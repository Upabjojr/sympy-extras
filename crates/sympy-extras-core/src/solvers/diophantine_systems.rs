//! Port of `sympy_extras/solvers/diophantine_systems.py`: systems of
//! Diophantine equations and inequalities, bounded problems, and linear
//! Diophantine systems with symbolic right-hand sides.
//!
//! [`diophantine_system`] gives *all* the integer solutions of a system of
//! polynomial equations with rational coefficients, with polynomial inequalities
//! (`<`, `<=`, `>`, `>=`, `!=`) beside them, as a list of [`IntegerFamily`]:
//! points, and families of points parametrised by integers. The system is reduced
//! step by step, each step keeping every integer solution (the reason is given
//! with each step):
//!
//! * an equation in one unknown `x`: `x` is one of its integer roots (the linear
//!   factors of the polynomial), each substituted in turn;
//! * an equation `x = g(y, ...)` with `x` of coefficient `±1` and in no other term:
//!   `g` has integer coefficients, so `x` is an integer whenever the others are,
//!   and is eliminated;
//! * the linear equations: their general integer solution, affine in free integer
//!   parameters (the column Hermite normal form `A U = H` with `U` unimodular,
//!   [`hermite_normal_form_with_transform`], so that the parametrisation is a
//!   bijection of `Z**k` onto the solutions), is substituted in the other
//!   equations, which are then solved for the parameters;
//! * an equation which factors: the solutions of the system are the union of those
//!   of the systems with one factor each (the zero set of `f*g` is the union of
//!   those of `f` and `g`);
//! * a bounded real solution set: the projection of the real solutions onto each
//!   unknown `x` is computed exactly by quantifier elimination ([`solution_set`], a
//!   union of intervals with algebraic endpoints); when every projection is bounded
//!   the integer points lie in the box of the integers of the projections, which
//!   are checked one by one with exact integer arithmetic (or, for a large box, the
//!   unknown with the fewest values is fixed and the fibres are bounded again). The
//!   bound is derived, not guessed: an empty projection proves that there is no
//!   solution at all, and an unbounded one that this step does not apply;
//! * an equation `F_1**e_1*...*F_k**e_k = m` with `m` a nonzero integer and `e_1 +
//!   ... + e_k >= 2`: each `F_i` (a polynomial with integer coefficients) takes a
//!   value `d_i` dividing `m`, so that the system is the union of the systems with
//!   the equations `F_i = d_i` added, over the finitely many `(d_1, ..., d_k)` with
//!   `d_1**e_1*...*d_k**e_k = m` (`x*y*z = 6`);
//! * a Gröbner basis for the lexicographic order (over `QQ`: the same complex
//!   solutions, hence the same integer ones), which is `[1]` when there is no
//!   solution and has an equation in the last unknown alone when the solutions are
//!   finitely many over the complex numbers;
//! * an equation which `diophantine` solves completely (the quadratics in three or
//!   more unknowns, the general Pythagorean equation included, by
//!   `diophantine_quadratic`): each family of its solutions is substituted in the other equations
//!   and inequalities, which are then solved for its parameters. A family which is
//!   not polynomial in its parameters (the powers of a unit of a Pell equation) can
//!   only end the reduction.
//!
//! Inequalities left over a family (`x > 0` on a family of a Pell equation, or over
//! infinitely many points of several parameters) are not dropped: the family is
//! marked as not `exact`, its points being solutions only where the inequalities
//! hold. A problem none of these steps solves within the time limit of the settings
//! (scaled by `time_scale`) raises `NotImplementedError`. Each answer is checked:
//! the points by exact substitution, the polynomial families by expansion.
//!
//! [`integer_points`] lists the integer points of a bounded set defined by
//! polynomial equations and inequalities (`x**2 + y**2 + z**2 <= 10`),
//! [`linear_system_cases`] gives the integer solutions of linear equations with
//! numeric coefficients and symbolic right-hand sides as cases on the parameters
//! (`2*x + 4*y = c` has solutions exactly when `c/2` is an integer), and
//! [`integer_solution_set`] writes the solutions as a set, which is how `solve`
//! answers with the domain `Integers` or `Naturals`.
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * the parameters of the families are integers `t0, t1, ...` (and the names of
//!   `diophantine`: `t`, `t_0`, `k`, `p`, `q`, ...), renamed when they would print
//!   as an unknown or a parameter of the problem; a half-line of integers `t >= a`
//!   is `a + s` with a parameter `s` which is a nonnegative integer (`Naturals0` in
//!   the sets of [`integer_solution_set`]);
//! * the sign flags of the unknowns (`positive`, `nonnegative`, `negative`,
//!   `nonpositive`, `nonzero`, `zero`) are constraints; other flags (`even`,
//!   `prime`) are refused (`ValueError`);
//! * the families may overlap (the cones of a homogeneous ternary quadratic, the
//!   factors of an equation): the solution set is their union;
//! * with symbolic right-hand sides, the solvability conditions are written
//!   `Contains(r/d, Integers)` and `Eq(r, 0)` with `r` a linear combination of the
//!   right-hand sides: they say the right thing for any value of the parameters,
//!   integer or not;
//! * with a symbolic coefficient `a` of an unknown the cases are those of its
//!   vanishing; under `Ne(a, 0)` the family is not exact, its integer points being
//!   those where the unknown solved for is an integer (the greatest common divisor
//!   of symbolic coefficients has no closed form), unless `a` is `1` or `-1` and the
//!   rest of the equation has integer values for the parameters known to be
//!   integers.
//!
//! References
//! ==========
//!
//! 1. H. Cohen, *A Course in Computational Algebraic Number Theory*, Springer 1993,
//!    section 2.4.3 (Hermite normal forms and the integer solutions of linear
//!    systems).
//! 2. D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*, 4th ed.,
//!    Springer, 2015, chapter 3 (elimination).
//! 3. G. E. Collins, Quantifier elimination for real closed fields by cylindrical
//!    algebraic decomposition, LNCS 33 (1975) (the exact projections of the bounded
//!    sets).
//! 4. L. J. Mordell, *Diophantine Equations*, Academic Press, 1969, chapter 1
//!    (finitely many solutions of `F_1*...*F_k = m` by the divisors of `m`).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::core::add::add;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head, RelOp};
use crate::core::expr::{is, is_expr};
use crate::core::function::{expand_default, tuple, xreplace_evaluated};
use crate::core::logic::{and_, boolean, false_, is_boolean};
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::relational::{eq, evaluate_relation, ne};
use crate::core::sorting::{sort_key, SortKey};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::ntheory::divisors;
use crate::numbers::*;
use crate::polys::cad::qe::{solution_set, Quantifier};
use crate::polys::domains::QQ;
use crate::polys::ideals::Ideal;
use crate::polys::polytools::{factor_list, Poly};
use crate::polys::rings::MonomialOrder;
use crate::sets::conditionset::condition_set;
use crate::sets::fancysets::image_set;
use crate::sets::sets::{contains_node, empty_set, interval_parts, is_set, point_set, product_set, union};
use crate::settings::settings;
use crate::solvers::diophantine as dio;
use crate::solvers::diophantine::{integer_of, integer_symbol, name_of, Exponents, Solution, Solutions};
use crate::solvers::diophantine_quadratic::handles_quadratic;
use crate::solvers::exponential_diophantine::next_choice;
use crate::solvers::integers::{hermite_normal_form_with_transform, IntMatrix};
use crate::timeout::attempt_within;

type R = PolyResult<Basic>;
/// A polynomial with rational coefficients, by the exponents of its monomials.
type RatTerms = BTreeMap<Exponents, Rat>;
/// A polynomial with integer coefficients, by the exponents of its monomials.
type IntTerms = BTreeMap<Exponents, Int>;
type Rule = HashMap<Basic, Basic>;

/// The most points of a box checked one by one before an unknown is fixed
/// (`_BOX`).
const BOX: i64 = 20000;
/// The most steps of a reduction (`_STEPS`).
const STEPS: usize = 4000;
/// The deepest reduction (`_DEPTH`).
const DEPTH: usize = 12;
/// The most systems a product equal to a constant is split into (`_SPLITS`).
const SPLITS: usize = 2000;

/// What ends a reduction: its budget is spent (`_GiveUp`), a statement is not
/// polynomial with rational coefficients in the unknowns (`_NotPolynomial`), or an
/// error of the computation.
#[derive(Debug, Clone, PartialEq)]
enum Stop {
    GiveUp,
    NotPolynomial(String),
    Error(PolyError),
}

impl From<PolyError> for Stop {
    fn from(e: PolyError) -> Stop {
        Stop::Error(e)
    }
}

type Reduced<T> = Result<T, Stop>;
/// The families of a system, `None` when the reduction does not end.
type Families = Reduced<Option<Vec<IntegerFamily>>>;

fn num(n: i64) -> Basic {
    Basic::int(n)
}

/// `NotImplementedError` of the Python (a missing part of the port is none).
fn is_not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(NOT_PORTED_PREFIX))
}

/// The errors of a polynomial which cannot be built: `BasePolynomialError`,
/// `NotImplementedError`, `ValueError`, `TypeError`.
fn is_no_polynomial(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) || is_not_implemented(e)
}

fn shown(items: &[Basic]) -> String {
    let names: Vec<String> = items.iter().map(|b| b.to_string()).collect();
    format!("[{}]", names.join(", "))
}

fn sorted_symbols(items: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let unique: BTreeSet<Basic> = items.into_iter().filter(|s| s.is_symbol()).collect();
    let mut result: Vec<Basic> = unique.into_iter().collect();
    result.sort_by_cached_key(sort_key);
    result
}

/// Integer solutions: the values of the unknowns, polynomials (or, for a Pell
/// equation, sums of powers of units) in integer `parameters`, for every value of
/// the parameters (a parameter with the flag `nonnegative` runs over the
/// nonnegative integers). A family without parameters is one point. `exact` is
/// `false` when the inequalities of the problem were not resolved on the family:
/// the solutions are then the points of the family at which they hold
/// (`IntegerFamily`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IntegerFamily {
    pub values: Vec<Basic>,
    pub parameters: Vec<Basic>,
    pub exact: bool,
}

impl IntegerFamily {
    pub fn new(values: Vec<Basic>, parameters: Vec<Basic>, exact: bool) -> IntegerFamily {
        IntegerFamily {
            values,
            parameters,
            exact,
        }
    }

    fn of_point(values: Vec<Basic>) -> IntegerFamily {
        IntegerFamily::new(values, Vec::new(), true)
    }

    pub fn is_point(&self) -> bool {
        self.parameters.is_empty()
    }

    /// The point as integers, `None` for a family with parameters.
    pub fn point(&self) -> Option<Vec<Int>> {
        if !self.parameters.is_empty() {
            return None;
        }
        self.values.iter().map(integer_of).collect()
    }

    /// The point of the family at these values of the parameters.
    pub fn at(&self, values: &[Int]) -> PolyResult<Solution> {
        let rule: Rule = self
            .parameters
            .iter()
            .cloned()
            .zip(values.iter().map(|v| Basic::integer(v.clone())))
            .collect();
        self.values
            .iter()
            .map(|e| expand_default(&xreplace_evaluated(e, &rule)?))
            .collect()
    }
}

impl fmt::Display for IntegerFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let written = |items: &[Basic]| -> String {
            let parts: Vec<String> = items.iter().map(|b| b.to_string()).collect();
            let comma: &str = if parts.len() == 1 { "," } else { "" };
            format!("({}{})", parts.join(", "), comma)
        };
        if self.parameters.is_empty() && self.exact {
            return write!(f, "IntegerFamily({})", written(&self.values));
        }
        let exact: &str = if self.exact { "" } else { ", exact=False" };
        write!(
            f,
            "IntegerFamily({}, {}{})",
            written(&self.values),
            written(&self.parameters),
            exact
        )
    }
}

// ---------------------------------------------------------------------------
// polynomials with integer coefficients

/// The terms of `e` as a polynomial with rational coefficients in the unknowns;
/// `None` when it is not one (`_polynomial_terms`).
fn polynomial_terms(e: &Basic, unknowns: &[Basic]) -> PolyResult<Option<RatTerms>> {
    if unknowns.is_empty() {
        // no term for 0, as below: 0 = 0 was taken for a false equation
        return Ok(e.as_rational().map(|v| {
            if v.is_zero() {
                RatTerms::new()
            } else {
                RatTerms::from([(Vec::new(), v.clone())])
            }
        }));
    }
    if !e.free_symbols().iter().all(|s| unknowns.contains(s)) {
        return Ok(None);
    }
    let poly: Poly = match Poly::new(e, unknowns) {
        Ok(poly) => poly,
        Err(e) if is_no_polynomial(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut terms: RatTerms = RatTerms::new();
    for (monomial, c) in poly.terms()? {
        let Some(value) = c.as_rational() else {
            return Ok(None);
        };
        if !value.is_zero() {
            terms.insert(monomial, value.clone());
        }
    }
    Ok(Some(terms))
}

/// The terms times the least common multiple of the denominators, and divided by
/// their greatest common divisor when `primitive` (`_integer_terms`).
fn integer_terms(terms: &RatTerms, primitive: bool) -> IntTerms {
    let scale: Int = terms.values().fold(Int::ONE, |s, c| lcm(&s, &denom(c)));
    let mut ints: IntTerms = terms
        .iter()
        .map(|(m, c)| (m.clone(), numer(c) * (&scale / denom(c))))
        .collect();
    let g: Int = ints.values().fold(Int::ZERO, |g, c| gcd(&g, c));
    if primitive && g > Int::ONE {
        for c in ints.values_mut() {
            *c = div_floor(c, &g);
        }
    }
    ints
}

/// The polynomial with these terms as an expression (`_expr_of`).
fn expr_of(terms: &IntTerms, unknowns: &[Basic]) -> R {
    let mut parts: Vec<Basic> = Vec::new();
    for (m, c) in terms.iter().rev() {
        let mut factors: Vec<Basic> = vec![Basic::integer(c.clone())];
        for (s, e) in unknowns.iter().zip(m) {
            if *e > 0 {
                factors.push(pow(s, &num(i64::from(*e)))?);
            }
        }
        parts.push(mul(&factors)?);
    }
    add(&parts)
}

/// The value of the polynomial at an integer point (`_value`).
fn value_at(terms: &IntTerms, point: &[Int]) -> Int {
    let mut total: Int = Int::ZERO;
    for (m, c) in terms {
        let mut v: Int = c.clone();
        for (x, e) in point.iter().zip(m) {
            if *e > 0 {
                v *= x.pow(*e as usize);
            }
        }
        total += v;
    }
    total
}

/// Whether `v op 0` (`_holds`).
fn holds(op: RelOp, v: &Int) -> bool {
    match op {
        RelOp::Eq => v.is_zero(),
        RelOp::Ne => !v.is_zero(),
        RelOp::Lt => *v < Int::ZERO,
        RelOp::Le => *v <= Int::ZERO,
        RelOp::Gt => *v > Int::ZERO,
        RelOp::Ge => *v >= Int::ZERO,
    }
}

/// The relation `e op 0`, evaluated (`_relation`).
fn relation(op: RelOp, e: &Basic) -> R {
    evaluate_relation(op, e, &Basic::zero())
}

/// `_substituted`.
fn substituted(e: &Basic, rule: &Rule) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    expand_default(&xreplace_evaluated(e, rule)?)
}

/// An inequality `expr op 0` (`op` one of `!=, <, <=, >, >=`) (`_Relation`).
#[derive(Debug, Clone)]
struct Relation {
    expr: Basic,
    op: RelOp,
}

impl Relation {
    fn formula(&self) -> R {
        relation(self.op, &self.expr)
    }

    fn substituted(&self, rule: &Rule) -> PolyResult<Relation> {
        Ok(Relation {
            expr: substituted(&self.expr, rule)?,
            op: self.op,
        })
    }
}

/// The relations `e op 0` of a statement: an expression (equal to zero), a
/// relation, or a conjunction of them (`_split_statement`).
fn split_statement(statement: &Basic) -> PolyResult<Vec<(Basic, RelOp)>> {
    match statement.head() {
        Head::BooleanTrue => Ok(Vec::new()),
        Head::BooleanFalse => Ok(vec![(Basic::one(), RelOp::Eq)]),
        Head::And => {
            let mut found: Vec<(Basic, RelOp)> = Vec::new();
            for a in statement.args() {
                if !is_boolean(a) || a.is_symbol() {
                    return Err(PolyError::Type(format!(
                        "a conjunction of relations is expected, got {}",
                        statement
                    )));
                }
                found.extend(split_statement(a)?);
            }
            Ok(found)
        }
        Head::Relational(op) => {
            let (lhs, rhs): (&Basic, &Basic) = (&statement.args()[0], &statement.args()[1]);
            if !is_expr(lhs) || !is_expr(rhs) {
                return Err(PolyError::Type(format!(
                    "a relation between expressions is expected, got {}",
                    statement
                )));
            }
            let difference: Basic = expand_default(&add(&[lhs.clone(), mul(&[num(-1), rhs.clone()])?])?)?;
            Ok(vec![(difference, *op)])
        }
        _ if is_expr(statement) => Ok(vec![(statement.clone(), RelOp::Eq)]),
        _ => Err(PolyError::Type(format!(
            "an equation, an inequality or a conjunction of them is expected, got {}",
            statement
        ))),
    }
}

/// The relation to zero the flag of a sign states (`_SIGN_FLAGS`).
fn sign_flag(name: Predicate, value: bool) -> Option<RelOp> {
    let op: RelOp = match name {
        Predicate::positive => RelOp::Gt,
        Predicate::negative => RelOp::Lt,
        Predicate::nonnegative => RelOp::Ge,
        Predicate::nonpositive => RelOp::Le,
        Predicate::nonzero => RelOp::Ne,
        Predicate::zero => RelOp::Eq,
        _ => return None,
    };
    Some(if value { op } else { op.negated() })
}

/// The flags which an integer has, and say nothing more (`_HARMLESS_FLAGS`).
const HARMLESS_FLAGS: [&str; 19] = [
    "integer",
    "rational",
    "real",
    "extended_real",
    "complex",
    "finite",
    "algebraic",
    "commutative",
    "hermitian",
    "infinite",
    "noninteger",
    "irrational",
    "transcendental",
    "imaginary",
    "extended_positive",
    "extended_negative",
    "extended_nonnegative",
    "extended_nonpositive",
    "extended_nonzero",
];

/// The flags which no integer has.
const FOREIGN_FLAGS: [&str; 5] = ["noninteger", "irrational", "transcendental", "imaginary", "infinite"];

/// The flags given to a symbol, sorted by name.
fn given_flags(u: &Basic) -> Vec<(Predicate, bool)> {
    let mut given: Vec<(Predicate, bool)> = Symbol(u.clone()).given_assumptions().to_vec();
    given.sort_by_key(|(p, _)| p.name());
    given
}

/// The relations `u op 0` the sign flags of an unknown state; `None` for a flag
/// which is no sign (`even`, `prime`) or which contradicts an integer
/// (`noninteger`) (`_flag_relations`).
fn flag_relations(u: &Basic) -> Option<Vec<RelOp>> {
    let mut found: Vec<RelOp> = Vec::new();
    for (name, value) in given_flags(u) {
        if let Some(op) = sign_flag(name, value) {
            found.push(op);
            continue;
        }
        if !HARMLESS_FLAGS.contains(&name.name()) {
            return None;
        }
        if value == FOREIGN_FLAGS.contains(&name.name()) {
            // a flag which no integer has
            return None;
        }
    }
    Some(found)
}

// ---------------------------------------------------------------------------
// the integers of a set of real numbers

/// The least integer `>= e` (`> e` if open) when `up`, the greatest `<= e` (`< e`)
/// otherwise, for a rational number or a real root; `None` for anything else
/// (`_first_integer`).
fn first_integer(e: &Basic, open: bool, up: bool) -> PolyResult<Option<Int>> {
    let Some(a) = crate::polys::cad::indexedroot::algebraic_of(e)? else {
        return Ok(None);
    };
    if let Some(value) = e.as_rational().filter(|v| rat_is_integer(v)) {
        let n: Int = numer(value);
        return Ok(Some(match (open, up) {
            (false, _) => n,
            (true, true) => n + Int::ONE,
            (true, false) => n - Int::ONE,
        }));
    }
    let f: Int = crate::polys::cad::samplepoints::floor_scaled(&a, 0)?;
    Ok(Some(if up { f + Int::ONE } else { f }))
}

/// The integers `low, ..., high` of a piece of a set (`high < low` for none).
type IntRange = (Int, Int);

/// `(start, end, left_open, right_open)` of an interval, `None` for another set.
fn as_interval(s: &Basic) -> Option<(Basic, Basic, bool, bool)> {
    matches!(s.head(), Head::Interval | Head::Reals).then(|| interval_parts(s))
}

fn is_infinite_end(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

/// The integers of a union of intervals and points with exact endpoints, as ranges
/// `(low, high)` sorted and disjoint; `None` when the set is unbounded (or not such
/// a union) (`_integer_ranges`).
fn integer_ranges(s: &Basic) -> PolyResult<Option<Vec<IntRange>>> {
    let mut pieces: Vec<IntRange> = Vec::new();
    match s.head() {
        Head::EmptySet => return Ok(Some(Vec::new())),
        Head::Union => {
            for part in s.args() {
                match integer_ranges(part)? {
                    Some(inner) => pieces.extend(inner),
                    None => return Ok(None),
                }
            }
        }
        Head::FiniteSet => {
            for e in s.args() {
                if let Some(value) = e.as_rational() {
                    if rat_is_integer(value) {
                        pieces.push((numer(value), numer(value)));
                    }
                } else if first_integer(e, false, true)?.is_none() {
                    return Ok(None);
                }
            }
        }
        _ => {
            let Some((start, end, left_open, right_open)) = as_interval(s) else {
                return Ok(None);
            };
            if is_infinite_end(&start) || is_infinite_end(&end) {
                return Ok(None);
            }
            let low: Option<Int> = first_integer(&start, left_open, true)?;
            let high: Option<Int> = first_integer(&end, right_open, false)?;
            let (Some(low), Some(high)) = (low, high) else {
                return Ok(None);
            };
            pieces.push((low, high));
        }
    }
    pieces.retain(|(low, high)| low <= high);
    pieces.sort();
    let mut merged: Vec<IntRange> = Vec::new();
    for (low, high) in pieces {
        match merged.last_mut() {
            Some(last) if low <= &last.1 + Int::ONE => {
                if high > last.1 {
                    last.1 = high;
                }
            }
            _ => merged.push((low, high)),
        }
    }
    Ok(Some(merged))
}

/// `_count`.
fn count(ranges: &[IntRange]) -> Int {
    ranges
        .iter()
        .fold(Int::ZERO, |total, (low, high)| total + high - low + Int::ONE)
}

/// `_members`.
fn members(ranges: &[IntRange]) -> Vec<Int> {
    let mut found: Vec<Int> = Vec::new();
    for (low, high) in ranges {
        let mut v: Int = low.clone();
        while v <= *high {
            found.push(v.clone());
            v += Int::ONE;
        }
    }
    found
}

/// A tenth of the time limit of the settings.
fn tenth_of_the_time() -> Option<f64> {
    settings().timeout.map(|t| t / 10.0)
}

/// The values of `x` at the real points of the formula, exactly (by a cylindrical
/// algebraic decomposition, within a tenth of the time limit); `None` when it is not
/// computed (`_real_projection`).
fn real_projection(formula: &Basic, x: &Basic, others: &[Basic]) -> PolyResult<Option<Basic>> {
    let prefix: Vec<(Quantifier, Basic)> = others.iter().map(|u| (Quantifier::Exists, u.clone())).collect();
    attempt_within(tenth_of_the_time(), || solution_set(formula, x, &prefix, None, true))
}

fn without(unknowns: &[Basic], x: &Basic) -> Vec<Basic> {
    unknowns.iter().filter(|u| *u != x).cloned().collect()
}

// ---------------------------------------------------------------------------
// the linear systems

/// The integer solutions of `A x = b` (`b` expressions in parameters of the
/// problem): the conditions on `b` for a solution, the values of `x` in the integer
/// parameters (the first of `parameters`, as many as the third value says), by the
/// column Hermite normal form `A U = H`: `x = U y` with `H y = b`, solved by forward
/// substitution, the entries of `y` at the zero columns of `H` free. A condition
/// which is `false` means no solution (`_hermite_solution`).
fn hermite_solution(a: &IntMatrix, b: &[Basic], parameters: &[Basic]) -> PolyResult<(Vec<Basic>, Vec<Basic>, usize)> {
    let n: usize = a[0].len();
    let (h, u) = hermite_normal_form_with_transform(a);
    let mut y: Vec<Option<Basic>> = vec![None; n];
    let mut conditions: Vec<Basic> = Vec::new();
    for i in 0..a.len() {
        let pivot: Option<usize> = (0..n).find(|j| !h[i][*j].is_zero() && (0..i).all(|r| h[r][*j].is_zero()));
        let mut terms: Vec<Basic> = vec![b[i].clone()];
        for j in 0..n {
            if let Some(known) = y[j].as_ref().filter(|_| !h[i][j].is_zero()) {
                terms.push(mul(&[Basic::integer(-h[i][j].clone()), known.clone()])?);
            }
        }
        let residual: Basic = expand_default(&add(&terms)?)?;
        let Some(p) = pivot else {
            conditions.push(eq(&residual, &Basic::zero())?);
            continue;
        };
        let quotient: Basic = expand_default(&mul(&[Basic::rational(Int::ONE, h[i][p].clone())?, residual])?)?;
        conditions.push(match quotient.as_rational() {
            Some(value) => boolean(rat_is_integer(value)),
            None => contains_node(&quotient, &Basic::atom(Head::Integers)),
        });
        y[p] = Some(quotient);
    }
    let mut free: usize = 0;
    let values_y: Vec<Basic> = y
        .into_iter()
        .map(|known| {
            known.unwrap_or_else(|| {
                free += 1;
                parameters[free - 1].clone()
            })
        })
        .collect();
    let mut values: Vec<Basic> = Vec::new();
    for row in &u {
        let mut terms: Vec<Basic> = Vec::new();
        for (c, value) in row.iter().zip(&values_y) {
            if !c.is_zero() {
                terms.push(mul(&[Basic::integer(c.clone()), value.clone()])?);
            }
        }
        values.push(expand_default(&add(&terms)?)?);
    }
    conditions.retain(|c| !matches!(c.head(), Head::BooleanTrue));
    Ok((conditions, values, free))
}

// ---------------------------------------------------------------------------
// the solutions of one equation by diophantine

/// The types whose solvers are complete (`complete` of `_diophantine_families`).
const COMPLETE: [dio::Kind; 10] = [
    dio::LINEAR,
    dio::UNIVARIATE,
    dio::BINARY_QUADRATIC,
    dio::HOMOGENEOUS_TERNARY_QUADRATIC,
    dio::HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL,
    dio::GENERAL_SUM_OF_SQUARES,
    dio::GENERAL_SUM_OF_EVEN_POWERS,
    dio::CUBIC_THUE,
    dio::BINARY_FORM,
    dio::GENERAL_PYTHAGOREAN,
];

/// `DiophantineEquation(e, unknowns)`, `None` on `TypeError` and `ValueError`.
fn analysed(e: &Basic, unknowns: &[Basic]) -> PolyResult<Option<dio::DiophantineEquation>> {
    match dio::DiophantineEquation::new(e, Some(unknowns)) {
        Ok(equation) => Ok(Some(equation)),
        Err(PolyError::Type(_) | PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// All the integer solutions of `e = 0` by the solvers of
/// [`crate::solvers::diophantine`], for each factor; `None` when a factor has no
/// solver whose answer is complete. The quadratics in three or more unknowns, the
/// general Pythagorean equation included, are solved completely by
/// [`crate::solvers::diophantine_quadratic`] (or refused with `NotImplemented`)
/// (`_diophantine_families`).
fn diophantine_families(
    e: &Basic,
    unknowns: &[Basic],
    taken: &BTreeSet<String>,
) -> PolyResult<Option<Vec<IntegerFamily>>> {
    let Some(whole) = analysed(e, unknowns)? else {
        return Ok(None);
    };
    let factors: Vec<Basic> = if whole.kind == Some(dio::GENERAL_SUM_OF_SQUARES) {
        // (factoring such expressions may hang, as diophantine says)
        vec![whole.equation.clone()]
    } else {
        factor_list(&whole.equation, unknowns)?
            .1
            .into_iter()
            .map(|(f, _)| f)
            .collect()
    };
    let mut name: String = "t".to_string();
    while taken.contains(&name) || unknowns.iter().any(|u| name_of(u) == name) {
        name.push('_');
    }
    let param: Basic = integer_symbol(&name);
    let mut families: Vec<IntegerFamily> = Vec::new();
    for f in &factors {
        let own: Vec<Basic> = unknowns.iter().filter(|u| f.has(u)).cloned().collect();
        if own.is_empty() {
            continue;
        }
        let Some(equation) = analysed(f, &own)? else {
            return Ok(None);
        };
        if !equation.kind.is_some_and(|k| COMPLETE.contains(&k)) && !handles_quadratic(&equation) {
            return Ok(None);
        }
        let mut solutions: Solutions = match dio::solve(&equation, &param) {
            Ok(solutions) => solutions,
            Err(e) if is_not_implemented(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        if [Some(dio::GENERAL_SUM_OF_SQUARES), Some(dio::GENERAL_SUM_OF_EVEN_POWERS)].contains(&equation.kind) {
            // the solvers give the representations in increasing nonnegative values
            let mut signed: Solutions = Solutions::new();
            for s in &solutions {
                let Some(ints) = s.iter().map(integer_of).collect::<Option<Vec<Int>>>() else {
                    return Ok(None);
                };
                for p in dio::signed_permutations(&ints) {
                    signed.insert(p.into_iter().map(Basic::integer).collect());
                }
            }
            solutions = signed;
        }
        let mut ordered: Vec<Solution> = solutions.into_iter().collect();
        ordered.sort_by_cached_key(|s| s.iter().map(sort_key).collect::<Vec<SortKey>>());
        for s in ordered {
            let values: Vec<Basic> = unknowns
                .iter()
                .map(|u| match own.iter().position(|o| o == u) {
                    Some(i) => s[i].clone(),
                    None => u.clone(),
                })
                .collect();
            let parameters: Vec<Basic> = sorted_symbols(values.iter().flat_map(|v| v.free_symbols()));
            families.push(IntegerFamily::new(values, parameters, true));
        }
    }
    if factors.is_empty() || polynomial_terms(e, unknowns)?.is_none() {
        return Ok(None);
    }
    let zero: Vec<Basic> = vec![Basic::zero(); unknowns.len()];
    let vanishes = |values: &[Basic]| -> PolyResult<bool> {
        let rule: Rule = unknowns.iter().cloned().zip(values.iter().cloned()).collect();
        Ok(expand_default(&xreplace_evaluated(e, &rule)?)? == Basic::zero())
    };
    if vanishes(&zero)? {
        // (diophantine adds the null solution where the solvers forget it)
        families.push(IntegerFamily::of_point(zero));
    }
    // every family is checked: the points exactly, the polynomial families by expansion
    for family in &families {
        if !family.is_point() && !are_polynomials(&family.values, &family.parameters)? {
            continue;
        }
        if !vanishes(&family.values)? {
            return Ok(None);
        }
    }
    Ok(Some(families))
}

/// Whether the values are polynomials with rational coefficients in the symbols.
fn are_polynomials(values: &[Basic], symbols: &[Basic]) -> PolyResult<bool> {
    for v in values {
        if polynomial_terms(v, symbols)?.is_none() {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// the reduction

/// A step of the reduction: the equations, the inequalities, the unknowns, the depth
/// (`_Step`).
type Step = fn(&mut Solver, &[Basic], &[Relation], &[Basic], usize) -> Families;

/// The step by step reduction of a system (see the module documentation)
/// (`_Solver`).
struct Solver {
    taken: BTreeSet<String>,
    steps: usize,
    counter: usize,
    reduced: BTreeSet<Vec<String>>,
}

fn others_than<T: Clone>(items: &[T], index: usize) -> Vec<T> {
    items
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, e)| e.clone())
        .collect()
}

/// The unknowns, with `value` in place of `x`.
fn mapping_of(unknowns: &[Basic], x: &Basic, value: &Basic) -> Vec<Basic> {
    unknowns
        .iter()
        .map(|u| if u == x { value.clone() } else { u.clone() })
        .collect()
}

/// The conjunction of the equations `e = 0` and of the inequalities.
fn system_formula(eqs: &[Basic], rels: &[Relation]) -> R {
    let mut parts: Vec<Basic> = Vec::new();
    for e in eqs {
        parts.push(eq(e, &Basic::zero())?);
    }
    for r in rels {
        parts.push(r.formula()?);
    }
    Ok(and_(&parts))
}

fn is_constant_only(terms: &RatTerms) -> bool {
    terms.len() == 1 && terms.keys().all(|m| m.iter().all(|e| *e == 0))
}

impl Solver {
    fn new(taken: BTreeSet<String>) -> Solver {
        Solver {
            taken,
            steps: 0,
            counter: 0,
            reduced: BTreeSet::new(),
        }
    }

    /// A new integer parameter (`parameter`).
    fn parameter(&mut self, nonnegative: bool) -> Basic {
        loop {
            let name: String = format!("{}{}", if nonnegative { "s" } else { "t" }, self.counter);
            self.counter += 1;
            if !self.taken.contains(&name) {
                return new_integer_symbol(&name, nonnegative);
            }
        }
    }

    fn parameters(&mut self, count: usize) -> Vec<Basic> {
        (0..count).map(|_| self.parameter(false)).collect()
    }

    /// The equations as primitive polynomials with integer coefficients and the
    /// inequalities with integer coefficients, those between numbers decided; `None`
    /// when one of them is false (`_normalized`).
    fn normalized(
        &self,
        eqs: &[Basic],
        rels: &[Relation],
        unknowns: &[Basic],
    ) -> Reduced<Option<(Vec<Basic>, Vec<Relation>)>> {
        let mut new_eqs: Vec<Basic> = Vec::new();
        let mut seen: BTreeSet<IntTerms> = BTreeSet::new();
        for e in eqs {
            let Some(terms) = polynomial_terms(&expand_default(e)?, unknowns)? else {
                return Err(Stop::NotPolynomial(e.to_string()));
            };
            if terms.is_empty() {
                continue;
            }
            if is_constant_only(&terms) {
                return Ok(None);
            }
            let mut ints: IntTerms = integer_terms(&terms, true);
            if ints.values().next_back().is_some_and(is_negative) {
                for c in ints.values_mut() {
                    *c = -c.clone();
                }
            }
            if !seen.insert(ints.clone()) {
                continue;
            }
            new_eqs.push(expr_of(&ints, unknowns)?);
        }
        let mut new_rels: Vec<Relation> = Vec::new();
        for r in rels {
            let Some(terms) = polynomial_terms(&expand_default(&r.expr)?, unknowns)? else {
                return Err(Stop::NotPolynomial(r.expr.to_string()));
            };
            if terms.is_empty() || is_constant_only(&terms) {
                let value: Int = terms.values().next().map_or(Int::ZERO, numer);
                if !holds(r.op, &value) {
                    return Ok(None);
                }
                continue;
            }
            new_rels.push(Relation {
                expr: expr_of(&integer_terms(&terms, false), unknowns)?,
                op: r.op,
            });
        }
        Ok(Some((new_eqs, new_rels)))
    }

    /// The integer solutions of the system in the unknowns, `None` when the
    /// reduction does not end (`solve`).
    fn solve(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        crate::timeout::check()?;
        self.steps += 1;
        if self.steps > STEPS || depth > DEPTH {
            return Err(Stop::GiveUp);
        }
        let Some((equations, relations)) = self.normalized(eqs, rels, unknowns)? else {
            return Ok(Some(Vec::new()));
        };
        if unknowns.is_empty() {
            return Ok(Some(vec![IntegerFamily::of_point(Vec::new())]));
        }
        let occurs = |u: &Basic| equations.iter().any(|e| e.has(u)) || relations.iter().any(|r| r.expr.has(u));
        let (used, free): (Vec<Basic>, Vec<Basic>) = unknowns.iter().cloned().partition(occurs);
        if !free.is_empty() {
            // the unknowns which occur nowhere are free
            if used.is_empty() {
                return Ok(Some(vec![IntegerFamily::new(
                    unknowns.to_vec(),
                    unknowns.to_vec(),
                    true,
                )]));
            }
            let Some(inner) = self.solve(&equations, &relations, &used, depth)? else {
                return Ok(None);
            };
            let mut results: Vec<IntegerFamily> = Vec::new();
            for f in &inner {
                results.push(composed(unknowns, &used, f, &free)?);
            }
            return Ok(Some(results));
        }
        let first: [Step; 3] = [Solver::by_univariate, Solver::by_unit, Solver::by_linear];
        for step in first {
            if let Some(found) = step(self, &equations, &relations, unknowns, depth)? {
                return Ok(Some(found));
            }
        }
        if equations.is_empty() {
            if let Some(found) = self.by_bounds(&equations, &relations, unknowns, depth)? {
                return Ok(Some(found));
            }
            return self.by_inequalities(&relations, unknowns);
        }
        let steps: Vec<Step> = if equations.len() == 1 && relations.is_empty() {
            vec![Solver::by_diophantine, Solver::by_product, Solver::by_bounds]
        } else {
            vec![
                Solver::by_factors,
                Solver::by_bounds,
                Solver::by_product,
                Solver::by_groebner,
                Solver::by_diophantine,
            ]
        };
        for step in steps {
            if let Some(found) = step(self, &equations, &relations, unknowns, depth)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// The solutions with the unknowns replaced by `mapping`, expressions in the
    /// `inner` unknowns, which are solved for (`_reduced`).
    fn reduce(
        &mut self,
        unknowns: &[Basic],
        mapping: &[Basic],
        inner: &[Basic],
        eqs: &[Basic],
        rels: &[Relation],
        depth: usize,
    ) -> Families {
        let rule: Rule = replacements(unknowns, mapping);
        let eqs: Vec<Basic> = eqs.iter().map(|e| substituted(e, &rule)).collect::<PolyResult<_>>()?;
        let rels: Vec<Relation> = rels.iter().map(|r| r.substituted(&rule)).collect::<PolyResult<_>>()?;
        let Some(found) = self.solve(&eqs, &rels, inner, depth + 1)? else {
            return Ok(None);
        };
        let mut results: Vec<IntegerFamily> = Vec::new();
        for f in &found {
            results.push(composed(mapping, inner, f, &[])?);
        }
        Ok(Some(results))
    }

    // the steps; each returns None when it does not apply or does not end

    /// An equation in one unknown: its integer roots (`_by_univariate`).
    fn by_univariate(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        for (i, e) in eqs.iter().enumerate() {
            let free: Vec<&Basic> = unknowns.iter().filter(|u| e.has(u)).collect();
            let [x] = free.as_slice() else { continue };
            let rest: Vec<Basic> = others_than(eqs, i);
            let others: Vec<Basic> = without(unknowns, x);
            let mut results: Vec<IntegerFamily> = Vec::new();
            for r in integer_roots(e, x)? {
                let mapping: Vec<Basic> = mapping_of(unknowns, x, &Basic::integer(r));
                match self.reduce(unknowns, &mapping, &others, &rest, rels, depth)? {
                    Some(found) => results.extend(found),
                    None => return Ok(None),
                }
            }
            return Ok(Some(results));
        }
        Ok(None)
    }

    /// An equation `±x + g = 0` with `x` in no term of `g`: `x = ∓g` is an integer for
    /// integer values of the others (`_by_unit`).
    fn by_unit(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        for (index, e) in eqs.iter().enumerate() {
            let Some(terms) = polynomial_terms(e, unknowns)? else {
                continue;
            };
            if terms.values().any(|t| !rat_is_integer(t)) {
                continue;
            }
            for (i, x) in unknowns.iter().enumerate() {
                let unit: Exponents = (0..unknowns.len()).map(|j| u32::from(j == i)).collect();
                let Some(c) = terms.get(&unit).filter(|c| abs(&numer(c)).is_one()) else {
                    continue;
                };
                if terms.keys().any(|m| m[i] > 0 && *m != unit) {
                    continue;
                }
                let sign: i64 = if rat_is_negative(c) { 1 } else { -1 };
                let rest: IntTerms = terms
                    .iter()
                    .filter(|(m, _)| **m != unit)
                    .map(|(m, v)| (m.clone(), numer(v)))
                    .collect();
                let value: Basic = expand_default(&mul(&[num(sign), expr_of(&rest, unknowns)?])?)?;
                let mapping: Vec<Basic> = mapping_of(unknowns, x, &value);
                return self.reduce(
                    unknowns,
                    &mapping,
                    &without(unknowns, x),
                    &others_than(eqs, index),
                    rels,
                    depth,
                );
            }
        }
        Ok(None)
    }

    /// The linear equations: their general integer solution substituted in the rest
    /// (`_by_linear`).
    fn by_linear(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        let n: usize = unknowns.len();
        let mut rest: Vec<Basic> = Vec::new();
        let mut a: IntMatrix = Vec::new();
        let mut b: Vec<Basic> = Vec::new();
        for e in eqs {
            let terms: Option<RatTerms> = polynomial_terms(e, unknowns)?
                .filter(|t| t.keys().all(|m| dio::degree_of(m) <= 1) && t.values().all(rat_is_integer));
            let Some(terms) = terms else {
                rest.push(e.clone());
                continue;
            };
            let at = |m: Exponents| terms.get(&m).map_or(Int::ZERO, numer);
            a.push(
                (0..n)
                    .map(|i| at((0..n).map(|j| u32::from(j == i)).collect()))
                    .collect(),
            );
            b.push(Basic::integer(-at(vec![0; n])));
        }
        if a.is_empty() {
            return Ok(None);
        }
        let parameters: Vec<Basic> = self.parameters(n);
        let (conditions, values, free) = hermite_solution(&a, &b, &parameters)?;
        if !conditions.is_empty() {
            // (the conditions of numbers are decided: one is false)
            return Ok(Some(Vec::new()));
        }
        self.reduce(unknowns, &values, &parameters[..free], &rest, rels, depth)
    }

    /// An equation which factors: the union over its factors (`_by_factors`).
    fn by_factors(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        for (i, e) in eqs.iter().enumerate() {
            let (_, factors) = factor_list(e, unknowns)?;
            if factors.len() < 2 {
                continue;
            }
            let mut results: Vec<IntegerFamily> = Vec::new();
            for (f, _) in factors {
                let mut system: Vec<Basic> = others_than(eqs, i);
                system.push(f);
                match self.solve(&system, rels, unknowns, depth + 1)? {
                    Some(found) => results.extend(found),
                    None => return Ok(None),
                }
            }
            return Ok(Some(results));
        }
        Ok(None)
    }

    /// A bounded set of real solutions: the integers of the box of its projections
    /// (`_by_bounds`).
    fn by_bounds(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        let formula: Basic = system_formula(eqs, rels)?;
        if formula == false_() {
            return Ok(Some(Vec::new()));
        }
        let mut ranges: Vec<Vec<IntRange>> = Vec::new();
        for x in unknowns {
            let Some(projection) = real_projection(&formula, x, &without(unknowns, x))? else {
                return Ok(None);
            };
            let Some(ints) = integer_ranges(&projection)? else {
                return Ok(None);
            };
            if ints.is_empty() {
                return Ok(Some(Vec::new()));
            }
            ranges.push(ints);
        }
        let counts: Vec<Int> = ranges.iter().map(|r| count(r)).collect();
        let size: Int = counts.iter().fold(Int::ONE, |size, c| size * c);
        if size <= Int::from(BOX) {
            return Ok(Some(points_of_box(eqs, rels, unknowns, &ranges)?));
        }
        // (the first of the least counts)
        let mut i: usize = 0;
        for (k, c) in counts.iter().enumerate() {
            if *c < counts[i] {
                i = k;
            }
        }
        if counts[i] > Int::from(BOX) || unknowns.len() == 1 {
            return Ok(None);
        }
        let x: &Basic = &unknowns[i];
        let others: Vec<Basic> = without(unknowns, x);
        let mut results: Vec<IntegerFamily> = Vec::new();
        for v in members(&ranges[i]) {
            let mapping: Vec<Basic> = mapping_of(unknowns, x, &Basic::integer(v));
            match self.reduce(unknowns, &mapping, &others, eqs, rels, depth)? {
                Some(found) => results.extend(found),
                None => return Ok(None),
            }
        }
        Ok(Some(results))
    }

    /// An equation `F_1**e_1*...*F_k**e_k = m`, `m` a nonzero integer: each `F_i`
    /// divides `m` (`_by_product`).
    fn by_product(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        let zero: Exponents = vec![0; unknowns.len()];
        for (index, e) in eqs.iter().enumerate() {
            let Some(terms) = polynomial_terms(e, unknowns)? else {
                continue;
            };
            let Some(constant) = terms.get(&zero).filter(|c| rat_is_integer(c)) else {
                continue;
            };
            // (the equations are normalised: their coefficients are integers)
            let others: IntTerms = terms
                .iter()
                .filter(|(m, _)| **m != zero)
                .map(|(m, c)| (m.clone(), numer(c)))
                .collect();
            let (content, factors) = factor_list(&expr_of(&others, unknowns)?, unknowns)?;
            let multiplicities: Vec<usize> = factors
                .iter()
                .map(|(_, k)| integer_of(k).and_then(|k| usize::try_from(k).ok()).unwrap_or(0))
                .collect();
            let Some(content) = integer_of(&content).filter(|_| multiplicities.iter().sum::<usize>() >= 2) else {
                continue;
            };
            let mut pieces: Vec<IntTerms> = Vec::new();
            for (f, _) in &factors {
                match polynomial_terms(f, unknowns)? {
                    Some(t) if t.values().all(rat_is_integer) => pieces.push(integer_terms(&t, false)),
                    _ => break,
                }
            }
            if pieces.len() < factors.len() {
                continue;
            }
            let (target, remainder) = div_mod_floor(&-numer(constant), &content);
            if !remainder.is_zero() {
                return Ok(Some(Vec::new()));
            }
            let assignments: Vec<Vec<Int>> = factorisations(&target, &multiplicities)?;
            if assignments.len() > SPLITS {
                continue;
            }
            let rest: Vec<Basic> = others_than(eqs, index);
            let mut results: Vec<IntegerFamily> = Vec::new();
            for assignment in assignments {
                let mut system: Vec<Basic> = rest.clone();
                for (t, d) in pieces.iter().zip(&assignment) {
                    let mut shifted: IntTerms = t.clone();
                    *shifted.entry(zero.clone()).or_insert(Int::ZERO) -= d;
                    system.push(expr_of(&shifted, unknowns)?);
                }
                match self.solve(&system, rels, unknowns, depth + 1)? {
                    Some(found) => results.extend(found),
                    None => return Ok(None),
                }
            }
            return Ok(Some(results));
        }
        Ok(None)
    }

    /// The reduced Gröbner basis for the lexicographic order, which has the same
    /// solutions (`_by_groebner`).
    fn by_groebner(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        let key_of = |eqs: &[Basic]| -> Vec<String> {
            let mut key: Vec<String> = eqs.iter().map(|e| e.to_string()).collect();
            key.sort();
            key.push("|".to_string());
            key.extend(unknowns.iter().map(name_of));
            key
        };
        let key: Vec<String> = key_of(eqs);
        if eqs.len() < 2 || self.reduced.contains(&key) {
            return Ok(None);
        }
        self.reduced.insert(key.clone());
        let found: Option<Vec<Basic>> = attempt_within(tenth_of_the_time(), || {
            let ideal = Ideal::new(eqs, unknowns, QQ, MonomialOrder::Grevlex)?;
            let basis = ideal.groebner_basis(Some(&MonomialOrder::Lex))?;
            basis.iter().map(|g| ideal.to_expr(g)).collect()
        })?;
        let Some(found) = found else {
            return Ok(None);
        };
        if found.iter().any(|g| g.as_rational().is_some_and(|v| !v.is_zero())) {
            return Ok(Some(Vec::new()));
        }
        let Some((basis, _)) = self.normalized(&found, &[], unknowns)? else {
            return Ok(Some(Vec::new()));
        };
        let new_key: Vec<String> = key_of(&basis);
        if new_key == key {
            return Ok(None);
        }
        self.reduced.insert(new_key);
        self.solve(&basis, rels, unknowns, depth + 1)
    }

    /// An equation which diophantine solves completely: its families substituted in the
    /// rest (`_by_diophantine`).
    fn by_diophantine(&mut self, eqs: &[Basic], rels: &[Relation], unknowns: &[Basic], depth: usize) -> Families {
        let mut order: Vec<((usize, u32), usize)> = Vec::new();
        for (i, e) in eqs.iter().enumerate() {
            let own: usize = unknowns.iter().filter(|u| e.has(u)).count();
            order.push(((own, degree(e, unknowns)?), i));
        }
        order.sort();
        let mut taken: BTreeSet<String> = self.taken.clone();
        taken.extend(unknowns.iter().map(name_of));
        for (_, i) in order {
            let e: &Basic = &eqs[i];
            let own: Vec<Basic> = unknowns.iter().filter(|u| e.has(u)).cloned().collect();
            let Some(families) = diophantine_families(e, &own, &taken)? else {
                continue;
            };
            let rest: Vec<Basic> = others_than(eqs, i);
            if let Some(found) = self.through_families(&families, &own, unknowns, &rest, rels, depth)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// The solutions on each family of the unknowns `own` of an equation: the other
    /// equations and the inequalities solved for its parameters (`_through_families`).
    fn through_families(
        &mut self,
        families: &[IntegerFamily],
        own: &[Basic],
        unknowns: &[Basic],
        rest: &[Basic],
        rels: &[Relation],
        depth: usize,
    ) -> Families {
        let mut results: Vec<IntegerFamily> = Vec::new();
        for family in families {
            // (the parameters made apart from those of the other families and of the unknowns, which may be
            // parameters of an outer family named as diophantine names them: t_0, k, p, q)
            let apart: Rule = family
                .parameters
                .iter()
                .filter(|p| !unknowns.contains(p))
                .map(|p| (p.clone(), fresh(p)))
                .collect();
            let mut mapping: Vec<Basic> = Vec::new();
            for u in unknowns {
                mapping.push(match own.iter().position(|o| o == u) {
                    Some(i) => substituted(&family.values[i], &apart)?,
                    None => u.clone(),
                });
            }
            let inner: Vec<Basic> = sorted_symbols(mapping.iter().flat_map(|m| m.free_symbols()));
            if !are_polynomials(&mapping, &inner)? {
                // (the powers of a unit of a Pell equation: nothing can be substituted)
                if !rest.is_empty() {
                    return Ok(None);
                }
                results.push(IntegerFamily::new(mapping, inner, rels.is_empty()));
                continue;
            }
            match self.reduce(unknowns, &mapping, &inner, rest, rels, depth) {
                Ok(Some(found)) => results.extend(found),
                Ok(None) | Err(Stop::NotPolynomial(_)) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
        Ok(Some(results))
    }

    /// Inequalities whose real solutions are unbounded: in one unknown, the integers of
    /// the intervals (a half-line `x >= a` is `a + s` for nonnegative `s`); in several,
    /// the unknowns themselves under the inequalities (`_by_inequalities`).
    fn by_inequalities(&mut self, rels: &[Relation], unknowns: &[Basic]) -> Families {
        let [x] = unknowns else {
            return Ok(Some(vec![IntegerFamily::new(
                unknowns.to_vec(),
                unknowns.to_vec(),
                false,
            )]));
        };
        let Some(found) = real_projection(&system_formula(&[], rels)?, x, &[])? else {
            return Ok(None);
        };
        let pieces: Vec<Basic> = if matches!(found.head(), Head::Union) {
            found.args().to_vec()
        } else {
            vec![found]
        };
        let mut results: Vec<IntegerFamily> = Vec::new();
        for piece in &pieces {
            if !is_set(piece) {
                return Ok(None);
            }
            if let Some(bounded) = integer_ranges(piece)? {
                if count(&bounded) > Int::from(BOX) {
                    return Ok(None);
                }
                results.extend(
                    members(&bounded)
                        .into_iter()
                        .map(|v| IntegerFamily::of_point(vec![Basic::integer(v)])),
                );
                continue;
            }
            let Some((start, end, left_open, right_open)) = as_interval(piece) else {
                return Ok(None);
            };
            let unbounded_below: bool = matches!(start.head(), Head::NegativeInfinity);
            let unbounded_above: bool = matches!(end.head(), Head::Infinity);
            if unbounded_below && unbounded_above {
                let t: Basic = self.parameter(false);
                results.push(IntegerFamily::new(vec![t.clone()], vec![t], true));
                continue;
            }
            let s: Basic = self.parameter(true);
            let value: Basic = if unbounded_above {
                let Some(low) = first_integer(&start, left_open, true)? else {
                    return Ok(None);
                };
                add(&[Basic::integer(low), s.clone()])?
            } else {
                let Some(high) = first_integer(&end, right_open, false)? else {
                    return Ok(None);
                };
                add(&[Basic::integer(high), mul(&[num(-1), s.clone()])?])?
            };
            results.push(IntegerFamily::new(vec![value], vec![s], true));
        }
        Ok(Some(results))
    }
}

/// The integer points of the box of the `ranges` which satisfy the system, checked
/// one by one.
fn points_of_box(
    eqs: &[Basic],
    rels: &[Relation],
    unknowns: &[Basic],
    ranges: &[Vec<IntRange>],
) -> Reduced<Vec<IntegerFamily>> {
    let mut compiled: Vec<(IntTerms, RelOp)> = Vec::new();
    for e in eqs {
        compiled.push((integer_terms(&checked_terms(e, unknowns)?, true), RelOp::Eq));
    }
    for r in rels {
        compiled.push((integer_terms(&checked_terms(&r.expr, unknowns)?, false), r.op));
    }
    let values: Vec<Vec<Int>> = ranges.iter().map(|r| members(r)).collect();
    let sizes: Vec<usize> = values.iter().map(|v| v.len()).collect();
    let mut choice: Vec<usize> = vec![0; sizes.len()];
    let mut points: Vec<IntegerFamily> = Vec::new();
    loop {
        crate::timeout::check()?;
        let point: Vec<Int> = choice.iter().zip(&values).map(|(i, v)| v[*i].clone()).collect();
        if compiled.iter().all(|(t, op)| holds(*op, &value_at(t, &point))) {
            points.push(IntegerFamily::of_point(point.into_iter().map(Basic::integer).collect()));
        }
        if !next_choice(&mut choice, &sizes) {
            return Ok(points);
        }
    }
}

/// `_checked_terms`.
fn checked_terms(e: &Basic, unknowns: &[Basic]) -> Reduced<RatTerms> {
    polynomial_terms(e, unknowns)?.ok_or_else(|| Stop::NotPolynomial(e.to_string()))
}

/// `_degree`.
fn degree(e: &Basic, unknowns: &[Basic]) -> PolyResult<u32> {
    Ok(polynomial_terms(e, unknowns)?
        .and_then(|terms| terms.keys().map(|m| dio::degree_of(m)).max())
        .unwrap_or(0))
}

/// The symbols which differ from their values, with these.
fn replacements(symbols: &[Basic], values: &[Basic]) -> Rule {
    symbols
        .iter()
        .zip(values)
        .filter(|(u, v)| u != v)
        .map(|(u, v)| (u.clone(), v.clone()))
        .collect()
}

/// The family of the outer unknowns: `mapping` (expressions in the `inner` unknowns)
/// at the values of an inner family; the `free` unknowns of the mapping are parameters
/// too (`_composed`).
fn composed(mapping: &[Basic], inner: &[Basic], family: &IntegerFamily, free: &[Basic]) -> PolyResult<IntegerFamily> {
    let rule: Rule = replacements(inner, &family.values);
    let values: Vec<Basic> = mapping
        .iter()
        .map(|m| substituted(m, &rule))
        .collect::<PolyResult<_>>()?;
    let mut parameters: Vec<Basic> = family.parameters.clone();
    parameters.extend(free.iter().cloned());
    Ok(IntegerFamily::new(values, parameters, family.exact))
}

/// The integer roots of a polynomial in `x` with integer coefficients, from its
/// linear factors (`_integer_roots`).
fn integer_roots(e: &Basic, x: &Basic) -> PolyResult<BTreeSet<Int>> {
    let gens: &[Basic] = std::slice::from_ref(x);
    let mut roots: BTreeSet<Int> = BTreeSet::new();
    for (f, _) in factor_list(e, gens)?.1 {
        let coefficients: Vec<Basic> = Poly::new(&f, gens)?.all_coeffs()?;
        if let [a, c] = coefficients.as_slice() {
            if let (Some(a), Some(c)) = (integer_of(a), integer_of(c)) {
                let (quotient, remainder) = div_mod_floor(&-c, &a);
                if remainder.is_zero() {
                    roots.insert(quotient);
                }
            }
        }
    }
    Ok(roots)
}

/// The tuples `(d_1, ..., d_k)` of integers with `d_1**e_1*...*d_k**e_k = m` for `m !=
/// 0` (`_factorisations`).
fn factorisations(m: &Int, exponents: &[usize]) -> PolyResult<Vec<Vec<Int>>> {
    let Some((e, rest)) = exponents.split_first() else {
        return Ok(if m.is_one() { vec![Vec::new()] } else { Vec::new() });
    };
    let mut found: Vec<Vec<Int>> = Vec::new();
    for d in divisors(&abs(m))? {
        crate::timeout::check()?;
        if !mod_floor(m, &d.pow(*e)).is_zero() {
            continue;
        }
        for signed in [d.clone(), -d.clone()] {
            for tail in factorisations(&div_floor(m, &signed.pow(*e)), rest)? {
                let mut assignment: Vec<Int> = vec![signed.clone()];
                assignment.extend(tail);
                found.push(assignment);
            }
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// the public functions

/// A system on the integer stand-ins of its unknowns.
struct Prepared {
    unknowns: Vec<Basic>,
    stand_ins: Vec<Basic>,
    eqs: Vec<Basic>,
    rels: Vec<Relation>,
}

/// The integer dummies with the names of the unknowns, and the rule which puts them.
fn stand_ins_of(unknowns: &[Basic]) -> (Vec<Basic>, Rule) {
    let stand_ins: Vec<Basic> = unknowns
        .iter()
        .map(|u| Dummy::new(&name_of(u), &[(Predicate::integer, true)]).0)
        .collect();
    let rule: Rule = unknowns.iter().cloned().zip(stand_ins.iter().cloned()).collect();
    (stand_ins, rule)
}

fn names_of(unknowns: &[Basic]) -> BTreeSet<String> {
    unknowns.iter().map(name_of).collect()
}

/// The unknowns, their integer stand-ins, the equations and the inequalities on the
/// stand-ins (the sign flags of the unknowns among them); `TypeError` for a statement
/// which is not polynomial with rational coefficients in the unknowns, `ValueError` for
/// a flag of an unknown which is no sign (`_prepared`).
fn prepared(statements: &[Basic], symbols: Option<&[Basic]>) -> PolyResult<Prepared> {
    let mut relations: Vec<(Basic, RelOp)> = Vec::new();
    for s in statements {
        relations.extend(split_statement(s)?);
    }
    let unknowns: Vec<Basic> = match symbols {
        Some(symbols) => symbols.to_vec(),
        None => sorted_symbols(relations.iter().flat_map(|(e, _)| e.free_symbols())),
    };
    if unknowns.is_empty() {
        return Err(value_error("no unknown to solve for".to_string()));
    }
    let (stand_ins, rule) = stand_ins_of(&unknowns);
    for u in &unknowns {
        let Some(ops) = flag_relations(u) else {
            return Err(value_error(format!("the flags of {} are not only those of a sign", u)));
        };
        relations.extend(ops.into_iter().map(|op| (u.clone(), op)));
    }
    let mut eqs: Vec<Basic> = Vec::new();
    let mut rels: Vec<Relation> = Vec::new();
    for (e, op) in &relations {
        let replaced: Basic = substituted(e, &rule)?;
        if polynomial_terms(&replaced, &stand_ins)?.is_none() {
            return Err(PolyError::Type(format!(
                "{} is not a polynomial with rational coefficients in {}",
                e,
                shown(&unknowns)
            )));
        }
        if *op == RelOp::Eq {
            eqs.push(replaced);
        } else {
            rels.push(Relation {
                expr: replaced,
                op: *op,
            });
        }
    }
    Ok(Prepared {
        unknowns,
        stand_ins,
        eqs,
        rels,
    })
}

fn is_nonnegative(p: &Basic) -> bool {
    is(p, Predicate::nonnegative) == Some(true)
}

/// The families with their parameters named for printing: the names of `diophantine`
/// (`t`, `k`, `p`, `q`, ...) are kept; the stand-ins of the unknowns, the parameters of
/// the reduction and those with the name of an unknown or of another parameter are
/// renamed `t0`, `t1`, ... (`s0`, ... for the nonnegative ones) (`_renamed`).
fn renamed(families: &[IntegerFamily], taken: &BTreeSet<String>) -> PolyResult<Vec<IntegerFamily>> {
    let mut result: Vec<IntegerFamily> = Vec::new();
    for family in families {
        let mut used: BTreeSet<String> = taken.clone();
        let mut rule: Rule = Rule::new();
        let mut again: Vec<&Basic> = Vec::new();
        for p in &family.parameters {
            let name: String = name_of(p);
            if used.contains(&name) || is_generated(&name) {
                again.push(p);
                continue;
            }
            if matches!(p.head(), Head::Dummy(..)) {
                rule.insert(p.clone(), new_integer_symbol(&name, is_nonnegative(p)));
            }
            used.insert(name);
        }
        let mut counters: [usize; 2] = [0, 0];
        for p in again {
            let nonnegative: bool = is_nonnegative(p);
            let counter: &mut usize = &mut counters[usize::from(nonnegative)];
            let name: String = loop {
                let name: String = format!("{}{}", if nonnegative { "s" } else { "t" }, counter);
                *counter += 1;
                if !used.contains(&name) {
                    break name;
                }
            };
            rule.insert(p.clone(), new_integer_symbol(&name, nonnegative));
            used.insert(name);
        }
        let parameters: Vec<Basic> = family
            .parameters
            .iter()
            .map(|p| rule.get(p).unwrap_or(p).clone())
            .collect();
        let values: Vec<Basic> = family
            .values
            .iter()
            .map(|v| substituted(v, &rule))
            .collect::<PolyResult<_>>()?;
        result.push(IntegerFamily::new(values, parameters, family.exact));
    }
    Ok(result)
}

/// The facts of a parameter.
fn parameter_facts(nonnegative: bool) -> Vec<(Predicate, bool)> {
    let mut facts: Vec<(Predicate, bool)> = vec![(Predicate::integer, true)];
    if nonnegative {
        facts.push((Predicate::nonnegative, true));
    }
    facts
}

/// `_integer_symbol`.
fn new_integer_symbol(name: &str, nonnegative: bool) -> Basic {
    Symbol::new(name, &parameter_facts(nonnegative)).0
}

/// A parameter like `p`, distinct from every other symbol (`_fresh`).
fn fresh(p: &Basic) -> Basic {
    Dummy::new(&name_of(p), &parameter_facts(is_nonnegative(p))).0
}

/// Whether the name is one of [`Solver::parameter`] (`t3`, `s0`), renamed from `0` in
/// each family (`_generated`).
fn is_generated(name: &str) -> bool {
    name.strip_prefix(['s', 't'])
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
}

/// Values of the parameters of a family at which it is the point: for one parameter
/// the integer roots of a coordinate minus its value, for several the zero values and
/// a small box; `None` when none is found (which proves nothing)
/// (`_parameter_values`).
fn parameter_values(family: &IntegerFamily, point: &[Basic]) -> PolyResult<Option<Vec<Int>>> {
    let lowest: Vec<i64> = family
        .parameters
        .iter()
        .map(|p| if is_nonnegative(p) { 0 } else { -2 })
        .collect();
    let mut trials: Vec<Vec<Int>> = Vec::new();
    if let [t] = family.parameters.as_slice() {
        for (value, target) in family.values.iter().zip(point) {
            let difference: Basic = expand_default(&add(&[value.clone(), mul(&[Basic::int(-1), target.clone()])?])?)?;
            if !difference.has(t) {
                continue;
            }
            let roots: BTreeSet<Int> = match integer_roots(&difference, t) {
                Ok(roots) => roots,
                Err(PolyError::Polys(..)) => return Ok(None),
                Err(e) => return Err(e),
            };
            let low: Int = Int::from(lowest[0]);
            trials = roots.into_iter().filter(|r| *r >= low).map(|r| vec![r]).collect();
            break;
        }
    } else {
        // the product of the ranges, the last one fastest
        trials.push(Vec::new());
        for lo in &lowest {
            trials = trials
                .iter()
                .flat_map(|head| {
                    (*lo..3).map(move |v| {
                        let mut values: Vec<Int> = head.clone();
                        values.push(Int::from(v));
                        values
                    })
                })
                .collect();
        }
    }
    for values in trials {
        crate::timeout::check()?;
        if family.at(&values)? == point {
            return Ok(Some(values));
        }
    }
    Ok(None)
}

/// The families without repetitions, the points first (sorted); a point which lies on
/// an exact family with parameters is dropped (every solution in one family where
/// possible: `(0, 0, 0)` beside `(t, t, t)`) (`_deduplicated`).
fn deduplicated(families: Vec<IntegerFamily>) -> PolyResult<Vec<IntegerFamily>> {
    let mut seen: HashSet<IntegerFamily> = HashSet::new();
    let (points, others): (Vec<IntegerFamily>, Vec<IntegerFamily>) = families
        .into_iter()
        .filter(|f| seen.insert(f.clone()))
        .partition(|f| f.is_point() && f.exact);
    let mut result: Vec<IntegerFamily> = Vec::new();
    for f in points {
        let mut covered: bool = false;
        for g in others.iter().filter(|g| g.exact && !g.is_point()) {
            if parameter_values(g, &f.values)?.is_some() {
                covered = true;
                break;
            }
        }
        if !covered {
            result.push(f);
        }
    }
    result.sort_by_cached_key(|f| f.values.iter().map(sort_key).collect::<Vec<SortKey>>());
    result.extend(others);
    Ok(result)
}

/// The reduction of the system, within the time limit of the settings; `None` when it
/// does not end (`_run`).
fn run(
    eqs: &[Basic],
    rels: &[Relation],
    unknowns: &[Basic],
    taken: &BTreeSet<String>,
) -> PolyResult<Option<Vec<IntegerFamily>>> {
    let mut solver: Solver = Solver::new(taken.clone());
    let found = attempt_within(settings().timeout, || match solver.solve(eqs, rels, unknowns, 0) {
        Ok(found) => Ok(found),
        Err(Stop::GiveUp | Stop::NotPolynomial(_)) => Ok(None),
        Err(Stop::Error(e)) => Err(e),
    })?;
    Ok(found.flatten())
}

/// All the integer solutions of a system of polynomial equations with rational
/// coefficients and of polynomial inequalities, as a list of [`IntegerFamily`] (points
/// first, sorted) whose values are in the order of `symbols` (by default the free
/// symbols, sorted).
///
/// An expression is an equation `e = 0`; the relations and their conjunctions are
/// accepted, and so are the sign flags of the unknowns. The reduction is described in
/// the module documentation; it raises `NotImplementedError` when it does not solve the
/// system (within the time limit of the settings), `TypeError` for a statement which is
/// not polynomial with rational coefficients in the unknowns (a parameter:
/// [`linear_system_cases`]), `ValueError` for a flag of an unknown which is no sign
/// (`diophantine_system`).
pub fn diophantine_system(equations: &[Basic], symbols: Option<&[Basic]>) -> PolyResult<Vec<IntegerFamily>> {
    let system: Prepared = prepared(equations, symbols)?;
    let taken: BTreeSet<String> = names_of(&system.unknowns);
    let Some(found) = run(&system.eqs, &system.rels, &system.stand_ins, &taken)? else {
        return Err(PolyError::NotImplemented(format!(
            "the system {} is not solved",
            shown(equations)
        )));
    };
    deduplicated(renamed(&found, &taken)?)
}

/// The integer points, sorted, of a bounded set given by polynomial equations and
/// inequalities with rational coefficients (the coordinates in the order of `symbols`).
/// The bound of each coordinate is computed exactly (the projection of the real points
/// by quantifier elimination); `ValueError` when the set of real points is not bounded,
/// `NotImplementedError` when the projections are not computed within the time limit
/// (`integer_points`).
pub fn integer_points(constraints: &[Basic], symbols: Option<&[Basic]>) -> PolyResult<Vec<Vec<Int>>> {
    let system: Prepared = prepared(constraints, symbols)?;
    let unknowns: &[Basic] = &system.stand_ins;
    let mut solver: Solver = Solver::new(names_of(&system.unknowns));
    let not_listed =
        || PolyError::NotImplemented(format!("the integer points of {} are not listed", shown(constraints)));
    let error_of = |stop: Stop| match stop {
        Stop::Error(e) => e,
        Stop::NotPolynomial(e) => PolyError::Type(format!("{} is not a polynomial", e)),
        Stop::GiveUp => not_listed(),
    };
    let Some((eqs, rels)) = solver
        .normalized(&system.eqs, &system.rels, unknowns)
        .map_err(error_of)?
    else {
        return Ok(Vec::new());
    };
    let found: Option<Vec<IntegerFamily>> = match solver.by_bounds(&eqs, &rels, unknowns, 0) {
        Ok(found) => found,
        Err(Stop::GiveUp) => None,
        Err(stop) => return Err(error_of(stop)),
    };
    let Some(found) = found else {
        let formula: Basic = system_formula(&eqs, &rels)?;
        for x in unknowns {
            let Some(projection) = real_projection(&formula, x, &without(unknowns, x))? else {
                return Err(PolyError::NotImplemented(format!(
                    "the projections of {} are not computed",
                    shown(constraints)
                )));
            };
            if integer_ranges(&projection)?.is_none() {
                return Err(value_error(format!("the set {} is not bounded", shown(constraints))));
            }
        }
        return Err(not_listed());
    };
    let points: Option<BTreeSet<Vec<Int>>> = found.iter().map(|f| f.point()).collect();
    Ok(points.ok_or_else(not_listed)?.into_iter().collect())
}

/// The integer solutions of an equation `e = 0` of a type which `diophantine` has no
/// solver for, by the reduction of [`diophantine_system`] (a bounded set of real
/// solutions, a product of polynomials equal to a constant): a set of tuples in the order
/// of `unknowns`, with integer parameters; `None` when it is not solved
/// (`solve_unsupported_equation`).
pub fn solve_unsupported_equation(e: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Solutions>> {
    let (stand_ins, rule) = stand_ins_of(unknowns);
    let replaced: Basic = substituted(e, &rule)?;
    if polynomial_terms(&replaced, &stand_ins)?.is_none() {
        return Ok(None);
    }
    let taken: BTreeSet<String> = names_of(unknowns);
    let found = run(std::slice::from_ref(&replaced), &[], &stand_ins, &taken)?;
    let Some(found) = found.filter(|f| f.iter().all(|f| f.exact)) else {
        return Ok(None);
    };
    Ok(Some(renamed(&found, &taken)?.into_iter().map(|f| f.values).collect()))
}

// ---------------------------------------------------------------------------
// linear systems with symbolic right-hand sides

/// A condition on the parameters and the families of the solutions where it holds.
pub type LinearCase = (Basic, Vec<IntegerFamily>);

/// The integer solutions of linear equations in the unknowns `symbols` with integer
/// coefficients and right-hand sides which are any expressions in parameters: pairs
/// `(condition, families)`, the families being the solutions where the condition on the
/// parameters holds (there is none where no condition holds). The conditions are those of
/// the Hermite normal form of the matrix: `Contains(r/d, Integers)` for a pivot `d` and
/// `Eq(r, 0)` for a row without pivot, `r` a linear combination of the right-hand sides.
/// When the coefficients of the unknowns are themselves symbolic the equation (only one)
/// is split by the vanishing of the coefficients: an unknown `x` of coefficient `a` (an
/// integer one first) is `(c - b*y - ...)/a` under `Ne(a, 0)`, a family which is not
/// `exact`: its solutions are its points at which `x` is an integer (the greatest common
/// divisor of symbolic coefficients has no closed form); the case `Eq(a, 0)` is solved
/// again without `x` (which is then free). For `a = 1` or `-1` the family is exact when
/// the right-hand side and the other coefficients are polynomials with integer
/// coefficients in the parameters `integers`, known to be integers (they could be anything
/// else). `TypeError` for equations of another kind (`linear_system_cases`).
pub fn linear_system_cases(equations: &[Basic], symbols: &[Basic], integers: &[Basic]) -> PolyResult<Vec<LinearCase>> {
    let mut rows: Vec<Basic> = Vec::new();
    for s in equations {
        for (e, op) in split_statement(s)? {
            if op != RelOp::Eq {
                return Err(PolyError::Type(format!("linear equations are expected, got {}", s)));
            }
            rows.push(e);
        }
    }
    let n: usize = symbols.len();
    let mut taken: BTreeSet<String> = names_of(symbols);
    for e in &rows {
        taken.extend(e.free_symbols().iter().filter(|s| s.is_symbol()).map(name_of));
    }
    let mut solver: Solver = Solver::new(taken.clone());
    let mut matrix: Vec<Vec<Basic>> = Vec::new();
    let mut rhs: Vec<Basic> = Vec::new();
    for e in &rows {
        let not_linear = || PolyError::Type(format!("{} is not linear in {}", e, shown(symbols)));
        let poly: Poly = match Poly::new(e, symbols) {
            Ok(poly) => poly,
            Err(e) if is_no_polynomial(&e) => return Err(not_linear()),
            Err(e) => return Err(e),
        };
        if poly.total_degree() > 1 {
            return Err(not_linear());
        }
        let mut row: Vec<Basic> = Vec::new();
        for i in 0..n {
            row.push(poly.nth(&(0..n).map(|j| u32::from(j == i)).collect::<Vec<u32>>())?);
        }
        matrix.push(row);
        rhs.push(expand_default(&mul(&[num(-1), poly.nth(&vec![0; n])?])?)?);
    }
    for (row, right) in matrix.iter_mut().zip(rhs.iter_mut()) {
        let values: Option<Vec<Rat>> = row.iter().map(|c| c.as_rational().cloned()).collect();
        if let Some(values) = values {
            // (rational coefficients: the equation times the lcm of their denominators)
            let scale: Int = values.iter().fold(Int::ONE, |s, c| lcm(&s, &denom(c)));
            *row = values
                .iter()
                .map(|c| Basic::integer(numer(c) * (&scale / denom(c))))
                .collect();
            *right = expand_default(&mul(&[Basic::integer(scale), right.clone()])?)?;
        }
    }
    let numeric: Option<IntMatrix> = matrix.iter().map(|row| row.iter().map(integer_of).collect()).collect();
    if let Some(a) = numeric.filter(|a| !a.is_empty()) {
        let parameters: Vec<Basic> = solver.parameters(n);
        let (conditions, values, free) = hermite_solution(&a, &rhs, &parameters)?;
        if conditions.contains(&false_()) {
            return Ok(Vec::new());
        }
        let family: IntegerFamily = IntegerFamily::new(values, parameters[..free].to_vec(), true);
        return Ok(vec![(and_(&conditions), renamed(&[family], &taken)?)]);
    }
    let ([row], [right]) = (matrix.as_slice(), rhs.as_slice()) else {
        if matrix.is_empty() {
            // (A[0] of the empty matrix)
            return Err(PolyError::Index("list index out of range".to_string()));
        }
        return Err(PolyError::Type(
            "symbolic coefficients of the unknowns are taken in one equation only".to_string(),
        ));
    };
    symbolic_cases(row, right, &mut solver, integers)?
        .into_iter()
        .map(|(c, f)| Ok((c, renamed(&f, &taken)?)))
        .collect()
}

/// Whether `e` is a polynomial with integer coefficients in the symbols `integers`,
/// hence an integer (`_integer_valued`).
fn integer_valued(e: &Basic, integers: &[Basic]) -> PolyResult<bool> {
    if !e.free_symbols().iter().all(|s| integers.contains(s)) {
        return Ok(false);
    }
    Ok(polynomial_terms(e, integers)?.is_some_and(|terms| terms.values().all(rat_is_integer)))
}

/// The cases of `sum(a_i*x_i) = c` by the vanishing of the symbolic coefficients (see
/// [`linear_system_cases`]) (`_symbolic_cases`).
fn symbolic_cases(
    coefficients: &[Basic],
    c: &Basic,
    solver: &mut Solver,
    integers: &[Basic],
) -> PolyResult<Vec<LinearCase>> {
    let n: usize = coefficients.len();
    let nonzero: Vec<usize> = (0..n).filter(|i| coefficients[*i] != Basic::zero()).collect();
    if nonzero.is_empty() {
        let condition: Basic = eq(c, &Basic::zero())?;
        if condition == false_() {
            return Ok(Vec::new());
        }
        let parameters: Vec<Basic> = solver.parameters(n);
        return Ok(vec![(
            condition,
            vec![IntegerFamily::new(parameters.clone(), parameters, true)],
        )]);
    }
    // an integer coefficient first (1 or -1 best): it is not zero
    let numeric = || {
        nonzero
            .iter()
            .copied()
            .filter(|i| integer_of(&coefficients[*i]).is_some())
    };
    let unit: Option<usize> = numeric().find(|i| integer_of(&coefficients[*i]).is_some_and(|v| abs(&v).is_one()));
    let k: usize = unit.or_else(|| numeric().next()).unwrap_or(nonzero[0]);
    let a: &Basic = &coefficients[k];
    let mut chosen: Vec<Basic> = Vec::new();
    let mut terms: Vec<Basic> = vec![c.clone()];
    for (i, coefficient) in coefficients.iter().enumerate() {
        if i != k {
            let p: Basic = solver.parameter(false);
            terms.push(mul(&[num(-1), coefficient.clone(), p.clone()])?);
            chosen.push(p);
        }
    }
    let value: Basic = expand_default(&mul(&[add(&terms)?, pow(a, &num(-1))?])?)?;
    let mut values: Vec<Basic> = chosen.clone();
    values.insert(k, value);
    // (the value of x_k is an integer at some values of the parameters only, unless a = 1 or -1 and the others
    // are integers)
    let mut exact: bool = unit.is_some() && integer_valued(c, integers)?;
    for (i, coefficient) in coefficients.iter().enumerate() {
        exact = exact && (i == k || integer_valued(coefficient, integers)?);
    }
    let family: IntegerFamily = IntegerFamily::new(values, chosen, exact);
    let mut cases: Vec<LinearCase> = vec![(ne(a, &Basic::zero())?, vec![family])];
    let zero: Basic = eq(a, &Basic::zero())?;
    if integer_of(a).is_none() && zero != false_() {
        // the case a = 0: a symbol is replaced by 0 in the other coefficients
        let mut rule: Rule = Rule::new();
        if a.is_symbol() {
            rule.insert(a.clone(), Basic::zero());
        }
        let mut rest: Vec<Basic> = Vec::new();
        for (i, coefficient) in coefficients.iter().enumerate() {
            rest.push(if i == k {
                Basic::zero()
            } else {
                substituted(coefficient, &rule)?
            });
        }
        for (condition, families) in symbolic_cases(&rest, &substituted(c, &rule)?, solver, integers)? {
            let both: Basic = and_(&[zero.clone(), condition]);
            if both != false_() {
                cases.push((both, families));
            }
        }
    }
    Ok(cases)
}

// ---------------------------------------------------------------------------
// the sets of solve

/// The points of a family: a point, or the image of the integers (of the nonnegative
/// integers for a nonnegative parameter) (`_image`).
fn image(family: &IntegerFamily) -> R {
    if family.is_point() {
        return point_set(&[tuple(family.values.clone())]);
    }
    let bases: Vec<Basic> = family
        .parameters
        .iter()
        .map(|p| {
            Basic::atom(if is_nonnegative(p) {
                Head::Naturals0
            } else {
                Head::Integers
            })
        })
        .collect();
    if family.values == family.parameters && bases.len() > 1 {
        return product_set(&bases);
    }
    image_set(&tuple(family.parameters.clone()), &tuple(family.values.clone()), &bases)
}

/// The union of the points of the families: the points as a finite set, the families as
/// images of the integers (of the nonnegative integers for a nonnegative parameter), those
/// which are not exact under `condition` (one `ConditionSet` of the unknowns `symbols`)
/// (`families_as_set`).
pub fn families_as_set(families: &[IntegerFamily], symbols: &[Basic], condition: &Basic) -> R {
    let points: Vec<Basic> = families
        .iter()
        .filter(|f| f.is_point() && f.exact)
        .map(|f| tuple(f.values.clone()))
        .collect();
    let mut parts: Vec<Basic> = Vec::new();
    if !points.is_empty() {
        parts.push(point_set(&points)?);
    }
    let mut inexact: Vec<Basic> = Vec::new();
    for f in families {
        if !f.exact {
            inexact.push(image(f)?);
        } else if !f.is_point() {
            parts.push(image(f)?);
        }
    }
    if !inexact.is_empty() {
        parts.push(condition_set(&tuple(symbols.to_vec()), condition, &union(&inexact)?)?);
    }
    if parts.is_empty() {
        return Ok(empty_set());
    }
    union(&parts)
}

/// The integer solutions of [`diophantine_system`] as a set of the core
/// ([`families_as_set`]), the families which are not exact under the condition of the
/// statements and of the sign flags of the unknowns. The unknowns are integers;
/// `NotImplementedError` when the system is not solved (`integer_solution_set`).
pub fn integer_solution_set(statements: &[Basic], symbols: &[Basic]) -> R {
    let families: Vec<IntegerFamily> = diophantine_system(statements, Some(symbols))?;
    families_as_set(&families, symbols, &statements_condition(statements, symbols)?)
}

/// The inequalities of the statements and the sign flags of the unknowns as one
/// conjunction, the condition of the families which are not exact (they satisfy the
/// equations) (`statements_condition`).
pub fn statements_condition(statements: &[Basic], symbols: &[Basic]) -> R {
    let mut relations: Vec<Basic> = Vec::new();
    for s in statements {
        for (e, op) in split_statement(s)? {
            if op != RelOp::Eq {
                relations.push(relation(op, &e)?);
            }
        }
    }
    for u in symbols {
        for op in flag_relations(u).unwrap_or_default() {
            relations.push(relation(op, u)?);
        }
    }
    Ok(and_(&relations))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbols<const N: usize>(names: [&str; N]) -> [Basic; N] {
        names.map(|n| Symbol::new(n, &[]).0)
    }

    fn sum(parts: &[Basic]) -> Basic {
        add(parts).unwrap()
    }

    fn times(c: i64, factors: &[&Basic]) -> Basic {
        let mut all: Vec<Basic> = vec![num(c)];
        all.extend(factors.iter().map(|f| (*f).clone()));
        mul(&all).unwrap()
    }

    fn written(families: &[IntegerFamily]) -> Vec<String> {
        families.iter().map(|f| f.to_string()).collect()
    }

    #[test]
    fn factorisations_of_a_constant() {
        assert_eq!(factorisations(&int(1), &[]).unwrap(), vec![Vec::<Int>::new()]);
        assert_eq!(factorisations(&int(-4), &[2, 1]).unwrap().len(), 4);
        assert!(is_generated("t3") && is_generated("s0") && !is_generated("t") && !is_generated("t_0"));
    }

    #[test]
    fn products_and_boxes() {
        let [x, y, z] = symbols(["x", "y", "z"]);
        let unknowns: [Basic; 3] = [x.clone(), y.clone(), z.clone()];
        let system: Vec<Basic> = vec![
            sum(&[times(1, &[&x, &y, &z]), num(-6)]),
            sum(&[x.clone(), y.clone(), z.clone(), num(-6)]),
        ];
        let found = diophantine_system(&system, Some(&unknowns)).unwrap();
        assert_eq!(found.len(), 6);
        assert_eq!(found[0].to_string(), "IntegerFamily((1, 2, 3))");
        let ball: Basic = evaluate_relation(
            RelOp::Le,
            &sum(&[times(1, &[&x, &x]), times(1, &[&y, &y]), times(1, &[&z, &z])]),
            &num(10),
        )
        .unwrap();
        assert_eq!(integer_points(&[ball], Some(&unknowns)).unwrap().len(), 147);
        let line: Basic = evaluate_relation(RelOp::Gt, &x, &y).unwrap();
        assert!(matches!(integer_points(&[line], None), Err(PolyError::Value(_))));
    }

    #[test]
    fn half_lines_and_cases() {
        let [x, y, a, c] = symbols(["x", "y", "a", "c"]);
        let unknowns: [Basic; 2] = [x.clone(), y.clone()];
        let system: Vec<Basic> = vec![
            sum(&[x.clone(), times(-3, &[&y]), num(-1)]),
            evaluate_relation(RelOp::Gt, &x, &num(0)).unwrap(),
        ];
        let found = diophantine_system(&system, Some(&unknowns)).unwrap();
        assert_eq!(written(&found), ["IntegerFamily((3*s0 + 1, s0), (s0,))"]);
        let set: Basic = integer_solution_set(&system, &unknowns).unwrap();
        assert_eq!(set.to_string(), "ImageSet(Lambda(s0, (3*s0 + 1, s0)), Naturals0)");
        let cases = linear_system_cases(
            &[sum(&[times(6, &[&x]), times(10, &[&y]), times(-1, &[&c])])],
            &unknowns,
            &[],
        )
        .unwrap();
        assert_eq!(cases.len(), 1);
        assert_eq!(cases[0].0.to_string(), "Contains(c/2, Integers)");
        assert_eq!(written(&cases[0].1), ["IntegerFamily((c - 5*t0, -c/2 + 3*t0), (t0,))"]);
        let cases = linear_system_cases(
            &[sum(&[times(1, &[&a, &x]), times(2, &[&y]), times(-1, &[&c])])],
            &unknowns,
            &[],
        )
        .unwrap();
        assert_eq!(
            written(&cases[0].1),
            ["IntegerFamily((t0, -a*t0/2 + c/2), (t0,), exact=False)"]
        );
    }
}
