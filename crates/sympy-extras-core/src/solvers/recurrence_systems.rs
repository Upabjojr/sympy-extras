//! Port of `sympy_extras/solvers/recurrence_systems.py`, whose documentation follows.
//!
//! Systems of linear recurrences, and linear recurrences in two indices.
//!
//! # Systems
//!
//! `rsolve_linear_system` solves a square system of linear recurrences
//! in the functions `y_1(n), \ldots, y_k(n)`, each equation a linear
//! combination of shifts `y_j(n + s)` with coefficients rational in `n` (and
//! in parameters) and a right-hand side which is a sum of hypergeometric
//! terms in `n`. The steps:
//!
//! 1. **The state.** Each function has a highest shift `t_j` over the
//!    equations; the state is the vector `X(n)` of the lower shifts
//!    `y_j(n + s)`, `s < t_j`, and the equations are written `L(n) T(n) +
//!    S(n) X(n) = b(n)` on the vector `T(n)` of the highest shifts.
//! 2. **The shuffle.** When the leading matrix `L` is singular, a vector
//!    `v` of its left kernel combines the equations into one without
//!    highest shifts, `c(n) X(n) = h(n)`; it replaces an equation `e` with
//!    `v_e(n) \ne 0` at every `n \ge 0` after being shifted to `c(n + 1)
//!    X(n + 1) = h(n + 1)`, and `c(0) X(0) = h(0)` constrains the initial
//!    state (the system is equivalent: `v_e` vanishes at no index). It is
//!    Luenberger's shuffle algorithm for descriptor systems [3] on the
//!    equations of the recurrences (Abramov's EG-eliminations [1] are its
//!    fraction-free form). A combination without any term leaves a function
//!    free (or the system inconsistent): `None`.
//! 3. **The explicit system** `X(n + 1) = A(n) X(n) + F(n)` and the initial
//!    state: the constraints of the shuffle and the initial values (given at
//!    any index: the value of `y_j(m)` is an affine function of `X(0)`,
//!    found by running the system) are solved for `X(0)`; the free
//!    coordinates (the last ones are eliminated first, so that the first
//!    values stay free) are the constants, `C_i` for the coordinate `i`
//!    of the state (`C0, C1, ...` when no value is determined).
//! 4. **Uncoupling** by a cyclic vector for each component [1] [2]: the
//!    rows `r_0 = e_c`, `r_{i + 1}(n) = r_i(n + 1) A(n)` (and `s_{i + 1}(n) =
//!    r_i(n + 1) F(n) + s_i(n + 1)`) give `x_c(n + i) = r_i(n) X(n) +
//!    s_i(n)`; the first `r_K` in the span of the previous ones, `r_K =
//!    \sum \lambda_i r_i`, gives the scalar recurrence `x_c(n + K) - \sum
//!    \lambda_i(n) x_c(n + i) = s_K(n) - \sum \lambda_i(n) s_i(n)` of the
//!    least order for that component, its denominators cleared. It is
//!    solved by `rsolve_linear` from the
//!    values of the component computed by running the system (as many as
//!    the order, and the values after the nonnegative integer zeros of its
//!    leading coefficient, which the scalar recurrence does not determine),
//!    so that the constants of the components agree. The functions are
//!    first grouped by the strongly connected components of the graph of
//!    `A` (block triangular form): the components of a block are tried first
//!    on the block alone, the components of the earlier blocks entering its
//!    right-hand side (a lower order); when `rsolve_linear` does not
//!    take that right-hand side (a sum) and the order is 1, the solution is
//!    written `H(n) (x(0) - \sum_{i < n} rhs(i)/(p_0(i) H(i)))` with `H` the
//!    solution of the homogeneous equation; failing that, the cyclic vector
//!    of the whole system is used. A component whose scalar recurrence is
//!    not solved gives `None`.
//! 5. **The check**: the solution is substituted into the equations at the
//!    first indices and compared with the initial values (exactly);
//!    `None` if it fails.
//!
//! **Parameters.** Where the parameters make the leading matrix singular,
//! the pivot of a shuffle vanish or the constraints of the initial state
//! degenerate (zeros of minors free of `n`), the structure of the system
//! changes: at each such isolated value the system is solved again, a case
//! `Eq(a, value)` of every component, before the generic solution (whose
//! components carry the cases of `rsolve_linear`, where characteristic
//! roots of a component meet: the Jordan structure changes). The candidate
//! values are those of `special_points`
//! of these minors; when the system at one of them is not solved, the
//! answer is `None` (the generic one may be wrong there).
//!
//! **Limitations.** A leading matrix singular at a nonnegative integer `n`
//! (`n*y(n + 1) = ...`) or coefficients with a pole there give `None`:
//! the values there are not determined by the closed form of the scalar
//! recurrences, and are not computed separately.
//!
//! # Recurrences in two indices
//!
//! `rsolve_bivariate` solves a linear recurrence with constant
//! coefficients in two indices, `\sum c_{ij} a(n + i, k + j) = f(n, k)` for
//! `n, k \ge 0`, whose highest shifts `(r, s)` in both indices are those of
//! one term (the *corner*, `c_{rs} \ne 0`): `a(n, k)` is determined for `n
//! \ge r`, `k \ge s` by the boundary values, the rows `a(i, k)`, `i < r`,
//! and the columns `a(n, j)`, `j < s`, given as closed forms (polynomials
//! times exponentials, with finitely many exceptions written with
//! `Piecewise((v, Eq(k, m)), ...)` or `KroneckerDelta`). The generating
//! functions of the rows `R_n(y) = \sum_k a(n, k) y^k` satisfy the linear
//! recurrence in `n` with coefficients in `\mathbb{Q}[y]`
//!
//! \sum_i p_i(y) R_{n + i}(y) = y^s F_n(y) + \sum_{i, j} c_{ij}
//!           y^{s - j} \sum_{l < j} a(n + i, l)\, y^l,
//!           \qquad p_i(y) = \sum_j c_{ij} y^{s - j},
//!
//! (multiply the recurrence by `y^{k + s}` and sum over `k \ge 0`), solved
//! by `rsolve_linear` with `y` as a parameter from the generating
//! functions of the boundary rows; its solution, a sum of terms `c(y)\, n^d
//! \rho(y)^n`, gives the bivariate generating function `\sum_n R_n(y)
//! x^n`, a rational function. The coefficient of `y^k` is extracted term by
//! term: `c(y)` and `\rho(y)` are factored into `y^e` and powers of linear
//! factors `1 - \beta y` (a numerator which does not split is expanded into
//! monomials), and
//!
//! [y^m] \prod_{l=1}^L (1 - \beta_l y)^{E_l} = \sum_{j_1 + \cdots
//!           + j_L = m} \prod_l \binom{E_l}{j_l} (-\beta_l)^{j_l},
//!
//! a nested finite sum (`binomial(E, j)` the generalised binomial
//! coefficient, zero for negative `j`, and `\binom{-m}{j}(-\beta)^j =
//! \binom{m + j - 1}{j}\beta^j` written so for the exponents negative at
//! every `n \ge 0`). When the characteristic polynomial in `n` does not
//! split over `\mathbb{Q}(y)`, the roles of `n` and `k` are exchanged (the
//! columns); otherwise, or when a factor of `\rho` or of the denominator of
//! `c` is not linear over `\mathbb{Q}`, the answer is `None`. The result
//! is checked against the values computed from the recurrence and the
//! boundary on a square of indices.
//!
//! A recurrence such as that of the Narayana numbers, which are no solution
//! of a recurrence with constant coefficients on the quarter plane (their
//! generating function is algebraic of degree two, not rational), is out of
//! reach of this method.
//!
//! # References
//!
//! * [1] S. A. Abramov, E. V. Zima, A universal program to uncouple linear
//!   systems, Proceedings of CMCP'96, Moscow (1996) 16–26; S. A. Abramov,
//!   EG-eliminations, Journal of Difference Equations and Applications 5
//!   (1999) 393–433.
//! * [2] M. A. Barkatou, An algorithm for computing a companion block
//!   diagonal form for a system of linear differential equations, AAECC 4
//!   (1993) 185–195 (cyclic vectors).
//! * [3] D. G. Luenberger, Time-invariant descriptor systems, Automatica 14
//!   (1978) 473–480 (the shuffle algorithm).
//! * [4] R. P. Stanley, Enumerative Combinatorics, Volume 1, Cambridge
//!   University Press (1997), chapter 4 (rational generating functions);
//!   H. S. Wilf, generatingfunctionology, 2nd edition, Academic Press
//!   (1994), sections 1.5–1.6 (two-index recurrences, Delannoy numbers).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::{factors_of, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::{derivative, doit, expand_default as expand};
use crate::core::logic::{and_, true_};
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::functions::combinatorial::factorials::binomial;
use crate::functions::special::tensor_functions::kronecker_delta;
use crate::matrices::dense::ExprMatrix;
use crate::matrices::linalg::{det, elimination_pivots, inverse, linear_solve, nullspace, rref};
use crate::polys::polytools::{factor_list, Poly};
use crate::simplify::radsimp::{denom_of, numer_of};
use crate::solvers::names::name_of;
use crate::solvers::recurr::{at_index, integer_value, is_expr, pairs_of, piecewise, rsolve_linear, soft_failure};
use crate::special_values::{point_condition, special_points, undefined_at, Point};

type R = PolyResult<Basic>;

/// A shift of a function of the system: `(index of the function, shift)`.
type Key = (usize, i64);

/// The values `y_j(m)` by `(j, m)`.
type Values = BTreeMap<Key, Basic>;

/// The most values of the parameters at which the structure of a system
/// changes which get cases (more give `None`; `_MAX_STRUCTURAL_POINTS`).
const MAX_STRUCTURAL_POINTS: usize = 6;

/// The number of indices after the initial ones at which a solution is checked
/// by substitution (`_CHECKED`).
const CHECKED: i64 = 5;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn mul2(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), b.clone()])
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn power(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn symbol(name: &str) -> Basic {
    Symbol::new(name, &[]).0
}
fn dummy(name: &str) -> Basic {
    Dummy::new(name, &[]).0
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn is_sum(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum)
}
fn is_sum_or_product(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum | Head::Product)
}
fn is_delta(e: &Basic) -> bool {
    e.is_function(Function::KroneckerDelta)
}
fn contains(e: &Basic, pattern: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(pattern)
}
fn rational_in(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true)
}
/// A new undefined function.
fn undefined(name: &str) -> Arc<UndefinedFunction> {
    Arc::new(UndefinedFunction::new(name, None, &[]))
}

/// An equation `sum coefficients[(j, s)]*y_j(n + s) = rhs` (`_Equation`).
#[derive(Clone)]
struct Equation {
    coefficients: BTreeMap<Key, Basic>,
    rhs: Basic,
}

impl Equation {
    fn coefficient(&self, key: Key) -> Basic {
        self.coefficients.get(&key).cloned().unwrap_or_else(Basic::zero)
    }

    fn substituted(&self, old: &Basic, new: &Basic) -> PolyResult<Equation> {
        let mut coefficients: BTreeMap<Key, Basic> = BTreeMap::new();
        for (key, c) in &self.coefficients {
            coefficients.insert(*key, normal(&subs(c, old, new)?)?);
        }
        Ok(Equation {
            coefficients,
            rhs: expand(&subs(&self.rhs, old, new)?)?,
        })
    }
}

// ---------------------------------------------------------------------------
// helpers

/// `lhs - rhs` of an `Eq`, another expression as it is (`_difference`).
pub(crate) fn difference(equation: &Basic) -> R {
    if matches!(equation.head(), Head::Relational(RelOp::Eq)) {
        sub(&equation.args()[0], &equation.args()[1])
    } else {
        Ok(equation.clone())
    }
}

/// `e` expanded and cancelled (`_normal`).
fn normal(e: &Basic) -> R {
    let expanded: Basic = expand(e)?;
    match cancel(&expanded) {
        Ok(reduced) => Ok(reduced),
        Err(error) if soft_failure(&error) => Ok(expanded),
        Err(error) => Err(error),
    }
}

/// Whether `e` is exactly zero: a rational function of its symbols (and
/// radicals) which cancels, or a number proved zero (`_vanishes`).
fn vanishes(e: &Basic) -> PolyResult<bool> {
    let normal: Basic = normal(e)?;
    if is_zero(&normal) {
        return Ok(true);
    }
    if !normal.free_symbols().is_empty() {
        return Ok(false);
    }
    crate::numeric::proved_zero_number(&normal)
}

/// `expr` with its sums and products with integer limits written out and its
/// factorials evaluated (`_evaluated`).
fn evaluated(expr: &Basic) -> R {
    if !contains(expr, &is_sum_or_product) {
        let factorials = |e: &Basic| e.is_function(Function::RisingFactorial) || e.is_function(Function::Factorial);
        return if contains(expr, &factorials) {
            doit(expr)
        } else {
            Ok(expr.clone())
        };
    }
    if is_sum_or_product(expr) {
        let sum: bool = is_sum(expr);
        let mut function: Basic = expr.args()[0].clone();
        for (index, lo, hi) in crate::concrete::expr_with_limits::limits(expr) {
            let (Some(lo), Some(hi)) = (integer_value(&lo), integer_value(&hi)) else {
                return doit(expr);
            };
            let between = |first: i64, end: i64| -> PolyResult<Vec<Basic>> {
                (first..end)
                    .map(|i| evaluated(&subs(&function, &index, &int(i))?))
                    .collect()
            };
            function = if hi < lo - 1 {
                // Karr's convention: the sum from lo to hi < lo - 1 is minus
                // the sum from hi + 1 to lo - 1
                let values: Vec<Basic> = between(hi + 1, lo)?;
                if sum {
                    neg(&add(&values)?)?
                } else {
                    power(&mul(&values)?, &int(-1))?
                }
            } else {
                let values: Vec<Basic> = between(lo, hi + 1)?;
                if sum {
                    add(&values)?
                } else {
                    mul(&values)?
                }
            };
        }
        return Ok(function);
    }
    if expr.args().is_empty() {
        return Ok(expr.clone());
    }
    // (the pairs of a `Piecewise` and the other arguments which are no
    // expressions stay as they are)
    let inside = |a: &Basic| if is_expr(a) { evaluated(a) } else { Ok(a.clone()) };
    let args: Vec<Basic> = expr.args().iter().map(inside).collect::<PolyResult<_>>()?;
    doit(&expr.rebuild(args))
}

/// `expr` at `n = at`, its finite sums written out (`_value`).
fn value(expr: &Basic, n: &Basic, at: i64) -> R {
    evaluated(&subs(expr, n, &int(at))?)
}

/// The generic branch of `expr`: the branches of a `Piecewise` whose
/// conditions are equations of the parameters are skipped (the conditions on
/// the index are decided once it is substituted); `None` without a default
/// branch (`_generic`).
fn generic(expr: &Basic) -> Option<Basic> {
    match pairs_of(expr) {
        None => Some(expr.clone()),
        Some(pairs) => pairs
            .iter()
            .find(|(_, condition)| *condition == true_())
            .and_then(|(branch, _)| generic(branch)),
    }
}

/// `m` for the condition `Eq(n, m)` (`_index_case`).
fn index_case(condition: &Basic, n: &Basic) -> Option<i64> {
    if !matches!(condition.head(), Head::Relational(RelOp::Eq)) {
        return None;
    }
    let (left, right) = (&condition.args()[0], &condition.args()[1]);
    [(left, right), (right, left)]
        .into_iter()
        .filter(|(a, _)| *a == n)
        .find_map(|(_, b)| integer_value(b))
}

/// `expr` without the cases just before its default branch which it covers:
/// the same expression, or `Eq(n, m)` with the value of the default branch at
/// `m` (a first value which the closed form gives) (`_tidy_cases`).
fn tidy_cases(expr: &Basic, n: &Basic) -> R {
    let Some(mut pairs) = pairs_of(expr) else {
        return Ok(expr.clone());
    };
    let Some((default, condition)) = pairs.pop() else {
        return Ok(expr.clone());
    };
    if condition != true_() {
        return Ok(expr.clone());
    }
    while let Some((case, condition)) = pairs.last() {
        let mut covered: bool = *case == default;
        if !covered {
            if let Some(m) = index_case(condition, n).filter(|m| *m >= 0) {
                let at: Basic = value(&default, n, m)?;
                covered = !super::recurr::has_undefined(&at) && vanishes(&sub(&at, case)?)?;
            }
        }
        if !covered {
            break;
        }
        pairs.pop();
    }
    if pairs.is_empty() {
        return Ok(default);
    }
    pairs.push((default, true_()));
    Ok(piecewise(&pairs))
}

/// The symbol of which `y` is a function (`_index`).
pub(crate) fn index_of(y: &Basic) -> R {
    match y.args() {
        [n] if n.is_symbol() => Ok(n.clone()),
        _ => Err(value_error(format!("{} is not a function of one symbol", y))),
    }
}

/// The undefined function of which `y` is a value.
pub(crate) fn function_of(y: &Basic) -> PolyResult<Arc<UndefinedFunction>> {
    match y.head() {
        Head::Undefined(function) => Ok(function.clone()),
        _ => Err(value_error(format!("{} is not an undefined function", y))),
    }
}

/// The values of the functions `heads` in `expr`, with the positions of their
/// functions.
fn applications_of(expr: &Basic, heads: &[Arc<UndefinedFunction>]) -> Vec<(Basic, usize)> {
    expr.atoms(Some(&|e: &Basic| matches!(e.head(), Head::Undefined(_))))
        .into_iter()
        .filter_map(|t| {
            let j: Option<usize> = match t.head() {
                Head::Undefined(function) => heads.iter().position(|h| h == function),
                _ => None,
            };
            j.map(|j| (t, j))
        })
        .collect()
}

/// The irreducible factors of the numerator of `p` (`[p]` when it is not
/// factored) (`_factors`).
fn factors(p: &Basic) -> PolyResult<Vec<Basic>> {
    let top: Basic = numer_of(&together(p)?)?;
    if top.free_symbols().is_empty() {
        return Ok(Vec::new());
    }
    match factor_list(&top, &[]) {
        Ok((_, found)) => Ok(found.into_iter().map(|(f, _)| f).collect()),
        Err(error) if soft_failure(&error) => Ok(vec![top]),
        Err(error) => Err(error),
    }
}

/// A polynomial of the generators, `None` for another expression.
pub(crate) fn polynomial(e: &Basic, gens: &[Basic]) -> PolyResult<Option<Poly>> {
    match Poly::new(e, gens) {
        Ok(p) => Ok(Some(p)),
        Err(crate::error::PolyError::Polys(..)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Whether `n` is the only free symbol of `e`.
fn only_in(e: &Basic, n: &Basic) -> bool {
    let free: BTreeSet<Basic> = e.free_symbols();
    free.len() == 1 && free.contains(n)
}

/// The nonnegative integer zeros in `n` of the numerator of `p` which do not
/// depend on the parameters; `None` when it is not factored
/// (`_integer_zeros`).
fn integer_zeros(p: &Basic, n: &Basic) -> PolyResult<Option<Vec<i64>>> {
    let mut zeros: BTreeSet<i64> = BTreeSet::new();
    for f in factors(p)? {
        if !only_in(&f, n) {
            continue;
        }
        let Some(poly) = polynomial(&f, std::slice::from_ref(n))? else {
            return Ok(None);
        };
        if poly.degree(0)? != 1 {
            continue;
        }
        let coefficients: Vec<Basic> = poly.all_coeffs()?;
        let root: Basic = cancel(&neg(&div(&coefficients[1], &coefficients[0])?)?)?;
        zeros.extend(integer_value(&root).filter(|m| *m >= 0));
    }
    Ok(Some(zeros.into_iter().collect()))
}

/// Whether `p` has no nonnegative integer zero (and is factored).
fn without_zeros(p: &Basic, n: &Basic) -> PolyResult<bool> {
    Ok(integer_zeros(p, n)?.is_some_and(|zeros| zeros.is_empty()))
}

/// `e` at `n + by` (`_shifted`).
fn shifted(e: &Basic, n: &Basic, by: i64) -> R {
    if by == 0 {
        return Ok(e.clone());
    }
    subs(e, n, &add(&[n.clone(), int(by)])?)
}

/// The linear combination of the `unknowns` which `expr` is, its terms free of
/// them last: `None` when a term is not linear in them.
pub(crate) fn linear_combination(expr: &Basic, unknowns: &[Basic]) -> PolyResult<Option<(Vec<Basic>, Basic)>> {
    let mut coefficients: Vec<Vec<Basic>> = vec![Vec::new(); unknowns.len()];
    let mut free: Vec<Basic> = Vec::new();
    for term in terms_of(expr) {
        let depends = |f: &Basic| unknowns.iter().any(|u| f.has(u));
        let (dependent, independent): (Vec<Basic>, Vec<Basic>) = factors_of(&term).into_iter().partition(depends);
        let coefficient: Basic = mul(&independent)?;
        match dependent.as_slice() {
            [] => free.push(coefficient),
            [u] => match unknowns.iter().position(|x| x == u) {
                Some(i) => coefficients[i].push(coefficient),
                None => return Ok(None),
            },
            _ => return Ok(None),
        }
    }
    let sums: Vec<Basic> = coefficients.iter().map(|c| add(c)).collect::<PolyResult<_>>()?;
    Ok(Some((sums, add(&free)?)))
}

// ---------------------------------------------------------------------------
// the parsing of a system

/// The coefficients of an equation, its least shift moved to `n` when it is
/// negative; `None` when it is not linear in the functions, or its
/// coefficients are not rational in `n` (`_parse_equation`).
fn parse_equation(
    equation: &Basic,
    functions: &[Basic],
    heads: &[Arc<UndefinedFunction>],
    n: &Basic,
) -> PolyResult<Option<Equation>> {
    let mut expr: Basic = difference(equation)?;
    let mut applications: Vec<(Basic, Key)> = Vec::new();
    for (t, j) in applications_of(&expr, heads) {
        let offset: Option<i64> = match t.args() {
            [point] => integer_value(&expand(&sub(point, n)?)?),
            _ => None,
        };
        let Some(offset) = offset else {
            return Err(value_error(format!(
                "{} is not a shift of {} by an integer",
                t, functions[j]
            )));
        };
        applications.push((t, (j, offset)));
    }
    let Some(least) = applications.iter().map(|(_, (_, s))| *s).min() else {
        return Ok(None);
    };
    if least < 0 {
        expr = shifted(&expr, n, -least)?;
        applications = applications
            .iter()
            .map(|(_, (j, s))| {
                Ok((
                    heads[*j].apply(vec![add(&[n.clone(), int(s - least)])?])?,
                    (*j, s - least),
                ))
            })
            .collect::<PolyResult<_>>()?;
    }
    let mut keys: Vec<Key> = Vec::new();
    let mut unknowns: Vec<Basic> = Vec::new();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (application, key) in applications {
        let at: usize = match keys.iter().position(|k| *k == key) {
            Some(at) => at,
            None => {
                keys.push(key);
                unknowns.push(dummy(&format!("y{}_{}", key.0, key.1)));
                keys.len() - 1
            }
        };
        rule.insert(application, unknowns[at].clone());
    }
    let replaced: Basic = expand(&expr.xreplace(&rule))?;
    let Some((coefficients, free)) = linear_combination(&replaced, &unknowns)? else {
        return Ok(None);
    };
    let mut result: BTreeMap<Key, Basic> = BTreeMap::new();
    for (key, c) in keys.iter().zip(&coefficients) {
        let c: Basic = normal(c)?;
        if unknowns.iter().any(|u| c.has(u)) || !rational_in(&c, n) {
            return Ok(None);
        }
        if !is_zero(&c) {
            result.insert(*key, c);
        }
    }
    if result.is_empty() {
        return Ok(None);
    }
    Ok(Some(Equation {
        coefficients: result,
        rhs: expand(&neg(&free)?)?,
    }))
}

// ---------------------------------------------------------------------------
// systems

/// The generic solution of a system: the components in the order of the
/// functions (with the dummies of the free values), the minors whose zeros in
/// the parameters change the structure of the system, and the dummies
/// (`_Generic`).
struct GenericSystem {
    components: Vec<Basic>,
    candidates: Vec<Basic>,
    constants: Vec<(usize, Basic)>,
}

/// The factors of the numerator of `p` which depend on parameters but not on
/// `n` (`_parameter_factors`).
fn parameter_factors(p: &Basic, n: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = factors(p)?;
    found.retain(|f| !f.has(n) && !f.free_symbols().is_empty());
    Ok(found)
}

/// `sum v[i]*equations[i]` (`_combination`).
fn combination(equations: &[Equation], v: &[Basic]) -> PolyResult<Equation> {
    let mut parts: BTreeMap<Key, Vec<Basic>> = BTreeMap::new();
    let mut right: Vec<Basic> = Vec::new();
    for (e, w) in equations.iter().zip(v) {
        right.push(mul2(w, &e.rhs)?);
        if is_zero(w) {
            continue;
        }
        for (key, c) in &e.coefficients {
            parts.entry(*key).or_default().push(mul2(w, c)?);
        }
    }
    let mut coefficients: BTreeMap<Key, Basic> = BTreeMap::new();
    for (key, terms) in parts {
        let c: Basic = normal(&add(&terms)?)?;
        if !is_zero(&c) {
            coefficients.insert(key, c);
        }
    }
    Ok(Equation {
        coefficients,
        rhs: expand(&add(&right)?)?,
    })
}

/// The matrix of the coefficients of the highest shifts.
fn leading_matrix(equations: &[Equation], top: &[i64]) -> PolyResult<ExprMatrix> {
    let rows: Vec<Vec<Basic>> = equations
        .iter()
        .map(|e| top.iter().enumerate().map(|(j, t)| e.coefficient((j, *t))).collect())
        .collect();
    ExprMatrix::from_rows(&rows)
}

/// The common denominator of the expressions.
fn common_denominator(exprs: &[Basic]) -> R {
    let terms: Vec<Basic> = exprs
        .iter()
        .enumerate()
        .map(|(i, e)| mul2(e, &dummy(&format!("v{}", i))))
        .collect::<PolyResult<_>>()?;
    denom_of(&together(&add(&terms)?)?)
}

/// The result of [`shuffle`].
struct Shuffled {
    /// the equations with an invertible leading matrix
    equations: Vec<Equation>,
    /// equations in the lower shifts at `n = 0`
    constraints: Vec<Equation>,
    /// the pivots of the shuffle which depend on the parameters
    pivots: Vec<Basic>,
}

/// The equations with an invertible leading matrix, the constraints at `n = 0`
/// found on the way and the pivots; `None` when a combination of the equations
/// has no term left, or no equation can be replaced at every index
/// (`_shuffle`).
fn shuffle(equations: &[Equation], top: &[i64], n: &Basic) -> PolyResult<Option<Shuffled>> {
    let k: usize = top.len();
    let mut current: Vec<Equation> = equations.to_vec();
    let mut constraints: Vec<Equation> = Vec::new();
    let mut pivots: Vec<Basic> = Vec::new();
    let state_size: i64 = top.iter().sum();
    for _ in 0..state_size + k as i64 + 1 {
        let lead: ExprMatrix = leading_matrix(&current, top)?;
        if !is_zero(&det(&lead)?) {
            return Ok(Some(Shuffled {
                equations: current,
                constraints,
                pivots,
            }));
        }
        let kernel: Vec<ExprMatrix> = nullspace(&lead.transpose())?;
        let Some(vector) = kernel.first() else {
            return Ok(None);
        };
        let column: Vec<Basic> = (0..k).map(|i| vector.at(i, 0).clone()).collect();
        let common: Basic = common_denominator(&column)?;
        let v: Vec<Basic> = column
            .iter()
            .map(|c| normal(&mul2(c, &common)?))
            .collect::<PolyResult<_>>()?;
        let combined: Equation = combination(&current, &v)?;
        if combined.coefficients.keys().any(|(j, s)| *s == top[*j]) {
            // (RuntimeError in Python)
            return Err(PolyError::Arithmetic("the leading terms did not cancel".to_string()));
        }
        if combined.coefficients.is_empty() {
            // a function is free (or the equations are inconsistent)
            return Ok(None);
        }
        let mut chosen: Option<usize> = None;
        for (i, w) in v.iter().enumerate().filter(|(_, w)| !is_zero(w) && !w.has(n)) {
            chosen = Some(i);
            if w.free_symbols().is_empty() {
                break;
            }
        }
        if chosen.is_none() {
            for (i, w) in v.iter().enumerate().filter(|(_, w)| !is_zero(w)) {
                if without_zeros(w, n)? && factors(w)?.iter().all(|f| only_in(f, n)) {
                    chosen = Some(i);
                    break;
                }
            }
        }
        let Some(chosen) = chosen else {
            return Ok(None);
        };
        pivots.extend(parameter_factors(&v[chosen], n)?);
        constraints.push(combined.substituted(n, &Basic::zero())?);
        let mut coefficients: BTreeMap<Key, Basic> = BTreeMap::new();
        for ((j, s), c) in &combined.coefficients {
            coefficients.insert((*j, s + 1), shifted(c, n, 1)?);
        }
        current[chosen] = Equation {
            coefficients,
            rhs: shifted(&combined.rhs, n, 1)?,
        };
    }
    Ok(None)
}

/// The explicit system `X(n + 1) = A(n) X(n) + F(n)`.
struct Explicit {
    a: ExprMatrix,
    f: Vec<Basic>,
}

impl Explicit {
    fn size(&self) -> usize {
        self.f.len()
    }

    /// `X(0), ..., X(count - 1)` from the initial state (`_run`).
    fn run(&self, x0: &[Basic], n: &Basic, count: i64) -> PolyResult<Vec<Vec<Basic>>> {
        let size: usize = x0.len();
        let mut state: Vec<Basic> = x0.iter().map(normal).collect::<PolyResult<_>>()?;
        let mut runs: Vec<Vec<Basic>> = vec![state.clone()];
        for m in 0..count - 1 {
            let mut next: Vec<Basic> = Vec::new();
            for r in 0..size {
                let mut terms: Vec<Basic> = Vec::new();
                for (c, x) in state.iter().enumerate() {
                    let entry: Basic = normal(&subs(self.a.at(r, c), n, &int(m))?)?;
                    terms.push(mul2(&entry, x)?);
                }
                terms.push(value(&self.f[r], n, m)?);
                next.push(normal(&add(&terms)?)?);
            }
            state = next;
            runs.push(state.clone());
        }
        Ok(runs)
    }

    /// `([p_0, ..., p_K], rhs)` with `sum p_i(n) x_c(n + i) = rhs(n)` for the
    /// component `c` of the solutions: the cyclic vector `e_c` (see the module
    /// documentation), the coefficients polynomials in `n`
    /// (`_scalar_recurrence`).
    fn scalar_recurrence(&self, c: usize, n: &Basic) -> PolyResult<Option<(Vec<Basic>, Basic)>> {
        let size: usize = self.size();
        let unit: Vec<Basic> = (0..size).map(|i| int(i64::from(i == c))).collect();
        let mut rows: Vec<Vec<Basic>> = vec![unit];
        let mut extra: Vec<Basic> = vec![Basic::zero()];
        let weights: Vec<Basic> = loop {
            let t: usize = rows.len() - 1;
            if t > 0 {
                let entries: Vec<Basic> = (0..size)
                    .flat_map(|r| rows[..t].iter().map(move |row| row[r].clone()))
                    .collect();
                let basis: ExprMatrix = ExprMatrix::new(size, t, entries)?;
                if let Some(found) = linear_solve(&basis, &ExprMatrix::column(rows[t].clone()))? {
                    break (0..t).map(|i| found.particular.at(i, 0).clone()).collect();
                }
            }
            if t == size {
                return Ok(None);
            }
            let ahead: Vec<Basic> = rows[t].iter().map(|e| shifted(e, n, 1)).collect::<PolyResult<_>>()?;
            let mut row: Vec<Basic> = Vec::new();
            for col in 0..size {
                let terms: Vec<Basic> = (0..size)
                    .map(|i| mul2(&ahead[i], self.a.at(i, col)))
                    .collect::<PolyResult<_>>()?;
                row.push(normal(&add(&terms)?)?);
            }
            let mut terms: Vec<Basic> = (0..size)
                .map(|i| mul2(&ahead[i], &self.f[i]))
                .collect::<PolyResult<_>>()?;
            terms.push(shifted(&extra[t], n, 1)?);
            rows.push(row);
            extra.push(expand(&add(&terms)?)?);
        };
        let order: usize = rows.len() - 1;
        let mut coefficients: Vec<Basic> = weights.iter().map(neg).collect::<PolyResult<_>>()?;
        coefficients.push(Basic::one());
        let mut right: Vec<Basic> = vec![extra[order].clone()];
        for (w, e) in weights.iter().zip(&extra) {
            right.push(neg(&mul2(w, e)?)?);
        }
        let common: Basic = common_denominator(&coefficients)?;
        let polys: Vec<Basic> = coefficients
            .iter()
            .map(|p| normal(&mul2(p, &common)?))
            .collect::<PolyResult<_>>()?;
        Ok(Some((polys, expand(&mul2(&add(&right)?, &common)?)?)))
    }
}

/// The functions `dynamic` grouped by the strongly connected components of the
/// graph of `X(n + 1) = A(n) X(n) + F(n)` (`j` depends on `i` when a row of `j`
/// has an entry in a column of `i`), the blocks ordered so that each depends on
/// earlier ones only: the block triangular form of the system (`_blocks`).
fn blocks(a: &ExprMatrix, state: &[Key], dynamic: &[usize]) -> Vec<Vec<usize>> {
    let mut depends: BTreeMap<usize, BTreeSet<usize>> = dynamic.iter().map(|j| (*j, BTreeSet::new())).collect();
    for (p, (j, _)) in state.iter().enumerate() {
        for (q, (i, _)) in state.iter().enumerate() {
            if i != j && !is_zero(a.at(p, q)) {
                depends.entry(*j).or_default().insert(*i);
            }
        }
    }
    let mut reach: BTreeMap<usize, BTreeSet<usize>> = depends.clone();
    let mut changed: bool = true;
    while changed {
        changed = false;
        for j in dynamic {
            let mut wider: BTreeSet<usize> = reach[j].clone();
            for i in &reach[j] {
                wider.extend(reach[i].iter().copied());
            }
            if wider != reach[j] {
                reach.insert(*j, wider);
                changed = true;
            }
        }
    }
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut solved: BTreeSet<usize> = BTreeSet::new();
    while solved.len() < dynamic.len() {
        for j in dynamic {
            if solved.contains(j) {
                continue;
            }
            let block: Vec<usize> = dynamic
                .iter()
                .copied()
                .filter(|i| i == j || (reach[j].contains(i) && reach[i].contains(j)))
                .collect();
            let ready: bool = block
                .iter()
                .all(|i| depends[i].iter().all(|d| solved.contains(d) || block.contains(d)));
            if ready {
                solved.extend(block.iter().copied());
                found.push(block);
                break;
            }
        }
    }
    found
}

/// `rsolve_linear` within the time limit of the settings.
fn solved_within(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let limit: Option<f64> = crate::settings::settings().timeout;
    Ok(crate::timeout::attempt_within(limit, || rsolve_linear(equation, y, Some(init)))?.flatten())
}

/// `sum p_i(n)*z(n + i)`, the zero coefficients left out.
fn applied_operator(coefficients: &[Basic], z: &Arc<UndefinedFunction>, n: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, p) in coefficients.iter().enumerate().filter(|(_, p)| !is_zero(p)) {
        terms.push(mul2(p, &z.apply(vec![shifted(n, n, i as i64)?])?)?);
    }
    add(&terms)
}

/// The system of which the components are asked, with its initial state.
struct Whole<'a> {
    system: &'a Explicit,
    x0: &'a [Basic],
    n: &'a Basic,
    z: Arc<UndefinedFunction>,
}

impl Whole<'_> {
    /// The closed form of the coordinate `c` of `part` (a subsystem of the
    /// whole one, of which it is the coordinate `position`): the scalar
    /// recurrence of the cyclic vector solved by [`rsolve_linear`] from the
    /// values of the whole system, `None` when it fails (`_component`).
    fn component(&self, part: &Explicit, c: usize, position: usize) -> PolyResult<Option<Basic>> {
        let n: &Basic = self.n;
        let Some((coefficients, right)) = part.scalar_recurrence(c, n)? else {
            return Ok(None);
        };
        let order: usize = coefficients.len() - 1;
        let Some(lead_zeros) = integer_zeros(&coefficients[order], n)? else {
            return Ok(None);
        };
        let count: i64 = order as i64 + lead_zeros.last().map_or(0, |m| m + 1);
        let run: Vec<Vec<Basic>> = self.system.run(self.x0, n, count)?;
        let start: Vec<(Basic, Basic)> = (0..count)
            .map(|m| Ok((self.z.apply(vec![int(m)])?, run[m as usize][position].clone())))
            .collect::<PolyResult<_>>()?;
        let equation: Basic = sub(&applied_operator(&coefficients, &self.z, n)?, &right)?;
        let zn: Basic = self.z.apply(vec![n.clone()])?;
        let found: Option<Basic> = solved_within(&equation, &zn, &start)?;
        if found.is_none() && order == 1 && contains(&right, &is_sum) && count == 1 {
            return first_order(&coefficients, &right, &start[0].1, n, &self.z);
        }
        Ok(found)
    }
}

/// The solution of `p1(n) x(n + 1) + p0(n) x(n) = right(n)`, `x(0) = initial`,
/// as `H(n) (x(0) - Sum(right(i)/(p0(i) H(i)), (i, 0, n - 1)))` with `H(n + 1) =
/// -p0(n)/p1(n) H(n)`, `H(0) = 1`: for a right-hand side with sums (a component
/// of an earlier block), which [`rsolve_linear`] does not take; `None` when
/// `p0` or `p1` vanish at an index `n >= 0` (`_first_order`).
fn first_order(
    coefficients: &[Basic],
    right: &Basic,
    initial: &Basic,
    n: &Basic,
    z: &Arc<UndefinedFunction>,
) -> PolyResult<Option<Basic>> {
    for p in coefficients {
        if !without_zeros(p, n)? {
            return Ok(None);
        }
    }
    let homogeneous: Basic = applied_operator(coefficients, z, n)?;
    let start: Vec<(Basic, Basic)> = vec![(z.apply(vec![int(0)])?, Basic::one())];
    let Some(h) = solved_within(&homogeneous, &z.apply(vec![n.clone()])?, &start)? else {
        return Ok(None);
    };
    let mut taken: BTreeSet<Basic> = right.free_symbols();
    taken.extend(h.free_symbols());
    let Some(i) = ["i", "j", "l", "m", "_i"]
        .iter()
        .map(|name| symbol(name))
        .find(|s| !taken.contains(s))
    else {
        return Err(value_error("no index left".to_string()));
    };
    let at_i: HashMap<Basic, Basic> = HashMap::from([(n.clone(), i.clone())]);
    // p1(i) H(i + 1) = -p0(i) H(i): cancel then sees the factor H(i) of the
    // components of the earlier blocks
    let inverse_term: Basic = power(
        &mul(&[int(-1), coefficients[0].xreplace(&at_i), h.xreplace(&at_i)])?,
        &int(-1),
    )?;
    // the terms grouped by their factors free of i (the sums of earlier
    // blocks, the constants), each coefficient cancelled
    let mut hidden: HashMap<Basic, Basic> = HashMap::new();
    let mut shown: HashMap<Basic, Basic> = HashMap::new();
    for s in right.atoms(Some(&is_sum)) {
        let d: Basic = dummy("s");
        shown.insert(d.clone(), s.xreplace(&at_i));
        hidden.insert(s, d);
    }
    let numerator: Basic = expand(&right.xreplace(&hidden).xreplace(&at_i))?;
    let mut groups: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for t in terms_of(&numerator) {
        let outside = |f: &Basic| !f.free_symbols().contains(&i) && !f.is_number_class();
        let (key, rest): (Vec<Basic>, Vec<Basic>) = factors_of(&t).into_iter().partition(outside);
        let (key, rest): (Basic, Basic) = (mul(&key)?, mul(&rest)?);
        match groups.iter_mut().find(|(known, _)| *known == key) {
            Some((_, parts)) => parts.push(rest),
            None => groups.push((key, vec![rest])),
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (key, rest) in &groups {
        terms.push(mul2(key, &normal(&mul2(&add(rest)?, &inverse_term)?)?)?);
    }
    let term: Basic = add(&terms)?.xreplace(&shown);
    let limits: [(Basic, Basic, Basic); 1] = [(i, int(0), shifted(n, n, -1)?)];
    let sum: Basic = crate::concrete::expr_with_limits::node(Head::Sum, &term, &limits)?;
    mul2(&h, &add(&[initial.clone(), sum])?).map(Some)
}

/// The generic solution of the parsed system with the initial values `{(j, m):
/// y_j(m)}`; `Value` when they are inconsistent (`_solve_generic`).
fn solve_generic(
    equations: &[Equation],
    heads: &[Arc<UndefinedFunction>],
    n: &Basic,
    values: &Values,
) -> PolyResult<Option<GenericSystem>> {
    let k: usize = heads.len();
    let top: Vec<i64> = (0..k)
        .map(|i| {
            let shifts = equations.iter().flat_map(|e| e.coefficients.keys());
            shifts.filter(|(j, _)| *j == i).map(|(_, s)| *s).max().unwrap_or(-1)
        })
        .collect();
    if top.iter().any(|t| *t < 0) {
        return Ok(None);
    }
    // the coefficients must be defined at every n >= 0
    for c in equations.iter().flat_map(|e| e.coefficients.values()) {
        if !without_zeros(&denom_of(&together(c)?)?, n)? {
            return Ok(None);
        }
    }
    let Some(Shuffled {
        equations: current,
        constraints,
        pivots: mut candidates,
    }) = shuffle(equations, &top, n)?
    else {
        return Ok(None);
    };
    let state: Vec<Key> = (0..k).flat_map(|j| (0..top[j]).map(move |s| (j, s))).collect();
    let position_of = |key: Key| -> usize { state.iter().position(|k| *k == key).expect("a coordinate of the state") };
    let size: usize = state.len();
    let lead: ExprMatrix = leading_matrix(&current, &top)?;
    let determinant: Basic = det(&lead)?;
    if !without_zeros(&determinant, n)? {
        // the highest shifts are not determined at some index
        return Ok(None);
    }
    candidates.extend(parameter_factors(&determinant, n)?);
    let inverted: ExprMatrix = inverse(&lead)?;
    // the highest shifts: T(n) = P(n) X(n) + g(n)
    let mut p: Vec<Vec<Basic>> = Vec::new();
    let mut g: Vec<Basic> = Vec::new();
    for j in 0..k {
        let mut row: Vec<Basic> = Vec::new();
        for key in &state {
            let terms: Vec<Basic> = (0..k)
                .map(|e| mul(&[int(-1), inverted.at(j, e).clone(), current[e].coefficient(*key)]))
                .collect::<PolyResult<_>>()?;
            row.push(normal(&add(&terms)?)?);
        }
        p.push(row);
        let terms: Vec<Basic> = (0..k)
            .map(|e| mul2(inverted.at(j, e), &current[e].rhs))
            .collect::<PolyResult<_>>()?;
        g.push(expand(&add(&terms)?)?);
    }
    let mut entries: Vec<Basic> = Vec::new();
    let mut forcing: Vec<Basic> = Vec::new();
    for (j, s) in &state {
        if s + 1 < top[*j] {
            let following: usize = position_of((*j, s + 1));
            entries.extend((0..size).map(|c| int(i64::from(c == following))));
            forcing.push(Basic::zero());
        } else {
            entries.extend(p[*j].iter().cloned());
            forcing.push(g[*j].clone());
        }
    }
    let system: Explicit = Explicit {
        a: ExprMatrix::new(size, size, entries)?,
        f: forcing,
    };
    // the initial state: X(0) = u, constrained
    let u: Vec<Basic> = (0..size).map(|i| dummy(&format!("u{}", i))).collect();
    let last: i64 = values.keys().map(|(_, m)| *m).fold(0, i64::max);
    let runs: Vec<Vec<Basic>> = if size > 0 {
        system.run(&u, n, last + 2)?
    } else {
        vec![Vec::new(); last as usize + 2]
    };
    let value_of = |j: usize, m: i64| -> R {
        if top[j] == 0 {
            let mut terms: Vec<Basic> = Vec::new();
            for (c, x) in runs[m as usize].iter().enumerate() {
                terms.push(mul2(&value(&p[j][c], n, m)?, x)?);
            }
            terms.push(value(&g[j], n, m)?);
            return expand(&add(&terms)?);
        }
        if m < top[j] {
            return Ok(u[position_of((j, m))].clone());
        }
        Ok(runs[(m - top[j] + 1) as usize][position_of((j, top[j] - 1))].clone())
    };
    let mut equations_u: Vec<Vec<Basic>> = Vec::new();
    let mut right_u: Vec<Basic> = Vec::new();
    for constraint in &constraints {
        equations_u.push(state.iter().map(|key| constraint.coefficient(*key)).collect());
        right_u.push(constraint.rhs.clone());
    }
    let zeros_u: HashMap<Basic, Basic> = u.iter().map(|x| (x.clone(), Basic::zero())).collect();
    for ((j, m), v) in values {
        if *m < 0 {
            return Err(value_error(format!(
                "an initial value at a negative index: {}",
                heads[*j].apply(vec![int(*m)])?
            )));
        }
        let affine: Basic = value_of(*j, *m)?;
        let constant: Basic = affine.xreplace(&zeros_u);
        let row: Vec<Basic> = u
            .iter()
            .map(|x| normal(&derivative(&affine, x)?))
            .collect::<PolyResult<_>>()?;
        equations_u.push(row);
        right_u.push(expand(&sub(v, &constant)?)?);
    }
    let inconsistent = || value_error("the initial values are inconsistent with the system".to_string());
    // the free values by their position in the state
    let mut constants: Vec<(usize, Basic)> = Vec::new();
    let mut x0: Vec<Basic> = u.clone();
    if !equations_u.is_empty() && size > 0 {
        // the last coordinates are eliminated first: the first values stay
        // free
        let reversed: Vec<Vec<Basic>> = equations_u
            .iter()
            .map(|row| row.iter().rev().cloned().collect())
            .collect();
        let c: ExprMatrix = ExprMatrix::from_rows(&reversed)?;
        let Some(solved) = linear_solve(&c, &ExprMatrix::column(right_u))? else {
            return Err(inconsistent());
        };
        for pivot in elimination_pivots(&c)?.unwrap_or_default() {
            candidates.extend(parameter_factors(&pivot, n)?);
        }
        let (_, pivot_columns) = rref(&c)?;
        let free_columns: Vec<usize> = (0..size).filter(|c| !pivot_columns.contains(c)).collect();
        if free_columns.len() != solved.nullspace.len() {
            return Ok(None);
        }
        let mut state_0: Vec<Basic> = (0..size)
            .map(|i| solved.particular.at(size - 1 - i, 0).clone())
            .collect();
        for (column, vector) in free_columns.iter().zip(&solved.nullspace) {
            let position: usize = size - 1 - column;
            let d: Basic = dummy(&format!("c{}", position));
            constants.push((position, d.clone()));
            for (i, x) in state_0.iter_mut().enumerate() {
                *x = add(&[x.clone(), mul2(&d, vector.at(size - 1 - i, 0))?])?;
            }
        }
        x0 = state_0.iter().map(normal).collect::<PolyResult<_>>()?;
    } else if !equations_u.is_empty() {
        for r in &right_u {
            if !vanishes(r)? {
                return Err(inconsistent());
            }
        }
    } else {
        constants = u.iter().cloned().enumerate().collect();
    }
    let mut components: Vec<Option<Basic>> = vec![None; k];
    let whole: Whole = Whole {
        system: &system,
        x0: &x0,
        n,
        z: undefined("_x"),
    };
    // (the earlier blocks and the functions of the state are solved)
    let known = |components: &[Option<Basic>], i: usize, by: i64| -> R {
        shifted(components[i].as_ref().expect("a component of an earlier block"), n, by)
    };
    let dynamic: Vec<usize> = (0..k).filter(|j| top[*j] > 0).collect();
    for block in blocks(&system.a, &state, &dynamic) {
        for j in &block {
            let position: usize = position_of((*j, 0));
            let mut component: Option<Basic> = None;
            if block.len() < dynamic.len() {
                // the earlier blocks are known: a smaller recurrence
                let inside: Vec<usize> = (0..size).filter(|row| block.contains(&state[*row].0)).collect();
                let mut forcing: Vec<Basic> = Vec::new();
                for row in &inside {
                    let mut terms: Vec<Basic> = vec![system.f[*row].clone()];
                    for (col, (i, t)) in state.iter().enumerate() {
                        let entry: &Basic = system.a.at(*row, col);
                        if !block.contains(i) && !is_zero(entry) {
                            terms.push(mul2(entry, &known(&components, *i, *t)?)?);
                        }
                    }
                    forcing.push(add(&terms)?);
                }
                let entries: Vec<Basic> = inside
                    .iter()
                    .flat_map(|row| inside.iter().map(|col| system.a.at(*row, *col).clone()))
                    .collect();
                let part: Explicit = Explicit {
                    a: ExprMatrix::new(inside.len(), inside.len(), entries)?,
                    f: forcing,
                };
                let c: usize = inside.iter().position(|row| *row == position).expect("a coordinate");
                component = whole.component(&part, c, position)?;
            }
            if component.is_none() {
                component = whole.component(&system, position, position)?;
            }
            if component.is_none() {
                return Ok(None);
            }
            components[*j] = component;
        }
    }
    for j in (0..k).filter(|j| top[*j] == 0) {
        let mut terms: Vec<Basic> = vec![g[j].clone()];
        for (position, (i, s)) in state.iter().enumerate() {
            if !is_zero(&p[j][position]) {
                terms.push(mul2(&p[j][position], &known(&components, *i, *s)?)?);
            }
        }
        components[j] = Some(add(&terms)?);
    }
    Ok(Some(GenericSystem {
        components: components.into_iter().flatten().collect(),
        candidates,
        constants,
    }))
}

/// The value `y_j(m)` of the generic branch of the `solution`, `None` without
/// one; the values met are `known`.
fn component_value(
    known: &mut BTreeMap<Key, Basic>,
    solution: &[Basic],
    n: &Basic,
    key: Key,
) -> PolyResult<Option<Basic>> {
    if let Some(found) = known.get(&key) {
        return Ok(Some(found.clone()));
    }
    let Some(branch) = generic(&subs(&solution[key.0], n, &int(key.1))?) else {
        return Ok(None);
    };
    let found: Basic = evaluated(&branch)?;
    known.insert(key, found.clone());
    Ok(Some(found))
}

/// Whether the generic branches of the `solution` (the cases of the index
/// decided at each index) satisfy the equations at `n = 0, ..., last` and have
/// the initial `values` (`_checked`).
fn checked(
    problems: &[Basic],
    heads: &[Arc<UndefinedFunction>],
    n: &Basic,
    solution: &[Basic],
    values: &Values,
    last: i64,
) -> PolyResult<bool> {
    let mut known: BTreeMap<Key, Basic> = BTreeMap::new();
    for problem in problems {
        let applications: Vec<(Basic, usize)> = applications_of(problem, heads);
        let mut least: i64 = 0;
        for (t, _) in &applications {
            least = least.min(integer_value(&expand(&sub(&t.args()[0], n)?)?).unwrap_or(0));
        }
        for m in -least..=last - least {
            let mut rule: HashMap<Basic, Basic> = HashMap::new();
            for (t, j) in &applications {
                let Some(point) = integer_value(&subs(&t.args()[0], n, &int(m))?) else {
                    return Ok(false);
                };
                let Some(found) = component_value(&mut known, solution, n, (*j, point))? else {
                    return Ok(false);
                };
                rule.insert(t.clone(), found);
            }
            if !vanishes(&evaluated(&subs(&problem.xreplace(&rule), n, &int(m))?)?)? {
                return Ok(false);
            }
        }
    }
    for (key, v) in values {
        match component_value(&mut known, solution, n, *key)? {
            Some(found) if vanishes(&sub(&found, v)?)? => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// The solution of the system with its cases at the values of the parameters at
/// which its structure changes (see the module documentation), the free value
/// of the coordinate `i` of the state named `C_i` (`_solve_system`).
fn solve_system(
    problems: &[Basic],
    functions: &[Basic],
    heads: &[Arc<UndefinedFunction>],
    n: &Basic,
    values: &Values,
) -> PolyResult<Option<Vec<Basic>>> {
    let mut parsed: Vec<Equation> = Vec::new();
    for problem in problems {
        let Some(equation) = parse_equation(problem, functions, heads, n)? else {
            return Ok(None);
        };
        parsed.push(equation);
    }
    let Some(generic) = solve_generic(&parsed, heads, n, values)? else {
        return Ok(None);
    };
    let renaming: HashMap<Basic, Basic> = generic
        .constants
        .iter()
        .map(|(i, d)| (d.clone(), symbol(&format!("C{}", i))))
        .collect();
    let components: Vec<Basic> = generic.components.iter().map(|e| e.xreplace(&renaming)).collect();
    let last: i64 = values.keys().map(|(_, m)| *m).fold(0, i64::max) + CHECKED;
    if !checked(problems, heads, n, &components, values, last)? {
        return Ok(None);
    }
    let mut free: BTreeSet<Basic> = BTreeSet::new();
    for e in problems.iter().chain(values.values()) {
        free.extend(e.free_symbols());
    }
    let mut parameters: Vec<Basic> = free
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_)) && s != n)
        .collect();
    parameters.sort_by_key(|s| name_of(s).to_string());
    let on_parameters = |e: &&Basic| {
        let free: BTreeSet<Basic> = e.free_symbols();
        parameters.iter().any(|p| free.contains(p))
    };
    let tidied = || -> PolyResult<Option<Vec<Basic>>> {
        components
            .iter()
            .map(|e| tidy_cases(e, n))
            .collect::<PolyResult<Vec<Basic>>>()
            .map(Some)
    };
    let mut points: Vec<Point> = Vec::new();
    for c in generic.candidates.iter().filter(on_parameters) {
        for point in special_points(&power(c, &int(-1))?, &parameters, &[], None)? {
            if !points.contains(&point) {
                points.push(point);
            }
        }
    }
    if points.len() > MAX_STRUCTURAL_POINTS {
        return Ok(None);
    }
    let mut cases: Vec<Vec<(Basic, Basic)>> = vec![Vec::new(); components.len()];
    for point in &points {
        let mut undefined: bool = false;
        for e in problems.iter().chain(values.values()) {
            undefined = undefined || undefined_at(e, point)?;
        }
        if undefined {
            continue;
        }
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let problems_at: Vec<Basic> = problems.iter().map(|p| p.xreplace(&rule)).collect();
        let values_at: Values = values.iter().map(|(key, v)| (*key, v.xreplace(&rule))).collect();
        let Some(at_point) = solve_system(&problems_at, functions, heads, n, &values_at)? else {
            return Ok(None);
        };
        let condition: Basic = point_condition(point)?;
        for (cases, found) in cases.iter_mut().zip(at_point) {
            match pairs_of(&found) {
                Some(pairs) => cases.extend(pairs.into_iter().map(|(e, c)| {
                    let joint: Basic = if c == true_() {
                        condition.clone()
                    } else {
                        and_(&[condition.clone(), c])
                    };
                    (e, joint)
                })),
                None => cases.push((found, condition.clone())),
            }
        }
    }
    if cases.iter().all(Vec::is_empty) {
        return tidied();
    }
    let mut result: Vec<Basic> = Vec::new();
    for (mut pairs, tail) in cases.into_iter().zip(components) {
        match pairs_of(&tail) {
            Some(branches) => pairs.extend(branches),
            None => pairs.push((tail, true_())),
        }
        result.push(tidy_cases(&piecewise(&pairs), n)?);
    }
    Ok(Some(result))
}

/// The solution of a system of linear recurrences with coefficients rational in
/// the index `n` (as many equations as functions): the solutions in the order
/// of the functions `y_j(n)`, with the free values `C0, C1, ...` (the values
/// `y_j(0), ..., y_j(t_j - 1)` below the highest shift `t_j` of each function,
/// in the order of the functions, which no constraint of the system and no
/// initial value determines); cases for the values of the parameters at which
/// the structure of the system changes. `init` gives values `(y_j(m), v)` at
/// any indices `m >= 0`. `None` when the system is not of this form, a function
/// is free, or a component is not solved (see the module documentation);
/// `Value` when the initial values are inconsistent (`rsolve_linear_system`).
pub fn rsolve_linear_system(
    equations: &[Basic],
    functions: &[Basic],
    init: &[(Basic, Basic)],
) -> PolyResult<Option<Vec<Basic>>> {
    if equations.len() != functions.len() || functions.is_empty() {
        return Ok(None);
    }
    let n: Basic = index_of(&functions[0])?;
    for f in functions {
        if index_of(f)? != n {
            return Err(value_error("the functions must have the same index".to_string()));
        }
    }
    let heads: Vec<Arc<UndefinedFunction>> = functions.iter().map(function_of).collect::<PolyResult<_>>()?;
    let mut values: Values = Values::new();
    for (key, v) in init {
        let point: Option<i64> = match (key.head(), key.args()) {
            (Head::Undefined(_), [point]) => integer_value(point),
            _ => None,
        };
        let head: Option<usize> = match key.head() {
            Head::Undefined(function) => heads.iter().position(|h| h == function),
            _ => None,
        };
        let (Some(point), Some(head)) = (point, head) else {
            return Err(value_error(format!(
                "{} is not a value of a function of the system at an integer",
                key
            )));
        };
        if v.has(&n) {
            return Err(value_error(format!(
                "the initial value of {} depends on {}: {}",
                key, n, v
            )));
        }
        values.insert((head, point), v.clone());
    }
    let problems: Vec<Basic> = equations.iter().map(difference).collect::<PolyResult<_>>()?;
    solve_system(&problems, functions, &heads, &n, &values)
}

// ---------------------------------------------------------------------------
// recurrences in two indices

/// The terms of a recurrence in two indices: `{(i, j): c_ij}`.
type Terms = BTreeMap<(i64, i64), Basic>;

/// The size of the square of indices on which a solution is checked (`_BOX`).
const BOX: i64 = 7;

/// A boundary sequence: a closed form in `index` and the values at finitely
/// many indices which differ from it (`_Sequence`).
#[derive(Clone)]
struct Sequence {
    smooth: Basic,
    index: Basic,
    exceptions: BTreeMap<i64, Basic>,
}

impl Sequence {
    /// The value of the closed form.
    fn smooth_at(&self, m: i64) -> R {
        evaluated(&subs(&self.smooth, &self.index, &int(m))?)
    }

    fn at(&self, m: i64) -> R {
        match self.exceptions.get(&m) {
            Some(v) => Ok(v.clone()),
            None => self.smooth_at(m),
        }
    }

    fn renamed(&self, index: &Basic) -> Sequence {
        let rule: HashMap<Basic, Basic> = HashMap::from([(self.index.clone(), index.clone())]);
        Sequence {
            smooth: self.smooth.xreplace(&rule),
            index: index.clone(),
            exceptions: self.exceptions.clone(),
        }
    }
}

/// The boundary rows or columns by their index.
type Boundary = BTreeMap<i64, Sequence>;

/// `m` for `KroneckerDelta(index, m)` (either order) (`_delta_point`).
fn delta_point(factor: &Basic, index: &Basic) -> PolyResult<Option<i64>> {
    let difference: Basic = expand(&sub(&factor.args()[0], &factor.args()[1])?)?;
    for sign in [1, -1] {
        let rest: Basic = expand(&sub(&mul2(&int(sign), &difference)?, index)?)?;
        if let Some(c) = integer_value(&rest) {
            return Ok(Some(-c));
        }
    }
    Ok(None)
}

/// The sequence of a boundary value: a closed form with `Piecewise` cases
/// `Eq(index, m)` and `KroneckerDelta(index, m)` terms (`_boundary_sequence`).
fn boundary_sequence(expr: &Basic, index: &Basic) -> PolyResult<Option<Sequence>> {
    let mut exceptions: BTreeMap<i64, Basic> = BTreeMap::new();
    let mut smooth: Basic = expr.clone();
    if let Some(pairs) = pairs_of(expr) {
        let mut default: Option<Basic> = None;
        for (e, condition) in pairs {
            if condition == true_() {
                default = Some(e);
                break;
            }
            let Some(m) = index_case(&condition, index) else {
                return Ok(None);
            };
            if m >= 0 {
                exceptions.entry(m).or_insert(e);
            }
        }
        match default {
            Some(e) => smooth = e,
            None => return Ok(None),
        }
    }
    if contains(&smooth, &is_delta) {
        let mut extra: BTreeMap<i64, Vec<Basic>> = BTreeMap::new();
        let mut rest: Vec<Basic> = Vec::new();
        for term in terms_of(&expand(&smooth)?) {
            let deltas: Vec<Basic> = factors_of(&term).into_iter().filter(is_delta).collect();
            let delta: &Basic = match deltas.as_slice() {
                [] => {
                    rest.push(term);
                    continue;
                }
                [delta] => delta,
                _ => return Ok(None),
            };
            let Some(m) = delta_point(delta, index)? else {
                return Ok(None);
            };
            if m >= 0 {
                let unit: HashMap<Basic, Basic> = HashMap::from([(delta.clone(), Basic::one())]);
                extra
                    .entry(m)
                    .or_default()
                    .push(subs(&term.xreplace(&unit), index, &int(m))?);
            }
        }
        smooth = add(&rest)?;
        for (m, mut v) in extra {
            if exceptions.contains_key(&m) {
                continue;
            }
            v.push(evaluated(&subs(&smooth, index, &int(m))?)?);
            exceptions.insert(m, add(&v)?);
        }
    }
    if contains(&smooth, &|e: &Basic| is_delta(e) || matches!(e.head(), Head::Piecewise)) {
        return Ok(None);
    }
    Ok(Some(Sequence {
        smooth,
        index: index.clone(),
        exceptions,
    }))
}

/// The factors of a product, a power whose exponent is a sum split into powers
/// of the terms (`_split_powers`).
fn split_powers(term: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for f in factors_of(term) {
        if f.is_pow() && f.args()[1].is_add() {
            for e in f.args()[1].args() {
                found.push(power(&f.args()[0], e)?);
            }
        } else {
            found.push(f);
        }
    }
    Ok(found)
}

/// `sum(expr*y**index, (index, 0, oo))` for a sum of terms `c * index**d *
/// beta**index` (rational `beta`), a rational function of `y`; `None` for
/// another expression (`_quasi_polynomial_gf`).
fn quasi_polynomial_gf(expr: &Basic, index: &Basic, y: &Basic) -> PolyResult<Option<Basic>> {
    let mut total: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(expr)?) {
        let mut degree: i64 = 0;
        let mut ratio: Basic = Basic::one();
        let mut constant: Basic = Basic::one();
        for f in split_powers(&term)? {
            if !f.has(index) {
                constant = mul2(&constant, &f)?;
                continue;
            }
            if f == *index {
                degree += 1;
                continue;
            }
            if !f.is_pow() {
                return Ok(None);
            }
            let (base, exponent) = (&f.args()[0], &f.args()[1]);
            if let Some(k) = integer_value(exponent).filter(|k| base == index && *k > 0) {
                degree += k;
                continue;
            }
            if base.has(index) {
                return Ok(None);
            }
            let exponent: Basic = expand(exponent)?;
            let slope: Basic = normal(&derivative(&exponent, index)?)?;
            let offset: Basic = normal(&subs(&exponent, index, &Basic::zero())?)?;
            let linear: Basic = add(&[mul2(&slope, index)?, offset.clone()])?;
            if integer_value(&slope).is_none() || !is_zero(&normal(&sub(&exponent, &linear)?)?) {
                return Ok(None);
            }
            ratio = mul2(&ratio, &power(base, &slope)?)?;
            constant = mul2(&constant, &power(base, &offset)?)?;
        }
        if !ratio.free_symbols().is_empty() || constant.has(index) {
            return Ok(None);
        }
        let mut gf: Basic = power(&sub(&Basic::one(), &mul2(&ratio, y)?)?, &int(-1))?;
        for _ in 0..degree {
            gf = cancel(&mul2(y, &derivative(&gf, y)?)?)?;
        }
        total.push(mul2(&constant, &gf)?);
    }
    cancel(&together(&add(&total)?)?).map(Some)
}

/// The generating function in `y` of a boundary sequence (`_sequence_gf`).
fn sequence_gf(sequence: &Sequence, y: &Basic) -> PolyResult<Option<Basic>> {
    let Some(smooth) = quasi_polynomial_gf(&sequence.smooth, &sequence.index, y)? else {
        return Ok(None);
    };
    let mut parts: Vec<Basic> = vec![smooth];
    for (m, v) in &sequence.exceptions {
        parts.push(mul2(&sub(v, &sequence.smooth_at(*m)?)?, &power(y, &int(*m))?)?);
    }
    cancel(&together(&add(&parts)?)?).map(Some)
}

/// `f(n, k)` as a sum of products `g(n)*h(k)` (`_separated`).
fn separated(f: &Basic, n: &Basic, k: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    if is_zero(f) {
        return Ok(Some(Vec::new()));
    }
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for term in terms_of(&expand(f)?) {
        let (mut g, mut h): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
        for factor in split_powers(&term)? {
            if !factor.has(k) {
                g.push(factor);
            } else if factor.has(n) {
                return Ok(None);
            } else {
                h.push(factor);
            }
        }
        pairs.push((mul(&g)?, mul(&h)?));
    }
    Ok(Some(pairs))
}

/// A term `outer * constant * y**shift * polynomial(y) * prod (1 -
/// beta*y)**exponent` of a generating function in `y` (`_Factored`).
struct Factored {
    outer: Basic,
    constant: Basic,
    shift: Basic,
    polynomial: Basic,
    /// `(beta, exponent)`
    factors: Vec<(Basic, Basic)>,
}

impl Factored {
    fn new() -> Factored {
        Factored {
            outer: Basic::one(),
            constant: Basic::one(),
            shift: Basic::zero(),
            polynomial: Basic::one(),
            factors: Vec::new(),
        }
    }

    fn scale(&mut self, base: &Basic, exponent: &Basic) -> PolyResult<()> {
        self.constant = mul2(&self.constant, &power(base, exponent)?)?;
        Ok(())
    }

    fn add_factor(&mut self, beta: Basic, exponent: &Basic) -> PolyResult<()> {
        match self.factors.iter_mut().find(|(known, _)| *known == beta) {
            Some((_, e)) => *e = expand(&add(&[e.clone(), exponent.clone()])?)?,
            None => self.factors.push((beta, expand(exponent)?)),
        }
        Ok(())
    }

    /// Puts the polynomial `p(y)**exponent` in: its linear factors `a*y + b` as
    /// `b**e * (1 - beta*y)**e` (`y**e` for `b = 0`); a numerator with a
    /// constant nonnegative exponent is kept as a polynomial. `false` when a
    /// factor is not linear (`_linear_factors`).
    fn linear_factors(&mut self, p: &Basic, y: &Basic, exponent: &Basic, numerator: bool) -> PolyResult<bool> {
        if numerator && integer_value(exponent).is_some_and(|e| e >= 0) {
            self.polynomial = expand(&mul2(&self.polynomial, &power(p, exponent)?)?)?;
            return Ok(true);
        }
        let (content, factors) = match factor_list(p, std::slice::from_ref(y)) {
            Ok(found) => found,
            Err(error) if soft_failure(&error) => return Ok(false),
            Err(error) => return Err(error),
        };
        self.scale(&content, exponent)?;
        for (f, multiplicity) in &factors {
            let Some(poly) = polynomial(f, std::slice::from_ref(y))? else {
                return Ok(false);
            };
            if poly.degree(0)? != 1 {
                return Ok(false);
            }
            let coefficients: Vec<Basic> = poly.all_coeffs()?;
            let (a1, b0) = (&coefficients[0], &coefficients[1]);
            let e: Basic = expand(&mul2(multiplicity, exponent)?)?;
            if is_zero(b0) {
                self.scale(a1, &e)?;
                self.shift = expand(&add(&[self.shift.clone(), e])?)?;
            } else {
                self.scale(b0, &e)?;
                self.add_factor(cancel(&neg(&div(a1, b0)?)?)?, &e)?;
            }
        }
        Ok(true)
    }
}

/// Whether `e` is a rational function of `y` without other symbols.
fn rational_function_of(e: &Basic, y: &Basic) -> bool {
    rational_in(e, y) && e.free_symbols().iter().all(|s| s == y)
}

/// The factored form of a term `c(y) * n**d * rho(y)**(e*n + f)` of a generating
/// function; `None` for another term (`_factored_term`).
fn factored_term(term: &Basic, y: &Basic, n: &Basic) -> PolyResult<Option<Factored>> {
    let mut result: Factored = Factored::new();
    let mut rational: Basic = Basic::one();
    for factor in factors_of(term) {
        if !factor.has(y) {
            result.outer = mul2(&result.outer, &factor)?;
        } else if factor.is_pow() && factor.args()[1].has(n) {
            let exponent: Basic = expand(&factor.args()[1])?;
            let slope: Basic = derivative(&exponent, n)?;
            let offset: Basic = expand(&subs(&exponent, n, &Basic::zero())?)?;
            if integer_value(&slope).is_none() || integer_value(&offset).is_none() || factor.args()[0].has(n) {
                return Ok(None);
            }
            let base: Basic = cancel(&together(&factor.args()[0])?)?;
            if !rational_function_of(&base, y) {
                return Ok(None);
            }
            for (part, sign) in [(numer_of(&base)?, 1), (denom_of(&base)?, -1)] {
                let signed: Basic = mul2(&int(sign), &exponent)?;
                if !part.has(y) {
                    result.scale(&part, &signed)?;
                } else if !result.linear_factors(&part, y, &signed, false)? {
                    return Ok(None);
                }
            }
        } else if factor.has(n) {
            return Ok(None);
        } else {
            rational = mul2(&rational, &factor)?;
        }
    }
    let rational: Basic = cancel(&together(&rational)?)?;
    if !rational_function_of(&rational, y) {
        return Ok(None);
    }
    let (top, bottom): (Basic, Basic) = (numer_of(&rational)?, denom_of(&rational)?);
    if !result.linear_factors(&top, y, &Basic::one(), true)? {
        return Ok(None);
    }
    if !bottom.has(y) {
        result.scale(&bottom, &int(-1))?;
    } else if !result.linear_factors(&bottom, y, &int(-1), false)? {
        return Ok(None);
    }
    result.factors.retain(|(_, e)| !is_zero(e));
    Ok(Some(result))
}

/// The integers `(slope, offset)` of an expression linear in `n`, `None` when
/// they are no integers.
fn slope_and_offset(e: &Basic, n: &Basic) -> PolyResult<Option<(i64, i64)>> {
    let slope: Option<i64> = integer_value(&derivative(e, n)?);
    let offset: Option<i64> = integer_value(&subs(e, n, &Basic::zero())?);
    Ok(slope.zip(offset))
}

/// `[y**i] (1 - beta*y)**exponent` for an exponent `e*n + f`: the generalised
/// binomial coefficient, zero for a negative `i`, written `binomial(m + i - 1,
/// i) * beta**i` for `exponent = -m` negative at every `n >= 0`; for a constant
/// `-m` and an index `i` known to be nonnegative (`nonnegative`), the
/// polynomial `binomial(i + m - 1, m - 1) * beta**i` (`_factor_coefficient`).
fn factor_coefficient(beta: &Basic, exponent: &Basic, i: &Basic, n: &Basic, nonnegative: bool) -> R {
    if let Some((slope, offset)) = slope_and_offset(exponent, n)?.filter(|(s, o)| *s <= 0 && *o <= -1) {
        if nonnegative && slope == 0 {
            let lower: Basic = int(-offset - 1);
            return mul2(&binomial(&add(&[i.clone(), lower.clone()])?, &lower)?, &power(beta, i)?);
        }
        let above: Basic = add(&[neg(exponent)?, i.clone(), int(-1)])?;
        return mul2(&binomial(&above, i)?, &power(beta, i)?);
    }
    mul2(&binomial(exponent, i)?, &power(&neg(beta)?, i)?)
}

/// `[y**m] prod (1 - beta*y)**exponent`: nested finite sums. The outermost
/// factor of a sum whose upper limit `m` may be negative has the generalised
/// binomial coefficient, zero at the negative indices, so that the sum (from 0
/// to `m < 0` in Karr's convention) is zero; the indices of the inner factors
/// are then nonnegative wherever the outer one is nonzero
/// (`_product_coefficient`).
fn product_coefficient(
    factors: &[(Basic, Basic)],
    m: &Basic,
    n: &Basic,
    k: &Basic,
    depth: usize,
    nonnegative: bool,
) -> R {
    let Some(((beta, exponent), others)) = factors.split_first() else {
        return match integer_value(&expand(&sub(m, k)?)?) {
            // m = k + c: 1 at k = -c only (k >= 0)
            Some(rest) if rest > 0 => Ok(Basic::zero()),
            Some(rest) => kronecker_delta(k, &int(-rest)),
            None => kronecker_delta(m, &Basic::zero()),
        };
    };
    if others.is_empty() {
        return factor_coefficient(beta, exponent, m, n, nonnegative);
    }
    let j: Basic = if depth > 0 {
        symbol(&format!("j{}", depth))
    } else {
        symbol("j")
    };
    let inner: Basic = product_coefficient(others, &sub(m, &j)?, n, k, depth + 1, true)?;
    let summand: Basic = mul2(&factor_coefficient(beta, exponent, &j, n, nonnegative)?, &inner)?;
    crate::concrete::expr_with_limits::node(Head::Sum, &summand, &[(j, int(0), m.clone())])
}

/// `[y**k] gf`, `k >= 0`, for a generating function `gf` in `y` whose terms are
/// of the form of [`factored_term`] (`_coefficient`).
fn coefficient_of(gf: &Basic, y: &Basic, n: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
    if let Some(cases) = pairs_of(gf) {
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        for (e, condition) in cases {
            let Some(found) = coefficient_of(&e, y, n, k)? else {
                return Ok(None);
            };
            pairs.push((found, condition));
        }
        return Ok(Some(piecewise(&pairs)));
    }
    if contains(gf, &is_sum_or_product) {
        return Ok(None);
    }
    let mut total: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(gf)?) {
        let Some(factored) = factored_term(&term, y, n)? else {
            return Ok(None);
        };
        let mut factors: Vec<(Basic, Basic)> = factored.factors;
        factors.sort_by_cached_key(|(beta, e)| (!e.has(n), beta.to_string()));
        let poly: Poly = Poly::new(&factored.polynomial, std::slice::from_ref(y))?;
        for (monomial, c) in poly.terms()? {
            // m = k - shift - d >= 0 for every k, n >= 0 when the shift (e*n +
            // f) plus d is never positive
            let lowest: Basic = add(&[factored.shift.clone(), int(i64::from(monomial[0]))])?;
            let nonnegative: bool = slope_and_offset(&lowest, n)?.is_some_and(|(s, o)| s <= 0 && o <= 0);
            let shift: Basic = expand(&sub(k, &lowest)?)?;
            total.push(mul(&[
                factored.outer.clone(),
                factored.constant.clone(),
                c,
                product_coefficient(&factors, &shift, n, k, 0, nonnegative)?,
            ])?);
        }
    }
    add(&total).map(Some)
}

/// `expr` without the branches whose conditions are on `y` (the special values
/// of the formal variable) (`_strip_cases`).
fn strip_cases(expr: &Basic, y: &Basic) -> Basic {
    let Some(pairs) = pairs_of(expr) else {
        return expr.clone();
    };
    let kept: Vec<(Basic, Basic)> = pairs
        .into_iter()
        .filter(|(_, c)| !c.has(y))
        .map(|(e, c)| (strip_cases(&e, y), c))
        .collect();
    match kept.as_slice() {
        [(only, condition)] if *condition == true_() => only.clone(),
        _ => piecewise(&kept),
    }
}

/// A recurrence in two indices with its boundary.
struct TwoIndices {
    terms: Terms,
    f: Basic,
    rows: Boundary,
    columns: Boundary,
}

impl TwoIndices {
    /// The highest shifts in both indices.
    fn corner(&self) -> (i64, i64) {
        let r: i64 = self.terms.keys().map(|(i, _)| *i).max().unwrap_or(0);
        let s: i64 = self.terms.keys().map(|(_, j)| *j).max().unwrap_or(0);
        (r, s)
    }

    /// `a(n, k)` by the generating functions of the rows (see the module
    /// documentation); `None` when a step fails. The exceptions of the columns
    /// make the right-hand side of the recurrence of the rows differ at
    /// finitely many `n`: the rows up to the last of them are computed by the
    /// recurrence, a case `Eq(n, m)` each, and the closed form holds after
    /// (`_quarter_plane`).
    fn quarter_plane(&self, n: &Basic, k: &Basic) -> PolyResult<Option<Basic>> {
        let (r, s) = self.corner();
        let y: Basic = dummy("y");
        let y_to = |e: i64| power(&y, &int(e));
        let mut p: Vec<Basic> = Vec::new();
        for i in 0..=r {
            let mut parts: Vec<Basic> = Vec::new();
            for ((_, j), c) in self.terms.iter().filter(|((i0, _), _)| *i0 == i) {
                parts.push(mul2(c, &y_to(s - j)?)?);
            }
            p.push(add(&parts)?);
        }
        let Some(separated) = separated(&self.f, n, k)? else {
            return Ok(None);
        };
        let mut right: Vec<Basic> = Vec::new();
        for (g, h) in &separated {
            let Some(gf) = quasi_polynomial_gf(h, k, &y)? else {
                return Ok(None);
            };
            right.push(mul(&[g.clone(), gf, y_to(s)?])?);
        }
        let mut impulses: BTreeMap<i64, Vec<Basic>> = BTreeMap::new();
        for ((i, j), c) in &self.terms {
            for l in 0..*j {
                let column: &Sequence = &self.columns[&l];
                let factor: Basic = mul2(c, &y_to(s - j + l)?)?;
                right.push(mul2(&factor, &shifted(&column.renamed(n).smooth, n, *i)?)?);
                for (m, v) in &column.exceptions {
                    let jump: Basic = sub(v, &column.smooth_at(*m)?)?;
                    if m - i >= 0 && !vanishes(&jump)? {
                        impulses.entry(m - i).or_default().push(mul2(&factor, &jump)?);
                    }
                }
            }
        }
        let rhs: Basic = expand(&add(&right)?)?;
        let first: i64 = impulses.keys().next_back().map_or(0, |m| m + 1);
        let mut explicit: Vec<Basic> = Vec::new();
        for i in 0..r {
            let Some(gf) = sequence_gf(&self.rows[&i], &y)? else {
                return Ok(None);
            };
            explicit.push(gf);
        }
        let lead: &Basic = &p[r as usize];
        for m in 0..first {
            let mut known: Vec<Basic> = vec![value(&rhs, n, m)?];
            known.extend(impulses.remove(&m).unwrap_or_default());
            for i in 0..r as usize {
                known.push(neg(&mul2(&p[i], &explicit[m as usize + i])?)?);
            }
            explicit.push(cancel(&together(&div(&add(&known)?, lead)?)?)?);
        }
        let later: Basic = if r == 0 {
            cancel(&together(&div(&shifted(&rhs, n, first)?, &p[0])?)?)?
        } else {
            let rows: Arc<UndefinedFunction> = undefined("_R");
            let start: Vec<(Basic, Basic)> = (0..r)
                .map(|i| Ok((rows.apply(vec![int(i)])?, explicit[(first + i) as usize].clone())))
                .collect::<PolyResult<_>>()?;
            let equation: Basic = sub(&applied_operator(&p, &rows, n)?, &shifted(&rhs, n, first)?)?;
            let Some(found) = solved_within(&equation, &rows.apply(vec![n.clone()])?, &start)? else {
                return Ok(None);
            };
            strip_cases(&found, &y)
        };
        let Some(tail) = coefficient_of(&later, &y, n, k)? else {
            return Ok(None);
        };
        if first == 0 {
            return Ok(Some(tail));
        }
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        for (m, gf) in (0..first).zip(&explicit) {
            let Some(found) = coefficient_of(gf, &y, n, k)? else {
                return Ok(None);
            };
            pairs.push((found, at_index(n, m)?));
        }
        let moved: Basic = shifted(&tail, n, -first)?;
        match pairs_of(&moved) {
            Some(cases) => pairs.extend(cases),
            None => pairs.push((moved, true_())),
        }
        Ok(Some(piecewise(&pairs)))
    }

    /// The values `a(i, j)`, `i, j < size`, from the recurrence and the
    /// boundary (`_table`).
    fn table(&self, n: &Basic, k: &Basic, size: i64) -> PolyResult<BTreeMap<(i64, i64), Basic>> {
        let (r, s) = self.corner();
        let corner: &Basic = &self.terms[&(r, s)];
        let mut table: BTreeMap<(i64, i64), Basic> = BTreeMap::new();
        for i in 0..size {
            for j in 0..size {
                let entry: Basic = if i < r {
                    self.rows[&i].at(j)?
                } else if j < s {
                    self.columns[&j].at(i)?
                } else {
                    let at: [(Basic, Basic); 2] = [(n.clone(), int(i - r)), (k.clone(), int(j - s))];
                    let mut parts: Vec<Basic> = vec![evaluated(&subs_mapping(&self.f, &at)?)?];
                    for ((di, dj), c) in self.terms.iter().filter(|(key, _)| **key != (r, s)) {
                        parts.push(neg(&mul2(c, &table[&(i - r + di, j - s + dj)])?)?);
                    }
                    normal(&div(&add(&parts)?, corner)?)?
                };
                table.insert((i, j), entry);
            }
        }
        Ok(table)
    }

    /// The recurrence of `b(k, n) = a(n, k)`.
    fn transposed(&self, n: &Basic, k: &Basic) -> TwoIndices {
        let swap: HashMap<Basic, Basic> = HashMap::from([(n.clone(), k.clone()), (k.clone(), n.clone())]);
        TwoIndices {
            terms: self.terms.iter().map(|((i, j), c)| ((*j, *i), c.clone())).collect(),
            f: self.f.xreplace(&swap),
            rows: self.columns.iter().map(|(j, c)| (*j, c.renamed(k))).collect(),
            columns: self.rows.iter().map(|(i, c)| (*i, c.renamed(n))).collect(),
        }
    }
}

/// Whether the solution has the values of the table (`_matches`).
fn matches_table(solution: &Basic, table: &BTreeMap<(i64, i64), Basic>, n: &Basic, k: &Basic) -> PolyResult<bool> {
    for ((i, j), v) in table {
        let at: [(Basic, Basic); 2] = [(n.clone(), int(*i)), (k.clone(), int(*j))];
        if !vanishes(&sub(&evaluated(&subs_mapping(solution, &at)?)?, v)?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The two indices of `a(n, k)` (`_two_index`).
fn two_index(a: &Basic) -> PolyResult<(Basic, Basic)> {
    match a.args() {
        [n, k] if n.is_symbol() && k.is_symbol() && n != k => Ok((n.clone(), k.clone())),
        _ => Err(value_error(format!("{} is not a function of two distinct symbols", a))),
    }
}

/// The solution `a(n, k)`, `n, k >= 0`, of a linear recurrence with constant
/// (rational) coefficients in two indices, `sum c_ij*a(n + i, k + j) = f(n,
/// k)`, whose highest shifts `(r, s)` in both indices are those of one term;
/// the recurrence holds for `n, k >= 0` (a negative least shift moves the index
/// up, as in [`rsolve_linear`]), and the `boundary` gives the rows `a(i, k)`,
/// `i < r`, and the columns `a(n, j)`, `j < s`, as closed forms
/// (`KroneckerDelta` or `Piecewise` cases `Eq(k, m)` for finitely many
/// exceptions), or single values `a(i, j)`. The right-hand side `f` is a sum of
/// products of a closed form in `n` and one in `k`. Bivariate generating
/// functions and coefficient extraction (see the module documentation): finite
/// sums of binomial coefficients. `None` when the method does not apply;
/// `Value` when a boundary value is missing or the rows and the columns
/// disagree (`rsolve_bivariate`): `binomial(n, k)` for Pascal's triangle.
pub fn rsolve_bivariate(equation: &Basic, a: &Basic, boundary: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let (n, k) = two_index(a)?;
    let head: Arc<UndefinedFunction> = function_of(a)?;
    let expr: Basic = difference(equation)?;
    let mut applications: Vec<(Basic, (i64, i64))> = Vec::new();
    for (t, _) in applications_of(&expr, std::slice::from_ref(&head)) {
        if t.args().len() != 2 {
            return Err(value_error(format!("{} is not a value of {}", t, a)));
        }
        let di: Option<i64> = integer_value(&expand(&sub(&t.args()[0], &n)?)?);
        let dj: Option<i64> = integer_value(&expand(&sub(&t.args()[1], &k)?)?);
        let Some(key) = di.zip(dj) else {
            return Err(value_error(format!("{} is not a shift of {} by integers", t, a)));
        };
        applications.push((t, key));
    }
    if applications.is_empty() {
        return Err(value_error(format!("no {} in the equation", a)));
    }
    let least_i: i64 = applications.iter().map(|(_, (i, _))| *i).fold(0, i64::min);
    let least_j: i64 = applications.iter().map(|(_, (_, j))| *j).fold(0, i64::min);
    let moved: [(Basic, Basic); 2] = [
        (n.clone(), add(&[n.clone(), int(-least_i)])?),
        (k.clone(), add(&[k.clone(), int(-least_j)])?),
    ];
    let expr: Basic = subs_mapping(&expr, &moved)?;
    let mut keys: Vec<(i64, i64)> = Vec::new();
    let mut unknowns: Vec<Basic> = Vec::new();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (t, (i, j)) in &applications {
        let key: (i64, i64) = (i - least_i, j - least_j);
        let at: usize = match keys.iter().position(|known| *known == key) {
            Some(at) => at,
            None => {
                keys.push(key);
                unknowns.push(dummy(&format!("a{}_{}", key.0, key.1)));
                keys.len() - 1
            }
        };
        rule.insert(subs_mapping(t, &moved)?, unknowns[at].clone());
    }
    let replaced: Basic = expand(&expr.xreplace(&rule))?;
    let Some((coefficients, free)) = linear_combination(&replaced, &unknowns)? else {
        return Ok(None);
    };
    let f: Basic = neg(&free)?;
    let mut terms: Terms = Terms::new();
    for (key, c) in keys.into_iter().zip(&coefficients) {
        let c: Basic = normal(c)?;
        if !is_zero(&c) {
            terms.insert(key, c);
        }
    }
    if terms.is_empty()
        || terms.values().any(|c| !c.free_symbols().is_empty())
        || f.free_symbols().iter().any(|s| *s != n && *s != k)
    {
        // coefficients with parameters or a right-hand side with other
        // symbols: not handled (no cases of the parameters)
        return Ok(None);
    }
    let mut problem: TwoIndices = TwoIndices {
        terms,
        f,
        rows: Boundary::new(),
        columns: Boundary::new(),
    };
    let (r, s) = problem.corner();
    if !problem.terms.contains_key(&(r, s)) {
        return Ok(None);
    }
    let mut points: BTreeMap<(i64, i64), Basic> = BTreeMap::new();
    for (given, v) in boundary {
        let of_the_function: bool = matches!(given.head(), Head::Undefined(function) if *function == head);
        if !of_the_function || given.args().len() != 2 {
            return Err(value_error(format!("{} is not a value of {}", given, a)));
        }
        let (first, second) = (&given.args()[0], &given.args()[1]);
        let renamed = |from: &Basic, to: &Basic| v.xreplace(&HashMap::from([(from.clone(), to.clone())]));
        match (integer_value(first), integer_value(second)) {
            (Some(i), Some(j)) => {
                points.insert((i, j), v.clone());
            }
            (Some(i), None) if second.is_symbol() => match boundary_sequence(&renamed(second, &k), &k)? {
                Some(sequence) => {
                    problem.rows.insert(i, sequence);
                }
                None => return Ok(None),
            },
            (None, Some(j)) if first.is_symbol() => match boundary_sequence(&renamed(first, &n), &n)? {
                Some(sequence) => {
                    problem.columns.insert(j, sequence);
                }
                None => return Ok(None),
            },
            _ => return Err(value_error(format!("{} is not a boundary value of {}", given, a))),
        }
    }
    for i in 0..r {
        if !problem.rows.contains_key(&i) {
            return Err(value_error(format!("the row a({}, k) is not given", i)));
        }
    }
    for j in 0..s {
        if !problem.columns.contains_key(&j) {
            return Err(value_error(format!("the column a(n, {}) is not given", j)));
        }
    }
    for ((i, j), v) in points {
        if i >= r && j >= s {
            return Err(value_error(format!("a({}, {}) is not a boundary value", i, j)));
        }
        if i < r {
            if let Some(row) = problem.rows.get_mut(&i) {
                row.exceptions.insert(j, v.clone());
            }
        }
        if j < s {
            if let Some(column) = problem.columns.get_mut(&j) {
                column.exceptions.insert(i, v);
            }
        }
    }
    let with_parameters = |c: &Sequence| c.smooth.free_symbols().iter().any(|s| *s != c.index);
    if problem
        .rows
        .values()
        .chain(problem.columns.values())
        .any(with_parameters)
    {
        return Ok(None);
    }
    for i in 0..r {
        for j in 0..s {
            if !vanishes(&sub(&problem.rows[&i].at(j)?, &problem.columns[&j].at(i)?)?)? {
                return Err(value_error(format!("the boundary values of a({}, {}) disagree", i, j)));
            }
        }
    }
    let table: BTreeMap<(i64, i64), Basic> = problem.table(&n, &k, BOX)?;
    if let Some(solution) = problem.quarter_plane(&n, &k)? {
        if matches_table(&solution, &table, &n, &k)? {
            return Ok(Some(solution));
        }
    }
    // the columns: a(n, k) = b(k, n)
    let Some(solution) = problem.transposed(&n, &k).quarter_plane(&n, &k)? else {
        return Ok(None);
    };
    let swap: HashMap<Basic, Basic> = HashMap::from([(n.clone(), k.clone()), (k.clone(), n.clone())]);
    let solution: Basic = solution.xreplace(&swap);
    Ok(matches_table(&solution, &table, &n, &k)?.then_some(solution))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Basic {
        crate::core::parsing::parse(text, true).unwrap()
    }

    fn pairs(init: &[(&str, &str)]) -> Vec<(Basic, Basic)> {
        init.iter().map(|(k, v)| (read(k), read(v))).collect()
    }

    /// The solution of two equations in `x(n)`, `y(n)` (checked by the solver).
    fn system(equations: [&str; 2], init: &[(&str, &str)]) -> PolyResult<Option<Vec<Basic>>> {
        rsolve_linear_system(&equations.map(read), &["x(n)", "y(n)"].map(read), &pairs(init))
    }

    #[test]
    fn systems_with_polynomial_coefficients() {
        let equations: [&str; 2] = ["x(n + 1) - (n + 1)*x(n) - y(n)", "y(n + 1) - (n + 1)*y(n)"];
        let found = system(equations, &[("x(0)", "0"), ("y(0)", "1")]).unwrap();
        assert_eq!(
            found,
            Some(vec![read("factorial(n)*harmonic(n)"), read("factorial(n)")])
        );
        let coupled: [&str; 2] = ["x(n + 1) - y(n)", "y(n + 1) - (n + 1)*(n + 2)*x(n)"];
        assert!(system(coupled, &[]).unwrap().is_some());
        // the block triangular form, the first component a sum
        let blocks: [&str; 2] = [
            "x(n + 1) - (n + 1)*x(n) - (2*n + 2)*y(n)",
            "y(n + 1) - (n + 1)*y(n) - 1",
        ];
        assert!(system(blocks, &[]).unwrap().is_some());
        // not solved: a leading coefficient zero at n = 0, a nonlinear system
        assert_eq!(
            system(["n*x(n + 1) - x(n) - y(n)", "y(n + 1) - y(n)"], &[]).unwrap(),
            None
        );
        assert_eq!(system(["x(n + 1) - x(n)*y(n)", "y(n + 1) - y(n)"], &[]).unwrap(), None);
    }

    #[test]
    fn a_singular_leading_matrix() {
        // 2*x(n) = y(n) at every n >= 0
        let equations: [&str; 2] = ["x(n + 1) + y(n + 1) - x(n)", "2*x(n + 1) + 2*y(n + 1) - y(n)"];
        let found: Vec<Basic> = system(equations, &[]).unwrap().unwrap();
        let n: Basic = read("n");
        assert_eq!(value(&found[0], &n, 0).unwrap(), read("C0"));
        assert_eq!(value(&found[1], &n, 2).unwrap(), read("2*C0/9"));
        assert!(system(equations, &[("x(0)", "1"), ("y(0)", "1")]).is_err());
    }

    #[test]
    fn cases_of_a_parameter() {
        // the leading matrix is singular at a = 0
        let equations: [&str; 2] = ["a*x(n + 1) - x(n) - y(n)", "y(n + 1) - y(n)"];
        let found: Vec<Basic> = system(equations, &[("y(0)", "1")]).unwrap().unwrap();
        assert!(pairs_of(&found[0]).is_some());
        let (n, a): (Basic, Basic) = (read("n"), read("a"));
        let at_zero: Basic = subs(&found[0], &a, &Basic::zero()).unwrap();
        assert_eq!(value(&at_zero, &n, 3).unwrap(), int(-1));
        let jordan: [&str; 2] = ["x(n + 1) - a*x(n) - y(n)", "y(n + 1) - y(n)"];
        assert!(system(jordan, &[]).unwrap().is_some());
    }

    #[test]
    fn recurrences_in_two_indices() {
        let solve = |equation: &str, boundary: &[(&str, &str)]| {
            rsolve_bivariate(&read(equation), &read("a(n, k)"), &pairs(boundary))
        };
        let delannoy: &str = "a(n, k) - a(n - 1, k) - a(n, k - 1) - a(n - 1, k - 1)";
        let found: Basic = solve(delannoy, &[("a(n, 0)", "1"), ("a(0, k)", "1")]).unwrap().unwrap();
        let at: [(Basic, Basic); 2] = [(read("n"), int(4)), (read("k"), int(4))];
        assert_eq!(evaluated(&subs_mapping(&found, &at).unwrap()).unwrap(), int(321));
        // rows computed up to the last exception of the column
        let shifted: &str = "a(n + 1, k + 1) - a(n, k) - a(n + 1, k)";
        let column: &str = "KroneckerDelta(n, 0) + 5*KroneckerDelta(n, 2)";
        assert!(solve(shifted, &[("a(n, 0)", column), ("a(0, k)", "1")])
            .unwrap()
            .is_some());
        let second: &str = "a(n + 2, k + 1) - 2*a(n + 1, k + 1) - a(n + 1, k) + a(n, k + 1) + a(n, k)";
        let boundary: [(&str, &str); 3] = [("a(0, k)", "1"), ("a(1, k)", "k + 2"), ("a(n, 0)", "n + 1")];
        assert!(solve(second, &boundary).unwrap().is_some());
        assert!(solve(delannoy, &[("a(n, 0)", "1")]).is_err());
        assert!(solve(delannoy, &[("a(n, 0)", "1"), ("a(0, k)", "2")]).is_err());
    }
}
