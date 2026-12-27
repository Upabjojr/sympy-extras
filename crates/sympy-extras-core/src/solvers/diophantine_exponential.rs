//! Port of `sympy_extras/solvers/diophantine_exponential.py`: exponential
//! Diophantine equations: the integer solutions of equations in which
//! unknowns are exponents of integer (or rational) bases, alone or with
//! polynomial terms in other unknowns.
//!
//! `diophantine` sends here every equation with an unknown in an exponent
//! ([`has_exponential`]); [`diop_exponential`] writes it as a sum of terms
//! `c * y**d * b**(a*n + e)` and solves these shapes:
//!
//! * **sums of powers** (no polynomial term): `2**x + 3**y = 5**z`, `3**x -
//!   2**y = 1`, `2**x + 2**y = 2**z`. The S-unit equation is solved by
//!   [`power_sum_solutions`]: families along the directions in which every term
//!   scales alike, Pillai's equation by Baker's method, equal valuations at the
//!   primes shared by every term, and otherwise congruences which bound one
//!   exponent (Bertók and Hajdu);
//! * **one unknown** in exponents and polynomials: `2**n = n**2`, by the
//!   dominance of the largest base ([`exponential_polynomial_roots`]);
//! * **a polynomial equal to a power**, `P(y) = r*b**x`:
//!
//!   - `P` of degree 1: the `x` in residue classes (`r*b**x` modulo the
//!     leading coefficient is eventually periodic), families in a nonnegative
//!     parameter;
//!   - a `p`-adic obstruction (`P` has no root in `Z_p` for a prime `p` of
//!     `b`): `v_p(P(y))` is bounded, hence `x` (`2**x + 3 = y**2`: `y**2 = 3`
//!     has no 2-adic root);
//!   - `P` of degree 2: `X**2 + D = K*b**x` after completing the square, the
//!     Ramanujan–Nagell equation (`x**2 + 7 = 2**n`), by Pell equations and
//!     Baker's method ([`ramanujan_nagell`]); `D = 0` gives families;
//!   - `P = a*(u*y + v)**k + g` with `k >= 3`: `x = k*q + j` turns it into the
//!     Thue equations `a*Y**k - r*u**k*b**j*W**k = -g*u**k` with `W = b**q`;
//!
//! * **a split binary quadratic form equal to a power** of a prime power:
//!   `z**2 - x**2 = 2**y`: the linear factors are divisors of the power, that
//!   is powers of the prime, and the integrality conditions are periodic in the
//!   two exponents: families in two nonnegative parameters.
//!
//! Every finite answer is complete (the methods prove it), every family gives
//! solutions only, and the families and the points together give every
//! solution. Other shapes raise `NotImplementedError`.
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * the unknowns range over all the integers unless their assumptions say
//!   otherwise (`nonnegative`, `positive`, `negative`, `nonpositive` bound them;
//!   the parity and the other assumptions filter): `2**x` at `x < 0` is a
//!   fraction, and solutions with negative exponents count (`3**x + 6**y =
//!   2**z` has `(-1, -1, -1)`: `1/3 + 1/6 = 1/2`);
//! * every solution is returned, with or without `permute`;
//! * the parameters of the families are `t` (`t_0, t_1, ...` for several),
//!   declared `nonnegative` when they range over the nonnegative integers only;
//!   a family over all the integers has a parameter without sign; an unknown
//!   which the equation leaves free (`x` even in `(-1)**x + y**2 = 5`) has a
//!   parameter `n1, n2, ...`, as in `diophantine`;
//! * `NotImplementedError` for the equations of other shapes and when the
//!   congruences do not bound the exponents, never an incomplete answer.
//!
//! References
//! ==========
//!
//! 1. Cs. Bertók, L. Hajdu, *A Hasse-type principle for exponential
//!    Diophantine equations and its applications*, Mathematics of Computation
//!    85 (2016), 849-860.
//! 2. T. Nagell, *The Diophantine equation x^2 + 7 = 2^n*, Arkiv för Matematik 4
//!    (1961), 185-187.
//! 3. N. P. Smart, *The Algorithmic Resolution of Diophantine Equations*,
//!    Cambridge University Press, 1998.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::core::add::add;
use crate::core::assumptions::Predicate;
use crate::core::basic::Basic;
use crate::core::expr::{factors_of, is, terms_of};
use crate::core::function::expand_default;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::core::symbol::Symbol;
use crate::error::{arithmetic_error, value_error, PolyError, PolyResult};
use crate::ntheory::{divisors, factorint, perfect_power};
use crate::numbers::*;
use crate::polys::polytools::{factor_list, Poly};
use crate::solvers::diophantine::{contradicts, diophantine, integer_of, integer_symbol, name_of, Solution, Solutions};
use crate::solvers::exponential_diophantine::{
    arithmetic_as_not_implemented, ceil_div, evaluate_at, exponent_of, exponential_polynomial_roots, integer_roots,
    power_sum_solutions, ramanujan_nagell, rat_power, valuation, Bounds, ExponentialTerm, RationalPowerTerm,
};

type R = PolyResult<Basic>;

/// How deep the residues of a polynomial are lifted looking for a `p`-adic
/// obstruction (`_LIFT_LEVELS`).
const LIFT_LEVELS: usize = 200;
/// The most residues kept while lifting (`_LIFT_WIDTH`).
const LIFT_WIDTH: usize = 4000;

fn not_implemented(message: &str) -> PolyError {
    PolyError::NotImplemented(message.to_string())
}

fn num(n: i64) -> Basic {
    Basic::int(n)
}

/// An exponent or a value of an exponent as a machine integer.
fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n.clone()).map_err(|_| arithmetic_error(format!("the exponent {} is too large", n)))
}

/// `b**e` for `e >= 0`.
fn int_power(b: &Int, e: i64) -> PolyResult<Int> {
    let e: usize = usize::try_from(e).map_err(|_| arithmetic_error(format!("a negative exponent {}", e)))?;
    Ok(b.pow(e))
}

/// A term `coefficient * prod_k y_k**degrees[k] * prod_k bases[k]**n_k *
/// (-1)**(sum_k signs[k]*n_k)` (`_Term`).
#[derive(Debug, Clone)]
struct Term {
    coefficient: Rat,
    degrees: Vec<i64>,
    bases: Vec<Rat>,
    signs: Vec<bool>,
}

/// Whether one of the `unknowns` occurs in an exponent of `expr`
/// (`has_exponential`).
pub fn has_exponential(expr: &Basic, unknowns: &[Basic]) -> bool {
    expr.preorder().iter().any(|node| {
        node.is_pow() && {
            let free: BTreeSet<Basic> = node.args()[1].free_symbols();
            unknowns.iter().any(|u| free.contains(u))
        }
    })
}

/// The integer coefficients and constant of an exponent linear in the
/// unknowns, `None` for another exponent (`_linear_exponent`).
fn linear_exponent(e: &Basic, unknowns: &[Basic]) -> PolyResult<Option<(Vec<i64>, i64)>> {
    let poly: Poly = match Poly::new(e, unknowns) {
        Ok(poly) => poly,
        Err(PolyError::Polys(..)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if poly.total_degree() > 1 {
        return Ok(None);
    }
    let d: usize = unknowns.len();
    let mut coefficients: Vec<i64> = Vec::new();
    for k in 0..d {
        let unit: Vec<u32> = (0..d).map(|i| u32::from(i == k)).collect();
        let Some(c) = integer_of(&poly.nth(&unit)?) else {
            return Ok(None);
        };
        coefficients.push(small(&c)?);
    }
    let Some(constant) = integer_of(&poly.nth(&vec![0; d])?) else {
        return Ok(None);
    };
    Ok(Some((coefficients, small(&constant)?)))
}

/// The terms of the expanded `expr`, `None` when it is not a sum of products of
/// rational numbers, positive integer powers of the unknowns and powers of
/// rational numbers with exponents linear in the unknowns (`_parse`).
fn parse(expr: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Vec<Term>>> {
    let d: usize = unknowns.len();
    let index: HashMap<&Basic, usize> = unknowns.iter().enumerate().map(|(i, s)| (s, i)).collect();
    let mut terms: Vec<Term> = Vec::new();
    for term in terms_of(expr) {
        let mut parsed: Term = Term {
            coefficient: Rat::ONE,
            degrees: vec![0; d],
            bases: vec![Rat::ONE; d],
            signs: vec![false; d],
        };
        for factor in factors_of(&term) {
            if let Some(value) = factor.as_rational() {
                parsed.coefficient *= value;
                continue;
            }
            if let Some(i) = index.get(&factor) {
                parsed.degrees[*i] += 1;
                continue;
            }
            if !factor.is_pow() {
                return Ok(None);
            }
            let (base, exponent): (&Basic, &Basic) = (&factor.args()[0], &factor.args()[1]);
            if let (Some(i), Some(e)) = (index.get(base), integer_of(exponent)) {
                if e > Int::ZERO {
                    parsed.degrees[*i] += small(&e)?;
                    continue;
                }
            }
            let Some(value) = base.as_rational().filter(|v| !v.is_zero()) else {
                return Ok(None);
            };
            let Some((slopes, constant)) = linear_exponent(exponent, unknowns)? else {
                return Ok(None);
            };
            parsed.coefficient *= rat_power(value, constant);
            let negative: bool = rat_is_negative(value);
            let size: Rat = if negative { -value } else { value.clone() };
            for (k, a) in slopes.iter().enumerate() {
                if *a != 0 {
                    parsed.bases[k] *= rat_power(&size, *a);
                    if negative && a % 2 != 0 {
                        parsed.signs[k] = !parsed.signs[k];
                    }
                }
            }
        }
        terms.push(parsed);
    }
    Ok(Some(terms))
}

/// The range of an unknown from its assumptions (`_bounds`).
fn bounds_of(symbol: &Basic) -> Bounds {
    let has = |p: Predicate| is(symbol, p) == Some(true);
    let low: Option<i64> = if has(Predicate::positive) {
        Some(1)
    } else if has(Predicate::nonnegative) {
        Some(0)
    } else {
        None
    };
    let high: Option<i64> = if has(Predicate::negative) {
        Some(-1)
    } else if has(Predicate::nonpositive) {
        Some(0)
    } else {
        None
    };
    (low, high)
}

/// A parameter of the families, with underscores appended while an unknown has
/// the name (`_parameter`).
fn parameter(name: &str, avoid: &[Basic], nonnegative: bool) -> Basic {
    let taken: BTreeSet<String> = avoid.iter().map(name_of).collect();
    let mut name: String = name.to_string();
    while taken.contains(&name) {
        name.push('_');
    }
    if nonnegative {
        return Symbol::new(&name, &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    }
    integer_symbol(&name)
}

/// Whether a value of a family meets the assumptions on its unknown for every
/// value of the parameters: `true`, `false` (for none), or `None` when the
/// assumptions cannot decide (`_satisfies`).
fn satisfies(value: &Basic, symbol: &Basic) -> Option<bool> {
    if integer_of(value).is_some() {
        return Some(!contradicts(value, symbol));
    }
    let mut result: Option<bool> = Some(true);
    for p in [
        Predicate::positive,
        Predicate::negative,
        Predicate::nonnegative,
        Predicate::nonpositive,
        Predicate::even,
        Predicate::odd,
        Predicate::zero,
        Predicate::nonzero,
    ] {
        if is(symbol, p) != Some(true) {
            continue;
        }
        match is(value, p) {
            Some(false) => return Some(false),
            None => result = None,
            Some(true) => {}
        }
    }
    result
}

/// The solutions which meet the assumptions on the unknowns;
/// `NotImplementedError` for a family which meets them only in part (`_kept`).
fn kept(solutions: Solutions, unknowns: &[Basic]) -> PolyResult<Solutions> {
    let mut result: Solutions = Solutions::new();
    for solution in solutions {
        let verdicts: Vec<Option<bool>> = solution.iter().zip(unknowns).map(|(v, s)| satisfies(v, s)).collect();
        if verdicts.contains(&Some(false)) {
            continue;
        }
        if verdicts.contains(&None) {
            return Err(not_implemented(
                "a family of solutions meets the assumptions on the unknowns only in part",
            ));
        }
        result.insert(solution);
    }
    Ok(result)
}

/// The integer solutions of `eq = 0`, an equation with unknowns in exponents (see
/// the module documentation for the shapes and conventions): a set of tuples of
/// values in the order of `unknowns`, the families in the parameters `t, t_0, t_1,
/// ...`.
///
/// `TypeError` for an expression which is not a sum of products of rational
/// numbers, powers of the unknowns and powers of rational numbers with exponents
/// linear in the unknowns; `ValueError` when no unknown is in an exponent
/// (`diophantine` solves those); `NotImplementedError` for the shapes without a
/// complete method (`diop_exponential`).
pub fn diop_exponential(eq: &Basic, unknowns: &[Basic]) -> PolyResult<Solutions> {
    let expr: Basic = expand_default(eq)?;
    let Some(terms) = parse(&expr, unknowns)? else {
        return Err(PolyError::Type(format!(
            "an exponential Diophantine equation should be a sum of products of rational numbers, powers of the \
             unknowns and powers of rational numbers with exponents linear in the unknowns: {}",
            expr
        )));
    };
    if !terms
        .iter()
        .any(|t| t.bases.iter().any(|b| *b != Rat::ONE) || t.signs.contains(&true))
    {
        return Err(value_error("no unknown in an exponent".to_string()));
    }
    let bounds: Vec<Bounds> = unknowns.iter().map(bounds_of).collect();
    kept(solve(&terms, unknowns, &bounds)?, unknowns)
}

/// `_solve`.
fn solve(terms: &[Term], unknowns: &[Basic], bounds: &[Bounds]) -> PolyResult<Solutions> {
    let d: usize = unknowns.len();
    let terms: &[Term] = &collected(terms);
    let exponents: Vec<usize> = (0..d)
        .filter(|k| terms.iter().any(|t| t.bases[*k] != Rat::ONE || t.signs[*k]))
        .collect();
    let polynomial: Vec<usize> = (0..d).filter(|k| terms.iter().any(|t| t.degrees[*k] != 0)).collect();
    let used: Vec<usize> = (0..d)
        .filter(|k| exponents.contains(k) || polynomial.contains(k))
        .collect();
    if (!polynomial.is_empty() || exponents.is_empty()) && used.len() < d {
        return with_free_unknowns(terms, unknowns, bounds, &used);
    }
    if exponents.is_empty() {
        return polynomial_solutions(terms, unknowns);
    }
    if let Some(k) = exponents.iter().find(|k| terms.iter().any(|t| t.signs[**k])) {
        return parity_split(terms, unknowns, bounds, *k);
    }
    if exponents.iter().any(|k| polynomial.contains(k)) {
        if d == 1 {
            return one_unknown(terms, &bounds[0]);
        }
        return Err(not_implemented(
            "an unknown both in an exponent and in a polynomial, with other unknowns",
        ));
    }
    match (polynomial.as_slice(), exponents.as_slice()) {
        ([], _) => sum_of_powers(terms, unknowns, bounds),
        ([iy], [ix]) => polynomial_and_power(terms, unknowns, bounds, *iy, *ix),
        ([i1, i2], [ix]) => form_and_power(terms, unknowns, bounds, (*i1, *i2), *ix),
        _ => Err(not_implemented("no method for this exponential Diophantine equation")),
    }
}

/// `2**j`.
fn int_power_of_two(j: i64) -> Int {
    Int::ONE << usize::try_from(j).unwrap_or(0)
}

/// The terms with like terms added, without the zero ones (`_collected`).
fn collected(terms: &[Term]) -> Vec<Term> {
    let mut sums: Vec<Term> = Vec::new();
    for t in terms {
        match sums
            .iter_mut()
            .find(|u| u.degrees == t.degrees && u.bases == t.bases && u.signs == t.signs)
        {
            Some(u) => u.coefficient += &t.coefficient,
            None => sums.push(t.clone()),
        }
    }
    sums.retain(|t| !t.coefficient.is_zero());
    sums
}

/// The equation without exponentials which the split by the parity leaves (`y**2 -
/// 1` in `(-1)**x + y**2 = 2`), in unknowns which all occur
/// (`_polynomial_solutions`).
fn polynomial_solutions(terms: &[Term], unknowns: &[Basic]) -> PolyResult<Solutions> {
    if unknowns.is_empty() {
        return Ok(if terms.is_empty() {
            Solutions::from([Vec::new()])
        } else {
            Solutions::new()
        });
    }
    let mut summands: Vec<Basic> = Vec::new();
    for t in terms {
        let mut factors: Vec<Basic> = vec![Basic::rational(numer(&t.coefficient), denom(&t.coefficient))?];
        for (s, e) in unknowns.iter().zip(&t.degrees) {
            if *e != 0 {
                factors.push(pow(s, &num(*e))?);
            }
        }
        summands.push(mul(&factors)?);
    }
    diophantine(&add(&summands)?, None, Some(unknowns), false)
}

/// The solutions in the unknowns `used`, those which occur in the terms, with every
/// value in the bounds for the others (they had the value 0 only: the bug of
/// `(-1)**x + 2**y - z**2 - 1`) (`_with_free_unknowns`).
fn with_free_unknowns(terms: &[Term], unknowns: &[Basic], bounds: &[Bounds], used: &[usize]) -> PolyResult<Solutions> {
    let reduced: Vec<Term> = terms
        .iter()
        .map(|t| Term {
            coefficient: t.coefficient.clone(),
            degrees: used.iter().map(|k| t.degrees[*k]).collect(),
            bases: used.iter().map(|k| t.bases[*k].clone()).collect(),
            signs: used.iter().map(|k| t.signs[*k]).collect(),
        })
        .collect();
    let inner: Vec<Basic> = used.iter().map(|k| unknowns[*k].clone()).collect();
    let inner_bounds: Vec<Bounds> = used.iter().map(|k| bounds[*k]).collect();
    let solutions: Solutions = solve(&reduced, &inner, &inner_bounds)?;
    let mut taken: Vec<Basic> = unknowns.to_vec();
    taken.extend(solutions.iter().flatten().flat_map(|v| v.free_symbols()));
    let free: Vec<usize> = (0..unknowns.len()).filter(|k| !used.contains(k)).collect();
    // the values of the free unknowns, one row for each combination
    let mut rows: Vec<Vec<Basic>> = vec![Vec::new()];
    for (index, k) in free.iter().enumerate() {
        let (low, high): Bounds = bounds[*k];
        let choices: Vec<Basic> = if let (Some(low), Some(high)) = (low, high) {
            (low..=high).map(num).collect()
        } else {
            let p: Basic = parameter(&format!("n{}", index + 1), &taken, low.is_some() || high.is_some());
            taken.push(p.clone());
            vec![match (low, high) {
                (Some(low), _) => add(&[num(low), p])?,
                (_, Some(high)) => add(&[num(high), mul(&[num(-1), p])?])?,
                _ => p,
            }]
        };
        rows = rows
            .iter()
            .flat_map(|row| {
                choices.iter().map(move |c| {
                    let mut row: Vec<Basic> = row.clone();
                    row.push(c.clone());
                    row
                })
            })
            .collect();
    }
    let mut result: Solutions = Solutions::new();
    for solution in &solutions {
        for row in &rows {
            let mut values: Vec<Basic> = vec![num(0); unknowns.len()];
            for (k, v) in used.iter().zip(solution).chain(free.iter().zip(row)) {
                values[*k] = v.clone();
            }
            result.insert(values);
        }
    }
    Ok(result)
}

/// `n_k = 2*m + s`: `(-b)**n_k = (-1)**s * b**s * (b**2)**m`, also in the powers of
/// `n_k` (`(-2)**n = n**2` lost 2 and 4) (`_parity_split`).
fn parity_split(terms: &[Term], unknowns: &[Basic], bounds: &[Bounds], k: usize) -> PolyResult<Solutions> {
    let mut solutions: Solutions = Solutions::new();
    // the unknown m: the assumptions on n_k are not assumptions on it
    let mut halved: Vec<Basic> = unknowns.to_vec();
    halved[k] = parameter("m", unknowns, false);
    for s in [0i64, 1] {
        let split: Vec<Term> = terms
            .iter()
            .flat_map(|t| {
                let mut new: Term = t.clone();
                if s == 1 {
                    new.coefficient *= &t.bases[k];
                    if t.signs[k] {
                        new.coefficient = -new.coefficient;
                    }
                }
                new.bases[k] = &t.bases[k] * &t.bases[k];
                new.signs[k] = false;
                let degree: i64 = t.degrees[k];
                let first: i64 = if s == 1 { 0 } else { degree };
                // binomial(degree, j)*2**j for j = 0, 1, ...
                let mut scale: Int = Int::ONE;
                (0..=degree)
                    .filter_map(|j| {
                        let factor: Int = &scale * int_power_of_two(j);
                        scale = &scale * Int::from(degree - j) / Int::from(j + 1);
                        (j >= first).then(|| {
                            let mut part: Term = new.clone();
                            part.degrees[k] = j;
                            part.coefficient *= rat_from_int(&factor);
                            part
                        })
                    })
                    .collect::<Vec<Term>>()
            })
            .collect();
        let (low, high): Bounds = bounds[k];
        let mut new_bounds: Vec<Bounds> = bounds.to_vec();
        new_bounds[k] = (
            low.map(|low| ceil_div(low - s, 2)),
            high.map(|high| (high - s).div_euclid(2)),
        );
        for mut solution in solve(&split, &halved, &new_bounds)? {
            solution[k] = expand_default(&add(&[mul(&[num(2), solution[k].clone()])?, num(s)])?)?;
            solutions.insert(solution);
        }
    }
    Ok(solutions)
}

/// `_in_bounds`.
fn in_bounds(n: i64, bounds: &Bounds) -> bool {
    let (low, high) = bounds;
    low.map_or(true, |low| n >= low) && high.map_or(true, |high| n <= high)
}

/// The coefficients of degrees `top, ..., 0`.
fn dense(coefficients: &BTreeMap<i64, Rat>, top: i64) -> Vec<Rat> {
    (0..=top)
        .rev()
        .map(|e| coefficients.get(&e).cloned().unwrap_or(Rat::ZERO))
        .collect()
}

/// `sum p_i(n)*b_i**n = 0` in one unknown (`_one_unknown`).
fn one_unknown(terms: &[Term], bounds: &Bounds) -> PolyResult<Solutions> {
    let mut polynomials: BTreeMap<Rat, BTreeMap<i64, Rat>> = BTreeMap::new();
    for t in terms {
        *polynomials
            .entry(t.bases[0].clone())
            .or_default()
            .entry(t.degrees[0])
            .or_insert(Rat::ZERO) += &t.coefficient;
    }
    let exponential: Vec<ExponentialTerm> = polynomials
        .into_iter()
        .map(|(base, coefficients)| {
            let top: i64 = coefficients.keys().next_back().copied().unwrap_or(0);
            (dense(&coefficients, top), base)
        })
        .collect();
    let roots: Vec<i64> = match exponential_polynomial_roots(&exponential) {
        Ok(roots) => roots,
        Err(PolyError::Value(_)) => return Err(not_implemented("the equation holds for every integer")),
        Err(e) => return Err(e),
    };
    Ok(roots
        .into_iter()
        .filter(|n| in_bounds(*n, bounds))
        .map(|n| vec![num(n)])
        .collect())
}

// ---------------------------------------------------------------------------
// sums of powers

/// `_sum_of_powers`.
fn sum_of_powers(terms: &[Term], unknowns: &[Basic], bounds: &[Bounds]) -> PolyResult<Solutions> {
    let power_terms: Vec<RationalPowerTerm> = terms.iter().map(|t| (t.coefficient.clone(), t.bases.clone())).collect();
    let (points, families) = power_sum_solutions(&power_terms, bounds)?;
    let mut solutions: Solutions = points
        .iter()
        .map(|p| p.iter().map(|v| num(*v)).collect::<Solution>())
        .collect();
    let count: usize = families
        .iter()
        .map(|(_, directions, _)| directions.len())
        .max()
        .unwrap_or(0);
    for (offset, directions, nonnegative) in &families {
        let parameters: Vec<Basic> = (0..directions.len())
            .map(|j| {
                let name: String = if count == 1 {
                    "t".to_string()
                } else {
                    format!("t_{}", j)
                };
                parameter(&name, unknowns, *nonnegative)
            })
            .collect();
        let mut values: Solution = Vec::new();
        for (k, start) in offset.iter().enumerate() {
            let mut parts: Vec<Basic> = vec![num(*start)];
            for (w, p) in directions.iter().zip(&parameters) {
                parts.push(mul(&[num(w[k]), p.clone()])?);
            }
            values.push(add(&parts)?);
        }
        solutions.insert(values);
    }
    Ok(solutions)
}

// ---------------------------------------------------------------------------
// a polynomial equal to a power

/// A family `x = start + step*t` (`t >= 0`) with `y` in terms of `t`: `(start,
/// step, y)`; a point has `step = 0` (`_Progression`).
type Progression = (i64, i64, Basic);

/// The values `value*base**t` modulo `modulus > 0` for `t = 0, 1, ...` before
/// the first repeated one, and the exponent at which that one occurred first.
fn power_residues(value: &Int, base: &Int, modulus: &Int) -> PolyResult<(Vec<Int>, usize)> {
    let mut seen: BTreeMap<Int, usize> = BTreeMap::new();
    let mut values: Vec<Int> = Vec::new();
    let mut value: Int = mod_floor(value, modulus);
    loop {
        crate::timeout::check()?;
        if let Some(start) = seen.get(&value) {
            return Ok((values, *start));
        }
        seen.insert(value.clone(), values.len());
        values.push(value.clone());
        value = mod_floor(&(value * base), modulus);
    }
}

/// The `t >= 0` with `A*base**t = target` modulo `modulus`, as pairs `(t0,
/// step)`: `t0` alone for `step = 0`, all the `t0 + step*s` (`s >= 0`) otherwise.
/// The residues are eventually periodic: the first repeated one ends the
/// preperiod (`_residue_progressions`).
fn residue_progressions(a: &Int, base: &Int, target: &Int, modulus: &Int) -> PolyResult<Vec<(i64, i64)>> {
    let modulus: Int = abs(modulus);
    if modulus.is_one() {
        return Ok(vec![(0, 1)]);
    }
    let (values, start) = power_residues(a, base, &modulus)?;
    let period: i64 = (values.len() - start) as i64;
    let goal: Int = mod_floor(target, &modulus);
    Ok(values
        .iter()
        .enumerate()
        .filter(|(_, v)| **v == goal)
        .map(|(s, _)| (s as i64, if s < start { 0 } else { period }))
        .collect())
}

/// `_power_expression`.
fn power_expression(coefficient: &Int, base: &Int, exponent: &Basic) -> R {
    mul(&[
        Basic::integer(coefficient.clone()),
        pow(&Basic::integer(base.clone()), exponent)?,
    ])
}

/// `start + step*t`.
fn progression(start: i64, step: i64, t: &Basic) -> R {
    add(&[num(start), mul(&[num(step), t.clone()])?])
}

/// `(c*base**exponent + shift)/divisor`, expanded.
fn shifted_quotient(c: &Int, base: &Int, exponent: &Basic, shift: &Int, divisor: &Int) -> R {
    let sum: Basic = add(&[power_expression(c, base, exponent)?, Basic::integer(shift.clone())])?;
    expand_default(&mul(&[Basic::rational(Int::ONE, divisor.clone())?, sum])?)
}

/// `alpha*y + beta = R*B**x`, `x >= 0`: `y = (R*B**x - beta)/alpha` is an integer
/// in residue classes of `x` (`_linear_families`).
fn linear_families(alpha: &Int, beta: &Int, r: &Int, b: &Int, t: &Basic) -> PolyResult<Vec<Progression>> {
    let mut result: Vec<Progression> = Vec::new();
    let opposite: Int = -beta.clone();
    for (x0, step) in residue_progressions(r, b, beta, alpha)? {
        if step == 0 {
            let y: Int = div_floor(&(r * int_power(b, x0)? + &opposite), alpha);
            result.push((x0, 0, Basic::integer(y)));
            continue;
        }
        let exponent: Basic = progression(x0, step, t)?;
        result.push((x0, step, shifted_quotient(r, b, &exponent, &opposite, alpha)?));
    }
    Ok(result)
}

/// The integer `w >= 0` with `w**k = n`, `None` if there is none (`_kth_root`).
fn kth_root(n: &Int, k: i64) -> Option<Int> {
    if is_negative(n) {
        return None;
    }
    let k: usize = k as usize;
    let mut low: Int = Int::ZERO;
    let mut high: Int = Int::from(2u8).pow(bits(n) as usize / k + 1);
    while low < high {
        let middle: Int = (&low + &high) / Int::from(2u8);
        if middle.pow(k) < *n {
            low = middle + Int::ONE;
        } else {
            high = middle;
        }
    }
    (low.pow(k) == *n).then_some(low)
}

/// The integers whose `k`-th power is `value` (`roots` of `_power_families`,
/// `_signed_square_roots`).
fn signed_roots(value: &Rat, k: i64) -> Vec<Int> {
    if !rat_is_integer(value) {
        return Vec::new();
    }
    let n: Int = numer(value);
    let negative: bool = is_negative(&n);
    let Some(w) = kth_root(&abs(&n), k) else {
        return Vec::new();
    };
    if negative && k % 2 == 0 {
        return Vec::new();
    }
    if k % 2 != 0 {
        return vec![if negative { -w } else { w }];
    }
    if w.is_zero() {
        vec![w]
    } else {
        vec![w.clone(), -w]
    }
}

/// `alpha*(u*y + v)**k = R*B**x`, `x >= 0` (`alpha, R, u` not zero, `B >= 2`):
/// `R*B**x/alpha` must be the `k`-th power of an integer `Y = u*y + v`. Beyond the
/// `x` which clear the denominator this is periodic in `x` with the period `P`,
/// the least with `B**P = beta**k`, and `Y = sigma*w*beta**s` along `x = x0 +
/// P*s`; then `Y = v` modulo `u` is periodic in `s` (`_power_families`).
fn power_families(
    alpha: &Int,
    k: i64,
    r: &Int,
    b: &Int,
    line: (&Int, &Int),
    t: &Basic,
) -> PolyResult<Vec<Progression>> {
    let (u, v) = line;
    let (root, e): (Int, i64) = match perfect_power(b) {
        Some((root, e)) => (root, e as i64),
        None => (b.clone(), 1),
    };
    let period: i64 = k / small(&gcd(&int(k), &int(e)))?;
    let beta: Int = int_power(&root, e * period / k)?;
    let mut start: i64 = 0;
    for (p, a) in factorint(&abs(alpha), None) {
        let excess: i64 = a as i64 - valuation(r, &p);
        if excess <= 0 {
            continue;
        }
        if !mod_floor(b, &p).is_zero() {
            return Ok(Vec::new());
        }
        start = start.max(ceil_div(excess, valuation(b, &p)));
    }
    let mut result: Vec<Progression> = Vec::new();
    let opposite: Int = -v.clone();
    let quotient = |x: i64| -> PolyResult<Rat> { Ok(rat_from_parts(r * int_power(b, x)?, alpha.clone())) };
    for x in 0..start {
        for y in signed_roots(&quotient(x)?, k) {
            let (value, remainder) = div_mod_floor(&(y - v), u);
            if remainder.is_zero() {
                result.push((x, 0, Basic::integer(value)));
            }
        }
    }
    for x0 in start..start + period {
        for y in signed_roots(&quotient(x0)?, k) {
            for (s0, step) in residue_progressions(&y, &beta, v, u)? {
                if step == 0 {
                    let value: Int = div_floor(&(&y * int_power(&beta, s0)? - v), u);
                    result.push((x0 + period * s0, 0, Basic::integer(value)));
                    continue;
                }
                let exponent: Basic = progression(s0, step, t)?;
                let value: Basic = shifted_quotient(&y, &beta, &exponent, &opposite, u)?;
                result.push((x0 + period * s0, period * step, value));
            }
        }
    }
    Ok(result)
}

/// The value of a polynomial with integer coefficients at an integer.
fn integer_value(coefficients: &[Int], y: &Int) -> Int {
    coefficients.iter().fold(Int::ZERO, |total, c| total * y + c)
}

/// The largest `v_p(P(y))` over the integers `y`, when it is finite (`P` has no
/// root in the `p`-adic integers): the residues `y` modulo `p**j` with `P(y) = 0`
/// modulo `p**j` are lifted until there are none. `None` when they do not die out
/// soon (`_largest_valuation`).
fn largest_valuation(coefficients: &[Int], p: &Int) -> PolyResult<Option<i64>> {
    let mut level: Vec<Int> = vec![Int::ZERO];
    let mut j: usize = 0;
    let mut power: Int = Int::ONE;
    while !level.is_empty() {
        if j >= LIFT_LEVELS || level.len() > LIFT_WIDTH {
            return Ok(None);
        }
        let modulus: Int = &power * p;
        let mut lifted: Vec<Int> = Vec::new();
        for r in &level {
            let mut y: Int = r.clone();
            while y < modulus {
                crate::timeout::check()?;
                if mod_floor(&integer_value(coefficients, &y), &modulus).is_zero() {
                    lifted.push(y.clone());
                }
                y += &power;
            }
        }
        level = lifted;
        power = modulus;
        j += 1;
    }
    Ok(Some(j as i64 - 1))
}

/// `(a, u, v, g)` with `P(y) = a*(y + v/u)**k + g` (`u > 0`, `k = deg P`), `None`
/// when `P` is not of this form: the shift is the root of the derivative of order
/// `k - 1` (`_shifted_power`).
fn shifted_power(p: &[Int]) -> Option<(Int, Int, Int, Rat)> {
    let k: usize = p.len() - 1;
    let a: &Int = &p[0];
    let rho: Rat = rat_from_parts(-p[1].clone(), Int::from(k) * a);
    let expanded: Vec<Rat> = shifted_power_coefficients(a, &rho, k);
    if p[..k].iter().zip(&expanded).any(|(c, e)| rat_from_int(c) != *e) {
        return None;
    }
    let shift: Rat = -rho.clone();
    let coefficients: Vec<Rat> = p.iter().map(rat_from_int).collect();
    // (_value_at)
    let g: Rat = evaluate_at(&coefficients, &rho);
    Some((a.clone(), denom(&shift), numer(&shift), g))
}

/// The coefficients of `a*(y - rho)**k`, highest degree first
/// (`_shifted_power_coefficients`).
fn shifted_power_coefficients(a: &Int, rho: &Rat, k: usize) -> Vec<Rat> {
    let mut coefficients: Vec<Rat> = vec![rat_from_int(a)];
    for _ in 0..k {
        let n: usize = coefficients.len();
        coefficients = (0..=n)
            .map(|i| {
                let c: Rat = if i < n { coefficients[i].clone() } else { Rat::ZERO };
                if i == 0 {
                    c
                } else {
                    c - rho * &coefficients[i - 1]
                }
            })
            .collect();
    }
    coefficients
}

/// `a*Y**k/u**k + g = R*B**x`, `Y = u*y + v`, `x >= 0`, `k >= 3`: with `x = k*q +
/// j`, `(Y, W = B**q)` solves the Thue equation `a*Y**k - R*u**k*B**j*W**k =
/// -g*u**k` (`_thue_route`).
fn thue_route(shifted: &(Int, Int, Int, Rat), k: i64, r: &Int, b: &Int, t: &Basic) -> PolyResult<Vec<Progression>> {
    let (a, u, v, g) = shifted;
    let scale: Int = int_power(u, k)?;
    let m: Rat = g * rat_from_int(&scale);
    if !rat_is_integer(&m) {
        return Err(arithmetic_error(
            "the constant of a shifted power is not integral".to_string(),
        ));
    }
    let constant: Int = numer(&m);
    let scaled: Int = r * &scale;
    if constant.is_zero() {
        return power_families(a, k, &scaled, b, (u, v), t);
    }
    let (y, w): (Basic, Basic) = (integer_symbol("Y"), integer_symbol("W"));
    let mut result: Vec<Progression> = Vec::new();
    for j in 0..k {
        let form: Basic = add(&[
            mul(&[Basic::integer(a.clone()), pow(&y, &num(k))?])?,
            mul(&[Basic::integer(-(&scaled * int_power(b, j)?)), pow(&w, &num(k))?])?,
            Basic::integer(constant.clone()),
        ])?;
        for solution in diophantine(&form, None, Some(&[y.clone(), w.clone()]), false)? {
            let values: Option<Vec<Int>> = solution.iter().map(integer_of).collect();
            let Some([y_value, w_value]) = values.as_deref() else {
                return Err(PolyError::NotImplemented(format!(
                    "the Thue equation {} = 0 has infinitely many solutions",
                    form
                )));
            };
            let Some(q) = exponent_of(w_value, b) else {
                continue;
            };
            let (value, remainder) = div_mod_floor(&(y_value - v), u);
            if remainder.is_zero() {
                result.push((k * q as i64 + j, 0, Basic::integer(value)));
            }
        }
    }
    Ok(result)
}

/// The solutions `x >= 0` of `P(y) = R*B**x` (integer coefficients, `R != 0`, `B
/// >= 2`, `deg P >= 1`) (`_nonnegative_exponents`).
fn nonnegative_exponents(p: &[Int], r: &Int, b: &Int, t: &Basic) -> PolyResult<Vec<Progression>> {
    let degree: usize = p.len() - 1;
    if degree == 1 {
        return linear_families(&p[0], &p[1], r, b, t);
    }
    for prime in factorint(b, None).keys() {
        if let Some(top) = largest_valuation(p, prime)? {
            // v_p(R) + x v_p(B) <= top
            let limit: i64 = (top - valuation(r, prime)).div_euclid(valuation(b, prime));
            let coefficients: Vec<Rat> = p.iter().map(rat_from_int).collect();
            return finite_exponents(
                &coefficients,
                &rat_from_int(r),
                &rat_from_int(b),
                &(0..=limit).collect::<Vec<_>>(),
            );
        }
    }
    if degree == 2 {
        let (a, b1, c): (&Int, &Int, &Int) = (&p[0], &p[1], &p[2]);
        let (two, four): (Int, Int) = (Int::from(2u8), Int::from(4u8));
        let (d, k): (Int, Int) = (&four * a * c - b1 * b1, &four * a * r);
        let twice: Int = &two * a;
        if d.is_zero() {
            return power_families(&Int::ONE, 2, &k, b, (&twice, b1), t);
        }
        let pairs: Vec<(Int, u64)> = ramanujan_nagell(&d, &k, b).map_err(arithmetic_as_not_implemented)?;
        let mut result: Vec<Progression> = Vec::new();
        for (x_value, x) in pairs {
            for value in BTreeSet::from([x_value.clone(), -x_value]) {
                let (y, remainder) = div_mod_floor(&(value - b1), &twice);
                if remainder.is_zero() {
                    result.push((x as i64, 0, Basic::integer(y)));
                }
            }
        }
        return Ok(result);
    }
    if let Some(shifted) = shifted_power(p) {
        return thue_route(&shifted, degree as i64, r, b, t).map_err(arithmetic_as_not_implemented);
    }
    Err(PolyError::NotImplemented(format!(
        "no method for a polynomial of degree {} equal to a power",
        degree
    )))
}

/// The solutions of `P(y) = r*B**x` for the given values of `x`
/// (`_finite_exponents`).
fn finite_exponents(p: &[Rat], r: &Rat, b: &Rat, xs: &[i64]) -> PolyResult<Vec<Progression>> {
    let mut result: Vec<Progression> = Vec::new();
    for x in xs {
        let mut shifted: Vec<Rat> = p.to_vec();
        if let Some(last) = shifted.last_mut() {
            *last -= r * rat_power(b, *x);
        }
        for y in integer_roots(&shifted)? {
            result.push((*x, 0, Basic::integer(y)));
        }
    }
    Ok(result)
}

/// All the solutions of `P(y) = r*B**x` (`r != 0`, `B > 0`, `B != 1`) in the
/// range of `x`, as points and progressions of `x`
/// (`_polynomial_power_solutions`).
fn polynomial_power_solutions(p: &[Rat], r: &Rat, b: &Rat, bounds: &Bounds, t: &Basic) -> PolyResult<Vec<Progression>> {
    let (low, high): Bounds = *bounds;
    if *b < Rat::ONE {
        // x -> -x
        let flipped = polynomial_power_solutions(p, r, &recip(b), &(high.map(|h| -h), low.map(|l| -l)), t)?;
        return Ok(flipped.into_iter().map(|(start, step, y)| (-start, -step, y)).collect());
    }
    if let (Some(low), Some(high)) = (low, high) {
        return finite_exponents(p, r, b, &(low..=high).collect::<Vec<_>>());
    }
    let scale: Int = p.iter().chain([r]).fold(Int::ONE, |s, c| lcm(&s, &denom(c)));
    let scaled = |c: &Rat| -> Int { numer(c) * (&scale / denom(c)) };
    let integral: Vec<Int> = p.iter().map(scaled).collect();
    let big_r: Int = scaled(r);
    let (top, bottom): (Int, Int) = (numer(b), denom(b));
    // P(y)*scale is an integer, so is R*B**x: p**(-x) divides R for x < 0
    // and q**x divides R for x >= 0
    let mut finite: Vec<i64> = Vec::new();
    // (the valuation at an integer which is not a prime: the largest power which divides)
    for x in 1..=valuation(&big_r, &top) {
        finite.push(-x);
    }
    let has_denominator: bool = !bottom.is_one();
    if has_denominator {
        for x in 0..=valuation(&big_r, &bottom) {
            finite.push(x);
        }
    }
    finite.retain(|x| in_bounds(*x, bounds));
    let mut result: Vec<Progression> = finite_exponents(p, r, b, &finite)?;
    if has_denominator {
        return Ok(result);
    }
    for (start, step, y) in nonnegative_exponents(&integral, &big_r, &top, t)? {
        if step == 0 {
            if in_bounds(start, bounds) {
                result.push((start, 0, y));
            }
            continue;
        }
        // start + step*t >= low and <= high (high is None here)
        let first: i64 = match low {
            Some(low) if start < low => ceil_div(low - start, step),
            _ => 0,
        };
        if first != 0 {
            let moved: Basic = subs(&y, t, &add(&[t.clone(), num(first)])?)?;
            result.push((start + step * first, step, expand_default(&moved)?));
        } else {
            result.push((start, step, y));
        }
    }
    Ok(result)
}

/// `{b: c for b, c in powers.items() if c}` when it has one entry; the error of
/// the callers otherwise.
fn single_power(powers: BTreeMap<Rat, Rat>, message: &str) -> PolyResult<(Rat, Rat)> {
    let mut nonzero = powers.into_iter().filter(|(_, c)| !c.is_zero());
    match (nonzero.next(), nonzero.next()) {
        (Some(only), None) => Ok(only),
        _ => Err(not_implemented(message)),
    }
}

/// `P(y) = r*B**x`: the terms without `x` make `P`, the others one power of `x`
/// with a constant coefficient (`_polynomial_and_power`).
fn polynomial_and_power(
    terms: &[Term],
    unknowns: &[Basic],
    bounds: &[Bounds],
    iy: usize,
    ix: usize,
) -> PolyResult<Solutions> {
    let mut polynomial: BTreeMap<i64, Rat> = BTreeMap::new();
    let mut powers: BTreeMap<Rat, Rat> = BTreeMap::new();
    for term in terms {
        if term.bases[ix] == Rat::ONE {
            *polynomial.entry(term.degrees[iy]).or_insert(Rat::ZERO) += &term.coefficient;
        } else if term.degrees[iy] != 0 {
            return Err(not_implemented(
                "a product of a power and a polynomial in another unknown",
            ));
        } else {
            *powers.entry(term.bases[ix].clone()).or_insert(Rat::ZERO) -= &term.coefficient;
        }
    }
    let (b, r) = single_power(powers, "a polynomial equal to a sum of powers of different bases")?;
    let top: i64 = polynomial
        .iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(e, _)| *e)
        .max()
        .ok_or_else(|| value_error("max() arg is an empty sequence".to_string()))?;
    let p: Vec<Rat> = dense(&polynomial, top);
    let t: Basic = parameter("t", unknowns, true);
    let mut solutions: Solutions = Solutions::new();
    for (start, step, y) in polynomial_power_solutions(&p, &r, &b, &bounds[ix], &t)? {
        let mut values: Solution = vec![num(0); unknowns.len()];
        values[iy] = y;
        values[ix] = if step == 0 {
            num(start)
        } else {
            progression(start, step, &t)?
        };
        solutions.insert(values);
    }
    Ok(solutions)
}

// ---------------------------------------------------------------------------
// a split quadratic form equal to a power

/// The preperiod and the period of `ell**i` modulo `modulus`
/// (`_eventual_period`).
fn eventual_period(ell: &Int, modulus: &Int) -> PolyResult<(i64, i64)> {
    let (values, start) = power_residues(&Int::ONE, ell, &abs(modulus))?;
    Ok((start as i64, (values.len() - start) as i64))
}

/// `ell**(start + step*parameter)` (`ell**start` for `step = 0`) (`_power_of`).
fn power_of(ell: &Int, start: i64, step: i64, parameter: &Basic) -> R {
    if step == 0 {
        return Ok(Basic::integer(int_power(ell, start)?));
    }
    pow(&Basic::integer(ell.clone()), &progression(start, step, parameter)?)
}

/// A class of exponents `start + step*s` (`s >= 0`; `step = 0` for the single
/// value `start`) (`_ExponentClass`).
type ExponentClass = (i64, i64);

/// The classes of two exponents `i, j` restricted to `i + j >= least`, as a union
/// of classes of the same kind (`_split_families`).
fn split_families(classes: (ExponentClass, ExponentClass), least: i64) -> Vec<(ExponentClass, ExponentClass)> {
    let ((i0, p), (j0, q)) = classes;
    if i0 + j0 >= least {
        return vec![classes];
    }
    if p == 0 && q == 0 {
        return Vec::new();
    }
    if q == 0 {
        return vec![((i0 + p * ceil_div(least - i0 - j0, p), p), (j0, 0))];
    }
    if p == 0 {
        return vec![((i0, 0), (j0 + q * ceil_div(least - i0 - j0, q), q))];
    }
    // p = q: s + t >= K, as s >= K, or s = s' < K and t >= K - s'
    let k: i64 = ceil_div(least - i0 - j0, p);
    let mut pieces: Vec<(ExponentClass, ExponentClass)> = vec![((i0 + p * k, p), (j0, q))];
    for s_value in 0..k {
        pieces.push(((i0 + p * s_value, 0), (j0 + q * (k - s_value), q)));
    }
    pieces
}

/// The places of the unknowns `x1, x2` of a form and of the exponent `n`, and
/// whether the values found are those of `-n`.
struct Places {
    i1: usize,
    i2: usize,
    ix: usize,
    size: usize,
    flip: bool,
}

impl Places {
    /// The solution with these values (`emit` of `_form_and_power`).
    fn solution(&self, v1: &Basic, v2: &Basic, n: &Basic) -> PolyResult<Solution> {
        let mut values: Solution = vec![num(0); self.size];
        values[self.i1] = expand_default(v1)?;
        values[self.i2] = expand_default(v2)?;
        values[self.ix] = if self.flip {
            expand_default(&mul(&[num(-1), n.clone()])?)?
        } else {
            expand_default(n)?
        };
        Ok(values)
    }
}

/// `(p*x + q*y)/det` for the numbers `p, q`.
fn combination(p: Int, x: &Basic, q: Int, y: &Basic, det: &Int) -> R {
    let sum: Basic = add(&[
        mul(&[Basic::integer(p), x.clone()])?,
        mul(&[Basic::integer(q), y.clone()])?,
    ])?;
    mul(&[Basic::rational(Int::ONE, det.clone())?, sum])
}

/// `Q(x1, x2) = r*B**n` for a binary quadratic form `Q` with a square
/// discriminant and `B` a power `ell**e` of a prime. `Q = kappa*L1*L2` over the
/// integers: `L1 = sigma*delta*ell**i`, `L2 = sigma*(rho0/delta)*ell**j` with
/// `r/kappa = rho0*ell**w`, `delta` a positive divisor of `rho0`, `i + j = w +
/// e*n`; the inverse of `(L1, L2)` is integral in classes of `i` and `j`
/// (`ell**i` modulo the determinant is eventually periodic). For `Q =
/// kappa*L**2`, `L = Y` is a line of solutions for every `Y` with `kappa*Y**2 =
/// r*B**n` (`_form_and_power`).
fn form_and_power(
    terms: &[Term],
    unknowns: &[Basic],
    bounds: &[Bounds],
    pair: (usize, usize),
    ix: usize,
) -> PolyResult<Solutions> {
    let (i1, i2) = pair;
    let (x1, x2): (&Basic, &Basic) = (&unknowns[i1], &unknowns[i2]);
    let mut form_terms: Vec<Basic> = Vec::new();
    let mut powers: BTreeMap<Rat, Rat> = BTreeMap::new();
    for term in terms {
        let degree: i64 = term.degrees[i1] + term.degrees[i2];
        if term.bases[ix] == Rat::ONE {
            if degree != 2 {
                return Err(not_implemented(
                    "a quadratic polynomial which is not a form, equal to a power",
                ));
            }
            form_terms.push(mul(&[
                Basic::from_rational(term.coefficient.clone()),
                pow(x1, &num(term.degrees[i1]))?,
                pow(x2, &num(term.degrees[i2]))?,
            ])?);
        } else if degree != 0 {
            return Err(not_implemented(
                "a product of a power and a polynomial in other unknowns",
            ));
        } else {
            *powers.entry(term.bases[ix].clone()).or_insert(Rat::ZERO) -= &term.coefficient;
        }
    }
    let (mut b, r) = single_power(powers, "a quadratic form equal to a sum of powers of different bases")?;
    let (mut low, mut high): Bounds = bounds[ix];
    let flip: bool = b < Rat::ONE;
    if flip {
        b = recip(&b);
        (low, high) = (high.map(|h| -h), low.map(|l| -l));
    }
    let base: Int = numer(&b);
    let (ell, e): (Int, i64) = match perfect_power(&base) {
        Some((root, e)) => (root, e as i64),
        None => (base.clone(), 1),
    };
    if !rat_is_integer(&b) || factorint(&ell, None).len() != 1 {
        return Err(not_implemented(
            "a quadratic form equal to a power of a number which is not a prime power",
        ));
    }
    let gens: [Basic; 2] = [x1.clone(), x2.clone()];
    let (content, factors) = factor_list(&add(&form_terms)?, &gens)?;
    let Some(content) = content.as_rational() else {
        return Err(not_implemented("a form with irrational coefficients"));
    };
    let mut linear: Vec<(Int, Int)> = Vec::new();
    for (factor, multiplicity) in &factors {
        let poly: Poly = Poly::new(factor, &gens)?;
        let multiplicity: Option<Int> = integer_of(multiplicity);
        let (1, Some(multiplicity)) = (poly.total_degree(), multiplicity) else {
            return Err(not_implemented(
                "a quadratic form which does not split, equal to a power",
            ));
        };
        let (Some(a), Some(b)) = (integer_of(&poly.nth(&[1, 0])?), integer_of(&poly.nth(&[0, 1])?)) else {
            return Err(not_implemented("a form with rational factors"));
        };
        for _ in 0..small(&multiplicity)? {
            linear.push((a.clone(), b.clone()));
        }
    }
    let rho: Rat = &r / content;
    let w: i64 = valuation(&numer(&rho), &ell) - valuation(&denom(&rho), &ell);
    let rho0: Rat = &rho / rat_power(&rat_from_int(&ell), w);
    let s_param: Basic = parameter("t_0", unknowns, true);
    let t_param: Basic = parameter("t_1", unknowns, true);
    let mut solutions: Solutions = Solutions::new();
    let places: Places = Places {
        i1,
        i2,
        ix,
        size: unknowns.len(),
        flip,
    };
    if !rat_is_integer(&rho0) {
        return Ok(solutions);
    }
    let [l1, l2] = linear.as_slice() else {
        // (the terms of the form cancel after a split by the parity: linear[0] of an empty list)
        return Err(PolyError::Index("list index out of range".to_string()));
    };
    if l1 == l2 || *l1 == (-l2.0.clone(), -l2.1.clone()) {
        return square_form_and_power(l1, content, &r, &base, &(low, high), unknowns, &places);
    }
    let ((a1, b1), (a2, b2)) = (l1, l2);
    let det: Int = a1 * b2 - a2 * b1;
    let n_min: i64 = ceil_div(-w, e);
    let (pre, period) = eventual_period(&ell, &det)?;
    let step: i64 = small(&lcm(&int(period), &int(e)))?;
    let classes: Vec<ExponentClass> = (0..pre)
        .map(|i| (i, 0))
        .chain((pre..pre + step).map(|i| (i, step)))
        .collect();
    let least: i64 = match (low, high) {
        (Some(low), None) => w + e * low,
        _ => 0,
    };
    let rho0: Int = numer(&rho0);
    let integral = |l1: &Int, l2: &Int| -> Option<(Int, Int)> {
        let (v1, r1) = div_mod_floor(&(b2 * l1 - b1 * l2), &det);
        let (v2, r2) = div_mod_floor(&(a1 * l2 - a2 * l1), &det);
        (r1.is_zero() && r2.is_zero()).then_some((v1, v2))
    };
    for delta in divisors(&abs(&rho0))? {
        for sigma in [Int::ONE, -Int::ONE] {
            let (big_a1, big_a2): (Int, Int) = (&sigma * &delta, div_floor(&(&sigma * &rho0), &delta));
            if let Some(high) = high {
                for n in low.map_or(n_min, |low| low.max(n_min))..=high {
                    let total: i64 = w + e * n;
                    for i in 0..=total {
                        crate::timeout::check()?;
                        let v1: Int = &big_a1 * int_power(&ell, i)?;
                        let v2: Int = &big_a2 * int_power(&ell, total - i)?;
                        if let Some((v1, v2)) = integral(&v1, &v2) {
                            solutions.insert(places.solution(&Basic::integer(v1), &Basic::integer(v2), &num(n))?);
                        }
                    }
                }
                continue;
            }
            for ci in &classes {
                for cj in &classes {
                    crate::timeout::check()?;
                    if (ci.0 + cj.0 - w).rem_euclid(e) != 0 {
                        continue;
                    }
                    let v1: Int = &big_a1 * int_power(&ell, ci.0)?;
                    let v2: Int = &big_a2 * int_power(&ell, cj.0)?;
                    if integral(&v1, &v2).is_none() {
                        continue;
                    }
                    for ((i0, p), (j0, q)) in split_families((*ci, *cj), least.max(0)) {
                        let power_i: Basic = power_of(&ell, i0, p, &s_param)?;
                        let power_j: Basic = power_of(&ell, j0, q, &t_param)?;
                        let v1: Basic = combination(b2 * &big_a1, &power_i, -(b1 * &big_a2), &power_j, &det)?;
                        let v2: Basic = combination(a1 * &big_a2, &power_j, -(a2 * &big_a1), &power_i, &det)?;
                        let n_expr: Basic = add(&[
                            num((i0 + j0 - w).div_euclid(e)),
                            mul(&[num(p / e), s_param.clone()])?,
                            mul(&[num(q / e), t_param.clone()])?,
                        ])?;
                        solutions.insert(places.solution(&v1, &v2, &n_expr)?);
                    }
                }
            }
        }
    }
    Ok(solutions)
}

/// `kappa*(a*x1 + b*x2)**2 = r*B**n`: `a*x1 + b*x2 = Y` for the `Y` of
/// [`power_families`], the line `Y*(u0, v0) + s*(b, -a)` (`a*u0 + b*v0 = 1`) with
/// `s` any integer (`_square_form_and_power`).
fn square_form_and_power(
    line: &(Int, Int),
    content: &Rat,
    r: &Rat,
    base: &Int,
    bounds: &Bounds,
    unknowns: &[Basic],
    places: &Places,
) -> PolyResult<Solutions> {
    let g: Int = gcd(&line.0, &line.1);
    let (a, b): (Int, Int) = (div_floor(&line.0, &g), div_floor(&line.1, &g));
    let kappa: Rat = content * rat_from_int(&(&g * &g));
    // kappa*Y**2 = r*B**n with integers: scale both sides
    let scale: Rat = rat_from_int(&(denom(&kappa) * denom(r)));
    let (alpha, big_r): (Int, Int) = (numer(&(&kappa * &scale)), numer(&(r * &scale)));
    let (u0, v0) = bezout(&a, &b);
    let t: Basic = parameter("t_0", unknowns, true);
    let s: Basic = parameter("t_1", unknowns, false);
    let mut solutions: Solutions = Solutions::new();
    let (low, high): Bounds = *bounds;
    let mut progressions: Vec<Progression> = Vec::new();
    for k in 1..=valuation(&big_r, base) {
        let value: Rat = rat_from_parts(div_floor(&big_r, &int_power(base, k)?), alpha.clone());
        for root in signed_roots(&value, 2) {
            progressions.push((-k, 0, Basic::integer(root)));
        }
    }
    progressions.extend(power_families(&alpha, 2, &big_r, base, (&Int::ONE, &Int::ZERO), &t)?);
    for (start, step, y) in progressions {
        let mut found: Vec<(Basic, Basic)> = Vec::new();
        if step == 0 {
            if in_bounds(start, bounds) {
                found.push((num(start), y));
            }
        } else {
            let first: i64 = match low {
                Some(low) if start < low => ceil_div(low - start, step),
                _ => 0,
            };
            if let Some(high) = high {
                for k in first..=(high - start).div_euclid(step) {
                    found.push((num(start + step * k), expand_default(&subs(&y, &t, &num(k))?)?));
                }
            } else {
                let moved: Basic = subs(&y, &t, &add(&[t.clone(), num(first)])?)?;
                found.push((progression(start + step * first, step, &t)?, expand_default(&moved)?));
            }
        }
        for (n_expr, y_expr) in found {
            let v1: Basic = add(&[
                mul(&[Basic::integer(u0.clone()), y_expr.clone()])?,
                mul(&[Basic::integer(b.clone()), s.clone()])?,
            ])?;
            let v2: Basic = add(&[
                mul(&[Basic::integer(v0.clone()), y_expr])?,
                mul(&[Basic::integer(-a.clone()), s.clone()])?,
            ])?;
            solutions.insert(places.solution(&v1, &v2, &n_expr)?);
        }
    }
    Ok(solutions)
}

/// `(u, v)` with `a*u + b*v = 1` for coprime `a, b` (`_bezout`).
fn bezout(a: &Int, b: &Int) -> (Int, Int) {
    let (mut old_r, mut r): (Int, Int) = (a.clone(), b.clone());
    let (mut old_u, mut u): (Int, Int) = (Int::ONE, Int::ZERO);
    let (mut old_v, mut v): (Int, Int) = (Int::ZERO, Int::ONE);
    while !r.is_zero() {
        let q: Int = div_floor(&old_r, &r);
        (old_r, r) = (r.clone(), &old_r - &q * &r);
        (old_u, u) = (u.clone(), &old_u - &q * &u);
        (old_v, v) = (v.clone(), &old_v - &q * &v);
    }
    if is_negative(&old_r) {
        return (-old_u, -old_v);
    }
    (old_u, old_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_and_residues() {
        assert_eq!(kth_root(&int(125), 3), Some(int(5)));
        assert_eq!(kth_root(&int(126), 3), None);
        assert_eq!(kth_root(&int(0), 2), Some(int(0)));
        assert_eq!(signed_roots(&rat(-8, 1), 3), vec![int(-2)]);
        assert_eq!(signed_roots(&rat(9, 1), 2), vec![int(3), int(-3)]);
        assert!(signed_roots(&rat(-9, 1), 2).is_empty());
        // 2**t = 1 modulo 3: t even; 2**t = 4 modulo 12: t = 2, 4, ...
        assert_eq!(
            residue_progressions(&int(1), &int(2), &int(1), &int(3)).unwrap(),
            vec![(0, 2)]
        );
        assert_eq!(
            residue_progressions(&int(1), &int(2), &int(4), &int(12)).unwrap(),
            vec![(2, 2)]
        );
        assert_eq!(
            residue_progressions(&int(1), &int(2), &int(1), &int(12)).unwrap(),
            vec![(0, 0)]
        );
        let (u, v) = bezout(&int(-7), &int(5));
        assert_eq!(int(-7) * u + int(5) * v, int(1));
    }

    #[test]
    fn shifts_and_valuations() {
        // 8 y**3 + 12 y**2 + 6 y + 3 = 8 (y + 1/2)**3 + 2
        let p: Vec<Int> = [8, 12, 6, 3].map(int).to_vec();
        assert_eq!(shifted_power(&p), Some((int(8), int(2), int(1), rat(2, 1))));
        assert_eq!(shifted_power(&[1, 0, 1, 0].map(int)), None);
        // y**2 - 3 has no 2-adic root: v_2 <= 1; y**2 + 7 has one
        assert_eq!(largest_valuation(&[1, 0, -3].map(int), &int(2)).unwrap(), Some(1));
        assert_eq!(largest_valuation(&[1, 0, 7].map(int), &int(2)).unwrap(), None);
    }

    #[test]
    fn sums_of_powers_of_the_docstring() {
        let [x, y, z] = ["x", "y", "z"].map(integer_symbol);
        let term = |b: i64, e: &Basic| pow(&num(b), e).unwrap();
        let minus = |e: Basic| mul(&[num(-1), e]).unwrap();
        let eq: Basic = add(&[term(3, &x), term(4, &y), minus(term(5, &z))]).unwrap();
        let found: Solutions = diop_exponential(&eq, &[x.clone(), y.clone(), z.clone()]).unwrap();
        assert_eq!(found, Solutions::from([vec![num(0), num(1), num(1)], vec![num(2); 3]]));
        let eq: Basic = add(&[pow(&x, &num(2)).unwrap(), num(7), minus(term(2, &y))]).unwrap();
        assert_eq!(diop_exponential(&eq, &[x, y]).unwrap().len(), 10);
    }
}
