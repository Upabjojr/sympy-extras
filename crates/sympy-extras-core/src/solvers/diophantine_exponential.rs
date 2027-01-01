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
//!   primes shared by every term, two cancelling pairs (`2**x + 3**y = 2**z +
//!   3**w`: the family `x = z`, `y = w` and the points which valuations and
//!   Baker's method bound,
//!   [`cancelling_pair_solutions`](crate::solvers::exponential_diophantine::cancelling_pair_solutions)),
//!   and otherwise congruences which bound one exponent (Bertók and Hajdu);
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
//! * **a polynomial in one unknown equal to a sum of powers** in other
//!   unknowns, `P(y) = sum_i r_i prod_k b_ik**n_k` (`2**x + 3**y = z**2`,
//!   `2**x*3**y + 1 = z**2`, `y = 2**x + 3**z`):
//!
//!   - the negative exponents are bounded by valuations: the sum is an
//!     integer, so a term whose valuation at a prime is negative and below
//!     those of all the others cannot occur; a bound found for one exponent
//!     serves for the next (`10**x + 5**z`), and where two valuations can
//!     tie (`3**x + 3**z`) the tie `x = z` is solved apart, with one
//!     unknown less; each exponent below 0 is fixed in turn;
//!   - `P` linear: the powers modulo the leading coefficient are
//!     eventually periodic, families in residue classes of the exponents;
//!   - `P` quadratic: `Y**2 = sum` after completing the square. A sieve
//!     by congruences modulo prime powers (the method of
//!     Bertók and Hajdu with the values of `P` in place of zero) shows that the
//!     exponents above a threshold lie in parity classes in which one of two
//!     terms is a square `V**2` (or, at a prime, in which the valuation of
//!     the sum is odd wherever one term has the least valuation: then only
//!     the ties of two valuations are left, solved apart); then `(Y - V)(Y +
//!     V) = W`, each factor
//!     a signed divisor of the coefficient times powers of the primes of
//!     `W`, and their difference `2 V` is a three-term S-unit equation
//!     (`power_sum_solutions`), in which a prime which divides no base of
//!     `V` divides one of the factors only (`2**x*3**y*5**z + 1 = w**2`:
//!     sixteen equations in three unknowns rather than one in six);
//!     the exponents below the threshold are fixed one at a time;
//!   - higher degrees: the sieve must exclude every class of large
//!     exponents;
//!
//! * **a definite binary quadratic form equal to a power**, `Q(x, z) =
//!   r*b**y` (`x**2 + z**2 = 2**y`): when `p**2 | Q` forces `p | x, z`
//!   at every prime `p` of `b`, the solutions are `b**t` times those of
//!   the two least exponents (families); when `b` has one prime `p` which
//!   splits, to the first power, and `Q` is the norm form of a ring of
//!   integers with unique factorisation (`x**2 + z**2 = 5**y`: `x + z*I =
//!   unit*(1 + 2*I)**t_0*(1 - 2*I)**t_1`), the families of the
//!   factorisations of `x + z*omega`, written with powers of complex
//!   quadratic integers whose values are integers;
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
//!   congruences do not bound the exponents, never an incomplete answer;
//! * the families of a norm form at a split prime are written with powers of
//!   the quadratic integers, `((1 - 2*I)**t_0*(1 + 2*I)**t_1 + (1 -
//!   2*I)**t_1*(1 + 2*I)**t_0)/2` for `x**2 + y**2 = 5**n`, integers for every
//!   value of the parameters (as the families of a Pell equation are written
//!   with `sqrt(2)`);
//! * a point which one of the families contains is not listed (every
//!   solution in one member of the answer where possible).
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
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::Symbol;
use crate::error::{arithmetic_error, value_error, PolyError, PolyResult};
use crate::ntheory::generate::primerange;
use crate::ntheory::{divisors, factorint, perfect_power};
use crate::numbers::*;
use crate::polys::polytools::{factor_list, Poly};
use crate::solvers::diophantine::{contradicts, diophantine, integer_of, integer_symbol, name_of, Solution, Solutions};
use crate::solvers::diophantine_quadratic::Tuples;
use crate::solvers::exponential_diophantine::{
    arithmetic_as_not_implemented, ceil_div, evaluate_at, exponent_of, exponential_polynomial_roots,
    integer_linear_solution, integer_roots, order_of, power_sum_solutions, ramanujan_nagell, rat_power, valuation,
    Bounds, ExponentFamily, ExponentialTerm, Exponents, PowerTerm, RationalPowerTerm,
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
    without_covered_points(kept(solve(&terms, unknowns, &bounds)?, unknowns)?)
}

/// Whether the `point` is a member of the `family`: its parameters are read off
/// the values which are linear in one parameter (`_family_member`).
fn family_member(point: &Solution, family: &Solution) -> PolyResult<bool> {
    let parameters: BTreeSet<Basic> = family.iter().flat_map(|v| v.free_symbols()).collect();
    let mut values: BTreeMap<Basic, Basic> = BTreeMap::new();
    for (v, target) in family.iter().zip(point) {
        let free: Vec<Basic> = v.free_symbols().into_iter().collect();
        let ([p], Some(target)) = (free.as_slice(), integer_of(target)) else {
            continue;
        };
        if values.contains_key(p) {
            continue;
        }
        let poly: Poly = match Poly::new(v, std::slice::from_ref(p)) {
            Ok(poly) => poly,
            Err(PolyError::Polys(..)) => continue,
            Err(e) => return Err(e),
        };
        if poly.total_degree() != 1 {
            continue;
        }
        let (Some(a), Some(b)) = (integer_of(&poly.nth(&[0])?), integer_of(&poly.nth(&[1])?)) else {
            continue;
        };
        let (t, remainder) = div_mod_floor(&(target - a), &b);
        if !remainder.is_zero() || (is_negative(&t) && is(p, Predicate::nonnegative) == Some(true)) {
            return Ok(false);
        }
        values.insert(p.clone(), Basic::integer(t));
    }
    if values.len() != parameters.len() {
        return Ok(false);
    }
    let rule: Vec<(Basic, Basic)> = values.into_iter().collect();
    for (v, target) in family.iter().zip(point) {
        if expand_default(&subs_mapping(v, &rule)?)? != *target {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The solutions without the points which a family contains, so that every
/// solution is in one member of the answer where possible
/// (`_without_covered_points`).
fn without_covered_points(solutions: Solutions) -> PolyResult<Solutions> {
    let (families, points): (Solutions, Solutions) = solutions
        .into_iter()
        .partition(|s| s.iter().any(|v| !v.free_symbols().is_empty()));
    let mut result: Solutions = families.clone();
    for point in points {
        let mut covered: bool = false;
        for family in &families {
            if family_member(&point, family)? {
                covered = true;
                break;
            }
        }
        if !covered {
            result.insert(point);
        }
    }
    Ok(result)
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
        ([iy], _) => polynomial_and_powers(terms, unknowns, bounds, *iy, &exponents),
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
    powers.retain(|_, c| !c.is_zero());
    let (1, Some((b, r))) = (powers.len(), powers.pop_first()) else {
        return polynomial_and_powers(terms, unknowns, bounds, iy, &[ix]);
    };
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
// a polynomial equal to a sum of powers

/// The periods of the exponents tried by the sieve of the values of a
/// polynomial (`_VALUE_SIEVE_PERIODS`).
const VALUE_SIEVE_PERIODS: [i64; 17] = [2, 4, 6, 8, 12, 16, 24, 36, 48, 60, 72, 120, 144, 180, 240, 360, 720];
/// The thresholds `T` of the sieve: the exponents below `T` are fixed one at a
/// time (`_VALUE_SIEVE_THRESHOLDS`).
const VALUE_SIEVE_THRESHOLDS: [i64; 3] = [2, 3, 5];
/// The most residue vectors the sieve examines at one period
/// (`_VALUE_SIEVE_VECTORS`).
const VALUE_SIEVE_VECTORS: i64 = 200_000;
/// The largest modulus `q**e` and the largest prime `q` of the sieve
/// (`_VALUE_SIEVE_MODULUS`, `_VALUE_SIEVE_PRIME`).
const VALUE_SIEVE_MODULUS: i64 = 4096;
const VALUE_SIEVE_PRIME: i64 = 400;
/// The most residue classes of the exponents of a linear polynomial
/// (`_LINEAR_CLASSES`).
const LINEAR_CLASSES: usize = 4096;
/// The widest finite range of an exponent which is tried value by value
/// (`_FINITE_RANGE`).
const FINITE_RANGE: i64 = 2000;

/// The residues modulo 2 of the exponents.
type Parity = Vec<i64>;
/// Solutions `(y, n)` of a polynomial equal to a sum of powers.
type Pairs = Vec<(Basic, Vec<Basic>)>;

/// The vectors with an entry of each set.
fn cartesian<T: Clone>(sets: &[Vec<T>]) -> Vec<Vec<T>> {
    sets.iter().fold(vec![Vec::new()], |rows, set| {
        rows.iter()
            .flat_map(|row| {
                set.iter().map(move |v| {
                    let mut row: Vec<T> = row.clone();
                    row.push(v.clone());
                    row
                })
            })
            .collect()
    })
}

/// Every vector of `d` residues modulo 2.
fn parities(d: usize) -> Vec<Parity> {
    cartesian(&vec![vec![0i64, 1]; d])
}

/// The entries but the `k`-th.
fn without<T: Clone>(values: &[T], k: usize) -> Vec<T> {
    values
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != k)
        .map(|(_, v)| v.clone())
        .collect()
}

/// The terms with the `k`-th unknown replaced by `value` and removed
/// (`_fixed_unknown`).
fn fixed_unknown(terms: &[Term], k: usize, value: i64) -> Vec<Term> {
    terms
        .iter()
        .map(|t| {
            let mut coefficient: Rat = &t.coefficient * rat_power(&t.bases[k], value);
            if t.degrees[k] != 0 {
                coefficient *= rat_power(&rat(value, 1), t.degrees[k]);
            }
            if t.signs[k] && value % 2 != 0 {
                coefficient = -coefficient;
            }
            Term {
                coefficient,
                degrees: without(&t.degrees, k),
                bases: without(&t.bases, k),
                signs: without(&t.signs, k),
            }
        })
        .collect()
}

/// The solutions with the `k`-th unknown equal to `value` (`_solve_fixed`).
fn solve_fixed(terms: &[Term], unknowns: &[Basic], bounds: &[Bounds], k: usize, value: i64) -> PolyResult<Solutions> {
    crate::timeout::check()?;
    if !in_bounds(value, &bounds[k]) {
        return Ok(Solutions::new());
    }
    let found: Solutions = solve(
        &fixed_unknown(terms, k, value),
        &without(unknowns, k),
        &without(bounds, k),
    )?;
    Ok(found
        .into_iter()
        .map(|mut solution| {
            solution.insert(k, num(value));
            solution
        })
        .collect())
}

/// Whether the term has a power of one of the exponents.
fn has_power(term: &Term, exps: &[usize]) -> bool {
    exps.iter().any(|j| term.bases[*j] != Rat::ONE)
}

/// The valuation of an integer given as a fraction.
fn numerator_valuation(value: &Rat, p: &Int) -> i64 {
    valuation(&numer(value), p)
}

/// A lower bound for the exponent `n_k` of `P(y) = sum_i r_i prod_j
/// b_ij**n_j` (integer bases, `scale` times the coefficients integers, `n_j >=
/// known[j]`), or `None`. `P(y)` is an integer, so at every prime `p` the sum of
/// the powers has a nonnegative valuation: a term whose valuation is below `0`
/// and below those of all the others cannot be. For a term in which only `n_k`
/// has a base divisible by `p`, its valuation `v_p(c) + n_k v_p(b)` is
/// therefore at least `min(0, lower bounds of the valuations of the other
/// terms)` (`_negative_exponent_bound`).
fn negative_exponent_bound(
    terms: &[Term],
    exps: &[usize],
    k: usize,
    scale: &Rat,
    known: &BTreeMap<usize, i64>,
) -> Option<i64> {
    let powered: Vec<&Term> = terms.iter().filter(|t| has_power(t, exps)).collect();
    // the lower bound of the valuation of a term, None when an exponent is not bounded
    let lowest = |t: &Term, p: &Int| -> Option<i64> {
        let mut lower: i64 = numerator_valuation(&(&t.coefficient * scale), p);
        for j in exps {
            let v: i64 = numerator_valuation(&t.bases[*j], p);
            if v != 0 {
                lower += known.get(j)? * v;
            }
        }
        Some(lower)
    };
    let mut best: Option<i64> = None;
    for (i, t) in powered.iter().enumerate() {
        if t.bases[k] == Rat::ONE {
            continue;
        }
        for p in factorint(&numer(&t.bases[k]), None).keys() {
            if exps
                .iter()
                .any(|j| *j != k && mod_floor(&numer(&t.bases[*j]), p).is_zero())
            {
                continue;
            }
            let floor_value: Option<i64> = powered
                .iter()
                .enumerate()
                .filter(|(m, _)| *m != i)
                .try_fold(0i64, |least, (_, other)| Some(least.min(lowest(other, p)?)));
            let Some(floor_value) = floor_value else { continue };
            let c: i64 = numerator_valuation(&(&t.coefficient * scale), p);
            let bound: i64 = ceil_div(floor_value - c, numerator_valuation(&t.bases[k], p));
            best = Some(best.map_or(bound, |best| best.max(bound)));
        }
    }
    best
}

/// A tie of the valuations of two terms at a prime: `n_a = a0 + alpha*t` and
/// `n_b = b0 + beta*t` for an integer `t` (`a == b`: `n_a = a0`) (`_Tie`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Tie {
    a: usize,
    b: usize,
    a0: i64,
    alpha: i64,
    b0: i64,
    beta: i64,
}

impl Tie {
    /// `n_a = value`.
    fn fixed(a: usize, value: i64) -> Tie {
        Tie {
            a,
            b: a,
            a0: value,
            alpha: 0,
            b0: 0,
            beta: 0,
        }
    }

    /// The integers with `ca + va*n_a = cb + vb*n_b`, for `va, vb > 0`; `None`
    /// when there are none.
    fn line(a: usize, ca: i64, va: i64, b: usize, cb: i64, vb: i64) -> PolyResult<Option<Tie>> {
        let g: i64 = small(&gcd(&int(va), &int(vb)))?;
        if (cb - ca) % g != 0 {
            return Ok(None);
        }
        let (u, w) = bezout(&int(va / g), &int(vb / g));
        let (u, w): (i64, i64) = (small(&u)?, small(&w)?);
        let q: i64 = (cb - ca) / g;
        // va*(q u) - vb*(-q w) = cb - ca
        Ok(Some(Tie {
            a,
            b,
            a0: q * u,
            alpha: vb / g,
            b0: -q * w,
            beta: va / g,
        }))
    }
}

/// When no bound of [`negative_exponent_bound`] applies to `n_k`: a prime `p`
/// of a base of `n_k` for which every term with a base divisible by `p` has one
/// such base only, `v_p` of the term `v_p(c_i) + n_(k_i) v_i`. The sum of these
/// terms is `p`-integral, so either all their valuations are at least 0 (lower
/// bounds for the `n_(k_i)`), or the least valuation, below 0, is that of two
/// terms (a linear equation in two exponents, or a value of one). The bounds
/// of the first case and the ties of the second; `None` when no prime serves
/// (`_tie_cases`).
fn tie_cases(
    terms: &[Term],
    exps: &[usize],
    k: usize,
    scale: &Rat,
) -> PolyResult<Option<(BTreeMap<usize, i64>, Vec<Tie>)>> {
    let powered: Vec<&Term> = terms.iter().filter(|t| has_power(t, exps)).collect();
    let candidates: BTreeSet<Int> = powered
        .iter()
        .filter(|t| t.bases[k] != Rat::ONE)
        .flat_map(|t| factorint(&numer(&t.bases[k]), None).into_keys())
        .collect();
    'primes: for p in candidates {
        let mut group: Vec<(usize, i64, i64)> = Vec::new();
        for t in &powered {
            let divisible: Vec<usize> = exps
                .iter()
                .copied()
                .filter(|j| mod_floor(&numer(&t.bases[*j]), &p).is_zero())
                .collect();
            match divisible.as_slice() {
                [] => {}
                [j] => group.push((
                    *j,
                    numerator_valuation(&(&t.coefficient * scale), &p),
                    numerator_valuation(&t.bases[*j], &p),
                )),
                _ => continue 'primes,
            }
        }
        let mut lower: BTreeMap<usize, i64> = BTreeMap::new();
        for (j, c, v) in &group {
            let bound: i64 = ceil_div(-c, *v);
            let entry: &mut i64 = lower.entry(*j).or_insert(bound);
            *entry = bound.max(*entry);
        }
        let mut ties: Vec<Tie> = Vec::new();
        for (i, (a, ca, va)) in group.iter().enumerate() {
            for (b, cb, vb) in &group[i + 1..] {
                if a != b {
                    ties.extend(Tie::line(*a, *ca, *va, *b, *cb, *vb)?);
                } else if va == vb {
                    if ca == cb {
                        continue 'primes;
                    }
                } else if (cb - ca) % (va - vb) == 0 {
                    ties.push(Tie::fixed(*a, (cb - ca) / (va - vb)));
                }
            }
        }
        return Ok(Some((lower, ties)));
    }
    Ok(None)
}

/// The solutions with `n_a = a0 + alpha*t` and `n_b = b0 + beta*t` for an
/// integer `t` (a new unknown in place of `n_a`, `n_b` removed), or with `n_a =
/// a0` when `a == b` (`_solve_on_tie`).
fn solve_on_tie(terms: &[Term], unknowns: &[Basic], bounds: &[Bounds], tie: &Tie) -> PolyResult<Solutions> {
    let (a, b): (usize, usize) = (tie.a, tie.b);
    if a == b {
        return solve_fixed(terms, unknowns, bounds, a, tie.a0);
    }
    let joined: Vec<Term> = terms
        .iter()
        .map(|t| {
            let mut bases: Vec<Rat> = t.bases.clone();
            bases[a] = rat_power(&t.bases[a], tie.alpha) * rat_power(&t.bases[b], tie.beta);
            Term {
                coefficient: &t.coefficient * rat_power(&t.bases[a], tie.a0) * rat_power(&t.bases[b], tie.b0),
                degrees: without(&t.degrees, b),
                bases: without(&bases, b),
                signs: without(&t.signs, b),
            }
        })
        .collect();
    let (mut low, mut high): Bounds = (None, None);
    for (start, step, (lo, hi)) in [(tie.a0, tie.alpha, bounds[a]), (tie.b0, tie.beta, bounds[b])] {
        if let Some(lo) = lo {
            let value: i64 = ceil_div(lo - start, step);
            low = Some(low.map_or(value, |low| low.max(value)));
        }
        if let Some(hi) = hi {
            let value: i64 = (hi - start).div_euclid(step);
            high = Some(high.map_or(value, |high| high.min(value)));
        }
    }
    if matches!((low, high), (Some(low), Some(high)) if low > high) {
        return Ok(Solutions::new());
    }
    let mut rest_unknowns: Vec<Basic> = unknowns.to_vec();
    rest_unknowns[a] = integer_symbol("_t");
    let mut rest_bounds: Vec<Bounds> = bounds.to_vec();
    rest_bounds[a] = (low, high);
    let place: usize = if a < b { a } else { a - 1 };
    let mut solutions: Solutions = Solutions::new();
    for mut values in solve(&joined, &without(&rest_unknowns, b), &without(&rest_bounds, b))? {
        let t_value: Basic = values[place].clone();
        values[place] = expand_default(&progression(tie.a0, tie.alpha, &t_value)?)?;
        values.insert(b, expand_default(&progression(tie.b0, tie.beta, &t_value)?)?);
        solutions.insert(values);
    }
    Ok(solutions)
}

/// The residue modulo a small number.
fn residue(n: &Int, modulus: i64) -> i64 {
    i64::try_from(&mod_floor(n, &int(modulus))).unwrap_or(0)
}

/// The values of the polynomial `P` (highest degree first) modulo `modulus`, as
/// a table (`_polynomial_values`; the tables are cheap here, without the cache
/// of the Python).
fn polynomial_values(p: &[Int], modulus: i64) -> Vec<bool> {
    let coefficients: Vec<i64> = p.iter().map(|c| residue(c, modulus)).collect();
    let mut values: Vec<bool> = vec![false; modulus as usize];
    for y in 0..modulus {
        let value: i64 = coefficients.iter().fold(0, |t, c| (t * y + c) % modulus);
        values[value as usize] = true;
    }
    values
}

/// A modulus `q**e` of the sieve of the values of a polynomial: the terms which
/// do not vanish modulo it with the powers of their bases, and the values of
/// the polynomial (`_ValueModulus`).
struct ValueModulus {
    modulus: i64,
    values: Vec<bool>,
    /// The share of the residues which are values of the polynomial.
    density: f64,
    tables: Vec<(i64, Vec<(usize, Vec<i64>)>)>,
}

impl ValueModulus {
    /// Whether the sum of the powers can be a value of the polynomial modulo
    /// `modulus` for exponents with these residues.
    fn allows(&self, residues: &[i64]) -> bool {
        let mut total: i64 = 0;
        for (c, tables) in &self.tables {
            total += tables.iter().fold(*c, |value, (k, table)| {
                value * table[residues[*k] as usize % table.len()] % self.modulus
            });
        }
        self.values[(total % self.modulus) as usize]
    }
}

/// The terms which do not vanish modulo `q**e` with the tables of the powers of
/// their bases, `None` when they are not periodic with a period dividing
/// `period`.
fn power_tables(
    power_terms: &[PowerTerm],
    threshold: i64,
    period: i64,
    (q, e, modulus): (i64, i64, i64),
) -> Option<Vec<(i64, Vec<(usize, Vec<i64>)>)>> {
    let prime: Int = int(q);
    let mut tables: Vec<(i64, Vec<(usize, Vec<i64>)>)> = Vec::new();
    for (c, bases) in power_terms {
        let divisible: Vec<&Int> = bases
            .iter()
            .filter(|b| !b.is_one() && mod_floor(b, &prime).is_zero())
            .collect();
        if !divisible.is_empty() {
            let total: i64 = divisible.iter().map(|b| valuation(b, &prime)).sum();
            if valuation(c, &prime) + threshold * total >= e {
                continue;
            }
            return None;
        }
        let coefficient: i64 = residue(c, modulus);
        if coefficient == 0 {
            continue;
        }
        let mut powers: Vec<(usize, Vec<i64>)> = Vec::new();
        for (k, b) in bases.iter().enumerate().filter(|(_, b)| !b.is_one()) {
            let b: i64 = residue(b, modulus);
            let order: i64 = order_of(b as u64, q as u64, e as u64) as i64;
            if period % order != 0 {
                return None;
            }
            let table: Vec<i64> = std::iter::successors(Some(1 % modulus), |v| Some(v * b % modulus))
                .take(order as usize)
                .collect();
            powers.push((k, table));
        }
        tables.push((coefficient, powers));
    }
    Some(tables)
}

/// For each prime `q` the largest modulus `q**e` at which the powers are
/// periodic with a period dividing `period`, once every exponent is at least
/// `threshold` (a term with a base divisible by `q` must vanish modulo `q**e`),
/// and at which the polynomial does not take every value; the most selective
/// first (`_value_moduli`).
fn value_moduli(p: &[Int], power_terms: &[PowerTerm], threshold: i64, period: i64) -> PolyResult<Vec<ValueModulus>> {
    let mut result: Vec<ValueModulus> = Vec::new();
    for q in primerange(&int(2), &int(VALUE_SIEVE_PRIME)) {
        crate::timeout::check()?;
        let q: i64 = small(&q)?;
        let mut best: Option<ValueModulus> = None;
        let (mut e, mut modulus): (i64, i64) = (1, q);
        while modulus <= VALUE_SIEVE_MODULUS {
            if let Some(tables) = power_tables(power_terms, threshold, period, (q, e, modulus)) {
                let values: Vec<bool> = polynomial_values(p, modulus);
                let count: usize = values.iter().filter(|v| **v).count();
                if count < values.len() {
                    best = Some(ValueModulus {
                        modulus,
                        density: count as f64 / modulus as f64,
                        values,
                        tables,
                    });
                }
            }
            e += 1;
            modulus *= q;
        }
        result.extend(best);
    }
    result.sort_by(|a, b| a.density.total_cmp(&b.density));
    Ok(result)
}

/// The parities of the exponents `n >= threshold` at which `P(y) = sum_i c_i
/// prod_k b_ik**n_k` is possible modulo every modulus of the sieve, when all of
/// them are `acceptable`; `None` when no period of [`VALUE_SIEVE_PERIODS`] shows
/// it. The residues of the powers modulo `q**e` depend only on the exponents
/// modulo the period, so a residue vector of the exponents which fails at one
/// modulus has no solution (the sieve of Bertók and Hajdu \[1\] with the values
/// of a polynomial in place of zero) (`_value_sieve`).
fn value_sieve(
    p: &[Int],
    power_terms: &[PowerTerm],
    threshold: i64,
    acceptable: &BTreeSet<Parity>,
) -> PolyResult<Option<BTreeSet<Parity>>> {
    let d: usize = power_terms[0].1.len();
    'periods: for period in VALUE_SIEVE_PERIODS {
        if int(period).pow(d) > int(VALUE_SIEVE_VECTORS) {
            break;
        }
        let moduli: Vec<ValueModulus> = value_moduli(p, power_terms, threshold, period)?;
        if moduli.is_empty() {
            continue;
        }
        let mut survivors: BTreeSet<Parity> = BTreeSet::new();
        for residues in Tuples::new(0, period, d) {
            crate::timeout::check()?;
            if moduli.iter().all(|m| m.allows(&residues)) {
                let parity: Parity = residues.iter().map(|r| r % 2).collect();
                if !acceptable.contains(&parity) {
                    continue 'periods;
                }
                survivors.insert(parity);
            }
        }
        return Ok(Some(survivors));
    }
    Ok(None)
}

/// `_power_sum_value`.
fn power_sum_value(power_terms: &[PowerTerm], n: &[i64]) -> PolyResult<Int> {
    let mut total: Int = Int::ZERO;
    for (c, bases) in power_terms {
        let mut value: Int = c.clone();
        for (b, e) in bases.iter().zip(n) {
            if !b.is_one() {
                value *= int_power(b, *e)?;
            }
        }
        total += value;
    }
    Ok(total)
}

/// `alpha*y + beta = sum_i c_i prod_k b_ik**n_k`, `n >= 0`: `y` is an integer
/// when the sum is `beta` modulo `alpha`; the powers of every base modulo
/// `alpha` are periodic from a preperiod on, so this holds in classes `n_k =
/// start + step*t_k` (`t_k >= 0`), or at single values (`step = 0`). The pairs
/// `(y, n)` (`_linear_classes`).
fn linear_classes(alpha: &Int, beta: &Int, power_terms: &[PowerTerm], parameters: &[Basic]) -> PolyResult<Pairs> {
    let modulus: Int = abs(alpha);
    let mut classes: Vec<Vec<ExponentClass>> = Vec::new();
    for k in 0..parameters.len() {
        let (mut pre, mut period): (i64, i64) = (0, 1);
        for (_, bases) in power_terms.iter().filter(|(_, bases)| !bases[k].is_one()) {
            let (p0, p1) = eventual_period(&bases[k], &modulus)?;
            (pre, period) = (pre.max(p0), small(&lcm(&int(period), &int(p1)))?);
        }
        classes.push(
            (0..pre)
                .map(|v| (v, 0))
                .chain((pre..pre + period).map(|v| (v, period)))
                .collect(),
        );
    }
    let total: usize = classes.iter().fold(1, |t, c| t.saturating_mul(c.len()));
    if total > LINEAR_CLASSES {
        return Err(not_implemented("too many residue classes of the exponents"));
    }
    let mut result: Pairs = Vec::new();
    for choice in cartesian(&classes) {
        crate::timeout::check()?;
        let starts: Vec<i64> = choice.iter().map(|(start, _)| *start).collect();
        if !mod_floor(&(power_sum_value(power_terms, &starts)? - beta), &modulus).is_zero() {
            continue;
        }
        let mut exponents: Vec<Basic> = Vec::new();
        for ((start, step), parameter) in choice.iter().zip(parameters) {
            exponents.push(if *step == 0 {
                num(*start)
            } else {
                progression(*start, *step, parameter)?
            });
        }
        let mut sum: Vec<Basic> = vec![Basic::integer(-beta)];
        for (c, bases) in power_terms {
            sum.push(product_of_powers(c, bases.iter().zip(&exponents))?);
        }
        let y: Basic = mul(&[Basic::rational(Int::ONE, alpha.clone())?, add(&sum)?])?;
        result.push((expand_default(&y)?, exponents));
    }
    Ok(result)
}

/// `c * prod b**e` over the bases other than 1.
fn product_of_powers<'a>(c: &Int, powers: impl Iterator<Item = (&'a Int, &'a Basic)>) -> R {
    let mut factors: Vec<Basic> = vec![Basic::integer(c.clone())];
    for (b, e) in powers.filter(|(b, _)| !b.is_one()) {
        factors.push(pow(&Basic::integer(b.clone()), e)?);
    }
    mul(&factors)
}

/// The side of the powers after completing the square, `Y**2 = sum_j c_j prod_k
/// b_jk**n_k` (a constant has the bases 1), and how `y` is recovered: `y = (Y -
/// shift)/divisor` (`_CompletedSquare`).
struct CompletedSquare {
    rhs: Vec<PowerTerm>,
    shift: Int,
    divisor: Int,
}

impl CompletedSquare {
    /// `A*y**2 + B*y + C = S` as `Y**2 = A*S - A*C` with `Y = A*y` when `B =
    /// 0`, as `Y**2 = 4*A*S + B**2 - 4*A*C` with `Y = 2*A*y + B` otherwise
    /// (`_completed_square`).
    fn new(p: &[Int], power_terms: &[PowerTerm]) -> CompletedSquare {
        let (a, b, c): (&Int, &Int, &Int) = (&p[0], &p[1], &p[2]);
        let (factor, constant, divisor): (Int, Int, Int) = if b.is_zero() {
            (a.clone(), -(a * c), a.clone())
        } else {
            (int(4) * a, b * b - int(4) * a * c, int(2) * a)
        };
        let mut rhs: Vec<PowerTerm> = Vec::new();
        for (c, bases) in power_terms {
            add_power(&mut rhs, &factor * c, bases.clone());
        }
        let ones: Vec<Int> = vec![Int::ONE; power_terms[0].1.len()];
        add_power(&mut rhs, constant, ones);
        rhs.retain(|(c, _)| !c.is_zero());
        CompletedSquare {
            rhs,
            shift: b.clone(),
            divisor,
        }
    }

    /// `_y_value`.
    fn y_value(&self, y: &Int) -> Option<Int> {
        let (quotient, remainder) = div_mod_floor(&(y - &self.shift), &self.divisor);
        remainder.is_zero().then_some(quotient)
    }

    /// Whether `y = ±Y`.
    fn is_plain(&self) -> bool {
        self.shift.is_zero() && abs(&self.divisor).is_one()
    }

    /// The index of a term of `Y**2 = rhs` which is a nonzero square in the
    /// parity class, and its square root, when `rhs` has two terms; `None`
    /// otherwise (`_factorable`).
    fn factorable(&self, parity: &[i64]) -> PolyResult<Option<(usize, Int)>> {
        if self.rhs.len() != 2 {
            return Ok(None);
        }
        for (j, term) in self.rhs.iter().enumerate() {
            if let Some(u) = square_root(&class_coefficient(term, parity)?) {
                return Ok(Some((j, u)));
            }
        }
        Ok(None)
    }
}

/// Add a term to a sum of powers, in the order of the first terms with the
/// bases (the dictionaries of the Python).
fn add_power(sum: &mut Vec<PowerTerm>, c: Int, bases: Vec<Int>) {
    match sum.iter_mut().find(|(_, known)| *known == bases) {
        Some((total, _)) => *total += c,
        None => sum.push((c, bases)),
    }
}

/// The coefficient of a term with `n_k = 2*m_k + parity_k`, as a term in the
/// `m_k` with the bases squared (`_class_coefficient`).
fn class_coefficient(term: &PowerTerm, parity: &[i64]) -> PolyResult<Int> {
    let (c, bases) = term;
    let mut c: Int = c.clone();
    for (b, s) in bases.iter().zip(parity) {
        c *= int_power(b, *s)?;
    }
    Ok(c)
}

/// The square root of a positive square (`_square_root`).
fn square_root(n: &Int) -> Option<Int> {
    if *n <= Int::ZERO {
        return None;
    }
    kth_root(n, 2)
}

/// The equation `P(y) = sum_i c_i prod_k b_ik**n_k` over the exponents `n >= 0`
/// in integers, with `P` quadratic and its square completed.
struct SquareProblem<'a> {
    p: &'a [Int],
    power_terms: &'a [PowerTerm],
    square: &'a CompletedSquare,
    parameter: &'a Basic,
}

/// The factorisation of a class: `sigma*delta`, `u`, `w` and the bases of `V`
/// (`_Factorisation`); the primes `S`, the rows `2 v_p(b_k)` of the exponents
/// of `W`, and the exponents of `V` and of `W` (`_FactorShape`).
struct Factorisation {
    u: Int,
    w: Int,
    v_bases: Vec<Int>,
    primes: Vec<Int>,
    rows: Vec<Vec<i64>>,
    in_v: Vec<usize>,
    in_w: Vec<usize>,
}

impl Factorisation {
    /// The exponents `m_W` with `2*sum_k v_p(b_k) m_k = values_p` for every
    /// prime, `None` when there are none.
    fn exponents_of_w(&self, values: &[i64]) -> PolyResult<Option<Vec<i64>>> {
        if self.in_w.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let Some((particular, kernel)) = integer_linear_solution(&self.rows, values)? else {
            return Ok(None);
        };
        if !kernel.is_empty() {
            return Err(not_implemented(
                "a power of dependent bases equal to a product of factors",
            ));
        }
        Ok(Some(particular))
    }
}

/// The value `P(y)` against the sum of the powers.
fn solves(p: &[Int], power_terms: &[PowerTerm], y: &Int, n: &[i64]) -> PolyResult<bool> {
    Ok(integer_value(p, y) == power_sum_value(power_terms, n)?)
}

/// The cases of the exponents `e_p` and `g_p` of `Y - V` and `Y + V` (the unknowns
/// `len(in_v) + i` and `len(in_v) + len(primes) + i` of [`factored_class`], separate
/// case): a prime `p` which divides no base of `V = u prod b_k**m_k` divides both
/// factors at most to the power `v_p(2 u)` (it divides their difference `2 V`), so
/// that `e_p = k` or `g_p = k` for some `k <= v_p(2 u)`. Each case fixes one unknown
/// at each such prime: the S-unit equations have fewer unknowns (`2**x*3**y*5**z + 1
/// = w**2` is sixteen equations in three unknowns and not one in six)
/// (`_coprime_cases`).
pub fn coprime_cases(primes: &[Int], u: &Int, v_bases: &[Int], in_v: &[usize]) -> Vec<BTreeMap<usize, i64>> {
    let (nv, count) = (in_v.len(), primes.len());
    let mut choices: Vec<Vec<(usize, i64)>> = Vec::new();
    for (i, p) in primes.iter().enumerate() {
        if in_v.iter().any(|k| mod_floor(&v_bases[*k], p).is_zero()) {
            continue;
        }
        let top: i64 = valuation(&(int(2) * u), p);
        let of = |place: usize| (0..=top).map(move |k| (place, k));
        choices.push(of(nv + i).chain(of(nv + count + i)).collect());
    }
    cartesian(&choices)
        .into_iter()
        .map(|choice| choice.into_iter().collect())
        .collect()
}

/// [`power_sum_solutions`] for unknowns `>= 0` with the unknowns of `fixed` set to
/// their values (removed from the equation, put back in the solutions)
/// (`_fixed_power_sum_solutions`).
fn fixed_power_sum_solutions(
    terms: &[RationalPowerTerm],
    count: usize,
    fixed: &BTreeMap<usize, i64>,
) -> PolyResult<(BTreeSet<Exponents>, Vec<ExponentFamily>)> {
    let keep: Vec<usize> = (0..count).filter(|k| !fixed.contains_key(k)).collect();
    let reduced: Vec<RationalPowerTerm> = terms
        .iter()
        .map(|(c, bases)| {
            let coefficient: Rat = fixed
                .iter()
                .fold(c.clone(), |c, (k, value)| c * rat_power(&bases[*k], *value));
            (coefficient, keep.iter().map(|k| bases[*k].clone()).collect())
        })
        .collect();
    let full = |vector: &[i64], filled: bool| -> Exponents {
        let mut values: Exponents = vec![0; count];
        if filled {
            for (k, value) in fixed {
                values[*k] = *value;
            }
        }
        for (k, v) in keep.iter().zip(vector) {
            values[*k] = *v;
        }
        values
    };
    if keep.is_empty() {
        let total: Rat = reduced.iter().fold(Rat::ZERO, |total, (c, _)| total + c);
        let points: BTreeSet<Exponents> = total.is_zero().then(|| full(&[], true)).into_iter().collect();
        return Ok((points, Vec::new()));
    }
    let (points, lines) = power_sum_solutions(&reduced, &vec![(Some(0), None); keep.len()])?;
    Ok((
        points.iter().map(|point| full(point, true)).collect(),
        lines
            .iter()
            .map(|(offset, directions, flag)| {
                let directions: Vec<Exponents> = directions.iter().map(|w| full(w, false)).collect();
                (full(offset, true), directions, *flag)
            })
            .collect(),
    ))
}

/// The solutions `(y, n)` with `n = parity` modulo 2 of `Y**2 = V**2 + W`, the
/// term `V**2 = u**2 prod_k b_k**(2 m_k)` a square in the class (`n_k = 2*m_k +
/// parity_k`): `(Y - V)*(Y + V) = W`. With `S` the primes of the bases of `W`
/// and `r` the part of its coefficient prime to them, `Y - V =
/// sigma*delta*prod_(p in S) p**e_p` with `delta` dividing `r`, and `Y + V =
/// W/(Y - V)`; their difference `2 V` is a three-term S-unit equation, solved by
/// [`power_sum_solutions`]. When `V` and `W` have no exponent in common, `Y + V
/// = sigma*(+-r/delta)*prod p**g_p` with `g_p` independent of `e_p` (the
/// exponents of `W` are recovered from `e_p + g_p`), so that the congruences
/// see that `Y - V` and `Y + V` have no large common factor, and at a prime which
/// divides no base of `V` one of `e_p`, `g_p` is at most `v_p(2 u)`
/// ([`coprime_cases`]); otherwise the unknowns are the `m_k` and the `e_p`. A
/// half-line of solutions of the S-unit equation (bases of one prime, `y**2 =
/// 2**x + 2**z`) is a family in `parameter >= 0` when `y = ±Y`. The pairs `(y,
/// n)` (`_factored_class`).
fn factored_class(problem: &SquareProblem, parity: &[i64]) -> PolyResult<Pairs> {
    let SquareProblem {
        p, power_terms, square, ..
    } = problem;
    let d: usize = parity.len();
    let Some((j, u)) = square.factorable(parity)? else {
        return Err(arithmetic_error("the class is not factorable".to_string()));
    };
    let v_bases: Vec<Int> = square.rhs[j].1.clone();
    let other: &PowerTerm = &square.rhs[1 - j];
    let w: Int = class_coefficient(other, parity)?;
    let w_bases: Vec<Int> = other.1.iter().map(|b| b * b).collect();
    let primes: Vec<Int> = other
        .1
        .iter()
        .filter(|b| !b.is_one())
        .flat_map(|b| factorint(b, None).into_keys())
        .collect::<BTreeSet<Int>>()
        .into_iter()
        .collect();
    let mut r: Int = abs(&w);
    for prime in &primes {
        r = div_floor(&r, &int_power(prime, valuation(&w, prime))?);
    }
    let in_v: Vec<usize> = (0..d).filter(|k| !v_bases[*k].is_one()).collect();
    let in_w: Vec<usize> = (0..d).filter(|k| !w_bases[*k].is_one()).collect();
    let separate: bool = !in_v.iter().any(|k| in_w.contains(k));
    let e_count: usize = primes.len();
    let rows: Vec<Vec<i64>> = primes
        .iter()
        .map(|prime| in_w.iter().map(|k| 2 * valuation(&other.1[*k], prime)).collect())
        .collect();
    let shape = Factorisation {
        u,
        w,
        v_bases,
        primes,
        rows,
        in_v,
        in_w,
    };
    let Factorisation { u, w, primes, .. } = &shape;
    let nv: usize = shape.in_v.len();
    let ones = |count: usize| std::iter::repeat(Rat::ONE).take(count);
    let prime_bases = || primes.iter().map(rat_from_int);
    let mut solutions: BTreeSet<(Int, Vec<i64>)> = BTreeSet::new();
    let mut families: Pairs = Vec::new();
    for delta in divisors(&r)? {
        for sigma in [Int::ONE, -Int::ONE] {
            crate::timeout::check()?;
            let signed_delta: Int = &sigma * &delta;
            // d1 = sigma*delta*prod p**e_p, d2 = W/d1, d2 - d1 - 2 V = 0
            let terms: Vec<RationalPowerTerm> = if separate {
                // unknowns: m_k (k in V), e_p, g_p
                let sign: Int = if *w > Int::ZERO { sigma.clone() } else { -&sigma };
                let of_v = shape.in_v.iter().map(|k| rat_from_int(&shape.v_bases[*k]));
                vec![
                    (
                        rat_from_parts(sign * &r, delta.clone()),
                        ones(nv + e_count).chain(prime_bases()).collect(),
                    ),
                    (
                        rat_from_int(&-&signed_delta),
                        ones(nv).chain(prime_bases()).chain(ones(e_count)).collect(),
                    ),
                    (rat_from_int(&(int(-2) * u)), of_v.chain(ones(2 * e_count)).collect()),
                ]
            } else {
                // unknowns: m_k (all k), e_p
                vec![
                    (
                        rat_from_parts(w.clone(), signed_delta.clone()),
                        w_bases
                            .iter()
                            .map(rat_from_int)
                            .chain(prime_bases().map(|prime| recip(&prime)))
                            .collect(),
                    ),
                    (rat_from_int(&-&signed_delta), ones(d).chain(prime_bases()).collect()),
                    (
                        rat_from_int(&(int(-2) * u)),
                        shape.v_bases.iter().map(rat_from_int).chain(ones(e_count)).collect(),
                    ),
                ]
            };
            let count: usize = if separate { nv + 2 * e_count } else { d + e_count };
            let cases: Vec<BTreeMap<usize, i64>> = if separate {
                coprime_cases(primes, u, &shape.v_bases, &shape.in_v)
            } else {
                vec![BTreeMap::new()]
            };
            let mut points: BTreeSet<Exponents> = BTreeSet::new();
            let mut lines: BTreeSet<ExponentFamily> = BTreeSet::new();
            for fixed in &cases {
                let (found_points, found_lines) = fixed_power_sum_solutions(&terms, count, fixed)?;
                points.extend(found_points);
                lines.extend(found_lines);
            }
            for (offset, directions, nonnegative) in &lines {
                let [direction] = directions.as_slice() else {
                    return Err(infinitely_many());
                };
                if !separate || !nonnegative {
                    return Err(infinitely_many());
                }
                families.extend(factored_family(
                    problem,
                    &shape,
                    &signed_delta,
                    (offset, direction),
                    parity,
                )?);
            }
            for point in &points {
                let (m, e): (Vec<i64>, &[i64]) = if separate {
                    let (e, g) = (&point[nv..nv + e_count], &point[nv + e_count..]);
                    // 2*sum_k v_p(b_k) m_k = e_p + g_p - v_p(w) for k in W
                    let values: Vec<i64> = (0..e_count).map(|i| e[i] + g[i] - valuation(w, &primes[i])).collect();
                    let Some(particular) = shape.exponents_of_w(&values)? else {
                        continue;
                    };
                    if particular.iter().any(|v| *v < 0) {
                        continue;
                    }
                    let mut m: Vec<i64> = vec![0; d];
                    for (k, v) in shape.in_v.iter().zip(point).chain(shape.in_w.iter().zip(&particular)) {
                        m[*k] = *v;
                    }
                    (m, e)
                } else {
                    (point[..d].to_vec(), &point[d..])
                };
                let mut d1: Int = signed_delta.clone();
                for (prime, ep) in primes.iter().zip(e) {
                    d1 *= int_power(prime, *ep)?;
                }
                let w_value: Int = power_sum_value(&[(w.clone(), w_bases.clone())], &m)?;
                let (d2, remainder) = div_mod_floor(&w_value, &d1);
                if !remainder.is_zero() {
                    continue;
                }
                let v_value: Int = power_sum_value(&[(u.clone(), shape.v_bases.clone())], &m)?;
                if d2 - &d1 != int(2) * &v_value {
                    continue;
                }
                let n: Vec<i64> = m.iter().zip(parity).map(|(mk, s)| 2 * mk + s).collect();
                let root: Int = d1 + v_value;
                for y in [root.clone(), -root] {
                    if let Some(y) = square.y_value(&y) {
                        if solves(p, power_terms, &y, &n)? {
                            solutions.insert((y, n.clone()));
                        }
                    }
                }
            }
        }
    }
    let mut result: Pairs = solutions
        .into_iter()
        .map(|(y, n)| (Basic::integer(y), n.into_iter().map(num).collect()))
        .collect();
    result.extend(families);
    Ok(result)
}

fn infinitely_many() -> PolyError {
    not_implemented("a square equal to a sum of powers with infinitely many solutions")
}

/// The family of [`factored_class`] along the half-line `offset + t*direction`
/// (`t >= 0`) of the S-unit equation in `(m_V, e, g)`: the exponents `m_W` from
/// `e + g` (affine in `t`), `Y = d1 + V` a sum of powers with exponents affine
/// in `t` (`_factored_family`).
fn factored_family(
    problem: &SquareProblem,
    shape: &Factorisation,
    signed_delta: &Int,
    (offset, direction): (&[i64], &[i64]),
    parity: &[i64],
) -> PolyResult<Pairs> {
    let SquareProblem {
        p,
        power_terms,
        square,
        parameter,
    } = problem;
    if !square.is_plain() {
        return Err(not_implemented(
            "a multiple of a square equal to a sum of powers with infinitely many solutions",
        ));
    }
    let d: usize = parity.len();
    let (e_count, nv): (usize, usize) = (shape.primes.len(), shape.in_v.len());
    let (mut m0, mut m1): (Vec<i64>, Vec<i64>) = (vec![0; d], vec![0; d]);
    for (i, k) in shape.in_v.iter().enumerate() {
        (m0[*k], m1[*k]) = (offset[i], direction[i]);
    }
    let starts: Vec<i64> = (0..e_count)
        .map(|i| offset[nv + i] + offset[nv + e_count + i] - valuation(&shape.w, &shape.primes[i]))
        .collect();
    let steps: Vec<i64> = (0..e_count)
        .map(|i| direction[nv + i] + direction[nv + e_count + i])
        .collect();
    let (Some(start), Some(step)) = (shape.exponents_of_w(&starts)?, shape.exponents_of_w(&steps)?) else {
        return Ok(Vec::new());
    };
    for (i, k) in shape.in_w.iter().enumerate() {
        (m0[*k], m1[*k]) = (start[i], step[i]);
    }
    if m0.iter().chain(&m1).any(|v| *v < 0) {
        return Err(not_implemented("a family of exponents which leaves the range"));
    }
    let affine = |a: i64, b: i64| -> R { progression(a, b, parameter) };
    let of_primes: Vec<Basic> = (0..e_count)
        .map(|i| affine(offset[nv + i], direction[nv + i]))
        .collect::<PolyResult<_>>()?;
    let of_v: Vec<Basic> = (0..d).map(|k| affine(m0[k], m1[k])).collect::<PolyResult<_>>()?;
    let d1: Basic = product_of_powers(signed_delta, shape.primes.iter().zip(&of_primes))?;
    let v: Basic = product_of_powers(&shape.u, shape.v_bases.iter().zip(&of_v))?;
    let n: Vec<Basic> = (0..d)
        .map(|k| expand_default(&affine(2 * m0[k] + parity[k], 2 * m1[k])?))
        .collect::<PolyResult<_>>()?;
    let mut result: Pairs = Vec::new();
    for sign in [1i64, -1] {
        let y: Basic = expand_default(&mul(&[
            Basic::integer(int(sign) * &square.divisor),
            add(&[d1.clone(), v.clone()])?,
        ])?)?;
        // the family solves the equation (an exact check at a few values)
        for t in 0..4 {
            let at = |e: &Basic| -> PolyResult<Int> {
                integer_of(&subs(e, parameter, &num(t))?)
                    .ok_or_else(|| arithmetic_error("a family of a factorisation is not integral".to_string()))
            };
            let exponents: Vec<i64> = n.iter().map(|v| small(&at(v)?)).collect::<PolyResult<_>>()?;
            if !solves(p, power_terms, &at(&y)?, &exponents)? {
                return Err(arithmetic_error(
                    "a family of a factorisation does not solve the equation".to_string(),
                ));
            }
        }
        result.push((y, n.clone()));
    }
    Ok(result)
}

/// `Y**2 = c prod_k b_k**n_k` (one term): in each parity class `n_k = 2*m_k +
/// s_k` with `c prod_k b_k**s_k = u**2`, `Y = ±u prod_k b_k**m_k` for every `m
/// >= 0`; `y = Y/divisor` must be an integer (only `divisor = ±1` gives
/// families here) (`_square_classes`).
fn square_classes(square: &CompletedSquare, parameters: &[Basic]) -> PolyResult<Pairs> {
    if !square.is_plain() {
        return Err(not_implemented("a multiple of a square equal to a product of powers"));
    }
    let term: &PowerTerm = &square.rhs[0];
    let mut result: Pairs = Vec::new();
    for parity in parities(parameters.len()) {
        let Some(u) = square_root(&class_coefficient(term, &parity)?) else {
            continue;
        };
        let exponents: Vec<Basic> = parity
            .iter()
            .zip(parameters)
            .map(|(s, parameter)| progression(*s, 2, parameter))
            .collect::<PolyResult<_>>()?;
        let y: Basic = product_of_powers(&u, term.1.iter().zip(parameters))?;
        for sign in [1i64, -1] {
            let value: Basic = mul(&[Basic::integer(int(sign) * &square.divisor), y.clone()])?;
            result.push((expand_default(&value)?, exponents.clone()));
        }
    }
    Ok(result)
}

/// The parity classes of the exponents (`n >= 0`) which the `p`-adic valuation
/// excludes from `Y**2 = sum_j c_j prod_k b_jk**n_k`, and the ties to be solved
/// apart. When every term has at most one exponent whose base `p` divides, its
/// valuation is `v_p(c_j) + n_(k_j) v_j`; where one term has the least
/// valuation, that is the valuation of `Y**2`, an even number, a condition on
/// the parity of `n_(k_j)`; a class in which no term may be the least is left
/// only with the ties, where two valuations are equal (a line of two exponents,
/// or a value of one). `None` when a term has two such exponents or two
/// valuations are always equal (`2**x + 2**z = y**2`: the class of odd `x` and
/// `z` holds only `x = z`) (`_valuation_classes`).
fn valuation_classes(rhs: &[PowerTerm], d: usize, p: &Int) -> PolyResult<Option<(BTreeSet<Parity>, Vec<Tie>)>> {
    let mut shapes: Vec<(Option<usize>, i64, i64)> = Vec::new();
    for (c, bases) in rhs {
        let divisible: Vec<usize> = (0..d)
            .filter(|k| !bases[*k].is_one() && mod_floor(&bases[*k], p).is_zero())
            .collect();
        match divisible.as_slice() {
            [] => shapes.push((None, valuation(c, p), 0)),
            [k] => shapes.push((Some(*k), valuation(c, p), valuation(&bases[*k], p))),
            _ => return Ok(None),
        }
    }
    if shapes.iter().all(|(k, _, _)| k.is_none()) {
        return Ok(None);
    }
    let mut ties: Vec<Tie> = Vec::new();
    for (i, (a, ca, va)) in shapes.iter().enumerate() {
        for (b, cb, vb) in &shapes[i + 1..] {
            // one exponent: ca + va*n = cb + vb*n (an absent exponent has v = 0)
            let (unknown, slope): (usize, i64) = match (a, b) {
                (None, None) => {
                    if ca == cb {
                        return Ok(None);
                    }
                    continue;
                }
                (Some(a), Some(b)) if a != b => {
                    ties.extend(Tie::line(*a, *ca, *va, *b, *cb, *vb)?);
                    continue;
                }
                (Some(a), _) => (*a, va - vb),
                (None, Some(b)) => (*b, -vb),
            };
            if slope == 0 {
                if ca == cb {
                    return Ok(None);
                }
                continue;
            }
            if (cb - ca) % slope == 0 && (cb - ca) / slope >= 0 {
                ties.push(Tie::fixed(unknown, (cb - ca) / slope));
            }
        }
    }
    let excluded: BTreeSet<Parity> = parities(d)
        .into_iter()
        .filter(|parity| {
            !shapes
                .iter()
                .any(|(k, c, v)| (c + k.map_or(0, |k| parity[k] * v)) % 2 == 0)
        })
        .collect();
    Ok(Some((excluded, ties)))
}

/// The parity classes of the exponents `n >= threshold` to be factored, with
/// the threshold and the ties of two valuations to be solved apart;
/// `NotImplemented` when the sieve leaves other classes.
fn sieved_classes(
    p: &[Int],
    power_terms: &[PowerTerm],
    square: Option<&CompletedSquare>,
    d: usize,
) -> PolyResult<(BTreeSet<Parity>, i64, Vec<Tie>)> {
    let mut acceptable: BTreeSet<Parity> = BTreeSet::new();
    if let Some(square) = square {
        for parity in parities(d) {
            if square.factorable(&parity)?.is_some() {
                acceptable.insert(parity);
            }
        }
    }
    for threshold in VALUE_SIEVE_THRESHOLDS {
        if let Some(classes) = value_sieve(p, power_terms, threshold, &acceptable)? {
            return Ok((classes, threshold, Vec::new()));
        }
    }
    if let Some(square) = square {
        // the valuation of Y**2 is even: classes left only with ties
        let primes: BTreeSet<Int> = square
            .rhs
            .iter()
            .flat_map(|(_, bases)| bases)
            .filter(|b| !b.is_one())
            .flat_map(|b| factorint(b, None).into_keys())
            .collect();
        for prime in primes {
            let Some((excluded, ties)) = valuation_classes(&square.rhs, d, &prime)? else {
                continue;
            };
            if excluded.is_empty() {
                continue;
            }
            let allowed: BTreeSet<Parity> = acceptable.union(&excluded).cloned().collect();
            for threshold in VALUE_SIEVE_THRESHOLDS {
                if let Some(classes) = value_sieve(p, power_terms, threshold, &allowed)? {
                    let classes: BTreeSet<Parity> = classes.difference(&excluded).cloned().collect();
                    return Ok((classes, threshold, ties));
                }
            }
        }
    }
    Err(not_implemented(
        "no congruence leaves only factorable classes of the exponents",
    ))
}

/// The lower bounds of the exponents, at least 0, of the region which is left
/// once the negative exponents are fixed one by one (their solutions go into
/// `result`), `None` when a finite range of an exponent was tried whole.
fn nonnegative_region(
    terms: &[Term],
    unknowns: &[Basic],
    bounds: &[Bounds],
    exps: &[usize],
    scale: &Rat,
    result: &mut Solutions,
) -> PolyResult<Option<BTreeMap<usize, i64>>> {
    // the lower bounds of the exponents in the region still to be solved
    let mut known: BTreeMap<usize, i64> = BTreeMap::new();
    for k in exps {
        if let Some(low) = bounds[*k].0 {
            known.insert(*k, low);
        }
    }
    let raise = |known: &mut BTreeMap<usize, i64>, k: usize, bound: i64| {
        let entry: &mut i64 = known.entry(k).or_insert(bound);
        *entry = bound.max(*entry);
    };
    let mut lows: BTreeMap<usize, i64> = BTreeMap::new();
    while lows.len() < exps.len() {
        let mut progress: bool = false;
        for &k in exps {
            if lows.contains_key(&k) {
                continue;
            }
            if let Some(bound) = negative_exponent_bound(terms, exps, k, scale, &known) {
                raise(&mut known, k, bound);
            }
            let Some(&low) = known.get(&k) else { continue };
            if let Some(high) = bounds[k].1 {
                if high - low > FINITE_RANGE {
                    return Err(not_implemented("a wide finite range of an exponent"));
                }
                for value in low..=high {
                    result.extend(solve_fixed(terms, unknowns, bounds, k, value)?);
                }
                return Ok(None);
            }
            for value in low..0 {
                result.extend(solve_fixed(terms, unknowns, bounds, k, value)?);
            }
            lows.insert(k, low.max(0));
            known.insert(k, low.max(0));
            progress = true;
        }
        if progress {
            continue;
        }
        let unbounded = || not_implemented("negative exponents which no valuation bounds");
        let k: usize = exps
            .iter()
            .copied()
            .find(|k| !lows.contains_key(k))
            .ok_or_else(unbounded)?;
        let (lower, ties) = tie_cases(terms, exps, k, scale)?.ok_or_else(unbounded)?;
        for tie in &ties {
            result.extend(solve_on_tie(terms, unknowns, bounds, tie)?);
        }
        for (j, bound) in lower {
            if !lows.contains_key(&j) {
                raise(&mut known, j, bound);
            }
        }
        if !known.contains_key(&k) {
            return Err(unbounded());
        }
    }
    Ok(Some(lows))
}

/// `P(y) = sum_i r_i prod_k b_ik**n_k`, a polynomial in one unknown equal to a
/// sum of powers of integers in other unknowns:
///
/// * the negative exponents are bounded by the valuation at a prime of one base
///   only (the sum must be an integer), and each exponent below 0 or below the
///   threshold of the sieve is fixed, an equation with one unknown less;
/// * `P` linear: residue classes of the exponents, families;
/// * `P` quadratic: `Y**2 = sum` after completing the square; a sieve by
///   congruences ([`value_sieve`]) leaves only parity classes in which one of
///   two terms is a square, `V**2`, and then `(Y - V)(Y + V)` is the other term,
///   an S-unit equation ([`factored_class`]); `2**x + 3**y = z**2`;
/// * higher degrees: the sieve must exclude every class of large exponents.
///
/// `NotImplemented` when the sieve leaves other classes
/// (`_polynomial_and_powers`).
fn polynomial_and_powers(
    terms: &[Term],
    unknowns: &[Basic],
    bounds: &[Bounds],
    iy: usize,
    exps: &[usize],
) -> PolyResult<Solutions> {
    if terms.iter().any(|t| has_power(t, exps) && t.degrees[iy] != 0) {
        return Err(not_implemented(
            "a product of a power and a polynomial in another unknown",
        ));
    }
    let mut flipped: BTreeSet<usize> = BTreeSet::new();
    for &k in exps {
        let sides: BTreeSet<bool> = terms
            .iter()
            .filter(|t| t.bases[k] != Rat::ONE)
            .map(|t| t.bases[k] > Rat::ONE)
            .collect();
        if sides.len() != 1 {
            return Err(not_implemented("an exponent of bases on both sides of 1"));
        }
        if sides.contains(&false) {
            flipped.insert(k);
        }
    }
    if !flipped.is_empty() {
        let mut turned: Vec<Term> = terms.to_vec();
        for t in &mut turned {
            for k in &flipped {
                t.bases[*k] = recip(&t.bases[*k]);
            }
        }
        let mut turned_bounds: Vec<Bounds> = bounds.to_vec();
        for k in &flipped {
            let (low, high): Bounds = bounds[*k];
            turned_bounds[*k] = (high.map(|h| -h), low.map(|l| -l));
        }
        let mut solutions: Solutions = Solutions::new();
        for mut solution in polynomial_and_powers(&turned, unknowns, &turned_bounds, iy, exps)? {
            for k in &flipped {
                solution[*k] = expand_default(&mul(&[num(-1), solution[*k].clone()])?)?;
            }
            solutions.insert(solution);
        }
        return Ok(solutions);
    }
    if terms.iter().any(|t| exps.iter().any(|k| !rat_is_integer(&t.bases[*k]))) {
        return Err(not_implemented("a power of a rational number which is not an integer"));
    }
    let scale: Rat = rat_from_int(&terms.iter().fold(Int::ONE, |s, t| lcm(&s, &denom(&t.coefficient))));
    let mut result: Solutions = Solutions::new();
    let Some(lows) = nonnegative_region(terms, unknowns, bounds, exps, &scale, &mut result)? else {
        return Ok(result);
    };
    // n_k = lows[k] + n'_k with n'_k >= 0: P(y) = sum c * prod b**n'
    let mut polynomial: BTreeMap<i64, Int> = BTreeMap::new();
    let mut power_terms: Vec<PowerTerm> = Vec::new();
    for t in terms {
        let mut c: Int = numer(&(&t.coefficient * &scale));
        if !has_power(t, exps) {
            *polynomial.entry(t.degrees[iy]).or_insert(Int::ZERO) += c;
            continue;
        }
        let bases: Vec<Int> = exps.iter().map(|k| numer(&t.bases[*k])).collect();
        for (b, k) in bases.iter().zip(exps) {
            c *= int_power(b, lows[k])?;
        }
        add_power(&mut power_terms, -c, bases);
    }
    power_terms.retain(|(c, _)| !c.is_zero());
    let degree: i64 = polynomial
        .iter()
        .filter(|(_, c)| !c.is_zero())
        .map(|(e, _)| *e)
        .max()
        .unwrap_or(0);
    let p: Vec<Int> = (0..=degree)
        .rev()
        .map(|e| polynomial.get(&e).cloned().unwrap_or(Int::ZERO))
        .collect();
    let d: usize = exps.len();
    if degree == 0 || power_terms.is_empty() {
        return Err(arithmetic_error(
            "no polynomial or no power after collecting the terms".to_string(),
        ));
    }
    let parameters: Vec<Basic> = if d == 1 {
        vec![parameter("t", unknowns, true)]
    } else {
        (0..d).map(|j| parameter(&format!("t_{}", j), unknowns, true)).collect()
    };
    let square: Option<CompletedSquare> = (degree == 2).then(|| CompletedSquare::new(&p, &power_terms));
    let one_product: Option<&CompletedSquare> = square
        .as_ref()
        .filter(|s| s.rhs.len() == 1 && s.rhs[0].1.iter().all(|b| !b.is_one()));
    let mut pairs: Pairs = Vec::new();
    if degree == 1 {
        pairs = linear_classes(&p[0], &p[1], &power_terms, &parameters)?;
    } else if let Some(square) = one_product {
        pairs = square_classes(square, &parameters)?;
    } else {
        let (classes, threshold, ties) = sieved_classes(&p, &power_terms, square.as_ref(), d)?;
        for &k in exps {
            for value in 0..threshold {
                result.extend(solve_fixed(terms, unknowns, bounds, k, lows[&k] + value)?);
            }
        }
        for tie in &ties {
            // in the exponents of the equation
            let (ka, kb): (usize, usize) = (exps[tie.a], exps[tie.b]);
            let moved: Tie = if tie.a == tie.b {
                Tie::fixed(ka, lows[&ka] + tie.a0)
            } else {
                Tie {
                    a: ka,
                    b: kb,
                    a0: lows[&ka] + tie.a0,
                    b0: lows[&kb] + tie.b0,
                    ..*tie
                }
            };
            result.extend(solve_on_tie(terms, unknowns, bounds, &moved)?);
        }
        if let Some(square) = &square {
            let problem = SquareProblem {
                p: &p,
                power_terms: &power_terms,
                square,
                parameter: &parameters[0],
            };
            for parity in &classes {
                pairs.extend(factored_class(&problem, parity)?);
            }
        }
    }
    for (y, exponents) in pairs {
        let mut values: Solution = vec![num(0); unknowns.len()];
        values[iy] = y;
        for (k, e) in exps.iter().zip(exponents) {
            values[*k] = expand_default(&add(&[num(lows[k]), e])?)?;
        }
        result.insert(values);
    }
    Ok(result)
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
    let places: Places = Places {
        i1,
        i2,
        ix,
        size: unknowns.len(),
        flip,
    };
    let mut form: [Rat; 3] = [Rat::ZERO, Rat::ZERO, Rat::ZERO];
    for term in terms.iter().filter(|t| t.bases[ix] == Rat::ONE) {
        form[term.degrees[i2] as usize] += &term.coefficient;
    }
    if rat_is_negative(&(&form[1] * &form[1] - rat(4, 1) * &form[0] * &form[2])) {
        return definite_form_and_power(&form, &r, &b, &(low, high), unknowns, &places);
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

/// The largest prime of the base at which the descent is checked
/// (`_DESCENT_PRIME`), and the largest square of the second unknown searched
/// for the representations (`_REPRESENTATION_SEARCH`).
const DESCENT_PRIME: i64 = 2000;
const REPRESENTATION_SEARCH: i64 = 10_000_000;

/// Whether `p**2` dividing `Q = a*x**2 + b*x*y + c*y**2` (a primitive form)
/// forces `p` to divide `x` and `y`: no zero `(x, y) != (0, 0)` modulo `p` lifts
/// to a zero modulo `p**2`. Up to a unit the zeros are `(1, y)` and `(0, 1)`; by
/// Taylor `Q(v + p w) = Q(v) + p grad Q(v).w (mod p**2)`, so a zero lifts
/// exactly when its gradient is nonzero modulo `p` or `Q(v) = 0 (mod p**2)`.
/// True for the primes which are inert, false for those which split; the
/// ramified ones depend on the form (`x**2 + y**2` at 2: yes) (`_descends`).
fn descends(form: &[Int; 3], p: i64) -> bool {
    let modulus: i64 = p * p;
    let [a, b, c]: [i64; 3] = [0, 1, 2].map(|i| residue(&form[i], modulus));
    std::iter::once((0, 1)).chain((0..p).map(|y| (1, y))).all(|(x, y)| {
        let value: i64 = a * x * x + b * x * y + c * y * y;
        value % p != 0 || (value % modulus != 0 && (2 * a * x + b * y) % p == 0 && (b * x + 2 * c * y) % p == 0)
    })
}

/// The integer `(x, y)` with `a*x**2 + b*x*y + c*y**2 = N` for a positive
/// definite form: `4 a Q = (2 a x + b y)**2 + D y**2`, `D = 4 a c - b**2`, bounds
/// `y` (`_representations`).
fn representations([a, b, c]: &[Int; 3], n: &Int) -> PolyResult<Vec<(Int, Int)>> {
    if is_negative(n) {
        return Ok(Vec::new());
    }
    let d: Int = int(4) * a * c - b * b;
    let scaled: Int = int(4) * a * n;
    let top: Int = div_floor(&scaled, &d);
    if top > int(REPRESENTATION_SEARCH) {
        return Err(not_implemented(
            "too many values to search for the representations by a form",
        ));
    }
    let size: i64 = small(&isqrt(&top))?;
    let double: Int = int(2) * a;
    let mut found: Vec<(Int, Int)> = Vec::new();
    for y in (-size..=size).map(int) {
        let square: Int = &scaled - &d * &y * &y;
        if is_negative(&square) {
            continue;
        }
        let root: Int = isqrt(&square);
        if &root * &root != square {
            continue;
        }
        // the positive root first, as the Python: the first element of a norm is taken for a prime
        let mut roots: Vec<Int> = vec![root.clone()];
        if !root.is_zero() {
            roots.push(-root);
        }
        for root in roots {
            let (x, remainder) = div_mod_floor(&(root - b * &y), &double);
            if remainder.is_zero() {
                found.push((x, y.clone()));
            }
        }
    }
    Ok(found)
}

/// The discriminants of the imaginary quadratic fields of class number one
/// (Heegner, Baker, Stark): their rings of integers have unique factorisation
/// (`_CLASS_NUMBER_ONE`).
const CLASS_NUMBER_ONE: [i64; 9] = [-3, -4, -7, -8, -11, -19, -43, -67, -163];

/// An element `x + y*omega` of `Z[omega]` (`_QuadraticInteger`).
type QuadraticInteger = (Int, Int);

/// The ring `Z[omega]`, `omega**2 = b*omega - c`, whose norm `N(x + y*omega) =
/// x**2 + b*x*y + c*y**2` is the principal form of discriminant `b**2 - 4*c`;
/// `sign = -1` when the given form is `x**2 - x*y + c*y**2` (`y` of the form is
/// `-y` here) (`_QuadraticOrder`).
struct QuadraticOrder {
    b: Int,
    c: Int,
    sign: i64,
}

impl QuadraticOrder {
    fn discriminant(&self) -> Int {
        &self.b * &self.b - int(4) * &self.c
    }

    fn product(&self, (x1, y1): &QuadraticInteger, (x2, y2): &QuadraticInteger) -> QuadraticInteger {
        (
            x1 * x2 - &self.c * y1 * y2,
            x1 * y2 + x2 * y1 + &self.b * y1 * y2,
        )
    }

    fn power(&self, u: &QuadraticInteger, k: i64) -> QuadraticInteger {
        (0..k).fold((Int::ONE, Int::ZERO), |result, _| self.product(&result, u))
    }

    fn conjugate(&self, (x, y): &QuadraticInteger) -> QuadraticInteger {
        (x + &self.b * y, -y)
    }

    /// The elements of norm `n`, units included.
    fn elements(&self, n: &Int) -> PolyResult<Vec<QuadraticInteger>> {
        representations(&[Int::ONE, self.b.clone(), self.c.clone()], n)
    }

    fn omega(&self) -> R {
        let root = |n: Int| -> R {
            let root: Basic = pow(&Basic::integer(n), &Basic::rational(Int::ONE, int(2))?)?;
            mul(&[Basic::imaginary_unit(), root])
        };
        if self.b.is_zero() {
            return root(self.c.clone());
        }
        mul(&[
            Basic::rational(Int::ONE, int(2))?,
            add(&[num(1), root(int(4) * &self.c - Int::ONE)?])?,
        ])
    }

    fn expr(&self, (x, y): &QuadraticInteger) -> R {
        add(&[
            Basic::integer(x.clone()),
            mul(&[Basic::integer(y.clone()), self.omega()?])?,
        ])
    }
}

/// The ring of integers of which the primitive positive definite form `a*x**2 +
/// b*x*y + c*y**2` is the norm form, when it is `x**2 + x*y + c*y**2` or `x**2 +
/// c*y**2` (or `x**2 - x*y + c*y**2`) and the field has class number one; `None`
/// otherwise (`_class_number_one_order`).
fn class_number_one_order([a, b, c]: &[Int; 3]) -> Option<QuadraticOrder> {
    if !a.is_one() || abs(b) > Int::ONE {
        return None;
    }
    let order = QuadraticOrder {
        b: abs(b),
        c: c.clone(),
        sign: if is_negative(b) { -1 } else { 1 },
    };
    let discriminant: Int = order.discriminant();
    CLASS_NUMBER_ONE
        .iter()
        .any(|d| int(*d) == discriminant)
        .then_some(order)
}

/// The prime `p` of `base` which splits in `field` when it is the only one, to
/// the first power, and the inert primes of `base` have even exponents; `None`
/// otherwise (`_split_shape`).
fn split_shape(field: &QuadraticOrder, base: &Int) -> PolyResult<Option<Int>> {
    let discriminant: Int = field.discriminant();
    let mut split: Vec<Int> = Vec::new();
    for (q, e) in factorint(base, None) {
        if mod_floor(&discriminant, &q).is_zero() {
            continue;
        }
        if !field.elements(&q)?.is_empty() {
            if e != 1 {
                return Ok(None);
            }
            split.push(q);
        } else if e % 2 != 0 {
            return Ok(None);
        }
    }
    Ok(if split.len() == 1 { split.pop() } else { None })
}

/// The families `(x, y, n)` of `Q(x, y) = r0*base**n`, `n >= 0`, `Q` the norm form
/// of `field` (unique factorisation) and `base` of the shape of [`split_shape`]
/// with the split prime `p = pi*conj(pi)`. `alpha = x + y*omega` has the norm
/// `r0*base**n`; its exponents at a ramified prime `theta` and at an inert `q` are
/// fixed by `n`, at `pi` and `conj(pi)` they are `a + b = n + v_p(r0)`, and the rest
/// is an element `g` of norm `r`, the part of `r0` prime to `base` (finitely many).
/// With `mu` the product of `theta**v_theta(base)` and `q**(v_q(base)/2)`, `Gamma`
/// that of `theta**v_theta(r0)` and `q**(v_q(r0)/2)`, and `rho = v_p(r0)`: `alpha =
/// g*Gamma*pi**rho*(pi*mu)**t_0*(conj(pi)*mu)**t_1` (`n = t_0 + t_1`), and for `a = j
/// < rho` `alpha = g*Gamma*pi**j*conj(pi)**(rho - j)*(conj(pi)*mu)**t_1` (`n =
/// t_1`). Then `y = (alpha - conj(alpha))/(omega - conj(omega))` and `x = alpha -
/// y*omega` (`_factorisation_families`).
fn factorisation_families(
    field: &QuadraticOrder,
    r0: &Int,
    base: &Int,
    unknowns: &[Basic],
) -> PolyResult<Vec<[Basic; 3]>> {
    let Some(p) = split_shape(field, base)? else {
        return Ok(Vec::new());
    };
    if *r0 <= Int::ZERO {
        return Ok(Vec::new());
    }
    let first_element = |n: &Int| -> PolyResult<QuadraticInteger> {
        let mut found: Vec<QuadraticInteger> = field.elements(n)?;
        if found.is_empty() {
            return Err(arithmetic_error(format!("no element of norm {}", n)));
        }
        Ok(found.swap_remove(0))
    };
    let discriminant: Int = field.discriminant();
    let pi: QuadraticInteger = first_element(&p)?;
    let pi_bar: QuadraticInteger = field.conjugate(&pi);
    let rho: i64 = valuation(r0, &p);
    let mut rest: Int = div_floor(r0, &int_power(&p, rho)?);
    let mut mu: QuadraticInteger = (Int::ONE, Int::ZERO);
    let mut gamma: QuadraticInteger = (Int::ONE, Int::ZERO);
    for (q, e) in factorint(base, None) {
        if q == p {
            continue;
        }
        let e: i64 = e as i64;
        let v: i64 = valuation(r0, &q);
        rest = div_floor(&rest, &int_power(&q, v)?);
        if mod_floor(&discriminant, &q).is_zero() {
            let theta: QuadraticInteger = first_element(&q)?;
            mu = field.product(&mu, &field.power(&theta, e));
            gamma = field.product(&gamma, &field.power(&theta, v));
        } else {
            if v % 2 != 0 {
                return Ok(Vec::new());
            }
            mu = field.product(&mu, &(int_power(&q, e / 2)?, Int::ZERO));
            gamma = field.product(&gamma, &(int_power(&q, v / 2)?, Int::ZERO));
        }
    }
    let s: Basic = parameter("t_0", unknowns, true);
    let t: Basic = parameter("t_1", unknowns, true);
    let (first, second) = (field.product(&pi, &mu), field.product(&pi_bar, &mu));
    let mut shapes: Vec<(QuadraticInteger, Vec<(QuadraticInteger, Basic)>, Basic)> = Vec::new();
    for g in field.elements(&rest)? {
        crate::timeout::check()?;
        let start: QuadraticInteger = field.product(&g, &gamma);
        shapes.push((
            field.product(&start, &field.power(&pi, rho)),
            vec![(first.clone(), s.clone()), (second.clone(), t.clone())],
            add(&[s.clone(), t.clone()])?,
        ));
        for j in 0..rho {
            let constant: QuadraticInteger = field.product(
                &start,
                &field.product(&field.power(&pi, j), &field.power(&pi_bar, rho - j)),
            );
            shapes.push((constant, vec![(second.clone(), t.clone())], t.clone()));
        }
    }
    let omega: Basic = field.omega()?;
    let omega_bar: Basic = field.expr(&field.conjugate(&(Int::ZERO, Int::ONE)))?;
    let root: Basic = pow(
        &add(&[omega.clone(), mul(&[num(-1), omega_bar.clone()])?])?,
        &num(-1),
    )?;
    let mut result: Vec<[Basic; 3]> = Vec::new();
    for (constant, factors, n) in shapes {
        let mut of_alpha: Vec<Basic> = vec![field.expr(&constant)?];
        let mut of_conjugate: Vec<Basic> = vec![field.expr(&field.conjugate(&constant))?];
        for (f, exponent) in &factors {
            of_alpha.push(pow(&field.expr(f)?, exponent)?);
            of_conjugate.push(pow(&field.expr(&field.conjugate(f))?, exponent)?);
        }
        let (alpha, alpha_bar) = (mul(&of_alpha)?, mul(&of_conjugate)?);
        let y: Basic = expand_default(&mul(&[
            root.clone(),
            add(&[alpha.clone(), mul(&[num(-1), alpha_bar.clone()])?])?,
        ])?)?;
        let x: Basic = expand_default(&mul(&[
            root.clone(),
            add(&[
                mul(&[alpha_bar, omega.clone()])?,
                mul(&[num(-1), alpha, omega_bar.clone()])?,
            ])?,
        ])?)?;
        result.push([x, expand_default(&mul(&[num(field.sign), y])?)?, n]);
    }
    Ok(result)
}

/// `Q(x1, x2) = r*B**n` for a positive or negative definite binary quadratic
/// form `Q` and an integer `B >= 2` (`x**2 + y**2 = 2**n`). When `p**2 | Q(x1,
/// x2)` forces `p | x1, x2` at every prime `p` of `B` ([`descends`]: the primes
/// of `B` are inert or suitably ramified for `Q`), every solution with `n >= 2`
/// is `B` times one with `n - 2`: the solutions are the families `B**t*(x0,
/// y0)`, `n = n0 + 2 t`, over the finitely many representations `Q(x0, y0) = r
/// B**n0` with `n0` the two least exponents, and the points of the negative `n`
/// for which `r B**n` is an integer. When a prime splits (`x**2 + y**2 = 5**n` has
/// more and more solutions) and `Q` is the norm form of the ring of integers of an
/// imaginary quadratic field of class number one (`x**2 + y**2`, `x**2 + 2*y**2`,
/// `x**2 + x*y + y**2`, ...), unique factorisation gives the families `x + y*omega =
/// g*(pi*mu)**t_0*(conj(pi)*mu)**t_1` ([`factorisation_families`]) for one split
/// prime to the first power; `NotImplementedError` for the other split cases
/// (`_definite_form_and_power`).
fn definite_form_and_power(
    form: &[Rat; 3],
    r: &Rat,
    b: &Rat,
    bounds: &Bounds,
    unknowns: &[Basic],
    places: &Places,
) -> PolyResult<Solutions> {
    let (low, high): Bounds = *bounds;
    if !rat_is_integer(b) {
        return Err(not_implemented("a definite form equal to a power of a rational number"));
    }
    let base: Int = numer(b);
    let scale: Int = form.iter().fold(Int::ONE, |s, v| lcm(&s, &denom(v)));
    // the form a*x1**2 + b*x1*x2 + c*x2**2, primitive with a > 0
    let integral: [Int; 3] = [0, 1, 2].map(|i| numer(&form[i]) * (&scale / denom(&form[i])));
    let mut content: Int = gcd(&gcd(&integral[0], &integral[1]), &integral[2]);
    if is_negative(&integral[0]) {
        content = -content;
    }
    let form: [Int; 3] = integral.map(|v| div_floor(&v, &content));
    let rho: Rat = r * rat_from_parts(scale, content);
    let descent: bool = factorint(&base, None).keys().all(|p| match i64::try_from(p) {
        Ok(p) if p <= DESCENT_PRIME => descends(&form, p),
        _ => false,
    });
    let mut field: Option<QuadraticOrder> = None;
    if !descent {
        let splits = || not_implemented("a definite form equal to a power of a prime which splits");
        let order: QuadraticOrder = class_number_one_order(&form).ok_or_else(splits)?;
        split_shape(&order, &base)?.ok_or_else(splits)?;
        field = Some(order);
    }
    let mut solutions: Solutions = Solutions::new();
    if factorint(&denom(&rho), None)
        .keys()
        .any(|p| !mod_floor(&base, p).is_zero())
    {
        return Ok(solutions);
    }
    let big_base: Rat = rat_from_int(&base);
    let value = |n: i64| -> Rat { &rho * rat_power(&big_base, n) };
    let points = |n: i64, solutions: &mut Solutions| -> PolyResult<()> {
        crate::timeout::check()?;
        let n_value: Rat = value(n);
        if rat_is_integer(&n_value) {
            for (x0, y0) in representations(&form, &numer(&n_value))? {
                solutions.insert(places.solution(&Basic::integer(x0), &Basic::integer(y0), &num(n))?);
            }
        }
        Ok(())
    };
    // the least n at which rho*B**n is an integer
    let mut start: i64 = 0;
    while !rat_is_integer(&value(start)) {
        start += 1;
    }
    let mut n: i64 = start - 1;
    while rat_is_integer(&value(n)) {
        if in_bounds(n, bounds) {
            points(n, &mut solutions)?;
        }
        n -= 1;
    }
    if let Some(high) = high {
        let first: i64 = start.max(low.unwrap_or(start));
        if high - first > FINITE_RANGE {
            return Err(not_implemented("a wide finite range of an exponent"));
        }
        for n in first..=high {
            points(n, &mut solutions)?;
        }
        return Ok(solutions);
    }
    if let Some(field) = &field {
        let first: i64 = start.max(low.unwrap_or(start));
        for [v1, v2, n] in factorisation_families(field, &numer(&value(first)), &base, unknowns)? {
            solutions.insert(places.solution(&v1, &v2, &add(&[num(first), n])?)?);
        }
        return Ok(solutions);
    }
    let t: Basic = parameter("t", unknowns, true);
    for n0 in [start, start + 1] {
        let shift: i64 = match low {
            Some(low) if n0 < low => ceil_div(low - n0, 2),
            _ => 0,
        };
        for (x0, y0) in representations(&form, &numer(&value(n0)))? {
            let m: Basic = add(&[t.clone(), num(shift)])?;
            let factor: Basic = pow(&Basic::integer(base.clone()), &m)?;
            solutions.insert(places.solution(
                &mul(&[Basic::integer(x0), factor.clone()])?,
                &mul(&[Basic::integer(y0), factor])?,
                &progression(n0, 2, &m)?,
            )?);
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

    #[test]
    fn descents() {
        // 2 is ramified for x**2 + y**2, 3 inert, 5 splits; 3 is ramified for the Eisenstein norm
        let gauss: [Int; 3] = [1, 0, 1].map(int);
        assert!(descends(&gauss, 2) && descends(&gauss, 3) && !descends(&gauss, 5));
        assert!(descends(&[1, 1, 1].map(int), 3) && !descends(&[1, 1, 1].map(int), 7));
        assert_eq!(representations(&gauss, &int(25)).unwrap().len(), 12);
        assert_eq!(representations(&gauss, &int(0)).unwrap(), vec![(int(0), int(0))]);
    }

    #[test]
    fn ties_of_valuations() {
        // x = z for 2**x + 2**z = y**2: the class of odd x and z is left with the tie
        let rhs: Vec<PowerTerm> = vec![(int(1), vec![int(2), int(1)]), (int(1), vec![int(1), int(2)])];
        let (excluded, ties) = valuation_classes(&rhs, 2, &int(2)).unwrap().unwrap();
        assert_eq!(excluded, BTreeSet::from([vec![1, 1]]));
        assert_eq!(ties.len(), 1);
        assert_eq!((ties[0].alpha, ties[0].beta), (1, 1));
        assert_eq!(ties[0].a0, ties[0].b0);
        // 2 + 4*n_a = 3*n_b
        let tie: Tie = Tie::line(0, 2, 4, 1, 0, 3).unwrap().unwrap();
        for t in -3..4 {
            assert_eq!(2 + 4 * (tie.a0 + tie.alpha * t), 3 * (tie.b0 + tie.beta * t));
        }
        assert_eq!(Tie::line(0, 1, 4, 1, 0, 2).unwrap(), None);
    }

    #[test]
    fn values_of_a_polynomial() {
        // the squares modulo 8
        let squares: Vec<bool> = polynomial_values(&[1, 0, 0].map(int), 8);
        let values: Vec<usize> = (0..8).filter(|v| squares[*v]).collect();
        assert_eq!(values, vec![0, 1, 4]);
    }

    /// `z**2 - 1` with the primes 2, 3, 5: 2 divides both factors at most once, 3 and
    /// 5 one of them only.
    #[test]
    fn cases_of_coprime_factors() {
        let primes: Vec<Int> = [2, 3, 5].map(int).to_vec();
        assert_eq!(
            coprime_cases(&primes, &int(1), &[1, 1, 1].map(int), &[]).len(),
            16
        );
    }

    /// `5 = (1 + 2*I)*(1 - 2*I)` splits in `Z[I]`, `65` has two primes which split
    /// and `25` a square; `x**2 + 3*y**2` is the norm form of no maximal order.
    #[test]
    fn split_primes() {
        let gauss: QuadraticOrder = class_number_one_order(&[1, 0, 1].map(int)).unwrap();
        for (base, prime) in [(5, Some(5)), (10, Some(5)), (45, Some(5)), (15, None), (65, None), (25, None)] {
            assert_eq!(split_shape(&gauss, &int(base)).unwrap(), prime.map(int), "{}", base);
        }
        assert!(class_number_one_order(&[1, 0, 3].map(int)).is_none());
        assert_eq!(class_number_one_order(&[1, -1, 1].map(int)).unwrap().sign, -1);
    }
}
