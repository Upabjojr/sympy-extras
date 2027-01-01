//! Port of `sympy_extras/solvers/inequalities_floor.py`: inequalities and
//! equations in one real unknown with `floor`, `ceiling`, `frac` and `Mod`.
//!
//! `ceiling(u)` is `-floor(-u)`, `frac(u)` is `u - floor(u)` and `Mod(u, c)`
//! (`c` a real constant other than 0) is `u - c*floor(u/c)`, so that only
//! `floor` is left. Two methods follow.
//!
//! **One floor of any argument, the unknown nowhere else.** With `n =
//! floor(g(x))` the formula is a formula `F(n)` in an integer; its solutions
//! over the integers are ranges `m1 <= n <= m2`, and the solutions in `x` are
//! those of `m1 <= g(x) < m2 + 1`: `floor(x)**2 - 3*floor(x) + 2 <= 0` is `[1,
//! 3)`, `floor(log(x)) = 0` is `[1, E)`.
//!
//! **Floors of linear arguments `p*x + q` (`p`, `q` rational), the unknown
//! anywhere.** The points where one of the floors jumps, `x = (m - q)/p` for
//! the integers `m`, repeat with the period `P`, the least common multiple of
//! the `1/|p|`. Writing `x = x0 + n*P + s` with an integer `n` and `0 <= s < P`
//! (`x0` the first jump), each floor is `k*n` plus a constant on each *cell* of
//! `[0, P)`: the jumps themselves and the open intervals between them (`k =
//! p*P` is an integer). On each cell the formula becomes a formula in `s` alone
//! (it holds on the same part of the cell for every `n`: a periodic set,
//! written with the remainder, `Contains(Mod(x, P), S)`), in `n` alone (solved
//! over the integers: whole cells for ranges of `n`), or in both, which is
//! solved for each `n` when the `n` for which it has solutions are bounded
//! (found by the cylindrical description of the formula in `(n, s)`). The cells
//! with the same ranges of `n` are put together, so that whole periods become
//! intervals: `floor(x) >= 2` is `[2, oo)`, `floor(x) > x/2` is `[1, oo)`.
//!
//! The answer is exact: every step is an equivalence, and a cell whose formula
//! is not solved, or whose solutions in `n` are neither ranges nor bounded,
//! makes the whole refused (`None`). Parameters are not handled.
//!
//! References: the decomposition of the line by the jumps of the floors is the
//! method of the floor-function chapters of the competition literature (for
//! example A. Engel, *Problem-Solving Strategies*, Springer 1998, chapter 6),
//! here with the period of all the jumps so that infinitely many cells are
//! finitely many classes.

// the nodes are immutable: their cached facts do not change the order
#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use super::inequalities::{solution_set, unsolved};
use super::inequalities_integers::{integer_ranges, IntegerRange};
use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::function::{derivative, expand_default as expand, xreplace_evaluated};
use crate::core::logic::{and_, false_, not_, or_, truth, true_};
use crate::core::mul::{div, mul, neg};
use crate::core::relational::{evaluate_relation, ge, gt, lt};
use crate::error::PolyResult;
use crate::functions::elementary::integers::floor;
use crate::numbers::{denom, gcd, numer, rat_ceil, rat_floor, rat_from_int, rat_from_parts, rat_is_negative, recip, Int, Rat};
use crate::sets::conditionset::condition_set;
use crate::sets::sets::{
    contains_node, empty_set, finite_set, intersection, interval, interval_node, interval_parts, reals, union,
};

type R = PolyResult<Basic>;

/// The most cells in a period (`_MAX_CELLS`).
const MAX_CELLS: usize = 200;
/// The most values of `n` listed (`_MAX_LISTED`).
const MAX_LISTED: i64 = 200;

fn integers() -> Basic {
    Basic::atom(Head::Integers)
}

/// Whether the node is `floor`, `ceiling`, `frac` or `Mod` of something
/// (`_ROUNDING`).
pub(super) fn is_rounding(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(Function::Floor | Function::Ceiling | Function::Frac | Function::Mod)
    )
}

fn is_empty_node(s: &Basic) -> bool {
    matches!(s.head(), Head::EmptySet)
}

/// `_relations_only`.
fn relations_only(b: &Basic) -> bool {
    match b.head() {
        Head::Relational(_) | Head::BooleanTrue | Head::BooleanFalse => true,
        Head::And | Head::Or | Head::Not => b.args().iter().all(relations_only),
        _ => false,
    }
}

/// The formula with `ceiling`, `frac` and `Mod` written with `floor`; `None`
/// when a rounding function holds another one, or a modulus is not a real
/// constant other than 0 (`_with_floors`).
fn with_floors(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in formula.atoms(Some(&is_rounding)) {
        if !atom.has(x) {
            continue;
        }
        let arguments: &[Basic] = atom.args();
        if arguments
            .iter()
            .any(|a| a.has(x) && a.preorder().iter().any(is_rounding))
        {
            return Ok(None);
        }
        let u: &Basic = &arguments[0];
        let replaced: Basic = match atom.head() {
            Head::Function(Function::Floor) => continue,
            Head::Function(Function::Ceiling) => neg(&floor(&neg(u)?)?)?,
            Head::Function(Function::Frac) => sub(u, &floor(u)?)?,
            _ => {
                let c: &Basic = &arguments[1];
                if !c.free_symbols().is_empty()
                    || !crate::core::expr::is_true(c, Predicate::real)
                    || !crate::core::expr::is_false(c, Predicate::zero)
                {
                    return Ok(None);
                }
                sub(u, &mul(&[c.clone(), floor(&div(u, c)?)?])?)?
            }
        };
        rule.insert(atom, replaced);
    }
    if rule.is_empty() {
        return Ok(Some(formula.clone()));
    }
    xreplace_evaluated(formula, &rule).map(Some)
}

/// The floors with the unknown, in the order of their texts (`_floors_of`).
fn floors_of(formula: &Basic, x: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = formula.atoms(Some(&|a: &Basic| a.is_function(Function::Floor)));
    found.retain(|a| a.has(x));
    found.sort_by_cached_key(|a| a.to_string());
    found
}

/// The solutions of a formula in one unknown when they are a plain set, `None`
/// for a `ConditionSet` or an error (`_solve`).
fn solve(formula: &Basic, v: &Basic, domain: &Basic) -> PolyResult<Option<Basic>> {
    Ok(solution_set(formula, v, domain)?.filter(|found| !super::inequalities::has_condition_set(found)))
}

/// The unknown only in `floor(g(x))`: the integer solutions `n` of the formula
/// in `n`, as ranges, and `m1 <= g(x) < m2 + 1` (`_by_one_floor`).
fn by_one_floor(formula: &Basic, x: &Basic, atom: &Basic) -> PolyResult<Option<Basic>> {
    let n: Basic = crate::core::symbol::Dummy::new("n", &[]).0;
    let reduced: Basic = xreplace_evaluated(formula, &HashMap::from([(atom.clone(), n.clone())]))?;
    if reduced.has(x) {
        return Ok(None);
    }
    let values: Option<Basic> = if reduced.free_symbols().contains(&n) {
        solve(&reduced, &n, &integers())?
    } else {
        truth(&reduced).map(|holds| if holds { integers() } else { empty_set() })
    };
    let Some(values) = values else { return Ok(None) };
    let Some(ranges) = integer_ranges(&values)? else {
        return Ok(None);
    };
    let g: &Basic = &atom.args()[0];
    let mut pieces: Vec<Basic> = Vec::new();
    for (low, high) in ranges {
        let mut bounds: Vec<Basic> = Vec::new();
        if let Some(low) = low {
            bounds.push(ge(g, &Basic::integer(low))?);
        }
        if let Some(high) = high {
            bounds.push(lt(g, &Basic::integer(high + Int::ONE))?);
        }
        if bounds.is_empty() {
            // (every integer: where g is a real number)
            bounds.push(lt(g, &Basic::oo())?);
        }
        let Some(found) = solve(&and_(&bounds), x, &reals())? else {
            return Ok(None);
        };
        pieces.push(found);
    }
    union(&pieces).map(Some)
}

/// The value of a rational number (`Rational`, not a float).
fn rational(e: &Basic) -> Option<Rat> {
    match e.head() {
        Head::Rational { value, .. } => Some(value.clone()),
        _ => None,
    }
}

/// `p*x + q`, the argument of a floor.
struct Line {
    p: Rat,
    q: Rat,
}

/// `(p, q)` with `g = p*x + q`, both rational, `p` not 0 (`_linear`).
fn linear(g: &Basic, x: &Basic) -> PolyResult<Option<Line>> {
    let slope: Basic = derivative(g, x)?;
    let Some(p) = rational(&slope).filter(|p| !p.is_zero()) else {
        return Ok(None);
    };
    let constant: Basic = expand(&sub(g, &mul(&[slope, x.clone()])?)?)?;
    Ok(rational(&constant).map(|q| Line { p, q }))
}

/// The least common multiple of the `1/|p|`: of fractions `a/b` in lowest
/// terms, `lcm(a)/gcd(b)` (`_period`).
fn common_period(lines: &[Line]) -> Rat {
    let (mut numerator, mut denominator): (Int, Int) = (Int::ONE, Int::ZERO);
    for line in lines {
        let inverse: Rat = recip(&line.p);
        let t: Rat = if rat_is_negative(&inverse) { -inverse } else { inverse };
        let common: Int = gcd(&numerator, &numer(&t));
        numerator = numerator * numer(&t) / common;
        denominator = gcd(&denominator, &denom(&t));
    }
    rat_from_parts(numerator, denominator)
}

/// A cell of the period: a jump `{c}` (`end` is `None`) or the open interval `(c,
/// end)`, in the coordinate `s` from the first jump (`_Cell`).
struct Cell {
    start: Rat,
    end: Option<Rat>,
}

impl Cell {
    fn sample(&self) -> Rat {
        match &self.end {
            None => self.start.clone(),
            Some(end) => (&self.start + end) / Rat::from(2),
        }
    }

    fn as_set(&self) -> Basic {
        let start: Basic = Basic::from_rational(self.start.clone());
        match &self.end {
            None => finite_set(&[start]),
            Some(end) => interval_node(&start, &Basic::from_rational(end.clone()), true, true),
        }
    }
}

/// The open interval `(start, end)` as a condition on `s` (`_Cell.region`).
fn region(start: &Rat, end: &Rat, s: &Basic) -> R {
    Ok(and_(&[
        gt(s, &Basic::from_rational(start.clone()))?,
        lt(s, &Basic::from_rational(end.clone()))?,
    ]))
}

/// `_cells`.
fn cells(jumps: &[Rat], period: &Rat) -> Vec<Cell> {
    let mut found: Vec<Cell> = Vec::new();
    for (i, c) in jumps.iter().enumerate() {
        found.push(Cell {
            start: c.clone(),
            end: None,
        });
        found.push(Cell {
            start: c.clone(),
            end: Some(jumps.get(i + 1).unwrap_or(period).clone()),
        });
    }
    found
}

/// What a cell gives: for each range of `n`, the part of the cell (in `s`) which
/// is a solution (`_Parts`).
type Parts = Vec<(IntegerRange, Basic)>;

/// `_cell_parts`.
fn cell_parts(formula: &Basic, cell: &Cell, n: &Basic, s: &Basic) -> PolyResult<Option<Parts>> {
    let mut formula: Basic = formula.clone();
    let mut inside: Basic = true_();
    match &cell.end {
        None => {
            let at: HashMap<Basic, Basic> = HashMap::from([(s.clone(), Basic::from_rational(cell.start.clone()))]);
            formula = xreplace_evaluated(&formula, &at)?;
        }
        Some(end) => inside = region(&cell.start, end, s)?,
    }
    let (has_n, has_s): (bool, bool) = (formula.has(n), formula.has(s));
    if !has_n && !has_s {
        return Ok(truth(&formula).map(|holds| {
            if holds {
                vec![((None, None), cell.as_set())]
            } else {
                Vec::new()
            }
        }));
    }
    if !has_n {
        let Some(found) = solve(&and_(&[formula, inside]), s, &reals())? else {
            return Ok(None);
        };
        return Ok(Some(if is_empty_node(&found) {
            Vec::new()
        } else {
            vec![((None, None), found)]
        }));
    }
    if !has_s {
        let Some(values) = solve(&formula, n, &integers())? else {
            return Ok(None);
        };
        let whole: Basic = cell.as_set();
        return Ok(integer_ranges(&values)?
            .map(|ranges| ranges.into_iter().map(|r| (r, whole.clone())).collect()));
    }
    mixed_parts(&formula, &inside, n, s)
}

/// The formula in both `n` and `s` on an open cell (`inside`, as a condition on
/// `s`), by its cylindrical description in `(n, s)`
/// ([`crate::assumptions::solve::solve`] in two unknowns): each piece bounds `n`
/// by numbers and `s` by functions of `n`. Where the bounds of `s` do not hold
/// `n`, the part of the cell is the same for each integer `n` of the piece;
/// otherwise each integer `n` is solved on its own, which needs them to be
/// finitely many (`_mixed_parts`).
fn mixed_parts(formula: &Basic, inside: &Basic, n: &Basic, s: &Basic) -> PolyResult<Option<Parts>> {
    let described: Basic = match crate::assumptions::solve::solve(
        &[and_(&[formula.clone(), inside.clone()])],
        Some(&[n.clone(), s.clone()]),
        &[],
        Some(&reals()),
        false,
    ) {
        Ok(described) => described,
        Err(e) if unsolved(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if is_empty_node(&described) {
        return Ok(Some(Vec::new()));
    }
    if !matches!(described.head(), Head::ConditionSet) {
        return Ok(None);
    }
    let condition: &Basic = &described.args()[1];
    let pieces: Vec<Basic> = if matches!(condition.head(), Head::Or) {
        condition.args().to_vec()
    } else {
        vec![condition.clone()]
    };
    let only_n: BTreeSet<Basic> = BTreeSet::from([n.clone()]);
    let mut parts: Parts = Vec::new();
    let mut listed: Int = Int::ZERO;
    for piece in pieces {
        let conjuncts: Vec<Basic> = if matches!(piece.head(), Head::And) {
            piece.args().to_vec()
        } else {
            vec![piece]
        };
        let (on_n, mut on_s): (Vec<Basic>, Vec<Basic>) =
            conjuncts.into_iter().partition(|c| c.free_symbols() == only_n);
        let values: Option<Basic> = if on_n.is_empty() {
            Some(integers())
        } else {
            solve(&and_(&on_n), n, &integers())?
        };
        let Some(values) = values else { return Ok(None) };
        let Some(ranges) = integer_ranges(&values)? else {
            return Ok(None);
        };
        on_s.push(inside.clone());
        let bounds: Basic = and_(&on_s);
        if !bounds.has(n) {
            let Some(found) = solve(&bounds, s, &reals())? else {
                return Ok(None);
            };
            if !is_empty_node(&found) {
                parts.extend(ranges.into_iter().map(|r| (r, found.clone())));
            }
            continue;
        }
        for range in ranges {
            let (Some(low), Some(high)) = range else {
                return Ok(None);
            };
            listed += &high - &low + Int::ONE;
            if listed > Int::from(MAX_LISTED) {
                return Ok(None);
            }
            let mut k: Int = low;
            while k <= high {
                let at: HashMap<Basic, Basic> = HashMap::from([(n.clone(), Basic::integer(k.clone()))]);
                let Some(found) = solve(&xreplace_evaluated(&bounds, &at)?, s, &reals())? else {
                    return Ok(None);
                };
                if !is_empty_node(&found) {
                    parts.push(((Some(k.clone()), Some(k.clone())), found));
                }
                k += Int::ONE;
            }
        }
    }
    Ok(Some(parts))
}

/// `s + offset` for a union of intervals and finite sets (`_translated`).
fn translated(s: &Basic, offset: &Basic) -> PolyResult<Option<Basic>> {
    let moved = |e: &Basic| add(&[e.clone(), offset.clone()]);
    match s.head() {
        Head::EmptySet => Ok(Some(s.clone())),
        Head::Interval | Head::Reals => {
            let (start, end, left_open, right_open) = interval_parts(s);
            interval(&moved(&start)?, &moved(&end)?, left_open, right_open).map(Some)
        }
        Head::FiniteSet => {
            let elements: Vec<Basic> = s.args().iter().map(moved).collect::<PolyResult<_>>()?;
            Ok(Some(finite_set(&elements)))
        }
        Head::Union => {
            let mut parts: Vec<Basic> = Vec::new();
            for a in s.args() {
                let Some(part) = translated(a, offset)? else {
                    return Ok(None);
                };
                parts.push(part);
            }
            union(&parts).map(Some)
        }
        _ => Ok(None),
    }
}

/// The period `[0, P)`.
fn window(period: &Rat) -> Basic {
    interval_node(&Basic::zero(), &Basic::from_rational(period.clone()), false, true)
}

/// `Mod(x - shift, P)` in `part` (a subset of `[0, P)`) as a condition on `Mod(x,
/// P)`: `part + shift` brought back into `[0, P)` (`_modular_condition`).
fn modular_condition(x: &Basic, part: &Basic, shift: &Rat, period: &Rat) -> PolyResult<Option<Basic>> {
    let moved: Option<Basic> = translated(part, &Basic::from_rational(shift.clone()))?;
    let back: Option<Basic> = translated(part, &Basic::from_rational(shift - period))?;
    let (Some(moved), Some(back)) = (moved, back) else {
        return Ok(None);
    };
    let window: Basic = window(period);
    let inside: Basic = union(&[
        intersection(&[moved, window.clone()])?,
        intersection(&[back, window.clone()])?,
    ])?;
    if inside == window {
        return Ok(Some(true_()));
    }
    if is_empty_node(&inside) {
        return Ok(Some(false_()));
    }
    let remainder: Basic = Basic::new(
        Head::Function(Function::Mod),
        vec![x.clone(), Basic::from_rational(period.clone())],
    );
    Ok(Some(contains_node(&remainder, &inside)))
}

/// `_contains_range`.
fn contains_range(outer: &IntegerRange, inner: &IntegerRange) -> bool {
    let below: bool = match (&outer.0, &inner.0) {
        (None, _) => true,
        (Some(a), Some(b)) => a <= b,
        (Some(_), None) => false,
    };
    let above: bool = match (&outer.1, &inner.1) {
        (None, _) => true,
        (Some(a), Some(b)) => b <= a,
        (Some(_), None) => false,
    };
    below && above
}

/// The parts on a common partition of the integers: the ranges cut at every end
/// of a range of a part, the parts of each piece put together, and the
/// consecutive pieces with the same parts joined again (`_elementary`).
fn elementary(parts: &Parts) -> PolyResult<Parts> {
    let mut cuts: BTreeSet<Int> = BTreeSet::new();
    for ((low, high), _) in parts {
        cuts.extend(low.clone());
        cuts.extend(high.as_ref().map(|h| h + Int::ONE));
    }
    let mut pieces: Vec<IntegerRange> = Vec::new();
    let mut start: Option<Int> = None;
    for cut in cuts {
        pieces.push((start, Some(&cut - Int::ONE)));
        start = Some(cut);
    }
    pieces.push((start, None));
    let mut joined: Parts = Vec::new();
    for piece in pieces {
        let there: Vec<Basic> = parts
            .iter()
            .filter(|(r, _)| contains_range(r, &piece))
            .map(|(_, p)| p.clone())
            .collect();
        let part: Basic = union(&there)?;
        if is_empty_node(&part) {
            continue;
        }
        if let Some(((_, last_high), last_part)) = joined.last_mut() {
            let adjacent: bool = matches!((last_high.as_ref(), &piece.0), (Some(h), Some(l)) if h + Int::ONE == *l);
            if adjacent && *last_part == part {
                *last_high = piece.1;
                continue;
            }
        }
        joined.push((piece, part));
    }
    Ok(joined)
}

/// The solutions in `x` from the parts of every cell, on a common partition of
/// the ranges of `n`: whole periods as intervals, a bounded range listed, an
/// unbounded one as a condition on `Mod(x, P)` (`_assembled`).
fn assembled(x: &Basic, parts: &Parts, shift: &Rat, period: &Rat) -> PolyResult<Option<Basic>> {
    // the start of the period n = k
    let start_of = |k: &Int| -> Basic { Basic::from_rational(shift + rat_from_int(k) * period) };
    let whole: Basic = window(period);
    let mut pieces: Vec<Basic> = Vec::new();
    for ((low, high), part) in elementary(parts)? {
        let start: Basic = low.as_ref().map_or_else(Basic::negative_oo, start_of);
        let end: Basic = high.as_ref().map_or_else(Basic::oo, |h| start_of(&(h + Int::ONE)));
        if part == whole {
            pieces.push(interval(&start, &end, low.is_none(), true)?);
            continue;
        }
        if let (Some(low), Some(high)) = (&low, &high) {
            if high - low < Int::from(MAX_LISTED) {
                let mut k: Int = low.clone();
                while k <= *high {
                    let Some(moved) = translated(&part, &start_of(&k))? else {
                        return Ok(None);
                    };
                    pieces.push(moved);
                    k += Int::ONE;
                }
                continue;
            }
        }
        let Some(condition) = modular_condition(x, &part, shift, period)? else {
            return Ok(None);
        };
        let base: Basic = if low.is_none() && high.is_none() {
            reals()
        } else {
            interval(&start, &end, low.is_none(), true)?
        };
        pieces.push(condition_set(x, &condition, &base)?);
    }
    union(&pieces).map(Some)
}

/// Each relation as `lhs - rhs op 0` with the difference expanded (`n` cancels in
/// `n > n + s - 1/3`), beside the conditions of definition which the difference
/// lost (`_normalized`).
fn normalized(formula: &Basic, symbols: &BTreeSet<Basic>) -> R {
    match formula.head() {
        Head::And | Head::Or => {
            let parts: Vec<Basic> = formula
                .args()
                .iter()
                .map(|a| normalized(a, symbols))
                .collect::<PolyResult<_>>()?;
            Ok(if matches!(formula.head(), Head::And) {
                and_(&parts)
            } else {
                or_(&parts)
            })
        }
        Head::Not => Ok(not_(&normalized(&formula.args()[0], symbols)?)),
        Head::Relational(op) => {
            let op: RelOp = *op;
            let difference: Basic = expand(&sub(&formula.args()[0], &formula.args()[1])?)?;
            let mut parts: Vec<Basic> = vec![evaluate_relation(op, &difference, &Basic::zero())?];
            parts.extend(super::domainrule::lost_conditions(formula, symbols)?);
            Ok(and_(&parts))
        }
        _ => Ok(formula.clone()),
    }
}

/// `_by_cells`.
fn by_cells(formula: &Basic, x: &Basic, atoms: &[Basic]) -> PolyResult<Option<Basic>> {
    let mut lines: Vec<Line> = Vec::new();
    for atom in atoms {
        let Some(line) = linear(&atom.args()[0], x)? else {
            return Ok(None);
        };
        lines.push(line);
    }
    let period: Rat = common_period(&lines);
    let mut jumps: BTreeSet<Rat> = BTreeSet::new();
    for Line { p, q } in &lines {
        // the m with 0 <= (m - q)/p < P: m between q and q + p*P
        let other: Rat = q + p * &period;
        let (low, high): (&Rat, &Rat) = if *q <= other { (q, &other) } else { (&other, q) };
        let last: Int = rat_ceil(high);
        let mut m: Int = rat_ceil(low);
        while m <= last {
            let point: Rat = (rat_from_int(&m) - q) / p;
            if !rat_is_negative(&point) && point < period {
                jumps.insert(point);
            }
            // (looked at here and not after the line only: the jumps of a steep line are many)
            if jumps.len() > MAX_CELLS {
                return Ok(None);
            }
            m += Int::ONE;
        }
    }
    let Some(shift) = jumps.iter().next().cloned() else {
        return Ok(None);
    };
    let relative: Vec<Rat> = jumps.iter().map(|c| c - &shift).collect();
    let n: Basic = crate::core::symbol::Dummy::new("n", &[]).0;
    let s: Basic = crate::core::symbol::Dummy::new("s", &[(Predicate::real, true)]).0;
    let coordinates: BTreeSet<Basic> = BTreeSet::from([n.clone(), s.clone()]);
    let on_cell: Basic = add(&[
        Basic::from_rational(shift.clone()),
        mul(&[Basic::from_rational(period.clone()), n.clone()])?,
        s.clone(),
    ])?;
    let mut parts: Parts = Vec::new();
    for cell in cells(&relative, &period) {
        let at: Rat = &shift + cell.sample();
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for (atom, Line { p, q }) in atoms.iter().zip(&lines) {
            // (an integer: P is a multiple of 1/|p|)
            let k: Basic = Basic::from_rational(p * &period);
            let constant: Basic = Basic::integer(rat_floor(&(p * &at + q)));
            rule.insert(atom.clone(), add(&[constant, mul(&[k, n.clone()])?])?);
        }
        let there: Basic = xreplace_evaluated(formula, &rule)?;
        let there: Basic = xreplace_evaluated(&there, &HashMap::from([(x.clone(), on_cell.clone())]))?;
        let there: Basic = normalized(&there, &coordinates)?;
        let Some(found) = cell_parts(&there, &cell, &n, &s)? else {
            return Ok(None);
        };
        parts.extend(found);
    }
    assembled(x, &parts, &shift, &period)
}

/// The real solutions of a formula in one unknown `x` with `floor`, `ceiling`,
/// `frac` or `Mod` of it, `None` when the formula has none of them, has
/// parameters, or is not solved (see the module documentation for the methods).
///
/// Periodic solutions are written with the remainder, as the periodic
/// inequalities of [`crate::assumptions::solve::solve`] are (`Contains(Mod(x,
/// 2*pi), ...)` for `sin(x) > 1/2`): `x - floor(x) < 1/2` is `ConditionSet(x,
/// Contains(Mod(x, 1), Interval.Ropen(0, 1/2)), Reals)`
/// (`solve_floor_relations`).
pub fn solve_floor_relations(formula: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !formula.preorder().iter().any(is_rounding)
        || !formula.free_symbols().iter().eq([x])
        || !relations_only(formula)
    {
        return Ok(None);
    }
    let Some(written) = with_floors(formula, x)? else {
        return Ok(None);
    };
    let atoms: Vec<Basic> = floors_of(&written, x);
    if atoms.is_empty() {
        return Ok(None);
    }
    if let [atom] = atoms.as_slice() {
        let found: Option<Basic> = by_one_floor(&written, x, atom)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    by_cells(&written, x, &atoms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn line(p: Rat) -> Line {
        Line { p, q: Rat::ZERO }
    }

    #[test]
    fn periods_of_the_jumps() {
        assert_eq!(common_period(&[line(rat(1, 3)), line(rat(1, 2))]), rat(6, 1));
        assert_eq!(common_period(&[line(rat(-2, 3))]), rat(3, 2));
        assert_eq!(common_period(&[line(rat(2, 1)), line(rat(1, 1))]), rat(1, 1));
    }

    #[test]
    fn parts_on_a_common_partition() {
        let int = |k: i64| Some(Int::from(k));
        let (a, b): (Basic, Basic) = (finite_set(&[Basic::zero()]), finite_set(&[Basic::one()]));
        let parts: Parts = vec![((int(1), None), a.clone()), ((int(1), int(3)), b.clone())];
        let both: Basic = union(&[a.clone(), b]).unwrap();
        assert_eq!(
            elementary(&parts).unwrap(),
            vec![((int(1), int(3)), both), ((int(4), None), a)]
        );
    }
}
