//! Port of `sympy_extras/assumptions/limits.py`: limits (`limit`,
//! `limit_seq`) and series (`series`) under assumptions on the
//! parameters. The parameters are replaced by dummies with the
//! properties the assumptions give (bases of powers by `exp(q)`), the
//! core's limit is taken, and the result is split into cases on the signs
//! it depends on, each case checked at sample points.

#![allow(clippy::mutable_key_type, clippy::too_many_arguments)]

use std::collections::HashMap;

use crate::assumptions::ask::evaluate;
use crate::assumptions::facts::{normalize, Facts};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Rat;

type R = PolyResult<Basic>;

/// The core's limit of an expression in a variable (`Engine`).
pub type Engine<'a> = &'a dyn Fn(&Basic, &Basic) -> R;

const MAX_DEPTH: usize = 3;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn zero() -> Basic {
    Basic::zero()
}
fn true_() -> Basic {
    crate::core::logic::true_()
}
fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
fn lt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::lt(a, b)
}
fn eq(a: &Basic, b: &Basic) -> R {
    crate::core::relational::eq(a, b)
}
fn and_(v: &[Basic]) -> Basic {
    crate::core::logic::and_(v)
}
fn is_true(b: &Basic) -> bool {
    matches!(b.head(), Head::BooleanTrue)
}
fn has_head(e: &Basic, p: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(p)
}
fn is_limit(e: &Basic) -> bool {
    matches!(e.head(), Head::Limit)
}
fn has_bounds(e: &Basic) -> bool {
    has_head(e, &crate::core::accumbounds::is_bounds)
}
fn is_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}
fn not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}
fn reals() -> Basic {
    crate::sets::sets::reals()
}

fn parameters(expr: &Basic, x: &Basic) -> Vec<Basic> {
    let mut v: Vec<Basic> = expr.free_symbols().into_iter().filter(|s| s != x).collect();
    v.sort_by_key(|s| match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    });
    v
}

fn replaced(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    crate::core::function::xreplace_evaluated(e, rule)
}

fn holds(statement: &Basic, facts: &Facts) -> PolyResult<bool> {
    Ok(evaluate(&normalize(statement)?, facts)? == Some(true))
}

fn with(case: &Basic, assumptions: &[Basic]) -> Vec<Basic> {
    let mut extra: Vec<Basic> = vec![case.clone()];
    extra.extend(assumptions.iter().cloned());
    extra
}

fn case_facts(extra: &[Basic], facts: &Facts) -> PolyResult<Facts> {
    Facts::new(extra, Some(&reals()), &facts.real)
}

/// Whether the node is an `Application` of the Python: a function applied
/// to arguments (`Hyper`, `Meijerg` and `Piecewise` are no `Application`).
fn is_application(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(_) | Head::Undefined(_))
}

fn abstract_(expr: &Basic, facts: &Facts, x: &Basic) -> PolyResult<(Basic, HashMap<Basic, Basic>)> {
    let refiner = crate::assumptions::refine::Refiner::new(facts.clone());
    let mut forward: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    let exp = crate::functions::elementary::exponential::exp;
    let log = crate::functions::elementary::exponential::log;
    // the values of functions of the parameters whose sign the facts state (zeta(a) > 0, a case of a split
    // on the sign of zeta(a)): a dummy of that sign, which no dummy for the parameter gives
    // (limit(exp(x*zeta(a)), x, oo) under a < 0 kept the unevaluated limit in the two sign cases)
    let mut signed: HashMap<Basic, Basic> = HashMap::new();
    for conjunct in &facts.conjuncts {
        let greater: bool = match conjunct.head() {
            Head::Relational(RelOp::Gt) => true,
            Head::Relational(RelOp::Lt) => false,
            _ => continue,
        };
        let (lhs, rhs) = (&conjunct.args()[0], &conjunct.args()[1]);
        for (side, other, positive) in [(lhs, rhs, greater), (rhs, lhs, !greater)] {
            let free = side.free_symbols();
            if *other == zero()
                && is_application(side)
                && !free.is_empty()
                && !free.contains(x)
                && !signed.contains_key(side)
                && expr.has(side)
            {
                let sign: Predicate = if positive {
                    Predicate::positive
                } else {
                    Predicate::negative
                };
                let of_sign: Basic = crate::core::symbol::Dummy::new("v", &[(sign, true)]).0;
                signed.insert(side.clone(), of_sign.clone());
                back.insert(of_sign, side.clone());
            }
        }
    }
    let written: Basic = if signed.is_empty() {
        expr.clone()
    } else {
        expr.xreplace(&signed)
    };
    let expr: &Basic = &written;
    for parameter in parameters(expr, x) {
        if holds(&eq(&parameter, &zero())?, facts)? {
            forward.insert(parameter, zero());
            continue;
        }
        if let Some(value) = known_value(&parameter, facts)? {
            forward.insert(parameter, value);
            continue;
        }
        if let Some((value, dummy, written)) = trivial_zero(&parameter, facts)? {
            // a parameter at the trivial zeros of zeta of one class modulo 4
            forward.insert(parameter, value);
            back.insert(dummy, written);
            continue;
        }
        if is_base(&parameter, expr, x) {
            let positive = || crate::core::symbol::Dummy::new("q", &[(Predicate::positive, true)]).0;
            if holds(&gt(&parameter, &Basic::one())?, facts)? {
                let q: Basic = positive();
                forward.insert(parameter.clone(), exp(&q)?);
                back.insert(q, log(&parameter)?);
                continue;
            }
            if holds(
                &and_(&[gt(&parameter, &zero())?, lt(&parameter, &Basic::one())?]),
                facts,
            )? {
                let q: Basic = positive();
                forward.insert(parameter.clone(), exp(&crate::core::mul::neg(&q)?)?);
                back.insert(q, crate::core::mul::neg(&log(&parameter)?)?);
                continue;
            }
        }
        if let Some(dummy) = refiner.dummy_for(&parameter)? {
            forward.insert(parameter.clone(), dummy.clone());
            back.insert(dummy, parameter);
        }
    }
    Ok((replaced(expr, &forward)?, back))
}

/// When the facts say `u < 0` and `Eq(Mod(u, 4), r)` with `r = 0` or `2`
/// for `u = k*parameter + m` (the cases of [`zeta_cases`]: `u` is a
/// negative even integer, a trivial zero of zeta): the parameter written
/// with an integer dummy `j`, `u = -4*j` with `j > 0` or `u = -4*j - 2`
/// with `j >= 0`, the dummy and its value in the parameter
/// (`_trivial_zero`).
fn trivial_zero(parameter: &Basic, facts: &Facts) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul};
    let (zero_, two, four): (Basic, Basic, Basic) = (zero(), int(2), int(4));
    for conjunct in &facts.conjuncts {
        if !matches!(conjunct.head(), Head::Relational(RelOp::Eq)) {
            continue;
        }
        let (lhs, rhs) = (&conjunct.args()[0], &conjunct.args()[1]);
        for (side, other) in [(lhs, rhs), (rhs, lhs)] {
            if !matches!(side.head(), Head::Function(Function::Mod))
                || side.args()[1] != four
                || !(*other == zero_ || *other == two)
            {
                continue;
            }
            let u: &Basic = &side.args()[0];
            let Some((slope, shift)) = linear(u, parameter)? else {
                continue;
            };
            if !holds(&lt(u, &zero_)?, facts)? {
                continue;
            }
            let minus_four_j = |j: &Basic| mul(&[int(-4), j.clone()]);
            if *other == zero_ {
                let j: Basic =
                    crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
                let value: Basic = div(&sub(&minus_four_j(&j)?, &number(&shift))?, &number(&slope))?;
                let written: Basic = div(&crate::core::mul::neg(u)?, &four)?;
                return Ok(Some((value, j, written)));
            }
            let j: Basic =
                crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
            let value: Basic = div(&sub(&sub(&minus_four_j(&j)?, &two)?, &number(&shift))?, &number(&slope))?;
            let written: Basic = div(&crate::core::mul::neg(&add(&[u.clone(), two.clone()])?)?, &four)?;
            return Ok(Some((value, j, written)));
        }
    }
    Ok(None)
}

/// The trivial zeros of zeta in a range are cases of their own up to this
/// number (`_MAX_ZEROS`).
const MAX_ZEROS: usize = 8;

/// The sign cases of `zeta(u)` for `u = k*p + m` with a real parameter
/// `p`: on the real line the zeros are the trivial ones, the negative even
/// integers (and `zeta < 0` on `(-2, 1)`), so the case `Eq(zeta(u), 0)`,
/// from which nothing can be computed, is
///
/// - each zero `Eq(p, value)` when the facts keep `u` above a number and
///   at most `MAX_ZEROS` of them are in the range (none for `u > -2`),
/// - the two classes `Eq(Mod(u, 4), 0)` and `Eq(Mod(u, 4), 2)` of the
///   negative `u` otherwise (with `u < 0` when the facts do not say so):
///   the next term of an expansion has the sign of `zeta(u + 1)`, which
///   depends on the class.
///
/// `None` for another expression (`_zeta_cases`).
fn zeta_cases(e: &Basic, facts: &Facts) -> PolyResult<Option<Vec<Basic>>> {
    if !matches!(e.head(), Head::Function(Function::Zeta)) || e.args().len() != 1 {
        return Ok(None);
    }
    let u: &Basic = &e.args()[0];
    let symbols: Vec<Basic> = sorted_symbols(u);
    if symbols.len() != 1 || !facts.real.contains(&symbols[0]) {
        return Ok(None);
    }
    let parameter: &Basic = &symbols[0];
    let Some((slope, shift)) = linear(u, parameter)? else {
        return Ok(None);
    };
    let StrictBounds { mut low, mut high } = strict_bounds(parameter, facts)?;
    if slope < Rat::ZERO {
        std::mem::swap(&mut low, &mut high);
    }
    let below: Option<Rat> = low.map(|l| &slope * &l + &shift);
    let above: Option<Rat> = high.map(|h| &slope * &h + &shift);
    let mut zeros: Vec<Basic> = Vec::new();
    if let Some(below) = &below {
        let mut z: i64 = -2;
        while Rat::from(z) > *below && zeros.len() <= MAX_ZEROS {
            if above.as_ref().map_or(true, |a| Rat::from(z) < *a) {
                let value: Rat = (Rat::from(z) - &shift) / &slope;
                zeros.push(eq(parameter, &number(&value))?);
            }
            z -= 2;
        }
    }
    if below.is_none() || zeros.len() > MAX_ZEROS {
        let four: Basic = int(4);
        let class = |r: i64| -> R {
            eq(
                &Basic::new(Head::Function(Function::Mod), vec![u.clone(), four.clone()]),
                &int(r),
            )
        };
        zeros = vec![class(0)?, class(2)?];
        let negative: Basic = lt(u, &zero())?;
        if !holds(&negative, facts)? {
            zeros = zeros.iter().map(|z| and_(&[z.clone(), negative.clone()])).collect();
        }
    }
    let mut candidates: Vec<Basic> = vec![gt(e, &zero())?];
    candidates.extend(zeros);
    candidates.push(lt(e, &zero())?);
    Ok(Some(candidates))
}

/// `(k, m)` when `e = k*parameter + m` with rational numbers `k != 0` and
/// `m` (`_linear`).
fn linear(e: &Basic, parameter: &Basic) -> PolyResult<Option<(Rat, Rat)>> {
    let free = e.free_symbols();
    if free.len() != 1 || !free.contains(parameter) {
        return Ok(None);
    }
    let slope: Basic = crate::core::function::derivative(e, parameter)?;
    let rule: HashMap<Basic, Basic> = [(parameter.clone(), zero())].into_iter().collect();
    let shift: Basic = replaced(e, &rule)?;
    let (Some(k), Some(m)) = (slope.as_rational(), shift.as_rational()) else {
        return Ok(None);
    };
    if *k == Rat::ZERO {
        return Ok(None);
    }
    let rest: Basic = crate::core::add::sub(
        &crate::core::add::sub(e, &crate::core::mul::mul(&[slope.clone(), parameter.clone()])?)?,
        &shift,
    )?;
    if crate::core::function::expand_default(&rest)? != zero() {
        return Ok(None);
    }
    Ok(Some((k.clone(), m.clone())))
}

/// The bounds `lo < parameter < hi` which the facts give (`None` for a
/// side without one).
struct StrictBounds {
    low: Option<Rat>,
    high: Option<Rat>,
}

/// The largest rational `lo` and the smallest rational `hi` with `lo <
/// parameter` and `parameter < hi` among the conjuncts of the facts which
/// are strict linear inequalities in the parameter alone (`None` for a
/// side without one) (`_strict_bounds`).
fn strict_bounds(parameter: &Basic, facts: &Facts) -> PolyResult<StrictBounds> {
    let mut low: Option<Rat> = None;
    let mut high: Option<Rat> = None;
    for conjunct in &facts.conjuncts {
        let greater: bool = match conjunct.head() {
            Head::Relational(RelOp::Gt) => true,
            Head::Relational(RelOp::Lt) => false,
            _ => continue,
        };
        let difference: Basic = crate::core::add::sub(&conjunct.args()[0], &conjunct.args()[1])?;
        let Some((slope, shift)) = linear(&difference, parameter)? else {
            continue;
        };
        let bound: Rat = -(&shift / &slope);
        if (slope > Rat::ZERO) == greater {
            low = match low {
                Some(l) if l >= bound => Some(l),
                _ => Some(bound),
            };
        } else {
            high = match high {
                Some(h) if h <= bound => Some(h),
                _ => Some(bound),
            };
        }
    }
    Ok(StrictBounds { low, high })
}

/// The rational number as a node.
fn number(r: &Rat) -> Basic {
    Basic::from_rational(r.clone())
}

/// A positive dummy `q`.
fn positive_dummy() -> Basic {
    crate::core::symbol::Dummy::new("q", &[(Predicate::positive, true)]).0
}

/// The abstraction of [`abstract_`] with the substitution which undoes it.
type Abstraction = (Basic, HashMap<Basic, Basic>);

/// The abstraction of [`abstract_`] when the facts decide the sign of
/// `dependency = k*p + m` (one parameter `p`, numbers `k` and `m`) which
/// the engine asked for: a dummy knows the sign of `p`, and not that of `p
/// - 1`. The parameter is written `p = c + q` or `p = c - q` with a
/// positive dummy `q`, so that the comparison reaches the core (the value
/// `-m/k` for the sign 0); `c` is the zero `-m/k` of the dependency, or a
/// bound of the facts on the same side which says more (`a > 2` when the
/// sign of `a - 1` was asked).
///
/// A parameter which the facts confine between two numbers (`0 < a < 1`)
/// cannot be written with one positive dummy: `a = 1 - q` forgets `a > 0`,
/// the engine asks for the sign of `q - 1` and the limit stayed
/// unevaluated. It is replaced by a
/// [`crate::core::symbol::BoundedDummy`] of its interval, whose
/// comparisons with every rational number the core decides.
///
/// A dependency on several parameters, linear in one of them, is written in
/// the same way, `a = b + 1 + q` for `a - b - 1 > 0`.
///
/// `None` when the sign is not decided or the dependency is not of this
/// form (`_pinned`).
fn pinned(expr: &Basic, facts: &Facts, x: &Basic, dependency: &Basic) -> PolyResult<Option<Abstraction>> {
    let mut dependency: Basic = dependency.clone();
    if let Some(against) = logarithm_bound(&dependency)? {
        if holds(&gt(&against.argument, &zero())?, facts)? {
            // (log(a) > 0 is a > 1)
            dependency = if against.rising {
                crate::core::add::sub(&against.argument, &against.bound)?
            } else {
                crate::core::add::sub(&against.bound, &against.argument)?
            };
        }
    }
    let dependency: &Basic = &dependency;
    let symbols: Vec<Basic> = sorted_symbols(dependency);
    if symbols.is_empty() || symbols.contains(x) {
        return Ok(None);
    }
    if symbols.len() > 1 {
        return pinned_to_others(expr, facts, x, dependency, &symbols);
    }
    let parameter: &Basic = &symbols[0];
    let Some((slope, shift)) = linear(dependency, parameter)? else {
        return Ok(None);
    };
    let Some(sign) = decide_sign(dependency, facts)? else {
        return Ok(None);
    };
    let zero_of: Rat = -(&shift / &slope);
    if sign == zero() {
        let rule: HashMap<Basic, Basic> = [(parameter.clone(), number(&zero_of))].into_iter().collect();
        let (abstracted, back) = abstract_(&replaced(expr, &rule)?, facts, x)?;
        return Ok(Some((abstracted, back)));
    }
    let StrictBounds { mut low, mut high } = strict_bounds(parameter, facts)?;
    // (the zero of the dependency is a rational number)
    if (sign == Basic::one()) == (slope > Rat::ZERO) {
        low = match low {
            Some(l) if l >= zero_of => Some(l),
            _ => Some(zero_of),
        };
    } else {
        high = match high {
            Some(h) if h <= zero_of => Some(h),
            _ => Some(zero_of),
        };
    }
    let q: Basic;
    let rest: Basic;
    let mut back: HashMap<Basic, Basic>;
    let value: Basic = match (&low, &high) {
        (Some(l), Some(h)) => {
            if l >= h {
                return Ok(None);
            }
            q = crate::core::symbol::BoundedDummy::new("q", l, h)?.0;
            let rule: HashMap<Basic, Basic> = [(parameter.clone(), q.clone())].into_iter().collect();
            (rest, back) = abstract_(&replaced(expr, &rule)?, facts, x)?;
            parameter.clone()
        }
        (Some(l), None) => {
            q = positive_dummy();
            let written: Basic = crate::core::add::add(&[number(l), q.clone()])?;
            let rule: HashMap<Basic, Basic> = [(parameter.clone(), written)].into_iter().collect();
            (rest, back) = abstract_(&replaced(expr, &rule)?, facts, x)?;
            crate::core::add::sub(parameter, &number(l))?
        }
        (None, Some(h)) => {
            q = positive_dummy();
            let written: Basic = crate::core::add::sub(&number(h), &q)?;
            let rule: HashMap<Basic, Basic> = [(parameter.clone(), written)].into_iter().collect();
            (rest, back) = abstract_(&replaced(expr, &rule)?, facts, x)?;
            crate::core::add::sub(&number(h), parameter)?
        }
        (None, None) => return Ok(None),
    };
    if rest.free_symbols().contains(parameter) {
        return Ok(None);
    }
    back.insert(q, value);
    Ok(Some((rest, back)))
}

/// The rational coefficient of a symbol in which `e` is linear, `None` when
/// the derivative is no rational number or 0.
fn rational_slope(e: &Basic, symbol: &Basic) -> PolyResult<Option<Rat>> {
    let slope: Basic = crate::core::function::derivative(e, symbol)?;
    Ok(slope.as_rational().filter(|k| **k != Rat::ZERO).cloned())
}

/// `symbol - e/slope`, expanded: the value of the symbol at the zero of `e`.
fn solved_for(e: &Basic, symbol: &Basic, slope: &Rat) -> R {
    let quotient: Basic = crate::core::mul::div(e, &number(slope))?;
    crate::core::function::expand_method(&crate::core::add::sub(symbol, &quotient)?)
}

/// [`pinned`] for a dependency on several parameters (the limit of
/// `gamma(x + a)/gamma(x + b) - x**(a - b)` asks for the sign of `a - b -
/// 1`, and stayed unevaluated) (`_pinned_to_others`).
fn pinned_to_others(
    expr: &Basic,
    facts: &Facts,
    x: &Basic,
    dependency: &Basic,
    symbols: &[Basic],
) -> PolyResult<Option<Abstraction>> {
    let Some(sign) = decide_sign(dependency, facts)? else {
        return Ok(None);
    };
    for parameter in symbols {
        let Some(slope) = rational_slope(dependency, parameter)? else {
            continue;
        };
        let at_zero: Basic = solved_for(dependency, parameter, &slope)?;
        if at_zero.has(parameter) {
            continue;
        }
        if sign == zero() {
            return Ok(Some(abstract_(&replaced_one(expr, parameter, &at_zero)?, facts, x)?));
        }
        let above: bool = (sign == Basic::one()) == (slope > Rat::ZERO);
        let q: Basic = positive_dummy();
        let (written, value): (Basic, Basic) = if above {
            (
                crate::core::add::add(&[at_zero.clone(), q.clone()])?,
                crate::core::add::sub(parameter, &at_zero)?,
            )
        } else {
            (
                crate::core::add::sub(&at_zero, &q)?,
                crate::core::add::sub(&at_zero, parameter)?,
            )
        };
        let (rest, mut back) = abstract_(&replaced_one(expr, parameter, &written)?, facts, x)?;
        if rest.has(parameter) {
            return Ok(None);
        }
        back.insert(q, value);
        return Ok(Some((rest, back)));
    }
    Ok(None)
}

/// [`pinned`] for several dependencies at once, linear in the parameters:
/// each one which the previous substitutions do not decide gives one of its
/// symbols, `a = 1 - q` for `a < 1` and then `b = -q - r` for `a - b > 1`,
/// with the positive dummies `q = 1 - a` and `r = a - b - 1`. (With the last
/// one alone, `a = b + 1 + r`, the sign of `a - 1` was not known any more,
/// and the limit of `gamma(x + a)/gamma(x) - x**a - x**b` stayed unevaluated
/// under `a - b > 1`.) `None` when a sign is not decided or no symbol can be
/// written so (`_pinned_together`).
fn pinned_together(expr: &Basic, facts: &Facts, x: &Basic, dependencies: &[Basic]) -> PolyResult<Option<Abstraction>> {
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    let mut rules: Vec<(Basic, Basic)> = Vec::new();
    let written = |e: &Basic, rules: &[(Basic, Basic)]| -> R {
        let mut e: Basic = e.clone();
        for (symbol, value) in rules {
            e = replaced_one(&e, symbol, value)?;
        }
        Ok(e)
    };
    for (index, dependency) in dependencies.iter().enumerate() {
        let Some(sign) = decide_sign(dependency, facts)? else {
            return Ok(None);
        };
        let positive: bool = sign == Basic::one();
        let vanishing: bool = sign == zero();
        let current: Basic = crate::core::function::expand_method(&written(dependency, &rules)?)?;
        let decided: bool = if vanishing {
            current == zero()
        } else if positive {
            is(&current, Predicate::positive) == Some(true)
        } else {
            is(&current, Predicate::negative) == Some(true)
        };
        if decided {
            continue;
        }
        if current.has(x) {
            return Ok(None);
        }
        let q: Basic = crate::core::symbol::Dummy::new(&format!("q{}", index), &[(Predicate::positive, true)]).0;
        // (the parameters first: a dummy is to stay positive; the sort is stable)
        let mut symbols: Vec<Basic> = sorted_symbols(&current);
        symbols.sort_by_key(|s| back.contains_key(s));
        let mut found: bool = false;
        for symbol in symbols {
            let Some(slope) = rational_slope(&current, &symbol)? else {
                continue;
            };
            let mut value: Basic = solved_for(&current, &symbol, &slope)?;
            let above: bool = positive == (slope > Rat::ZERO);
            if !vanishing {
                value = if above {
                    crate::core::add::add(&[value, q.clone()])?
                } else {
                    crate::core::add::sub(&value, &q)?
                };
            }
            if value.has(&symbol) || back.contains_key(&symbol) && is(&value, Predicate::positive) != Some(true) {
                continue;
            }
            rules.push((symbol, value));
            if !vanishing {
                let of_sign: Rat = if above { slope } else { -slope };
                let quotient: Basic = crate::core::mul::div(dependency, &number(&of_sign))?;
                back.insert(q.clone(), crate::core::function::expand_method(&quotient)?);
            }
            found = true;
            break;
        }
        if !found {
            return Ok(None);
        }
    }
    let (rest, mut others) = abstract_(&written(expr, &rules)?, facts, x)?;
    others.extend(back);
    Ok(Some((rest, others)))
}

/// `expr` with a parameter written with the others where the facts (the case
/// "the sign of `a + b - 1` is 0" of a split) have an equation between
/// several parameters, linear in it (`_on_the_equations`).
fn on_the_equations(expr: &Basic, x: &Basic, facts: &Facts) -> R {
    let mut expr: Basic = expr.clone();
    for conjunct in &facts.conjuncts {
        if !matches!(conjunct.head(), Head::Relational(RelOp::Eq)) {
            continue;
        }
        let difference: Basic =
            crate::core::function::expand_method(&crate::core::add::sub(&conjunct.args()[0], &conjunct.args()[1])?)?;
        let symbols: Vec<Basic> = sorted_symbols(&difference);
        let free = expr.free_symbols();
        if symbols.len() < 2 || symbols.contains(x) || symbols.iter().any(|s| !free.contains(s)) {
            continue;
        }
        for parameter in &symbols {
            if let Some(slope) = rational_slope(&difference, parameter)? {
                expr = replaced_one(&expr, parameter, &solved_for(&difference, parameter, &slope)?)?;
                break;
            }
        }
    }
    Ok(expr)
}

/// The value of the engine on the abstraction of [`pinned`] with the
/// substitution which undoes it, and the dependency (`_pinned_value`).
struct PinnedValue {
    value: Option<Abstraction>,
    dependency: Option<Basic>,
}

/// The value of the engine on the abstraction of [`pinned`] with the
/// substitution which undoes it, and the dependency. Without a value
/// (`None`) the dependency is the one whose sign cases are to be made: the
/// given one when the facts do not decide it, or the next one the engine
/// asked for with the first decided (the sign of `a - 1/2` after that of `a
/// - 1`, at most four times); `None` for it when the engine fails otherwise.
/// When the engine asks again for a sign which an earlier substitution said,
/// all of them are written together ([`pinned_together`])
/// (`_pinned_value`).
fn pinned_value(engine: Engine, expr: &Basic, x: &Basic, facts: &Facts, dependency: &Basic) -> PolyResult<PinnedValue> {
    let mut asked: Vec<Basic> = vec![dependency.clone()];
    let failed = || PinnedValue {
        value: None,
        dependency: None,
    };
    let mut together: bool = false;
    for _ in 0..5 {
        let last: Basic = asked[asked.len() - 1].clone();
        let found: Option<Abstraction> = if together {
            pinned_together(expr, facts, x, &asked)?
        } else {
            pinned(expr, facts, x, &last)?
        };
        let Some((abstracted, back)) = found else {
            let decided: bool = together && decide_sign(&last, facts)?.is_some();
            return Ok(PinnedValue {
                value: None,
                dependency: if decided { None } else { Some(last) },
            });
        };
        match engine(&abstracted, x) {
            Ok(value) => {
                return Ok(PinnedValue {
                    value: Some((value, back)),
                    dependency: Some(last),
                })
            }
            Err(PolyError::NotImplemented(message)) if !message.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                let following: Option<Basic> = dependency_of(&message, &back, facts)?;
                match following {
                    Some(f) if !asked.contains(&f) => asked.push(f),
                    Some(_) if !together => together = true,
                    _ => return Ok(failed()),
                }
            }
            Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => return Ok(failed()),
            Err(e) => return Err(e),
        }
    }
    Ok(failed())
}

/// The free symbols of `e` sorted by name (`sorted(e.free_symbols, key=lambda
/// s: s.name)`).
fn sorted_symbols(e: &Basic) -> Vec<Basic> {
    let mut v: Vec<Basic> = e.free_symbols().into_iter().collect();
    v.sort_by_key(|s| match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    });
    v
}

fn is_base(parameter: &Basic, expr: &Basic, x: &Basic) -> bool {
    expr.preorder()
        .iter()
        .any(|p| p.is_pow() && p.args()[0] == *parameter && p.args()[1].has(x))
}

fn known_value(parameter: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    for conjunct in &facts.conjuncts {
        if matches!(conjunct.head(), Head::Relational(RelOp::Eq)) {
            let (lhs, rhs) = (&conjunct.args()[0], &conjunct.args()[1]);
            if lhs == parameter && rhs.free_symbols().is_empty() {
                return Ok(Some(rhs.clone()));
            }
            if rhs == parameter && lhs.free_symbols().is_empty() {
                return Ok(Some(lhs.clone()));
            }
            // k*p + m = 0 (the case "the sign of p - 1 is 0" of a split)
            let difference: Basic = crate::core::add::sub(lhs, rhs)?;
            let free = difference.free_symbols();
            if free.len() == 1 && free.contains(parameter) {
                if let Some((slope, shift)) = linear(&difference, parameter)? {
                    return Ok(Some(number(&-(&shift / &slope))));
                }
            }
        }
    }
    Ok(None)
}

fn sign_dependency(message: &str, back: &HashMap<Basic, Basic>) -> PolyResult<Option<Basic>> {
    let Some(at) = message.find("sign of ") else {
        return Ok(None);
    };
    let text: &str = message[at + "sign of ".len()..].trim();
    let Ok(mut e) = crate::core::parsing::parse(text, true) else {
        return Ok(None);
    };
    let names: HashMap<Basic, Basic> = back
        .keys()
        .filter(|d| d.is_symbol())
        .map(|d| (crate::core::symbol::Symbol::new(&d.to_string(), &[]).0, d.clone()))
        .collect();
    e = replaced(&e, &names)?;
    // (the sign of -sign(t), which Gruntz's algorithm asks for at -oo, is that of t: it was split on -sign(t), and the
    // limit of exp(t*x) at -oo stayed)
    let (coefficient, rest) = crate::core::expr::as_coeff_mul(&e);
    if rest.is_function(Function::Sign)
        && is(&coefficient, Predicate::extended_real) == Some(true)
        && coefficient != zero()
    {
        e = rest;
    }
    if matches!(e.head(), Head::Function(Function::Sign)) {
        e = e.args()[0].clone();
    }
    Ok(Some(replaced(&e, back)?))
}

/// [`sign_dependency`], reduced: a quotient whose denominator has a sign
/// which the facts decide is replaced by its numerator with that sign. The
/// engine asks for the sign of `-1 + 1/q` when `a = 1 - q` was written for
/// `a < 1`: that is `-1 + 1/(1 - a)`, whose cases `a*(1 - a) > 0` gave
/// facts in which the bounds of `a` were not read, and it is the sign of
/// `a`.
///
/// A quotient whose denominator has no sign the facts decide is replaced by
/// the product of its numerator and denominator, of the same sign where it is
/// defined (the sign of `1/(a - 1)`, which the limit of `exp(x/(a - 1))` at
/// `oo` asks for, is that of `a - 1`); and a product, once the factors of a
/// known sign are set apart, by its first factor whose sign is not known
/// ([`undecided_factor`]): the sign of `a*b` asked for by the limit of
/// `atan(a*b*x)` is split on the sign of `a`, then on that of `b`. (Both
/// raised `UnknownSignError` with `cases=True`: the cases of a quotient or of
/// a product did not reach the core, which knows the signs of symbols.)
/// (`_dependency`)
fn dependency_of(message: &str, back: &HashMap<Basic, Basic>, facts: &Facts) -> PolyResult<Option<Basic>> {
    let Some(found) = sign_dependency(message, back)? else {
        return Ok(None);
    };
    if crate::core::expr::polynomial_like(
        &found,
        &sorted_symbols(&found),
        crate::core::expr::PolynomialKind::Rational,
    ) != Some(true)
    {
        return Ok(Some(found));
    }
    let cancelled = crate::polys::polytools::cancel(&found, &[]).and_then(|c| crate::simplify::radsimp::fraction(&c));
    let (numerator, denominator) = match cancelled {
        Ok(parts) => parts,
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Err(PolyError::NotImplemented(m))
        }
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::NotImplemented(_)) => return Ok(Some(found)),
        Err(e) => return Err(e),
    };
    if denominator.free_symbols().is_empty() {
        return undecided_factor(found, facts).map(Some);
    }
    let sign: Option<Basic> = decide_sign(&denominator, facts)?;
    let reduced: Basic = match sign {
        Some(s) if s != zero() && !numerator.free_symbols().is_empty() => {
            if s == Basic::one() {
                numerator
            } else {
                crate::core::mul::neg(&numerator)?
            }
        }
        // (with a constant numerator the parameters are in the denominator, which is to be written with the dummies:
        // the sign of 1/(a - 1) under a > 1 is that of a - 1, where its numerator 1 said nothing)
        _ => crate::core::mul::mul(&[numerator, denominator])?,
    };
    undecided_factor(reduced, facts).map(Some)
}

/// The first factor (by name) of the polynomial `e` whose sign the facts do
/// not decide, when `e` has several factors with parameters and its own sign
/// is not decided; `e` otherwise. The cases of the signs of that factor decide
/// the sign of `e` once those of the other factors are decided too, which the
/// next questions of the engine split in turn (`_undecided_factor`).
fn undecided_factor(e: Basic, facts: &Facts) -> PolyResult<Basic> {
    if e.free_symbols().len() < 2 || decide_sign(&e, facts)?.is_some() {
        return Ok(e);
    }
    let factors: Vec<(Basic, Basic)> = match crate::polys::polytools::factor_list(&e, &[]) {
        Ok((_, factors)) => factors,
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Err(PolyError::NotImplemented(m))
        }
        Err(
            PolyError::Polys(..)
            | PolyError::HeuristicGCDFailed(_)
            | PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::NotImplemented(_),
        ) => return Ok(e),
        Err(error) => return Err(error),
    };
    let mut bases: Vec<Basic> = factors
        .into_iter()
        .map(|(base, _)| base)
        .filter(|base| !base.free_symbols().is_empty())
        .collect();
    bases.sort_by_cached_key(|base| base.to_string());
    if bases.len() < 2 {
        return Ok(e);
    }
    for base in bases {
        match decide_sign(&base, facts)? {
            Some(sign) if sign != zero() => {}
            _ => return Ok(base),
        }
    }
    Ok(e)
}

fn cases(e: &Basic, facts: &Facts, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    if is(e, Predicate::extended_real) == Some(false) || has_bounds(e) {
        return Ok(Vec::new());
    }
    let one: Basic = Basic::one();
    let mut candidates: Vec<Basic> = vec![gt(e, &zero())?, eq(e, &zero())?, lt(e, &zero())?];
    if is_application(e) && !e.free_symbols().is_empty() {
        // the value of a function whose sign the bounds of the parameter decide (zeta(a) < 0 for -2 < a <
        // 0): the one case, as a statement, which gives the value a dummy of its sign
        let bounded: Option<Basic> = bounded_sign(e, facts)?;
        if bounded == Some(one.clone()) {
            return Ok(vec![normalize(&gt(e, &zero())?)?]);
        }
        if bounded == Some(int(-1)) {
            return Ok(vec![normalize(&lt(e, &zero())?)?]);
        }
    }
    if let Some(of_zeta) = zeta_cases(e, facts)? {
        candidates = of_zeta;
    }
    if is_gamma(e) {
        // gamma has no zero: between its two signs are its poles
        candidates = vec![gt(e, &zero())?];
        let any: Basic = crate::core::symbol::Dummy::new("x", &[]).0;
        candidates.extend(pole_classes(e, &any, facts)?.into_iter().map(|pole| pole.condition));
        candidates.push(lt(e, &zero())?);
    }
    if matches!(e.head(), Head::Function(Function::Log)) {
        let u: &Basic = &e.args()[0];
        let minus_one: Basic = int(-1);
        candidates = if holds(&gt(u, &zero())?, facts)? {
            vec![gt(u, &one)?, eq(u, &one)?, lt(u, &one)?]
        } else {
            vec![
                gt(u, &one)?,
                eq(u, &one)?,
                and_(&[gt(u, &zero())?, lt(u, &one)?]),
                eq(u, &zero())?,
                and_(&[gt(u, &minus_one)?, lt(u, &zero())?]),
                eq(u, &minus_one)?,
                lt(u, &minus_one)?,
            ]
        };
    }
    if !e.is_function(Function::Log) {
        if let Some(against) = logarithm_bound(e)? {
            let LogarithmBound {
                argument,
                bound,
                rising,
            } = against;
            if holds(&gt(&argument, &zero())?, facts)? {
                // the sign of k*log(u) + m, u > 0, is the position of u with
                // respect to exp(-m/k): at p = E the limit of loggamma(p*x) -
                // p*x*log(x) was left under Eq(p*log(p) - p, 0)
                candidates = vec![gt(&argument, &bound)?, eq(&argument, &bound)?, lt(&argument, &bound)?];
                if !rising {
                    candidates.reverse();
                }
            }
        }
    }
    for case in candidates {
        let case_: Basic = normalize(&case)?;
        match evaluate(&case_, facts)? {
            Some(false) => continue,
            Some(true) => return Ok(vec![true_()]),
            None => {}
        }
        if matches!(
            crate::assumptions::sat::satisfiable(&case_, assumptions, None)?,
            crate::assumptions::sat::Sat::Unsatisfiable
        ) {
            continue;
        }
        result.push(case_);
    }
    Ok(result)
}

/// `k*log(argument) + m` with rational numbers `k != 0` and `m` against 0:
/// `bound = exp(-m/k)`, `rising` for `k > 0`.
struct LogarithmBound {
    argument: Basic,
    bound: Basic,
    rising: bool,
}

/// The [`LogarithmBound`] of `e = k*log(u) + m`; `None` for another
/// expression (`_logarithm_bound`).
fn logarithm_bound(e: &Basic) -> PolyResult<Option<LogarithmBound>> {
    let logarithms: Vec<Basic> = e.atoms(Some(&|n: &Basic| n.is_function(Function::Log)));
    let [node] = logarithms.as_slice() else {
        return Ok(None);
    };
    let v: Basic = crate::core::symbol::Dummy::new("v", &[]).0;
    let Some((k, m)) = linear(&replaced_one(e, node, &v)?, &v)? else {
        return Ok(None);
    };
    Ok(Some(LogarithmBound {
        argument: node.args()[0].clone(),
        bound: crate::functions::elementary::exponential::exp(&number(&-(&m / &k)))?,
        rising: k > Rat::ZERO,
    }))
}

/// The limit of `expr` as `x -> x0` from `direction` under the
/// assumptions (`limit`): a `Piecewise` on the signs of the parameters
/// it depends on, the unevaluated `Limit` when it is not found.
pub fn limit(expr: &Basic, x: &Basic, x0: &Basic, direction: &str, assumptions: &[Basic], domain: Option<&Basic>) -> R {
    limit_or_cases(expr, x, x0, direction, assumptions, domain, false)
}

/// [`limit`] with a case, before the generic value, for every isolated
/// value of the parameters at which the limit differs from the generic one
/// (`limit(..., cases=True)`, `crate::series::limitcases`): `x/(x - b)` at `1`
/// has the case `b = 1`.
pub fn limit_with_cases(
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    assumptions: &[Basic],
    domain: Option<&Basic>,
) -> R {
    limit_or_cases(expr, x, x0, direction, assumptions, domain, true)
}

/// [`limit`], [`limit_with_cases`] with `with_cases` (`limit`).
fn limit_or_cases(
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    assumptions: &[Basic],
    domain: Option<&Basic>,
    with_cases: bool,
) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let at_an_infinity: bool = has_head(x0, &|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    });
    let symbolic: bool = !x0.free_symbols().is_empty();
    if symbolic && !at_an_infinity && !assumptions.iter().any(|a| a.free_symbols().contains(x)) {
        // a symbolic point: the limit of expr(x0 + x) at 0, so that the parameters of the point are those of the
        // expression (the bug: the parameters of the expression were replaced by dummies carrying their assumptions
        // and those of the point were not, and limit(1/(x - c), x, c, '+') under c < 1 was zoo, that of
        // atan(1/(x - b)) at b from above AccumBounds(-pi/2, pi/2), and the integral of atan(1/(x - c)) over (0, 1)
        // for 0 < c < 1 found no limit of its antiderivative at the jump)
        let moved: Basic = replaced_one(expr, x, &crate::core::add::add(&[x.clone(), x0.clone()])?)?;
        let shifted: Basic = limit_or_cases(&moved, x, &zero(), direction, assumptions, domain, with_cases)?;
        return unshifted(&shifted, x, x0);
    }
    let mut symbols: Vec<Basic> = expr.free_symbols().into_iter().collect();
    symbols.push(x.clone());
    let real_domain: Basic = domain.cloned().unwrap_or_else(reals);
    let facts: Facts = crate::assumptions::ask::facts_of(assumptions, Some(&real_domain), &symbols)?;
    let result: Basic = if symbolic && is(x0, Predicate::finite) == Some(true) {
        // a point with parameters: the limit at 0 of the expression written in the distance from it, so that the
        // parameters are in the expression only and the dummies of their cases replace them there (the point kept
        // them: the limit of x/(x - t) at t for t > 0 stayed unevaluated)
        // (in a dummy without the assumptions of x, which would not hold for the distance: a positive x minus the
        // point goes to 0 from either side)
        let name: String = match x.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => x.to_string(),
        };
        let distance: Basic = crate::core::symbol::Dummy::new(&name, &[]).0;
        let moved: Basic = replaced_one(expr, x, &crate::core::add::add(&[distance.clone(), x0.clone()])?)?;
        let found: Basic = limit_under(&moved, &distance, &zero(), direction, &facts, assumptions, 0, None)?;
        // (the unevaluated limits in the distance, cases which are not found, are the limit asked for)
        let asked: Basic = crate::core::limits::limit_node(expr, x, x0, direction)?;
        let rule: HashMap<Basic, Basic> = found
            .atoms(Some(&|n: &Basic| is_limit(n) && n.args()[1] == distance))
            .into_iter()
            .map(|node| (node, asked.clone()))
            .collect();
        replaced(&found, &rule)?
    } else {
        limit_under(expr, x, x0, direction, &facts, assumptions, 0, None)?
    };
    if !with_cases {
        return Ok(result);
    }
    let at = |point: &crate::special_values::Point| -> PolyResult<Option<Basic>> {
        let Some(under) = crate::special_values::point_assumptions(point, assumptions)? else {
            return Ok(None);
        };
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let found: R = (|| {
            limit_with_cases(
                &replaced(expr, &rule)?,
                x,
                &replaced(x0, &rule)?,
                direction,
                &under,
                domain,
            )
        })();
        match found {
            Ok(value) => Ok(Some(value)),
            Err(e) if not_ported(&e) => Err(e),
            Err(
                PolyError::NotImplemented(_)
                | PolyError::Value(_)
                | PolyError::Type(_)
                | PolyError::Pole(_)
                | PolyError::ZeroDivision(_),
            ) => Ok(None),
            Err(e) => Err(e),
        }
    };
    crate::series::limitcases::limit_cases(&result, expr, x, x0, &at, assumptions)
}

/// The limit at `0` of `expr(x0 + x)` ([`limit`] at a symbolic point) with
/// its unevaluated limits written back at `x0` (`_unshifted`).
fn unshifted(result: &Basic, x: &Basic, x0: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in result.atoms(Some(&is_limit)) {
        let (expr, variable, point, direction) = crate::core::limits::parts(&node);
        if variable == *x && point == zero() {
            let back: Basic = replaced_one(&expr, x, &crate::core::add::sub(x, x0)?)?;
            rule.insert(node, crate::core::limits::limit_node(&back, x, x0, &direction)?);
        }
    }
    Ok(if rule.is_empty() {
        result.clone()
    } else {
        result.xreplace(&rule)
    })
}

fn continuous(e: &Basic, x: &Basic, x0: &Basic, direction: &str) -> R {
    crate::core::limits::limit(e, x, x0, direction)
}

fn sequence(e: &Basic, n: &Basic) -> R {
    if let Some(value) = crate::series::limitseq::limit_seq(e, Some(n), 5)? {
        return Ok(value);
    }
    let value: Basic = crate::core::limits::limit(e, n, &Basic::oo(), "-")?;
    if is_limit(&value) || crate::core::accumbounds::is_bounds(&value) {
        return crate::core::limits::limit_node(e, n, &Basic::oo(), "-");
    }
    Ok(value)
}

fn decide_sign(e: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    if crate::core::expr::is(e, crate::core::assumptions::Predicate::extended_real) == Some(false) {
        // (the direction of an infinity, oo*sign(1 - I): the comparison raised NonRealComparison)
        return Ok(None);
    }
    if holds(&gt(e, &zero())?, facts)? {
        return Ok(Some(Basic::one()));
    }
    if holds(&lt(e, &zero())?, facts)? {
        return Ok(Some(int(-1)));
    }
    if holds(&eq(e, &zero())?, facts)? {
        return Ok(Some(zero()));
    }
    if !e.is_function(Function::Log) {
        if let Some(against) = logarithm_bound(e)? {
            if holds(&gt(&against.argument, &zero())?, facts)? {
                // (log(p) - 1 for 0 < p < E)
                if holds(&gt(&against.argument, &against.bound)?, facts)? {
                    return Ok(Some(int(if against.rising { 1 } else { -1 })));
                }
                if holds(&lt(&against.argument, &against.bound)?, facts)? {
                    return Ok(Some(int(if against.rising { -1 } else { 1 })));
                }
            }
        }
    }
    bounded_sign(e, facts)
}

/// The sign of `e` which the core finds once every parameter is written
/// with the dummy of the interval the facts give it (`c + q`, `c - q` with
/// a positive dummy, a [`crate::core::symbol::BoundedDummy`] between two
/// bounds): `gamma(1 - a)` is negative for `1 < a < 2`, `zeta(a)` for `-2 <
/// a < 1`, which the statements about polynomials do not say. `None` when
/// a parameter has no bound or the core does not know (`_bounded_sign`).
fn bounded_sign(e: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for parameter in sorted_symbols(e) {
        let StrictBounds { low, high } = strict_bounds(&parameter, facts)?;
        let written: Basic = match (&low, &high) {
            (Some(l), Some(h)) => {
                if l >= h {
                    return Ok(None);
                }
                crate::core::symbol::BoundedDummy::new("q", l, h)?.0
            }
            (Some(l), None) => crate::core::add::add(&[number(l), positive_dummy()])?,
            (None, Some(h)) => crate::core::add::sub(&number(h), &positive_dummy())?,
            (None, None) => return Ok(None),
        };
        rule.insert(parameter, written);
    }
    if rule.is_empty() {
        return Ok(None);
    }
    let written: Basic = match replaced(e, &rule) {
        Ok(w) => w,
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if is(&written, Predicate::positive) == Some(true) {
        return Ok(Some(Basic::one()));
    }
    if is(&written, Predicate::negative) == Some(true) {
        return Ok(Some(int(-1)));
    }
    if is(&written, Predicate::zero) == Some(true) {
        return Ok(Some(zero()));
    }
    Ok(None)
}

fn nonpositive_base(expr: &Basic, x: &Basic, x0: &Basic, facts: &Facts) -> PolyResult<Option<Basic>> {
    if !is_infinity(x0) {
        return Ok(None);
    }
    let (coefficient, power) = crate::core::expr::as_independent(expr, x, false)?;
    if !power.is_pow() {
        return Ok(None);
    }
    let (base, exponent) = (&power.args()[0], &power.args()[1]);
    let slope: Basic = crate::core::function::derivative(exponent, x)?;
    let linear: Basic = crate::core::add::sub(exponent, &crate::core::mul::mul(&[slope.clone(), x.clone()])?)?;
    if base.free_symbols().contains(x) || slope.free_symbols().contains(x) || linear != zero() {
        return Ok(None);
    }
    let Some(upwards) = decide_sign(&slope, facts)? else {
        return Ok(None);
    };
    if upwards == zero() {
        return Ok(None);
    }
    let growing: bool = (upwards == Basic::one()) == matches!(x0.head(), Head::Infinity);
    let zoo: Basic = Basic::atom(Head::ComplexInfinity);
    if holds(&eq(base, &zero())?, facts)? {
        return Ok(Some(if growing { zero() } else { zoo }));
    }
    if !holds(&lt(base, &zero())?, facts)? {
        return Ok(None);
    }
    if holds(&eq(base, &int(-1))?, facts)? {
        return Ok(Some(Basic::atom(Head::NaN)));
    }
    let small: Option<bool> = evaluate(&normalize(&and_(&[gt(base, &int(-1))?, lt(base, &zero())?]))?, facts)?;
    let large: Option<bool> = evaluate(&normalize(&lt(base, &int(-1))?)?, facts)?;
    if small != Some(true) && large != Some(true) {
        return Ok(None);
    }
    if (small == Some(true)) == growing {
        return Ok(Some(zero()));
    }
    if coefficient != Basic::one() {
        return Ok(Some(crate::core::mul::mul(&[zoo, coefficient])?));
    }
    Ok(Some(zoo))
}

fn run(engine: Option<Engine>, e: &Basic, x: &Basic, x0: &Basic, direction: &str) -> R {
    match engine {
        Some(f) => f(e, x),
        None => continuous(e, x, x0, direction),
    }
}

fn limit_under(
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    facts: &Facts,
    assumptions: &[Basic],
    depth: usize,
    engine: Option<Engine>,
) -> R {
    crate::timeout::check()?;
    let on_equations: Basic = if depth > 0 {
        on_the_equations(expr, x, facts)?
    } else {
        expr.clone()
    };
    let expr: &Basic = &on_equations;
    let unevaluated = || crate::core::limits::limit_node(expr, x, x0, direction);
    if engine.is_none() {
        if let Some(special) = nonpositive_base(expr, x, x0, facts)? {
            return Ok(special);
        }
    }
    let engine_: &dyn Fn(&Basic, &Basic) -> R = &|e: &Basic, v: &Basic| run(engine, e, v, x0, direction);
    for pole in pole_classes(expr, x, facts)? {
        // the facts put the parameter at poles of a gamma function of the expression (an integer a > 1 in
        // gamma(1 - a)): the limit of the expression written there
        if holds(&pole.condition, facts)? {
            if let Some(at_poles) = pole_value(&pole, expr, x, x0, direction, facts, engine_)? {
                return Ok(at_poles);
            }
        }
    }
    let (abstracted, mut back) = abstract_(expr, facts, x)?;
    let value: Basic = match engine_(&abstracted, x) {
        Ok(v) => v,
        Err(PolyError::NotImplemented(message)) if !message.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            let Some(dependency) = dependency_of(&message, &back, facts)? else {
                return unevaluated();
            };
            if depth > MAX_DEPTH {
                return unevaluated();
            }
            let PinnedValue {
                value: pinned,
                dependency: following,
            } = pinned_value(engine_, expr, x, facts, &dependency)?;
            match pinned {
                None => {
                    let Some(following) = following else {
                        return unevaluated();
                    };
                    return split(expr, x, x0, direction, facts, assumptions, &following, depth, engine);
                }
                Some((value, pinned_back)) => {
                    back = pinned_back;
                    value
                }
            }
        }
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => return unevaluated(),
        Err(e) => return Err(e),
    };
    let of_parameters: Basic = match replaced(&value, &back) {
        Ok(of_parameters) => of_parameters,
        // (bounds whose ends are not known real once the dummies are the parameters again: AccumBounds(-b**b, b**b),
        // the limit of x**b*sin(1/(x - b)) at b under b > 0, raised)
        Err(PolyError::Value(_)) => return unevaluated(),
        Err(e) => return Err(e),
    };
    let mut result: Basic = unimodular_signs_apart(&of_parameters, facts)?;
    let undecided_: Option<Basic> = undecided(&result)?;
    if let Some(u) = &undecided_ {
        if depth <= MAX_DEPTH {
            if let Some(decided) = decide_sign(u, facts)? {
                let sign: Basic = Basic::new(Head::Function(Function::Sign), vec![u.clone()]);
                let mut rule: HashMap<Basic, Basic> = [(sign, decided.clone())].into_iter().collect();
                // (oo**(c - b), the limit of x**(c - b) times a constant, too: it stayed, and the limit of
                // gamma(x + c)/gamma(x + b) at oo was not found)
                let power: Basic = if decided == Basic::one() {
                    Basic::oo()
                } else if decided == zero() {
                    Basic::one()
                } else {
                    zero()
                };
                // (0**u: 0 for u > 0, 1 at u = 0, an infinity of a direction the engine did not say for u < 0)
                let power_of_zero: Basic = if decided == Basic::one() {
                    zero()
                } else if decided == zero() {
                    Basic::one()
                } else {
                    Basic::zoo()
                };
                for atom in result.atoms(Some(&|n: &Basic| n.is_pow())) {
                    if atom.args()[1] != *u {
                        continue;
                    }
                    if matches!(atom.args()[0].head(), Head::Infinity) {
                        rule.insert(atom, power.clone());
                    } else if atom.args()[0] == zero() {
                        rule.insert(atom, power_of_zero.clone());
                    }
                }
                result = replaced(&result, &rule)?;
                if decided == zero() && has_head(&result, &|n| matches!(n.head(), Head::NaN)) {
                    // oo*sign(u) where u vanishes says nothing: the leading term the engine found is not there
                    // (x/gamma(a) at a = 0 is 0, and the limit at infinity was nan)
                    return unevaluated();
                }
                return finish(
                    &result,
                    u,
                    &decided,
                    expr,
                    x,
                    x0,
                    direction,
                    facts,
                    assumptions,
                    depth,
                    engine,
                );
            }
            return split(expr, x, x0, direction, facts, assumptions, u, depth, engine);
        }
        return unevaluated();
    }
    if is_limit(&result) && depth <= MAX_DEPTH {
        for parameter in parameters(expr, x) {
            if cases(&parameter, facts, assumptions)?.len() > 1 {
                return split(expr, x, x0, direction, facts, assumptions, &parameter, depth, engine);
            }
        }
    }
    if depth <= MAX_DEPTH && !is_limit(&result) {
        if let Some(degenerate) = degenerate_parameter(&result, expr, x, facts, assumptions, engine_)? {
            return split(expr, x, x0, direction, facts, assumptions, &degenerate, depth, engine);
        }
    }
    let final_: Basic = undirected(&result, expr, x, x0, direction)?;
    if depth <= MAX_DEPTH {
        return with_pole_cases(&final_, expr, x, x0, direction, facts, engine_);
    }
    Ok(final_)
}

/// Values of a parameter at which a gamma function of the expression has a
/// pole: `condition` on the parameter, which is `written` there (a number,
/// or an expression in the integer `dummy`, whose value in the parameter is
/// `index`) (`_PoleClass`).
struct PoleClass {
    parameter: Basic,
    condition: Basic,
    written: Basic,
    dummy: Option<Basic>,
    index: Basic,
}

fn is_gamma(e: &Basic) -> bool {
    e.is_function(Function::Gamma)
}

/// The gamma functions of `e` sorted by their text (`sorted(e.atoms(Gamma),
/// key=str)`).
fn gamma_atoms(e: &Basic) -> Vec<Basic> {
    let mut nodes: Vec<Basic> = e.atoms(Some(&is_gamma));
    nodes.sort_by_cached_key(|node| node.to_string());
    nodes
}

/// The poles of the gamma functions `gamma(k*p + m)` of `expr` (`p` a real
/// parameter, rational `k` and `m`, no variable) within the bounds the
/// facts give `p`: each one when they are at most `MAX_ZEROS` in a range
/// bounded below, otherwise the class of the integers `k*p + m <= 0`. The
/// poles of the first such function which has some (`_pole_classes`).
fn pole_classes(expr: &Basic, x: &Basic, facts: &Facts) -> PolyResult<Vec<PoleClass>> {
    use crate::core::add::{add, sub};
    use crate::core::mul::div;
    use crate::numbers::{rat_ceil, rat_floor, Int};
    let atoms: Vec<Basic> = gamma_atoms(expr);
    for node in &atoms {
        if node.free_symbols().contains(x) {
            continue;
        }
        let u: &Basic = &node.args()[0];
        let symbols: Vec<Basic> = sorted_symbols(u);
        if symbols.len() != 1 || !facts.real.contains(&symbols[0]) {
            continue;
        }
        let parameter: &Basic = &symbols[0];
        let Some((slope, shift)) = linear(u, parameter)? else {
            continue;
        };
        if known_value(parameter, facts)?.is_some() {
            continue;
        }
        let StrictBounds { mut low, mut high } = strict_bounds(parameter, facts)?;
        if slope < Rat::ZERO {
            std::mem::swap(&mut low, &mut high);
        }
        let mut below: Option<Rat> = low.map(|l| &slope * &l + &shift);
        let above: Option<Rat> = high.map(|h| &slope * &h + &shift);
        for other in &atoms {
            // a gamma function of the same parameter whose sign the facts state (a case of a split on it)
            // is at no pole: gamma(a) > 0 keeps a + 1 off the integers below 2
            if holds(&gt(other, &zero())?, facts)? || holds(&lt(other, &zero())?, facts)? {
                let difference: Basic = crate::core::function::expand_method(&sub(&other.args()[0], u)?)?;
                if let Some(d) = difference.as_rational().filter(|d| d.is_int()) {
                    let bound: Rat = -d.clone();
                    if below.as_ref().map_or(true, |b| *b < bound) {
                        below = Some(bound);
                    }
                }
            }
        }
        // the largest pole below the upper bound
        let mut top: Int = Int::ZERO;
        if let Some(above) = above.as_ref().filter(|a| **a <= Rat::ZERO) {
            top = rat_ceil(above) - Int::ONE;
        }
        // the parameter at u = z
        let parameter_at = |z: &Basic| -> R { div(&sub(z, &number(&shift))?, &number(&slope)) };
        if let Some(below) = &below {
            let bottom: Int = rat_floor(below) + Int::ONE;
            if bottom > top {
                continue;
            }
            if &top - &bottom < Int::from(MAX_ZEROS) {
                let mut classes: Vec<PoleClass> = Vec::new();
                let mut z: Int = top;
                while z >= bottom {
                    let value: Basic = parameter_at(&Basic::integer(z.clone()))?;
                    classes.push(PoleClass {
                        parameter: parameter.clone(),
                        condition: eq(parameter, &value)?,
                        written: value,
                        dummy: None,
                        index: zero(),
                    });
                    z -= Int::ONE;
                }
                return Ok(classes);
            }
        }
        let j: Basic =
            crate::core::symbol::Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
        let unit: bool = (slope == Rat::ONE || slope == -Rat::ONE) && shift.is_int();
        let integer: Basic = crate::assumptions::facts::element(
            if unit { parameter } else { u },
            &Basic::new(Head::Integers, Vec::new()),
        )?;
        let condition: Basic = if above.as_ref().is_some_and(|a| *a <= Rat::ONE) {
            integer
        } else {
            and_(&[integer, crate::core::relational::le(u, &zero())?])
        };
        let top_: Basic = Basic::integer(top);
        return Ok(vec![PoleClass {
            parameter: parameter.clone(),
            condition,
            written: parameter_at(&add(&[top_.clone(), crate::core::mul::neg(&j)?])?)?,
            dummy: Some(j),
            index: sub(&top_, u)?,
        }]);
    }
    Ok(Vec::new())
}

/// `e` with the gamma functions of an integer which is not positive written
/// `zoo` (the node of a symbolic one stays) (`_at_the_poles`).
fn at_the_poles(e: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in gamma_atoms(e) {
        let argument: &Basic = &node.args()[0];
        if is(argument, Predicate::integer) == Some(true) && is(argument, Predicate::nonpositive) == Some(true) {
            rule.insert(node, Basic::zoo());
        }
    }
    if rule.is_empty() {
        Ok(e.clone())
    } else {
        replaced(e, &rule)
    }
}

/// The value, `None` where it raises `ValueError`, `TypeError` or
/// `PoleError`.
fn defined(value: R) -> PolyResult<Option<Basic>> {
    match value {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

/// `e` with one node replaced.
fn replaced_one(e: &Basic, old: &Basic, new: &Basic) -> R {
    replaced(e, &[(old.clone(), new.clone())].into_iter().collect())
}

/// The limit of the expression written at the values of a class of poles;
/// `None` when the expression is defined there (`1/gamma(a)`: the generic
/// result is trusted) (`_pole_value`).
fn pole_value(
    pole: &PoleClass,
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    facts: &Facts,
    engine: Engine,
) -> PolyResult<Option<Basic>> {
    let written: R = replaced_one(expr, &pole.parameter, &pole.written).and_then(|e| at_the_poles(&e));
    let Some(instance) = defined(written)? else {
        return Ok(None);
    };
    if !has_head(&instance, &|n| matches!(n.head(), Head::ComplexInfinity | Head::NaN)) {
        return Ok(None);
    }
    let mut value: Basic = if !instance.has(x) {
        instance
    } else {
        let (abstracted, back) = abstract_(&instance, facts, x)?;
        match engine(&abstracted, x).and_then(|value| replaced(&value, &back)) {
            Ok(value) => value,
            Err(err) if not_ported(&err) => return Err(err),
            Err(PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) => {
                crate::core::limits::limit_node(&instance, x, x0, direction)?
            }
            Err(err) => return Err(err),
        }
    };
    if let Some(dummy) = &pole.dummy {
        value = replaced_one(&value, dummy, &pole.index)?;
    }
    Ok(Some(value))
}

/// The result with cases for the values of a parameter at which the
/// expression itself is not defined because a gamma function of it has a
/// pole (isolated values, which the generic answer does not see:
/// `polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)` has the limit `zeta(a)`
/// at 1 for `a > 1`, and is `zoo` for every `x` at the integers `a >= 2`).
/// The limit is that of the expression written at these values; no case
/// when it is what the result gives there (`_with_pole_cases`).
fn with_pole_cases(
    result: &Basic,
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    facts: &Facts,
    engine: Engine,
) -> R {
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for pole in pole_classes(expr, x, facts)? {
        let Some(value) = pole_value(&pole, expr, x, x0, direction, facts, engine)? else {
            continue;
        };
        let written: R = replaced_one(result, &pole.parameter, &pole.written).and_then(|e| at_the_poles(&e));
        let Some(mut generic) = defined(written)? else {
            continue;
        };
        if let Some(dummy) = &pole.dummy {
            generic = replaced_one(&generic, dummy, &pole.index)?;
        }
        if value == generic {
            continue;
        }
        pieces.push((value, pole.condition));
    }
    if pieces.is_empty() || is_limit(result) {
        // (the cases of a limit which is not found say nothing more)
        return Ok(result.clone());
    }
    let mut merged: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for (value, condition) in pieces {
        match merged.iter_mut().find(|(existing, _)| *existing == value) {
            Some(entry) => entry.1.push(condition),
            None => merged.push((value, vec![condition])),
        }
    }
    let mut cases: Vec<(Basic, Basic)> = merged
        .into_iter()
        .map(|(value, conditions)| (value, crate::core::logic::or_(&conditions)))
        .collect();
    if matches!(result.head(), Head::Piecewise) {
        cases.extend(
            result
                .args()
                .iter()
                .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone())),
        );
    } else {
        cases.push((result.clone(), true_()));
    }
    crate::functions::elementary::piecewise::piecewise(&cases)
}

fn engine_value(engine: Engine, instance: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let value = match crate::timeout::attempt_within(crate::settings::settings().timeout, || engine(instance, x)) {
        Ok(v) => v,
        Err(e) if not_ported(&e) => return Err(e),
        Err(PolyError::TimeLimit(m)) => return Err(PolyError::TimeLimit(m)),
        Err(_) => return Ok(None),
    };
    match value {
        Some(v) if !is_limit(&v) && !has_bounds(&v) => Ok(Some(v)),
        _ => Ok(None),
    }
}

fn degenerate_parameter(
    result: &Basic,
    expr: &Basic,
    x: &Basic,
    facts: &Facts,
    assumptions: &[Basic],
    engine: Engine,
) -> PolyResult<Option<Basic>> {
    for parameter in parameters(expr, x) {
        if cases(&parameter, facts, assumptions)?.len() <= 1 {
            continue;
        }
        let rule: HashMap<Basic, Basic> = [(parameter.clone(), zero())].into_iter().collect();
        let generic: Basic = replaced(result, &rule)?;
        let instance: Basic = replaced(expr, &rule)?;
        if has_head(&generic, &|n| matches!(n.head(), Head::ComplexInfinity | Head::NaN)) {
            return Ok(Some(parameter));
        }
        if let Some(value) = engine_value(engine, &instance, x)? {
            if same_limit(&value, &generic)? == Some(false) {
                return Ok(Some(parameter));
            }
        }
    }
    Ok(None)
}

fn same_limit(first: &Basic, second: &Basic) -> PolyResult<Option<bool>> {
    if first == second {
        return Ok(Some(true));
    }
    if is(first, Predicate::infinite) == Some(true) || is(second, Predicate::infinite) == Some(true) {
        return Ok(Some(first == second));
    }
    let difference: Basic = crate::core::add::sub(first, second)?;
    let simplified = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::simplify::simplify::simplify(&difference, &crate::simplify::simplify::Options::default())
    })?;
    let Some(d) = simplified else { return Ok(None) };
    if d == zero() {
        return Ok(Some(true));
    }
    if crate::core::assumptions::is_number(&d) && is(&d, Predicate::zero) == Some(false) {
        return Ok(Some(false));
    }
    Ok(None)
}

fn undirected(result: &Basic, expr: &Basic, x: &Basic, x0: &Basic, direction: &str) -> R {
    let zoo: Basic = Basic::atom(Head::ComplexInfinity);
    if !(is(result, Predicate::infinite) == Some(true) && *result != zoo && !matches!(result.head(), Head::NaN)) {
        return Ok(result.clone());
    }
    let free = expr.free_symbols();
    if free.len() != 1 || !free.contains(x) {
        return Ok(result.clone());
    }
    for sample in approach_samples(x0, direction)? {
        let Some(number) = crate::numeric::reliable_value(expr, 30, &[(x.clone(), sample)]) else {
            return Ok(result.clone());
        };
        let (re, im) = crate::core::evalf::parts(&number);
        let (re, im) = (re.to_f64().value(), im.to_f64().value());
        if !re.is_finite() || !im.is_finite() {
            return Ok(result.clone());
        }
        if im.abs() > 1e-12 * re.abs().max(1.0) {
            return Ok(zoo);
        }
    }
    Ok(result.clone())
}

fn approach_samples(x0: &Basic, direction: &str) -> PolyResult<Vec<Basic>> {
    let r = |p: i64, q: i64| crate::core::mul::div(&int(p), &int(q));
    match x0.head() {
        Head::Infinity => return Ok(vec![int(7), r(31, 2)?, int(101)]),
        Head::NegativeInfinity => return Ok(vec![int(-7), r(-31, 2)?, int(-101)]),
        _ => {}
    }
    if !crate::core::assumptions::is_number(x0) {
        return Ok(Vec::new());
    }
    let mut out: Vec<Basic> = Vec::new();
    for q in [10, 100, 1000] {
        let h: Basic = r(1, q)?;
        let step: Basic = if direction == "+" {
            h
        } else {
            crate::core::mul::neg(&h)?
        };
        out.push(crate::core::add::add(&[x0.clone(), step])?);
    }
    Ok(out)
}

fn sign_case(undecided: &Basic, decided: &Basic) -> R {
    if *decided == Basic::one() {
        return gt(undecided, &zero());
    }
    if *decided == int(-1) {
        return lt(undecided, &zero());
    }
    eq(undecided, &zero())
}

fn finish(
    result: &Basic,
    undecided_: &Basic,
    decided: &Basic,
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    facts: &Facts,
    assumptions: &[Basic],
    depth: usize,
    engine: Option<Engine>,
) -> R {
    if undecided(result)?.is_none() {
        return Ok(result.clone());
    }
    let extra: Vec<Basic> = with(&sign_case(undecided_, decided)?, assumptions);
    let facts2: Facts = case_facts(&extra, facts)?;
    limit_under(expr, x, x0, direction, &facts2, &[and_(&extra)], depth + 1, engine)
}

fn undecided(result: &Basic) -> PolyResult<Option<Basic>> {
    let nodes: Vec<Basic> = result.preorder();
    for n in &nodes {
        if matches!(n.head(), Head::Function(Function::Sign)) {
            return Ok(Some(n.args()[0].clone()));
        }
    }
    for n in &nodes {
        if n.is_pow() && (is_infinity(&n.args()[0]) || n.args()[0] == zero()) && !n.args()[1].free_symbols().is_empty()
        {
            return Ok(Some(n.args()[1].clone()));
        }
    }
    for n in &nodes {
        if n.is_mul() && n.args().iter().any(is_infinity) && !n.free_symbols().is_empty() {
            // (a turning direction exp(I*t) has no sign: oo*exp(I*pi*(c - 1)) is decided)
            let real: Vec<Basic> = n.free_symbols().into_iter().collect();
            let mut others: Vec<Basic> = Vec::new();
            for a in n.args() {
                if !is_infinity(a) && !is_unimodular(a, &real)? {
                    others.push(a.clone());
                }
            }
            if !others.is_empty() {
                let product: Basic = crate::core::mul::mul(&others)?;
                if !product.free_symbols().is_empty() {
                    return Ok(Some(product));
                }
            }
        }
    }
    Ok(None)
}

/// Whether `f` is `exp(I*t)` or `(-1)**t` for a polynomial `t` with real
/// coefficients in the `real` parameters: a number of modulus 1, which has no
/// sign (`_is_unimodular`).
fn is_unimodular(f: &Basic, real: &[Basic]) -> PolyResult<bool> {
    let i: Basic = Basic::imaginary_unit();
    let real_polynomial = |t: &Basic| -> bool {
        !t.has(&i)
            && t.free_symbols().iter().all(|s| real.contains(s))
            && crate::core::expr::polynomial_like(t, &sorted_symbols(t), crate::core::expr::PolynomialKind::Polynomial)
                == Some(true)
    };
    if f.is_function(Function::Exp) {
        let (coefficient, rest) = crate::core::expr::as_independent(&f.args()[0], &i, false)?;
        return Ok(rest == i && real_polynomial(&coefficient));
    }
    Ok(f.is_pow() && f.args()[0] == int(-1) && real_polynomial(&f.args()[1]))
}

/// `result` with `sign(exp(I*t)*u)`, `t` a real polynomial in the real
/// parameters, written `exp(I*t)*sign(u)`: the direction of an infinity which
/// turns with a parameter. Its sign cannot be split into cases (a complex
/// number has none), the sign of `u` can (the limit of sympy/sympy#5172 at `r
/// = -1`, `c > 1`, is `oo*sign(exp(I*pi*(c - 1))*(1 - 2**(c - 1)))`,
/// `-oo*exp(I*pi*(c - 1))`) (`_unimodular_signs_apart`).
fn unimodular_signs_apart(result: &Basic, facts: &Facts) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for atom in result.atoms(Some(&|n: &Basic| n.is_function(Function::Sign))) {
        let argument: Basic = crate::core::exprtools::factor_terms(&atom.args()[0], false, false, false, true)?;
        let mut turning: Vec<Basic> = Vec::new();
        let mut rest: Vec<Basic> = Vec::new();
        for f in crate::core::expr::factors_of(&argument) {
            if is_unimodular(&f, &facts.real)? {
                turning.push(f);
            } else {
                rest.push(f);
            }
        }
        if !turning.is_empty() {
            let direction: Basic = crate::functions::elementary::complexes::sign(&crate::core::mul::mul(&rest)?)?;
            let turned: Basic = crate::core::mul::mul(&turning)?;
            rule.insert(atom, crate::core::mul::mul(&[turned, direction])?);
        }
    }
    if rule.is_empty() {
        return Ok(result.clone());
    }
    replaced(result, &rule)
}

fn split(
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    facts: &Facts,
    assumptions: &[Basic],
    dependency: &Basic,
    depth: usize,
    engine: Option<Engine>,
) -> R {
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for case in cases(dependency, facts, assumptions)? {
        let extra: Vec<Basic> = with(&case, assumptions);
        let facts2: Facts = case_facts(&extra, facts)?;
        let combined: Vec<Basic> = vec![and_(&extra)];
        if is_true(&case) {
            return limit_under(expr, x, x0, direction, &facts2, &combined, depth + 1, engine);
        }
        let value: Basic = limit_under(expr, x, x0, direction, &facts2, &combined, depth + 1, engine)?;
        let value: Basic = verified_piece(&value, &case, expr, x, x0, direction, &facts2, &combined, depth, engine)?;
        pieces.push((value, case));
    }
    if pieces.is_empty() {
        return crate::core::limits::limit_node(expr, x, x0, direction);
    }
    let result: Basic = piecewise(&pieces)?;
    if matches!(result.head(), Head::Piecewise) {
        EXCLUSIVE.with(|exclusive| {
            let mut exclusive = exclusive.borrow_mut();
            if exclusive.len() > 256 {
                exclusive.clear();
            }
            exclusive.insert(result.clone());
        });
    }
    Ok(result)
}

thread_local! {
    /// The results of [`split`]: their conditions exclude one another (unions of sign cases), which
    /// [`piecewise`] need not say again when one of them is a piece of the next split. (A node which is not
    /// here gets the conditions of an ordered `Piecewise`, which are right for every one.) (`_EXCLUSIVE`)
    static EXCLUSIVE: std::cell::RefCell<std::collections::HashSet<Basic>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

fn verified_piece(
    value: &Basic,
    case: &Basic,
    expr: &Basic,
    x: &Basic,
    x0: &Basic,
    direction: &str,
    facts: &Facts,
    assumptions: &[Basic],
    depth: usize,
    engine: Option<Engine>,
) -> R {
    if is_limit(value) || matches!(value.head(), Head::Piecewise) || has_bounds(value) || depth > MAX_DEPTH {
        return Ok(value.clone());
    }
    let params: Vec<Basic> = parameters(expr, x);
    let engine_: &dyn Fn(&Basic, &Basic) -> R = &|e: &Basic, v: &Basic| run(engine, e, v, x0, direction);
    let mut wrong: bool = false;
    // (points of the case which the assumptions exclude say nothing: a*(1 - a) < 0 under a < 1 is a < 0)
    let mut under_parts: Vec<Basic> = vec![case.clone()];
    under_parts.extend(assumptions.iter().cloned());
    let under: Basic = and_(&under_parts);
    for point in points_of(&under, &params, 4)? {
        let Some(instance) = engine_value(engine_, &replaced(expr, &point)?, x)? else {
            continue;
        };
        if same_limit(&instance, &replaced(value, &point)?)? == Some(false) {
            let singular: Option<Basic> = match vanishing_base(value, &point, facts, assumptions)? {
                Some(base) => Some(base),
                None => vanishing_leading_coefficient(expr, x, &point, facts, assumptions)?,
            };
            if let Some(singular) = singular {
                // the piece is not defined at the point, a degenerate value of the parameters (r = -1 in
                // (2/(r + 1))**c, sympy/sympy#5172): the sign cases of the base which vanishes there, not of the
                // differences of the parameters
                return split(expr, x, x0, direction, facts, assumptions, &singular, depth + 1, engine);
            }
            wrong = true;
            break;
        }
    }
    if !wrong {
        return Ok(value.clone());
    }
    for (i, first) in params.iter().enumerate() {
        for second in &params[i + 1..] {
            let difference: Basic = crate::core::add::sub(first, second)?;
            if cases(&difference, facts, assumptions)?.len() > 1 {
                return split(
                    expr,
                    x,
                    x0,
                    direction,
                    facts,
                    assumptions,
                    &difference,
                    depth + 1,
                    engine,
                );
            }
        }
    }
    crate::core::limits::limit_node(expr, x, x0, direction)
}

/// The expression with the fewest symbols, then the first as printed.
fn simplest(found: Vec<Basic>) -> Option<Basic> {
    found
        .into_iter()
        .min_by_key(|e| (e.free_symbols().len(), e.to_string()))
}

/// Whether `e`, an expression in the parameters, vanishes at the `point` and
/// has a sign which the facts do not decide.
fn vanishes_undecided(
    e: &Basic,
    point: &HashMap<Basic, Basic>,
    facts: &Facts,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    Ok(replaced(e, point)? == zero() && cases(e, facts, assumptions)?.len() > 1)
}

/// A base of a power with a negative or symbolic exponent in `value` (a
/// denominator), polynomial in the parameters, which vanishes at the `point`
/// and whose sign the facts do not decide; `None` when the value is defined
/// there (`_vanishing_base`).
fn vanishing_base(
    value: &Basic,
    point: &HashMap<Basic, Basic>,
    facts: &Facts,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for node in value.atoms(Some(&|n: &Basic| n.is_pow())) {
        if is(&node.args()[1], Predicate::extended_nonnegative) == Some(true) {
            continue;
        }
        let base: &Basic = &node.args()[0];
        let symbols: Vec<Basic> = sorted_symbols(base);
        if symbols.is_empty()
            || crate::core::expr::polynomial_like(base, &symbols, crate::core::expr::PolynomialKind::Polynomial)
                != Some(true)
        {
            continue;
        }
        if vanishes_undecided(base, point, facts, assumptions)? {
            found.push(base.clone());
        }
    }
    Ok(simplest(found))
}

/// The degree and the leading coefficient in `x` of the polynomial `e` in
/// `x`; the degree -1 when a term is not a coefficient times a natural power.
fn leading_in(e: &Basic, x: &Basic) -> PolyResult<(i64, Basic)> {
    let mut degree: i64 = -1;
    let mut leading: Basic = zero();
    for term in crate::core::expr::terms_of(&crate::core::function::expand_default(e)?) {
        let (coefficient, dependent) = crate::core::expr::as_independent(&term, x, false)?;
        let (base, exponent) = crate::core::expr::as_base_exp(&dependent)?;
        let k: i64 = if dependent == Basic::one() {
            0
        } else if base == *x && exponent.is_integer_value() {
            exponent.to_string().parse::<i64>().unwrap_or(-1)
        } else {
            -1
        };
        if k < 0 {
            return Ok((-1, leading));
        }
        if k > degree {
            (degree, leading) = (k, coefficient);
        } else if k == degree {
            leading = crate::core::add::add(&[leading, coefficient])?;
        }
    }
    Ok((degree, leading))
}

/// The leading coefficient in `x` of a numerator or denominator of a base of
/// a power in `expr`, polynomial in `x`, which vanishes at the `point` of the
/// parameters and whose sign the facts do not decide: there the degree drops
/// and the generic limit need not hold (`n + r*(n - r + 1)` is `-2` at `r =
/// -1`, sympy/sympy#5172); `None` when there is none
/// (`_vanishing_leading_coefficient`).
fn vanishing_leading_coefficient(
    expr: &Basic,
    x: &Basic,
    point: &HashMap<Basic, Basic>,
    facts: &Facts,
    assumptions: &[Basic],
) -> PolyResult<Option<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for node in expr.atoms(Some(&|n: &Basic| n.is_pow() && n.args()[0].free_symbols().contains(x))) {
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&node.args()[0])?;
        for polynomial in [numerator, denominator] {
            if crate::core::expr::polynomial_like(
                &polynomial,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Polynomial,
            ) != Some(true)
            {
                continue;
            }
            let (degree, leading) = leading_in(&polynomial, x)?;
            if degree <= 0 || leading.free_symbols().is_empty() {
                continue;
            }
            if vanishes_undecided(&leading, point, facts, assumptions)? {
                found.push(leading);
            }
        }
    }
    Ok(simplest(found))
}

/// Whether the assumptions of the symbol `parameter` allow the rational
/// `value` (`_admissible`).
fn admissible(parameter: &Basic, value: &Basic) -> bool {
    [
        Predicate::positive,
        Predicate::negative,
        Predicate::nonnegative,
        Predicate::nonpositive,
        Predicate::nonzero,
        Predicate::integer,
    ]
    .into_iter()
    .all(|p| is(parameter, p) != Some(true) || is(value, p) == Some(true))
}

fn points_of(case: &Basic, params: &[Basic], count: usize) -> PolyResult<Vec<HashMap<Basic, Basic>>> {
    let r = |p: i64, q: i64| crate::core::mul::div(&int(p), &int(q));
    let candidates: Vec<Basic> = vec![
        int(2),
        r(1, 2)?,
        int(-1),
        int(3),
        r(-5, 2)?,
        int(0),
        int(1),
        int(5),
        int(-3),
        int(-2),
        int(-4),
    ];
    let mut found: Vec<HashMap<Basic, Basic>> = Vec::new();
    let k: usize = params.len();
    let total: usize = candidates.len().pow(k as u32);
    for index in 0..total {
        // itertools.product order: the last parameter varies fastest
        let mut choice: Vec<usize> = vec![0; k];
        let mut rest: usize = index;
        for j in (0..k).rev() {
            choice[j] = rest % candidates.len();
            rest /= candidates.len();
        }
        if !params.iter().zip(&choice).all(|(p, c)| admissible(p, &candidates[*c])) {
            // (a point which the assumptions of a symbol exclude: p = -1 for a positive p, where (-1)**x has no
            // limit, made the piece 0 of p**x under p < 1 an unevaluated limit)
            continue;
        }
        let point: HashMap<Basic, Basic> = params
            .iter()
            .cloned()
            .zip(choice.iter().map(|c| candidates[*c].clone()))
            .collect();
        let holds: bool = match replaced(case, &point) {
            Ok(b) => is_true(&b),
            // (1/b > 0 at b = 0: no comparison with zoo)
            Err(PolyError::Type(_)) => continue,
            Err(e) => return Err(e),
        };
        if holds {
            found.push(point);
            if found.len() >= count {
                break;
            }
        }
    }
    Ok(found)
}

fn piecewise(pieces: &[(Basic, Basic)]) -> R {
    let mut flat: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in pieces {
        if matches!(value.head(), Head::Piecewise) {
            // the pieces of a Piecewise are ordered: a condition holds
            // when the previous ones fail
            // (the cases of a split exclude one another, and so do their unions; saying so again left
            // ~((zeta(a) > 0) | Eq(Mod(a, 4), 0)) next to (zeta(a) < 0) | Eq(Mod(a, 4), 2), which no
            // simplification of the formulas removes)
            let ordered: bool = !EXCLUSIVE.with(|exclusive| exclusive.borrow().contains(value));
            let mut previous: Vec<Basic> = Vec::new();
            for pair in value.args() {
                let (e, c) = (&pair.args()[0], &pair.args()[1]);
                let mut parts: Vec<Basic> = vec![condition.clone(), c.clone()];
                // (the last condition is written true when it is the rest of the others: taken alone it was the
                // whole case, and the limit of gamma(x + a)/gamma(x) - x**a - x**b at a = 3, b = 1 was 0, not oo)
                if ordered || is_true(c) {
                    parts.extend(previous.iter().map(crate::core::logic::not_));
                }
                flat.push((e.clone(), and_(&parts)));
                previous.push(c.clone());
            }
        } else {
            flat.push((value.clone(), condition.clone()));
        }
    }
    let mut merged: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for (value, condition) in flat {
        match merged.iter_mut().find(|(v, _)| *v == value) {
            Some(entry) => entry.1.push(condition),
            None => merged.push((value, vec![condition])),
        }
    }
    if merged.len() == 1 {
        return Ok(merged[0].0.clone());
    }
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (value, conditions) in merged {
        pairs.push((value, condition(&crate::core::logic::or_(&conditions))?));
    }
    crate::functions::elementary::piecewise::piecewise(&pairs)
}

/// A condition on the parameters simplified over the reals when it is
/// polynomial (`(a > 0) & (a > 1)` is `a > 1`) (`_condition`).
fn condition(formula: &Basic) -> R {
    // the values of functions of the parameters compared with numbers (zeta(a) > 0, the sign the limit of
    // x**a*zeta(a, x) depends on) are variables of their own for the simplification: what holds for every
    // real value of them holds for theirs (the conditions were left as the cases had piled them up,
    // (zeta(a) <= 0) & (zeta(a) < 0) & Ne(zeta(a), 0) & ~(...))
    let mut names: HashMap<Basic, Basic> = HashMap::new();
    // (the atoms in the order they are first met, with the relations comparing them)
    let mut compared: Vec<(Basic, Vec<Basic>)> = Vec::new();
    let mut relations: Vec<Basic> = Vec::new();
    for node in formula.preorder() {
        if matches!(node.head(), Head::Relational(_)) && !relations.contains(&node) {
            relations.push(node);
        }
    }
    for relation in &relations {
        let (lhs, rhs) = (&relation.args()[0], &relation.args()[1]);
        for (side, other) in [(lhs, rhs), (rhs, lhs)] {
            if matches!(side.head(), Head::Function(_) | Head::Undefined(_))
                && !side.free_symbols().is_empty()
                && other.is_rational_class()
                && is(side, Predicate::extended_real) != Some(false)
            {
                match compared.iter_mut().find(|(a, _)| a == side) {
                    Some(entry) => entry.1.push(relation.clone()),
                    None => compared.push((side.clone(), vec![relation.clone()])),
                }
            }
        }
    }
    compared.sort_by_key(|(atom, _)| atom.to_string());
    for (atom, its) in &compared {
        // (only a value which is nowhere else: Eq(1/gamma(a), 0) holds at the poles of gamma, and of no
        // real number)
        let rule: HashMap<Basic, Basic> = its.iter().map(|r| (r.clone(), true_())).collect();
        let elsewhere: Basic = formula.xreplace(&rule);
        if !elsewhere.has(atom) {
            names.insert(
                atom.clone(),
                crate::core::symbol::Dummy::new("v", &[(Predicate::real, true)]).0,
            );
        }
    }
    let mut abstracted: Basic = formula.clone();
    if !names.is_empty() {
        let replaced_: Basic = formula.xreplace(&names);
        if crate::core::logic::is_boolean(&replaced_) {
            abstracted = replaced_;
        }
    }
    let simplified = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::assumptions::resolve::resolve(&abstracted, None, &[], None)
    })?;
    let mut simplified: Basic = match simplified {
        Some(s) if crate::core::logic::is_boolean(&s) => s,
        _ => return Ok(formula.clone()),
    };
    if simplified == abstracted && matches!(abstracted.head(), Head::And) && !names.is_empty() {
        // nothing came of the whole formula ((a < 0) & (a < 1) & (Eq(v, 0) | (w > 0)) with two values of
        // functions): the statements on the parameters alone are simplified together
        let dummies: Vec<&Basic> = names.values().collect();
        let touches = |c: &Basic| c.free_symbols().iter().any(|s| dummies.contains(&s));
        let alone: Vec<Basic> = abstracted
            .args()
            .iter()
            .filter(|c| crate::core::logic::is_boolean(c) && !touches(c))
            .cloned()
            .collect();
        let others: Vec<Basic> = abstracted
            .args()
            .iter()
            .filter(|c| crate::core::logic::is_boolean(c) && touches(c))
            .cloned()
            .collect();
        if alone.len() > 1 {
            let together = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                crate::assumptions::resolve::resolve(&and_(&alone), None, &[], None)
            })?;
            if let Some(together) = together.filter(crate::core::logic::is_boolean) {
                let mut parts: Vec<Basic> = vec![together];
                parts.extend(others);
                simplified = and_(&parts);
            }
        }
    }
    if !names.is_empty() {
        let inverse: HashMap<Basic, Basic> = names
            .iter()
            .map(|(atom, dummy)| (dummy.clone(), atom.clone()))
            .collect();
        let restored: Basic = simplified.xreplace(&inverse);
        return Ok(if crate::core::logic::is_boolean(&restored) {
            restored
        } else {
            formula.clone()
        });
    }
    Ok(simplified)
}

/// The limit of the sequence `expr` as `n -> oo` under the assumptions
/// (`limit_seq`), with cases on the signs of the bases of powers.
pub fn limit_seq(expr: &Basic, n: &Basic, assumptions: &[Basic], domain: Option<&Basic>) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let mut symbols: Vec<Basic> = expr.free_symbols().into_iter().collect();
    symbols.push(n.clone());
    let domain: Basic = domain.cloned().unwrap_or_else(reals);
    let facts: Facts = crate::assumptions::ask::facts_of(assumptions, Some(&domain), &symbols)?;
    limit_seq_under(expr, n, &facts, assumptions, 0)
}

fn limit_seq_under(expr: &Basic, n: &Basic, facts: &Facts, assumptions: &[Basic], depth: usize) -> R {
    let mut powers: Vec<Basic> = Vec::new();
    for p in expr.preorder() {
        if p.is_pow() && !powers.contains(&p) {
            powers.push(p);
        }
    }
    powers.sort_by_key(|p| p.to_string());
    let mut negative: Vec<Basic> = Vec::new();
    let oo: Basic = Basic::oo();
    for power in powers {
        let (base, exponent) = (&power.args()[0], &power.args()[1]);
        if !(exponent.has(n) && !base.has(n) && !base.free_symbols().is_empty()) {
            continue;
        }
        let s: Option<Basic> = decide_sign(base, facts)?;
        if s.is_none() && depth <= MAX_DEPTH {
            let mut pieces: Vec<(Basic, Basic)> = Vec::new();
            for case in cases(base, facts, assumptions)? {
                let extra: Vec<Basic> = with(&case, assumptions);
                let facts2: Facts = case_facts(&extra, facts)?;
                let value: Basic = limit_seq_under(expr, n, &facts2, &[and_(&extra)], depth + 1)?;
                if is_true(&case) {
                    return Ok(value);
                }
                pieces.push((value, case));
            }
            return if pieces.is_empty() {
                crate::core::limits::limit_node(expr, n, &oo, "-")
            } else {
                piecewise(&pieces)
            };
        }
        if s == Some(int(-1)) {
            negative.push(power);
        }
    }
    let seq: &dyn Fn(&Basic, &Basic) -> R = &sequence;
    if !negative.is_empty() {
        let mut magnitude: Basic = expr.clone();
        for power in &negative {
            let flipped: Basic = crate::core::power::pow(&crate::core::mul::neg(&power.args()[0])?, &power.args()[1])?;
            let rule: HashMap<Basic, Basic> = [(power.clone(), flipped)].into_iter().collect();
            magnitude = replaced(&magnitude, &rule)?;
        }
        let size: Basic = limit_under(&magnitude, n, &oo, "-", facts, assumptions, depth, Some(seq))?;
        let pieces: Vec<(Basic, Basic)> = if matches!(size.head(), Head::Piecewise) {
            size.args()
                .iter()
                .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                .collect()
        } else {
            vec![(size, true_())]
        };
        let mut out: Vec<(Basic, Basic)> = Vec::new();
        for (v, c) in pieces {
            let value: Basic = if v == zero() {
                zero()
            } else {
                crate::core::limits::limit_node(expr, n, &oo, "-")?
            };
            out.push((value, c));
        }
        return piecewise(&out);
    }
    limit_under(expr, n, &oo, "-", facts, assumptions, depth, Some(seq))
}

/// The series of `expr` in `x` at `x0` under the assumptions (`series`).
pub fn series(expr: &Basic, x: &Basic, x0: &Basic, n: i64, assumptions: &[Basic], domain: Option<&Basic>) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let mut symbols: Vec<Basic> = expr.free_symbols().into_iter().collect();
    symbols.push(x.clone());
    let domain: Basic = domain.cloned().unwrap_or_else(reals);
    let facts: Facts = crate::assumptions::ask::facts_of(assumptions, Some(&domain), &symbols)?;
    let (abstracted, back) = abstract_(expr, &facts, x)?;
    let expansion: Basic = crate::core::series::series(&abstracted, Some(x), x0, n, "+", None, &Basic::zero())?;
    replaced(&expansion, &back)
}

/// The helpers of the signs on the facts of `assumptions` (over the
/// reals, the free symbols of `e` and of the assumptions), for the
/// comparisons with Python: `strict_bounds` of the symbol `e` (low, high),
/// `decide_sign` and `bounded_sign` of `e` (the sign, `None`).
pub fn sign_probe(which: &str, e: &Basic, assumptions: &[Basic]) -> PolyResult<(Option<Basic>, Option<Basic>)> {
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().collect();
    for a in assumptions {
        symbols.extend(a.free_symbols());
    }
    let facts: Facts = crate::assumptions::ask::facts_of(assumptions, Some(&reals()), &symbols)?;
    match which {
        "strict_bounds" => {
            let StrictBounds { low, high } = strict_bounds(e, &facts)?;
            Ok((low.as_ref().map(number), high.as_ref().map(number)))
        }
        "decide_sign" => Ok((decide_sign(e, &facts)?, None)),
        _ => Ok((bounded_sign(e, &facts)?, None)),
    }
}

#[cfg(test)]
mod wave19_tests {
    use super::*;
    use crate::core::parsing::{parse, parse_boolean};

    #[test]
    fn points_with_parameters_and_powers_of_zero() {
        let x: Basic = parse("x", true).unwrap();
        for (text, point, assumption, expected) in [
            ("1/(x - c)", "c", "c < 1", "oo"),
            ("atan(1/(x - b))", "b", "b > 0", "pi/2"),
            ("x/(x - t)", "t", "t > 0", "oo"),
            ("exp(t*x)", "-oo", "t > 0", "0"),
            ("x**b", "0", "b > 0", "0"),
        ] {
            let e: Basic = parse(text, true).unwrap();
            let point: Basic = parse(point, true).unwrap();
            let given: Basic = parse_boolean(assumption, true).unwrap();
            let found: Basic = limit(&e, &x, &point, "+", &[given], None).unwrap();
            assert_eq!(found.to_string(), expected, "{text} at {point} under {assumption}");
        }
    }
}
