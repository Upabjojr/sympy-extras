//! Port of `sympy_extras/series/branchcuts.py`: limits of special functions
//! at a point of a branch cut, from the side on which the function is not
//! continuous.
//!
//! The series and the substitutions of the limit algorithm take the value
//! at the limit of the argument. On a cut this is the limit from one side of
//! it only: `expint(1, -1 - I*x)` tends to `conjugate(expint(1, -1))` as `x
//! -> 0+`, and `expint(1, -1)` is the limit of `expint(1, -1 + I*x)`. The
//! powers, the logarithm and the inverse functions have their own rules (the
//! leading terms with the direction); this module is for the others, told by
//! their values next to the point, and for the powers and logarithms inside
//! another function, which substitutes the point in its argument:
//! `sin(sqrt(-1 - I*x))` is `-sin(I*sqrt(1 + I*x))` for a small `x > 0`.
//! [`undecided_cut`] is for the limits whose side of a cut depends on the
//! sign of a parameter.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{numeric_value, parts, real_int, Complex, Real};
use crate::core::expr::{factors_of, is};
use crate::core::function::{expand_method, rebuild_evaluated, xreplace_evaluated};
use crate::core::limits::{limit, limit_node};
use crate::core::mul::{div, mul, neg};
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::error::{PolyError, PolyResult};
use crate::functions::Package;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The bits of the values compared (`_PREC`).
const PREC: usize = 160;

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

/// `Ok(None)` for Python's `NotImplementedError`, `ValueError` and
/// `PoleError`, which the caller catches.
pub(super) fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(None),
        Err(PolyError::Value(_) | PolyError::Pole(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// A function of the core or a hypergeometric function.
fn is_a_function(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(_) | Head::Hyper)
}

/// The nodes with `z` which lie in an argument of a function or in an
/// exponent of `e` (`_inside_functions`).
fn inside_functions(e: &Basic, z: &Basic) -> BTreeSet<Basic> {
    fn visit(node: &Basic, z: &Basic, inside: bool, found: &mut BTreeSet<Basic>) {
        if !node.has(z) {
            return;
        }
        if inside {
            found.insert(node.clone());
        }
        for (k, a) in node.args().iter().enumerate() {
            visit(a, z, inside || is_a_function(node) || (node.is_pow() && k == 1), found);
        }
    }
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    visit(e, z, false, &mut found);
    found
}

/// 1 when `base` tends to a negative number from the upper half plane, -1
/// from the lower one; `None` otherwise or when not known (`_side`).
fn side(base: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<i64>> {
    use crate::core::symbol::Dummy;
    if is(z0, Predicate::infinite) != Some(false) {
        return Ok(None);
    }
    let real: Basic = Dummy::new("x", &[(Predicate::real, true)]).0;
    if yes(&subs(base, z, &real)?, Predicate::extended_real) {
        return Ok(None);
    }
    let at: Basic = subs(base, z, z0)?;
    if !yes(&at, Predicate::extended_negative) || is(&at, Predicate::finite) == Some(false) {
        return Ok(None);
    }
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let place: Basic = if dir == "+" {
        add(&[z0.clone(), t.clone()])?
    } else {
        sub(z0, &t)?
    };
    let moved: Basic = subs(base, z, &place)?;
    let first = || -> R {
        let term: Basic =
            crate::core::series::as_leading_term(&sub(&moved, &at)?, std::slice::from_ref(&t), None, &Basic::zero())?;
        crate::functions::elementary::complexes::im(&crate::solvers::solvers::as_coeff_exponent(&term, &t)?.0)
    };
    let c: Basic = soft(first())?.unwrap_or_else(Basic::zero);
    if yes(&c, Predicate::positive) {
        return Ok(Some(1));
    }
    if yes(&c, Predicate::negative) {
        return Ok(Some(-1));
    }
    let mut found: Option<i64> = None;
    for digits in [6i64, 9, 12] {
        let Some(there) = number_near(&moved, &t, &pow(&Basic::int(10), &Basic::int(-digits))?)? else {
            return Ok(None);
        };
        let imaginary: f64 = parts(&there).1.to_f64().value();
        if imaginary.abs() < 1e-40 * (1.0 + size(&there)) {
            return Ok(None);
        }
        let here: i64 = if imaginary > 0.0 { 1 } else { -1 };
        if found.is_some_and(|known| known != here) {
            return Ok(None);
        }
        found = Some(here);
    }
    Ok(found)
}

/// `e` with the logarithms and the powers of a base on its way to a
/// negative number from one side, where they lie inside a function, written
/// by the opposite base: `log(u) = log(-u) +- I*pi` and `u**a =
/// exp(+-I*pi*a)*(-u)**a` in the half planes `im(u) > 0` and `im(u) < 0`
/// (`_continued`).
fn continued(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    use crate::functions::elementary::exponential::{exp, log};
    let mut e: Basic = e.clone();
    for _ in 0..4 {
        let mut rules: Vec<(Basic, Basic)> = Vec::new();
        for node in inside_functions(&e, z) {
            let turn = |s: i64| mul(&[Basic::int(s), Basic::imaginary_unit(), Basic::pi()]);
            if node.is_function(Function::Log) {
                let u: &Basic = &node.args()[0];
                if let Some(s) = side(u, z, z0, dir)? {
                    let value: Basic = add(&[log(&expand_method(&neg(u)?)?)?, turn(s)?])?;
                    rules.push((node.clone(), value));
                }
            } else if node.is_pow() {
                let (u, a) = (&node.args()[0], &node.args()[1]);
                if yes(a, Predicate::integer) || !u.has(z) {
                    continue;
                }
                if let Some(s) = side(u, z, z0, dir)? {
                    let factor: Basic = exp(&mul(&[turn(s)?, a.clone()])?)?;
                    let value: Basic = mul(&[factor, pow(&expand_method(&neg(u)?)?, a)?])?;
                    rules.push((node.clone(), value));
                }
            }
        }
        // (the innermost ones first: the others are looked at again)
        let innermost: HashMap<Basic, Basic> = rules
            .iter()
            .filter(|(node, _)| !rules.iter().any(|(other, _)| other != node && node.has(other)))
            .cloned()
            .collect();
        if innermost.is_empty() {
            return Ok(e);
        }
        e = xreplace_evaluated(&e, &innermost)?;
    }
    Ok(e)
}

fn is_inverse(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(
            Function::Acos
                | Function::Acosh
                | Function::Acot
                | Function::Acoth
                | Function::Acsc
                | Function::Acsch
                | Function::Asec
                | Function::Asech
                | Function::Asin
                | Function::Asinh
                | Function::Atan
                | Function::Atanh
        )
    )
}

/// The nodes of `e` with a cut which no rule of the series knows (the
/// inverse functions inside another function too) and with an argument
/// which is not real for a real `z` (`_candidates`).
fn candidates(e: &Basic, z: &Basic) -> PolyResult<Vec<Basic>> {
    let inside: BTreeSet<Basic> = if e.preorder().iter().any(is_inverse) {
        inside_functions(e, z)
    } else {
        BTreeSet::new()
    };
    let real: Basic = crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0;
    let mut found: Vec<(i64, String, Basic)> = Vec::new();
    for node in e.atoms(Some(&is_a_function)) {
        if !node.has(z) {
            continue;
        }
        let wanted: bool = match node.head() {
            Head::Function(Function::Arg | Function::LambertW) | Head::Hyper => true,
            Head::Function(f) => {
                crate::functions::package_of(*f) == Package::Special || (is_inverse(&node) && inside.contains(&node))
            }
            _ => false,
        };
        if !wanted {
            continue;
        }
        // (li, with the value 0 at 0, tends to +-I*pi there but on the cut (0, 1); real arguments too)
        if !node.is_function(Function::LogIntegral) {
            let mut all_real: bool = true;
            for a in node.args().iter().filter(|a| crate::core::expr::is_expr(a) && a.has(z)) {
                all_real = all_real && yes(&subs(a, z, &real)?, Predicate::extended_real);
            }
            if all_real {
                continue;
            }
        }
        found.push((crate::core::function::count_ops(&node)?, node.to_string(), node));
    }
    found.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    Ok(found.into_iter().map(|(_, _, node)| node).collect())
}

pub(super) fn size(z: &Complex) -> f64 {
    let (a, b) = parts(z);
    a.to_f64().value().hypot(b.to_f64().value())
}

/// The value of `e` at the bits compared, `None` when it has none
/// (`_number`).
fn number(e: &Basic) -> Option<Complex> {
    numeric_value(e, PREC).filter(|value| {
        let (a, b) = parts(value);
        !a.repr().is_infinite() && !b.repr().is_infinite()
    })
}

/// The modulus as a number whose exponent is not that of a `f64`:
/// `zeta(-1000.4)` is about `10**1769`.
fn modulus(z: &Complex) -> Real {
    let (a, b) = parts(z);
    (&a * &a + &b * &b).sqrt()
}

/// The value of `e` at `point`; `None` when it has a large exact power or
/// root there (`(1 + I*x)**(1/x)` at `10**-24`, and `Abs(sin(n)/n)**(1/n)`,
/// for which it looked for exact roots) (`number_near`).
pub fn number_near(e: &Basic, z: &Basic, point: &Basic) -> PolyResult<Option<Complex>> {
    for node in e.atoms(Some(&|n: &Basic| n.is_pow())) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if exponent.has(z) && !matches!(base.head(), Head::Exp1) {
            let there: Option<f64> = number(&subs(exponent, z, point)?).map(|value| size(&value));
            if !there.is_some_and(|s| s > 0.01 && s < 100.0) {
                return Ok(None);
            }
        }
    }
    match subs(e, z, point) {
        Ok(at) => Ok(number(&at)),
        Err(PolyError::Recursion(_) | PolyError::Value(_) | PolyError::ZeroDivision(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether the argument (every entry of a tuple) is real (`_real`).
fn real(a: &Basic) -> bool {
    if crate::core::expr::is_expr(a) {
        yes(a, Predicate::extended_real)
    } else {
        a.args().iter().all(real)
    }
}

fn conjugated(z: &Complex) -> Complex {
    let (a, b) = parts(z);
    crate::core::evalf::complex(a, -b)
}

/// The limit of `node` and whether it is proved (`false`: there is a jump
/// and the limit is not known) when its value at the limits of its
/// arguments is not its limit; `None` when no jump is seen
/// (`_value_at_cut`).
fn value_at_cut(node: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<(Basic, bool)>> {
    use crate::functions::elementary::complexes::conjugate;
    let mut args: Vec<Basic> = Vec::new();
    for a in node.args() {
        if !crate::core::expr::is_expr(a) {
            if !a.free_symbols().is_empty() {
                return Ok(None);
            }
            args.push(a.clone()); // (the parameters of a hypergeometric function)
            continue;
        }
        let at: Basic = if a.has(z) {
            match soft(limit(a, z, z0, dir))? {
                Some(at) => at,
                None => return Ok(None),
            }
        } else {
            a.clone()
        };
        let from_minus_infinity: bool =
            matches!(node.head(), Head::Function(Function::Chi | Function::Ci | Function::Ei))
                && matches!(at.head(), Head::NegativeInfinity);
        if !is_number(&at)
            || at.preorder().iter().any(|n| matches!(n.head(), Head::Limit))
            || (is(&at, Predicate::finite) == Some(false) && !from_minus_infinity)
        {
            return Ok(None);
        }
        args.push(at);
    }
    let value: Basic = rebuild_evaluated(node, args.clone())?;
    let Some(here) = number(&value) else {
        return Ok(None);
    };
    let mut near: Vec<Complex> = Vec::new();
    for digits in [12i64, 24] {
        let step: Basic = pow(&Basic::int(10), &Basic::int(digits))?;
        let inverse: Basic = div(&Basic::one(), &step)?;
        let point: Basic = match z0.head() {
            Head::Infinity => step,
            Head::NegativeInfinity => neg(&step)?,
            _ if dir == "+" => add(&[z0.clone(), inverse])?,
            _ => sub(z0, &inverse)?,
        };
        let Some(there) = number_near(node, z, &point)? else {
            return Ok(None);
        };
        near.push(there);
    }
    let tends_to = |target: &Complex| -> bool {
        let (first, second) = (size(&(&near[0] - target)), size(&(&near[1] - target)));
        second < 1e-4 * (1.0 + size(target)) && (second < first / 8.0 || second < 1e-30)
    };
    if tends_to(&here) {
        return Ok(None);
    }
    let mirror: Complex = conjugated(&here);
    if tends_to(&mirror) && args.iter().all(real) {
        // (Schwarz' reflection, the other arguments being real)
        return Ok(Some((conjugate(&value)?, true)));
    }
    if tends_to(&-mirror) && args.len() == 1 && crate::core::expr::is_expr(&args[0]) {
        // (an odd function on the imaginary axis: atan, asinh, acot, acsch)
        if real(&expand_method(&mul(&[Basic::imaginary_unit(), args[0].clone()])?)?) {
            return Ok(Some((neg(&conjugate(&value)?)?, true)));
        }
    }
    if node.is_function(Function::Arg) && tends_to(&-here.clone()) {
        return Ok(Some((neg(&value)?, true)));
    }
    if matches!(node.head(), Head::Function(Function::Ei | Function::LogIntegral)) {
        // real on the cut, the mean of its two limits
        for s in [1i64, -1] {
            let turn: Basic = mul(&[Basic::int(s), Basic::imaginary_unit(), Basic::pi()])?;
            let Some(step) = numeric_value(&turn, PREC) else {
                continue;
            };
            if tends_to(&(&here + &step)) {
                return Ok(Some((add(&[value, turn])?, true)));
            }
        }
    }
    let gap: f64 = size(&(&near[1] - &here));
    let jump: bool = gap > 1e-3 * (1.0 + size(&here)) && size(&(&near[1] - &near[0])) < gap / 1e4;
    Ok(jump.then_some((value, false)))
}

/// The functions of `e` whose limit is not their value, with
/// `value_at_cut`; empty when there are none (`jumps_on_cuts`).
pub fn jumps_on_cuts(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Vec<(Basic, Basic, bool)>> {
    let mut found: Vec<(Basic, Basic, bool)> = Vec::new();
    for node in candidates(e, z)? {
        if let Some((value, known)) = value_at_cut(&node, z, z0, dir)? {
            found.push((node, value, known));
        }
    }
    Ok(found)
}

/// The limit of `e` when some function of it jumps on its cut: with a
/// symbol in the place of each such function, then its limit; the
/// unevaluated `Limit` when this is not a finite value which depends
/// continuously on it (a pole, a cancellation which needs the next term of
/// the function). `None` when no function jumps (`limit_on_cut`).
pub fn limit_on_cut(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let is_limit = |n: &Basic| matches!(n.head(), Head::Limit);
    let moved: Basic = continued(e, z, z0, dir)?;
    let jumps: Vec<(Basic, Basic, bool)> = jumps_on_cuts(&moved, z, z0, dir)?;
    let unevaluated = || limit_node(e, z, z0, dir);
    if jumps.is_empty() {
        if moved == *e {
            return Ok(None);
        }
        return Ok(Some(match soft(limit(&moved, z, z0, dir))? {
            Some(found) if !found.preorder().iter().any(is_limit) => found,
            _ => unevaluated()?,
        }));
    }
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for (node, value, known) in jumps {
        if !known {
            return Ok(Some(unevaluated()?));
        }
        let symbol: Basic = crate::core::symbol::Dummy::new("c", &[(Predicate::zero, false)]).0;
        rules.insert(node, symbol.clone());
        back.insert(symbol, value);
    }
    let moved: Basic = xreplace_evaluated(&moved, &rules)?;
    let Some(found) = soft(limit(&moved, z, z0, dir))? else {
        return Ok(Some(unevaluated()?));
    };
    let nodes: Vec<Basic> = found.preorder();
    if found.has(z) || nodes.iter().any(|n| is_limit(n) || matches!(n.head(), Head::NaN)) {
        return Ok(Some(unevaluated()?));
    }
    let infinite: bool = nodes.iter().any(is_an_infinity);
    if infinite && back.keys().any(|symbol| found.has(symbol)) {
        // (an infinity whatever the value, log(x) + c, is the limit; its direction is known for a factor only)
        let factors: Vec<Basic> = factors_of(&moved);
        if !back.keys().all(|symbol| factors.contains(symbol) || !moved.has(symbol))
            || back
                .values()
                .any(|value| is(value, Predicate::zero) != Some(false) && is_small(value))
        {
            return Ok(Some(unevaluated()?));
        }
    }
    Ok(Some(xreplace_evaluated(&found, &back)?))
}

fn is_an_infinity(n: &Basic) -> bool {
    matches!(
        n.head(),
        Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
    )
}

/// `_is_small`.
fn is_small(value: &Basic) -> bool {
    number(value).map_or(true, |v| size(&v) < 1e-20)
}

/// The functions whose expansions where the argument goes to an infinity
/// are used, for all directions, and the incomplete gamma functions
/// (`_WITH_EXPANSION`).
const WITH_EXPANSION: [Function; 10] = [
    Function::Beta,
    Function::Binomial,
    Function::DiGamma,
    Function::Factorial,
    Function::Gamma,
    Function::LogGamma,
    Function::LowerGamma,
    Function::PolyGamma,
    Function::TriGamma,
    Function::UpperGamma,
];

/// Whether the values of `e` on the way to `z0` go away from the limit
/// `found`, for an `e` with a function which has no expansion where its
/// argument goes to an infinity: the algorithm takes it for a constant
/// there, and the limits of `x*lucas(-1/x)`, `exp(-1/x)*catalan(1/x)` and
/// `exp(-1/x)*airybi(1/x)` at 0 were 0 (`contradicted`).
pub fn contradicted(e: &Basic, found: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    let infinite: bool = matches!(z0.head(), Head::Infinity | Head::NegativeInfinity);
    if e.free_symbols() != BTreeSet::from([z.clone()]) || !(infinite || is_number(z0)) {
        return Ok(false);
    }
    let mut unknown: bool = false;
    for node in e.atoms(Some(&crate::functions::is_special_or_combinatorial)) {
        if WITH_EXPANSION.iter().any(|f| node.is_function(*f)) {
            continue;
        }
        for a in node.args().iter().filter(|a| crate::core::expr::is_expr(a) && a.has(z)) {
            unknown = unknown || infinite || subs(a, z, z0)?.preorder().iter().any(is_an_infinity);
        }
    }
    if !unknown {
        return Ok(false);
    }
    let mut values: Vec<Complex> = Vec::new();
    // (of different phases modulo 2 and 4: lucas and zeta oscillate at -oo)
    for tenths in [307i64, 1003, 3027, 10004] {
        let distance: Basic = div(&Basic::int(tenths), &Basic::int(10))?;
        let inverse: Basic = div(&Basic::one(), &distance)?;
        let point: Basic = match z0.head() {
            Head::Infinity => distance,
            Head::NegativeInfinity => neg(&distance)?,
            _ if dir == "+" => add(&[z0.clone(), inverse])?,
            _ => sub(z0, &inverse)?,
        };
        let Some(value) = number_near(e, z, &point)? else {
            return Ok(false);
        };
        values.push(value);
    }
    if matches!(found.head(), Head::Infinity | Head::NegativeInfinity) {
        let upwards: bool = matches!(found.head(), Head::Infinity);
        let reals: Vec<Real> = values
            .iter()
            .map(|v| if upwards { parts(v).0 } else { -parts(v).0 })
            .collect();
        let sizes: Vec<Real> = values.iter().map(modulus).collect();
        let thousand: Real = whole(1000);
        // (erfc(sqrt(-1/x)) + 1/x)
        let across: Real = if reals[3] < Real::ZERO {
            -reals[3].clone()
        } else {
            reals[3].clone()
        };
        let sideways: bool = sizes[3] > thousand && sizes[3] > &thousand * &across;
        let vanishing: bool = sizes[3] < whole(1) && &sizes[3] * whole(2) < sizes[1];
        let least: Real = -thousand;
        return Ok(sideways || vanishing || reals[2] < least || reals[3] < least);
    }
    let Some(limit_value) = number(found) else {
        return Ok(false);
    };
    let error = |k: usize| modulus(&(&values[k] - &limit_value));
    Ok(error(3) > whole(1) + modulus(&limit_value) && error(3) > whole(10) * error(1))
}

/// The values of the real parameters at which [`undecided_cut`] compares the
/// limit with the values of the expression (both signs, inside and outside of
/// `(-1, 1)`: the cuts of the logarithm and the powers, of asin, acos, atanh,
/// acosh, acoth, asec, acsc) (`_PARAMETER_VALUES`).
const PARAMETER_VALUES: [(i64, i64); 6] = [(-3, 1), (-1, 3), (1, 3), (3, 1), (-7, 5), (7, 5)];

/// Whether the assumptions of `parameter` allow the number `value`
/// (`_admissible`).
fn admissible(parameter: &Basic, value: &Basic) -> bool {
    [
        Predicate::positive,
        Predicate::negative,
        Predicate::nonnegative,
        Predicate::nonpositive,
        Predicate::nonzero,
        Predicate::integer,
    ]
    .iter()
    .all(|p| !yes(parameter, *p) || yes(value, *p))
}

/// The expression whose sign says whether the limit `at` of an argument of
/// `node` lies on its cut: `at` for the logarithm, the powers and the other
/// functions, `at - 1` (or `at + 1`) for the inverse functions whose cuts end
/// at 1 and -1 (`_critical`).
fn critical(node: &Basic, at: &Basic) -> R {
    let below: Basic = sub(at, &Basic::one())?;
    if node.is_function(Function::Acosh) {
        return Ok(below);
    }
    let ends_at_one: bool = [
        Function::Asin,
        Function::Acos,
        Function::Atanh,
        Function::Acoth,
        Function::Asec,
        Function::Acsc,
    ]
    .iter()
    .any(|f| node.is_function(*f));
    if !ends_at_one {
        return Ok(at.clone());
    }
    if is(&below, Predicate::extended_positive).is_none() {
        return Ok(below);
    }
    add(&[at.clone(), Basic::one()])
}

/// The values of `e` at two points next to `z0` on the side `dir` when they
/// agree (to `10**-12`); `None` otherwise (`_numerical_limit`).
fn numerical_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Complex>> {
    let mut near: Vec<Complex> = Vec::new();
    for digits in [24i64, 36] {
        let step: Basic = pow(&Basic::int(10), &Basic::int(digits))?;
        let inverse: Basic = div(&Basic::one(), &step)?;
        let point: Basic = match z0.head() {
            Head::Infinity => step,
            Head::NegativeInfinity => neg(&step)?,
            _ if dir == "+" => add(&[z0.clone(), inverse])?,
            _ => sub(z0, &inverse)?,
        };
        let Some(value) = number_near(e, z, &point)? else {
            return Ok(None);
        };
        near.push(value);
    }
    if apart(&near[1], &near[0], 12) {
        return Ok(None);
    }
    Ok(near.pop())
}

fn whole(n: i64) -> Real {
    real_int(&crate::numbers::Int::from(n), PREC)
}

/// `10**digits` at the bits compared.
fn power_of_ten(digits: usize) -> Real {
    real_int(&crate::numbers::Int::from(10).pow(digits), PREC)
}

/// `abs(a - b) > 10**-digits*(1 + abs(a))`.
fn apart(a: &Complex, b: &Complex, digits: usize) -> bool {
    modulus(&(a - b)) * power_of_ten(digits) > whole(1) + modulus(a)
}

/// The sign of the number `e` at the values `rule` of its symbols, `None`
/// when it is not real or not known (`_sign_at`).
fn sign_at(e: &Basic, rule: &HashMap<Basic, Basic>) -> PolyResult<Option<i64>> {
    let Some(value) = number(&xreplace_evaluated(e, rule)?) else {
        return Ok(None);
    };
    let scale: Real = power_of_ten(20);
    let (re, im) = parts(&value);
    let im: Real = if im < Real::ZERO { -im } else { im };
    let small: bool = modulus(&value) * &scale < whole(1);
    if small {
        return Ok(Some(0));
    }
    if im * &scale > whole(1) {
        return Ok(None);
    }
    Ok(Some(if re > Real::ZERO { 1 } else { -1 }))
}

/// The limits of the arguments of the functions of `e` with a cut which tend
/// to a real value with real parameters from off the real axis, as the
/// expressions whose signs decide the side of the cut (the first loop of
/// `undecided_cut`).
fn critical_expressions(e: &Basic, z: &Basic, z0: &Basic, sides: &[&str]) -> PolyResult<Vec<Basic>> {
    let real: Basic = crate::core::symbol::Dummy::new("x", &[(Predicate::real, true)]).0;
    let mut found: Vec<Basic> = Vec::new();
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        matches!(n.head(), Head::Function(_) | Head::Pow) && n.has(z)
    }));
    nodes.sort_by_cached_key(|n| n.to_string());
    for node in &nodes {
        let arguments: Vec<Basic> = match node.head() {
            Head::Pow => {
                if yes(&node.args()[1], Predicate::integer) || !node.args()[0].has(z) {
                    continue;
                }
                vec![node.args()[0].clone()]
            }
            // (Abs, arg, re, im and sign of a complex argument are continuous or jump by the side, which the
            // algorithm sees)
            Head::Function(Function::Abs | Function::Arg | Function::Re | Function::Im | Function::Sign) => continue,
            _ => node
                .args()
                .iter()
                .filter(|a| crate::core::expr::is_expr(a) && a.has(z))
                .cloned()
                .collect(),
        };
        for argument in &arguments {
            if yes(&subs(argument, z, &real)?, Predicate::extended_real) {
                continue;
            }
            for side in sides {
                let at: Basic =
                    match limit_node(argument, z, z0, side).and_then(|n| crate::core::limits::doit(&n, false)) {
                        Ok(at) => at,
                        Err(err) if crate::core::series::caught(&err, true, true, true, true) => continue,
                        Err(err) => return Err(err),
                    };
                if matches!(at.head(), Head::Limit)
                    || at.free_symbols().is_empty()
                    || !yes(&at, Predicate::extended_real)
                    || !yes(&at, Predicate::finite)
                {
                    continue;
                }
                found.push(critical(node, &at)?);
            }
        }
    }
    Ok(found)
}

/// The points of the parameters: the product of their `choices`, the last one
/// running first (`itertools.product`).
fn products(choices: &[Vec<Basic>]) -> Vec<Vec<Basic>> {
    let mut points: Vec<Vec<Basic>> = vec![Vec::new()];
    for values in choices {
        points = points
            .iter()
            .flat_map(|point| {
                values.iter().map(move |v| {
                    let mut longer: Vec<Basic> = point.clone();
                    longer.push(v.clone());
                    longer
                })
            })
            .collect();
    }
    points
}

/// `e` at the values of `rule`, `None` for an error which Python's `except
/// (ValueError, TypeError, ZeroDivisionError, PoleError)` catches.
fn instance(e: &Basic, rule: &HashMap<Basic, Basic>) -> OptR {
    match xreplace_evaluated(e, rule) {
        Ok(at) => Ok(Some(at)),
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) | PolyError::Pole(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

/// The expression of the parameters whose sign decides the limit of `e`, when
/// `found`, the limit computed for the parameters in general position, is not
/// the limit at some real values of them: a function of `e` (a logarithm, a
/// power, an inverse function, another function with a cut) has an argument
/// which tends to a real value with real parameters from off the real axis,
/// and the cut of the function may lie there. `found` is the value of the
/// function at that point, the limit from one side of the cut only, and it is
/// compared with the values of `e` next to `z0` at a few values of the
/// parameters. `None` when no such argument is seen or `found` agrees
/// everywhere; `nan` when it disagrees at every value tried, with the same
/// signs of the expressions there (`found` is wrong whatever their sign).
///
/// The limit of `log(t + I*x)` at 0 from the left was `log(t)` for a real
/// `t`, which is `log(-t) + I*pi` for `t < 0` where the limit is `log(-t) -
/// I*pi`; that of `asin(t + I*x)` from the right was `asin(t)`, whose
/// imaginary part has the other sign for `t > 1` (SymPy 1.14 answers the
/// same). `Limit.doit` raises `UnknownSignError` for the expression returned
/// (the limit depends on its sign), so that `cases=True` splits it
/// (`undecided_cut`).
pub fn undecided_cut(e: &Basic, found: &Basic, z: &Basic, z0: &Basic, dir: &str) -> OptR {
    let mut free: BTreeSet<Basic> = e.free_symbols();
    free.extend(z0.free_symbols());
    free.remove(z);
    let mut parameters: Vec<Basic> = free.iter().cloned().collect();
    parameters.sort_by_cached_key(symbol_name);
    if parameters.is_empty() || parameters.len() > 2 || !parameters.iter().all(|p| yes(p, Predicate::extended_real)) {
        return Ok(None);
    }
    if found
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Limit | Head::NaN))
        || !found.free_symbols().is_subset(&free)
    {
        return Ok(None);
    }
    let sides: Vec<&str> = if dir == "+-" { vec!["+", "-"] } else { vec![dir] };
    let critical: Vec<Basic> = critical_expressions(e, z, z0, &sides)?;
    if critical.is_empty() {
        return Ok(None);
    }
    let mut choices: Vec<Vec<Basic>> = Vec::new();
    for parameter in &parameters {
        let mut allowed: Vec<Basic> = Vec::new();
        for (p, q) in PARAMETER_VALUES {
            let value: Basic = Basic::from_rational(crate::numbers::rat(p, q));
            if admissible(parameter, &value) {
                allowed.push(value);
            }
        }
        choices.push(allowed);
    }
    // (two disagreements: the cut is an interval of the parameters, and one point could be an isolated value at
    // which the limit is another one, x/(x + t - 3) at t = 3)
    let mut agree: Vec<HashMap<Basic, Basic>> = Vec::new();
    let mut disagree: Vec<HashMap<Basic, Basic>> = Vec::new();
    let points: Vec<Vec<Basic>> = products(&choices);
    let stride: usize = (points.len() / 12).max(1);
    for values in points.iter().step_by(stride) {
        let rule: HashMap<Basic, Basic> = parameters.iter().cloned().zip(values.iter().cloned()).collect();
        let Some(value) = number(&xreplace_evaluated(found, &rule)?) else {
            continue;
        };
        let (Some(at), Some(point)) = (instance(e, &rule)?, instance(z0, &rule)?) else {
            continue;
        };
        let mut verdict: Option<bool> = None;
        for side in &sides {
            let Some(near) = numerical_limit(&at, z, &point, side)? else {
                continue;
            };
            // abs(near - value) > 10**-8*(1 + abs(value))
            if apart(&value, &near, 8) {
                verdict = Some(false);
                break;
            }
            verdict = Some(true);
        }
        match verdict {
            Some(true) => agree.push(rule),
            Some(false) => disagree.push(rule),
            None => {}
        }
    }
    if disagree.len() < 2 {
        return Ok(None);
    }
    // the expression whose sign changes between the values of the parameters: where the found value is the limit
    // and where it is not (asin(1 + v + I*x) for v > 0 from above was asin(1 + v): wrong at every v, and the
    // sign of v + 2 was asked)
    for c in &critical {
        let mut signs: BTreeSet<Option<i64>> = BTreeSet::new();
        for rule in agree.iter().chain(&disagree) {
            signs.insert(sign_at(c, rule)?);
        }
        if !signs.contains(&None) && signs.len() > 1 {
            return Ok(Some(c.clone()));
        }
    }
    Ok(Some(if agree.is_empty() {
        Basic::nan()
    } else {
        critical[0].clone()
    }))
}

fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn the_products_are_those_of_itertools() {
        let ints = |v: &[i64]| -> Vec<Basic> { v.iter().map(|n| Basic::int(*n)).collect() };
        let found: Vec<Vec<Basic>> = products(&[ints(&[1, 2]), ints(&[3, 4])]);
        assert_eq!(found, vec![ints(&[1, 3]), ints(&[1, 4]), ints(&[2, 3]), ints(&[2, 4])]);
        assert!(products(&[ints(&[1]), Vec::new()]).is_empty());
    }

    #[test]
    fn the_logarithm_from_below_its_cut_depends_on_the_sign_of_the_parameter() {
        use crate::functions::elementary::exponential::log;
        let t: Basic = Symbol::new("t", &[(Predicate::real, true)]).0;
        let x: Basic = Symbol::new("x", &[]).0;
        let inside: Basic =
            add(&[t.clone(), mul(&[Basic::imaginary_unit(), x.clone()]).expect("I*x")]).expect("t + I*x");
        let e: Basic = log(&inside).expect("the logarithm");
        let found: Basic = log(&t).expect("log(t)");
        let zero: Basic = Basic::zero();
        assert_eq!(undecided_cut(&e, &found, &x, &zero, "-"), Ok(Some(t)));
        assert_eq!(undecided_cut(&e, &found, &x, &zero, "+"), Ok(None));
    }
}
