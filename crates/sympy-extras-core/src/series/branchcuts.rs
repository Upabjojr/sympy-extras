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
    let whole = |n: i64| real_int(&crate::numbers::Int::from(n), PREC);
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
