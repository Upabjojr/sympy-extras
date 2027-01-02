//! Port of `sympy_extras/core/limits.py` and `sympy_extras/core/gruntz.py`
//! (SymPy's `limits.py` and `gruntz.py`): the node `Limit(e, z, z0, dir)`
//! (`Head::Limit`, the arguments `(e, z, z0, Symbol(dir))`, or the number
//! `d` itself for an approach along `z0 + d*t`, `t -> 0+`), its `doit`
//! (the leading term of a meromorphic expression, of the series at the
//! point, then Gruntz's algorithm, then the heuristics), [`limit`], and
//! Gruntz's algorithm: the most rapidly varying subexpressions (`mrv`),
//! their rewriting in one `w` going to zero and the leading term of the
//! series in `w`.
//!
//! The tractable rewriting of the special functions (`gamma`, `erf`,
//! `Ei`, the Bessel functions, ...) waits for their ports: an expression
//! with one of them in the variable is `NotImplemented`. The caches of
//! Python (`cacheit`) are not needed for the results.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use super::basic::{Basic, Function, Head};
use super::series::{as_leading_term, eval_nseries, is_order, leadterm};
use crate::core::assumptions::Predicate;
use crate::core::expr::{factors_of, is};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{pole_error, value_error, PolyError, PolyResult};
use crate::numbers::*;

type R = PolyResult<Basic>;

fn add2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn mul2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn is_number(e: &Basic, value: i64) -> bool {
    e.is_number_class() && *e == Basic::int(value)
}
fn oo() -> Basic {
    Basic::oo()
}
fn sign_fn(e: &Basic) -> R {
    crate::functions::elementary::complexes::sign(e)
}
fn caught(e: &PolyError, value: bool, not_implemented: bool, pole: bool) -> bool {
    match e {
        PolyError::Value(_) => value,
        PolyError::NotImplemented(m) => not_implemented && !m.starts_with("not ported"),
        PolyError::Pole(_) => pole,
        _ => false,
    }
}
fn has_any(e: &Basic, pred: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(pred)
}
fn has_infinities(e: &Basic) -> bool {
    has_any(e, &|n| {
        matches!(
            n.head(),
            Head::NaN | Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    })
}
fn is_limit(e: &Basic) -> bool {
    matches!(e.head(), Head::Limit)
}
fn sym(name: &str) -> Basic {
    Symbol::new(name, &[]).0
}

// -- the node

/// The parts `(e, z, z0, dir)` of a `Limit`: `dir` is `+`, `-`, `+-`, or the
/// printed form of a direction off the real axis ([`complex_direction`]).
pub fn parts(e: &Basic) -> (Basic, Basic, Basic, String) {
    let a = e.args();
    (a[0].clone(), a[1].clone(), a[2].clone(), a[3].to_string())
}

/// The number `d` of an approach along `z0 + d*t`, `t -> 0+`, which is not
/// real; `None` for the sides of the real axis (`Limit.complex_direction`).
pub fn complex_direction(node: &Basic) -> Option<Basic> {
    let d: &Basic = &node.args()[3];
    (!d.is_symbol()).then(|| d.clone())
}

/// The direction of an approach ([`direction_of_a_number`]).
enum Direction {
    /// A side of the real axis: `+`, `-`.
    Side(&'static str),
    /// A number off the real axis.
    Number(Basic),
}

/// The side (`+`, `-`) of a real direction `d`, or `d` itself for a
/// direction off the real axis, in which a finite `point` is approached along
/// `point + d*t`, `t -> 0+`. `ValueError` for a direction which is not a
/// nonzero finite number, or which is given with an infinite point (the point
/// is its direction) (`_direction_of_a_number`).
fn direction_of_a_number(d: &Basic, point: &Basic) -> PolyResult<Direction> {
    if !crate::core::assumptions::is_number(d) || has_infinities(d) || is(d, Predicate::zero) != Some(false) {
        return Err(value_error(format!(
            "direction must be one of '+', '-' or '+-', or a nonzero number, not {}",
            d
        )));
    }
    match is(d, Predicate::extended_real) {
        Some(true) => {
            return match is(d, Predicate::extended_positive) {
                Some(positive) => Ok(Direction::Side(if positive { "+" } else { "-" })),
                None => Err(value_error(format!("the sign of the direction {} is not decided", d))),
            };
        }
        None => {
            if is(&crate::functions::elementary::complexes::im(d)?, Predicate::zero) != Some(false) {
                return Err(value_error(format!(
                    "the direction {} is not decided to be real or not",
                    d
                )));
            }
        }
        Some(false) => {}
    }
    if yes(point, Predicate::infinite) {
        return Err(value_error(format!(
            "a direction off the real axis is for a finite point, not {}",
            point
        )));
    }
    Ok(Direction::Number(d.clone()))
}

/// [`limit_node`] with the direction as the node stores it among its
/// arguments: a symbol named as the side, or a number (the point is
/// approached along `z0 + d*t`, `t -> 0+`; a real one is a side).
pub fn limit_node_towards(e: &Basic, z: &Basic, z0: &Basic, direction: &Basic) -> R {
    if let Head::Symbol(d) = direction.head() {
        return limit_node(e, z, z0, &d.name);
    }
    match direction_of_a_number(direction, z0)? {
        Direction::Side(side) => limit_node(e, z, z0, side),
        Direction::Number(d) => {
            refuse_a_variable_point(z, z0)?;
            Ok(Basic::new(Head::Limit, vec![e.clone(), z.clone(), z0.clone(), d]))
        }
    }
}

/// `NotImplementedError` for a point with the variable `z` in it.
fn refuse_a_variable_point(z: &Basic, z0: &Basic) -> PolyResult<()> {
    if z0.has(z) {
        return Err(PolyError::NotImplemented(format!(
            "Limits approaching a variable point are not supported ({} -> {})",
            z, z0
        )));
    }
    Ok(())
}

/// The node `Limit(e, z, z0, dir)` (`Limit.__init__`): the direction `-`
/// at `oo` and `I*oo`, `+` at `-oo` and `-I*oo`.
pub fn limit_node(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    let mut dir: String = dir.to_string();
    let i_oo: Basic = mul2(&Basic::imaginary_unit(), &oo())?;
    let i_moo: Basic = mul2(&Basic::imaginary_unit(), &Basic::negative_oo())?;
    if matches!(z0.head(), Head::Infinity) || *z0 == i_oo {
        dir = "-".to_string();
    } else if matches!(z0.head(), Head::NegativeInfinity) || *z0 == i_moo {
        dir = "+".to_string();
    }
    refuse_a_variable_point(z, z0)?;
    if dir != "+" && dir != "-" && dir != "+-" {
        return Err(value_error(format!(
            "direction must be one of '+', '-' or '+-', or a nonzero number, not {}",
            dir
        )));
    }
    Ok(Basic::new(
        Head::Limit,
        vec![e.clone(), z.clone(), z0.clone(), sym(&dir)],
    ))
}

/// The node rebuilt from new arguments (`Limit._evaluated`: not evaluated).
pub fn evaluated(args: &[Basic]) -> R {
    if !args[1].is_symbol() {
        return Err(PolyError::Type("a limit of an expression is expected".to_string()));
    }
    limit_node_towards(&args[0], &args[1], &args[2], &args[3])
}

/// The free symbols: those of the expression but the variable, and of
/// the point.
pub fn free_symbols(e: &Basic) -> BTreeSet<Basic> {
    let (expr, z, z0, _) = parts(e);
    let mut s: BTreeSet<Basic> = expr.free_symbols();
    s.remove(&z);
    s.extend(z0.free_symbols());
    s
}

/// `Limit(e, z, z0, dir='+')` as Python prints it; `dir=I` without quotes
/// for a direction off the real axis.
pub fn print(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let (expr, z, z0, dir) = parts(e);
    if let Some(d) = complex_direction(e) {
        return format!(
            "Limit({}, {}, {}, dir={})",
            doprint(&expr),
            doprint(&z),
            doprint(&z0),
            doprint(&d)
        );
    }
    format!(
        "Limit({}, {}, {}, dir='{}')",
        doprint(&expr),
        doprint(&z),
        doprint(&z0),
        dir
    )
}

/// The limit of `e` as `z` goes to `z0` from `dir` (`+`, `-`, `+-`); the
/// unevaluated `Limit` when it is not found (`limit`).
///
/// Unevaluated sums, integrals, products and limits in `z` are evaluated
/// first, `z` taken with the sign it has next to `z0`, or taken at the point
/// when `z` is a bound (`Integral(sin(s)/s, s, 0, x)` at `oo` is the improper
/// integral); when that fails the limit stays unevaluated, it raises no
/// error. `Piecewise` is replaced by the piece which holds next to `z0`; when
/// that depends on the sign of an expression of the parameters, and the limit
/// with it, `UnknownSignError` is raised, which [`limit_with_cases`] splits; a
/// `Piecewise` whose conditions are in the parameters only gives the
/// `Piecewise` of the limits of its pieces, and a condition which mixes `z`
/// with relations of the parameters is read relation by relation (`(x < 1) &
/// (y > 0)` next to 0 is the case `y > 0`; see "Limits with unevaluated
/// objects, pieces and cuts" in `docs/conventions.md`). `floor`, `ceiling` and `frac` of
/// an argument which tends to a point with parameters from one side take
/// their one-sided values at every point: `floor(x + r)` at `0` from the left
/// is `ceiling(r) - 1`. A function whose argument tends with real parameters
/// to a real point from off the real axis, where a cut may lie for some of
/// their values (`log(r + I*x)` at `0` from the left, `log(r)` for `r > 0` and
/// `log(-r) - I*pi` for `r < 0`), raises `UnknownSignError` for the expression
/// whose sign decides, and stays unevaluated when the value found is the one
/// from the other side of the cut for every sign (docs/conventions.md,
/// *Limits with unevaluated objects, pieces and cuts*).
///
/// An integer variable with `floor`, `ceiling`, `frac` or `Mod` of it and no
/// limit leaves the limit unevaluated: the bounds of the function of a real
/// variable are not those of the integers (`2*floor(m/2) - m` is 0 or -1, the
/// function fills `[-2, 0]`); `limit_seq` gives the bounds of the terms. So
/// does an expression in which Gruntz's algorithm finds no leading term.
/// `0**g` tends to 0 where the real part of `g` is positive next to `z0`, to
/// `zoo` where it is negative (docs/conventions.md, *Integer parts and powers
/// of zero in limits*; sympy/sympy#32055 LG6, LG10, LF20).
///
/// `atan` of an argument which goes to `oo` or `-oo` by the sign of a real
/// parameter is computed for both signs: one value, or a value with `sign`
/// (the limit of `atan(a*x)` at `oo` is `pi*sign(a)/2`, which
/// [`limit_with_cases`] splits), or `UnknownSignError` when a value is infinite
/// (`x*(atan(a*x) - pi/2)`: `-1/a` for `a > 0`, `-oo` for `a < 0`). A power with
/// an oscillating exponent inside a sum (`x**sin(x) - x`), or with a base which
/// is not eventually nonnegative (`x**sin(x)` at `-oo`), is left unevaluated.
/// Gamma functions of gamma functions at `oo` and `-oo` are tried between
/// elementary bounds when the usual route has not finished within its time
/// ([`crate::series::enclosures`]). See docs/conventions.md: *`atan` of a real
/// parameter times the variable*, *Limits with unevaluated objects, pieces and
/// cuts*, *Limits of gamma functions of gamma functions*.
pub fn limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    doit(&limit_node(e, z, z0, dir)?, false)
}

/// [`limit`] in a direction given as an expression: a symbol named as the
/// side, or a number. A number `d` off the real axis is the limit along `z0 +
/// d*t` as `t -> 0+` (a positive real `d` is `+`, a negative one `-`;
/// Mathematica's `Direction -> d` is `-d` here, docs/conventions.md, *Limits in
/// a direction of the complex plane*): the limit of `log(x)` at -1 in the
/// direction `-I` is `-I*pi`, from below the cut.
pub fn limit_towards(e: &Basic, z: &Basic, z0: &Basic, direction: &Basic, cases: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let node: Basic = limit_node_towards(e, z, z0, direction)?;
    if cases {
        doit_with_cases(&node, false)
    } else {
        doit(&node, false)
    }
}

/// Whether the base `b` of a power is not negative near the limit point, as far
/// as its limit tells: an infinity `oo`, a positive number, bounds of
/// nonnegative numbers (`sin(x) + 1`), or 0 for a base which is nonnegative by
/// the facts on the path (`_nonnegative_base`).
fn nonnegative_base(b: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    let Some(found) = as_asked(b, z, z0, dir)? else {
        return Ok(false);
    };
    if crate::core::accumbounds::is_bounds(&found) {
        return Ok(yes(&found.args()[0], Predicate::extended_nonnegative));
    }
    if yes(&found, Predicate::zero) {
        let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
        let path: Basic = if yes(z0, Predicate::infinite) {
            if yes(z0, Predicate::extended_positive) {
                t
            } else {
                neg(&t)?
            }
        } else if dir == "-" {
            sub(z0, &t)?
        } else {
            add2(z0, &t)?
        };
        return Ok(yes(&subs(b, z, &path)?, Predicate::extended_nonnegative));
    }
    Ok(yes(&found, Predicate::extended_positive))
}

/// The state of [`NESTING`] and [`RULES`] restored when a limit computed as
/// one asked for is left.
struct AsAsked(usize, bool);

impl AsAsked {
    fn enter() -> AsAsked {
        AsAsked(NESTING.with(|n| n.replace(0)), RULES.with(|r| r.replace(false)))
    }
}

impl Drop for AsAsked {
    fn drop(&mut self) {
        NESTING.with(|n| n.set(self.0));
        RULES.with(|r| r.set(self.1));
    }
}

/// The limit of `e` with every step of a limit asked for (those of the
/// outermost limit: the oscillations, the rules), from inside another limit;
/// `None` when it is not found or has `z` (`_as_asked`).
fn as_asked(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let found: Option<Basic> = {
        let _asked: AsAsked = AsAsked::enter();
        softer(limit(e, z, z0, dir))?
    };
    Ok(found.filter(|f| !is_limit(f) && !f.has(z)))
}

/// The limit along `z0 + d*t` as `t -> 0+` for a direction `d` off the real
/// axis: the limit from the right of the expression in `t`, by definition (the
/// node itself when it is not found) (`Limit._doit_in_direction`).
fn doit_in_direction(node: &Basic, d: &Basic, deep: bool, cases: bool) -> R {
    let (e, z, z0, _) = parts(node);
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let moved: Basic = subs(&e, &z, &add2(&z0, &mul2(d, &t)?)?)?;
    let inner: Basic = limit_node(&moved, &t, &Basic::zero(), "+")?;
    let mut found: Basic = if cases {
        doit_with_cases(&inner, deep)?
    } else {
        doit(&inner, deep)?
    };
    if found.has(&t) {
        // (an unevaluated case of a Piecewise: this limit there)
        let back: HashMap<Basic, Basic> = [(inner, node.clone())].into_iter().collect();
        found = found.xreplace(&back);
    }
    Ok(if is_limit(&found) || found.has(&t) {
        node.clone()
    } else {
        found
    })
}

/// [`limit`] with the cases of the isolated values of the parameters at
/// which the limit is another one, before the generic value
/// (`limit(..., cases=True)`, `crate::series::limitcases`): `limit(x/(x +
/// b), x, 0)` is `Piecewise((1, Eq(b, 0)), (0, True))`.
pub fn limit_with_cases(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    doit_with_cases(&limit_node(e, z, z0, dir)?, false)
}

/// `Limit.doit(deep, cases=True)` (`Limit._doit_with_cases`).
pub fn doit_with_cases(node: &Basic, deep: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    if let Some(d) = complex_direction(node) {
        return doit_in_direction(node, &d, deep, true);
    }
    let (e, z, z0, dir) = parts(node);
    let mut parameters: BTreeSet<Basic> = e.free_symbols();
    parameters.extend(z0.free_symbols());
    parameters.remove(&z);
    // the pieces of a split, whose conditions are those of real parameters: the unevaluated limit stays for the others
    let for_real_parameters = |split: Basic| -> R {
        if !matches!(split.head(), Head::Piecewise) || parameters.iter().all(|s| yes(s, Predicate::extended_real)) {
            return Ok(split);
        }
        let mut pairs: Vec<(Basic, Basic)> = split
            .args()
            .iter()
            .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
            .collect();
        pairs.push((limit_node(&e, &z, &z0, &dir)?, crate::core::logic::boolean(true)));
        crate::functions::elementary::piecewise::piecewise(&pairs)
    };
    let generic: Basic = match doit(node, deep) {
        Ok(found) => {
            if signs_undecided(&found) {
                // a value which holds the sign of a parameter, oo**t or 0**t (the limits of x**t at oo and at 0 from
                // the left for a real t were these), oo*sign(t) for a real t: split by the signs as above
                let split: Basic = crate::assumptions::limits::limit(&e, &z, &z0, &dir, &[], None)?;
                // (a split with a case left unevaluated says less than the value with the sign in it)
                if has_any(&split, &is_limit) {
                    found
                } else {
                    for_real_parameters(split)?
                }
            } else {
                found
            }
        }
        Err(err @ PolyError::NotImplemented(_)) if caught(&err, false, true, false) => {
            // the limit depends on the sign of a parameter (UnknownSignError, "Result depends on the sign of
            // sign(a)"): split by the signs (the conditions are those of real parameters, so the unevaluated limit
            // stays for the others); the error stays when they do not decide it either
            let split: Basic = crate::assumptions::limits::limit(&e, &z, &z0, &dir, &[], None)?;
            if is_limit(&split) {
                return Err(err);
            }
            for_real_parameters(split)?
        }
        Err(err) => return Err(err),
    };
    let at = |point: &crate::special_values::Point| -> PolyResult<Option<Basic>> {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let found: R = (|| {
            limit_with_cases(
                &crate::core::function::xreplace_evaluated(&e, &rule)?,
                &z,
                &crate::core::function::xreplace_evaluated(&z0, &rule)?,
                &dir,
            )
        })();
        match found {
            Err(PolyError::Type(_) | PolyError::ZeroDivision(_)) => Ok(None),
            found => soft(found),
        }
    };
    crate::series::limitcases::limit_cases(&generic, &e, &z, &z0, &at, &[])
}

/// The outermost unevaluated sums, products, integrals and limits of `e` in
/// which `z` is free (Gruntz's algorithm has no mrv set for them)
/// (`_unevaluated_nodes`).
fn unevaluated_nodes(e: &Basic, z: &Basic) -> Vec<Basic> {
    fn visit(node: &Basic, z: &Basic, found: &mut Vec<Basic>) {
        if !node.free_symbols().contains(z) {
            return;
        }
        if matches!(
            node.head(),
            Head::Sum | Head::Product | Head::Integral | Head::NonElementaryIntegral | Head::Limit
        ) {
            if !found.contains(node) {
                found.push(node.clone());
            }
            return;
        }
        for a in node.args() {
            visit(a, z, found);
        }
    }
    let mut found: Vec<Basic> = Vec::new();
    visit(e, z, &mut found);
    found
}

thread_local! {
    /// The unevaluated nodes which [`unevaluated_in_the_variable`] is evaluating (their values may hold them again, in
    /// the case of a `Piecewise` where a series is not found to converge) (`_EVALUATING`).
    static EVALUATING: std::cell::RefCell<std::collections::HashSet<Basic>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

/// Entries of [`EVALUATING`], taken out when the limit is left, by an error
/// or an unwinding time limit too (Python's `finally`).
struct EvaluatingNodes(Vec<Basic>);

impl EvaluatingNodes {
    fn enter(nodes: Vec<Basic>) -> EvaluatingNodes {
        EVALUATING.with(|e| e.borrow_mut().extend(nodes.iter().cloned()));
        EvaluatingNodes(nodes)
    }
}

impl Drop for EvaluatingNodes {
    fn drop(&mut self) {
        EVALUATING.with(|e| {
            let mut e = e.borrow_mut();
            for node in &self.0 {
                e.remove(node);
            }
        });
    }
}

/// The errors `NotImplementedError` (not a gap of the port), `ValueError`,
/// `TypeError` and `PoleError` as `None`.
fn softer<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Err(PolyError::Type(_)) => Ok(None),
        r => soft(r),
    }
}

/// The limit of a constant times `Sum(f, (k, a, z))`, `Product(f, (k, a, z))`
/// or `Integral(f, s, a, z)` with `f` and `a` free of `z` at `z0 = oo`: the
/// series, the infinite product or the improper integral to `oo`, the limit
/// of the partial sums, products or integrals by definition
/// (sympy/sympy#6491). `None` for another expression, or when the series,
/// product or integral is not found or is not found to converge
/// (`_partial_to_infinity`).
fn partial_to_infinity(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    use crate::concrete::expr_with_limits::{limits, node};
    if !matches!(z0.head(), Head::Infinity) {
        return Ok(None);
    }
    let (constant, rest) = crate::core::expr::as_independent(e, z, false)?;
    let of_a_series: bool = matches!(rest.head(), Head::Sum | Head::Product);
    let of_an_integral: bool = matches!(rest.head(), Head::Integral | Head::NonElementaryIntegral);
    let infinite: Basic = if of_a_series && limits(&rest).len() == 1 && !rest.args()[0].has(z) {
        let (k, lower, upper) = limits(&rest)[0].clone();
        if upper != *z || lower.has(z) {
            return Ok(None);
        }
        let head: Head = if matches!(rest.head(), Head::Sum) {
            Head::Sum
        } else {
            Head::Product
        };
        node(head, &rest.args()[0], &[(k, lower, oo())])?
    } else if of_an_integral {
        let (function, variable, bounds) = crate::integrals::integral::parts(&rest);
        let Some((lower, upper)) = bounds.filter(|_| !function.has(z)) else {
            return Ok(None);
        };
        if upper != z || lower.has(z) {
            return Ok(None);
        }
        crate::integrals::integral::integral(function, variable, Some((lower, &oo())))?
    } else {
        return Ok(None);
    };
    let limit_of_time: Option<f64> = crate::settings::settings().timeout;
    let total: Option<Basic> =
        crate::timeout::attempt_within(limit_of_time, || crate::core::function::doit(&infinite))?;
    let Some(total) = total.filter(|t| *t != infinite) else {
        return Ok(None);
    };
    // (the series unevaluated where it is not found to converge, a case of a Piecewise: this limit there)
    let dropped: HashMap<Basic, Basic> = [(infinite.clone(), Basic::zero())].into_iter().collect();
    let without: Basic = total.xreplace(&dropped);
    let same_class = |n: &Basic| match infinite.head() {
        Head::Sum => matches!(n.head(), Head::Sum),
        Head::Product => matches!(n.head(), Head::Product),
        _ => matches!(n.head(), Head::Integral | Head::NonElementaryIntegral),
    };
    if !unevaluated_nodes(&without, z).is_empty() || has_any(&without, &same_class) {
        return Ok(None);
    }
    if of_an_integral && !yes(&total, Predicate::finite) {
        // (an improper integral which the integrator does not find to converge says nothing of the limit)
        return Ok(None);
    }
    let unevaluated: HashMap<Basic, Basic> = [(infinite.clone(), limit_node(&rest, z, z0, dir)?)]
        .into_iter()
        .collect();
    Ok(Some(mul2(&constant, &total.xreplace(&unevaluated))?))
}

/// The limit of an expression with unevaluated sums, products, integrals or
/// limits in which the variable `z` is free (Gruntz's algorithm has no mrv
/// set for them: SymPy raises `NotImplementedError`): the nodes evaluated
/// (within the time limit of the settings) and the limit of the closed
/// forms; the series, the infinite product or the improper integral for the
/// partial sums, products or integrals to `z` at infinity
/// ([`partial_to_infinity`]). `None` when there is no such node or none is
/// evaluated; an unevaluated `Limit` when the limit of the closed forms is
/// not found.
///
/// `limit(Sum(x**k/factorial(k), (k, 0, oo)), x, 0)` (`exp(x)`) and
/// `limit(Integral(sin(s)/s, s, 0, x), x, oo)` raised `NotImplementedError`;
/// they are 1 and `pi/2` (`_unevaluated_in_the_variable`).
fn unevaluated_in_the_variable(e: &Basic, z: &Basic, z0: &Basic, dir: &str, deep: bool) -> PolyResult<Option<Basic>> {
    use crate::core::function::xreplace_evaluated;
    let nodes: Vec<Basic> = unevaluated_nodes(e, z)
        .into_iter()
        .filter(|node| !EVALUATING.with(|v| v.borrow().contains(node)))
        .collect();
    if nodes.is_empty() {
        return Ok(None);
    }
    if let Some(at_infinity) = partial_to_infinity(e, z, z0, dir)? {
        return Ok(Some(at_infinity));
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    // (the variable with the sign it has next to z0: the integral of exp(-x*s) over (0, oo) is 1/x for x > 0, the
    // inner limit of x**y at 0 is 0 for y > 0)
    let signed: Basic = signed_variable(z, z0, dir);
    let forth: HashMap<Basic, Basic> = [(z.clone(), signed.clone())].into_iter().collect();
    let back: HashMap<Basic, Basic> = [(signed.clone(), z.clone())].into_iter().collect();
    for node in &nodes {
        let written: Basic = xreplace_evaluated(node, &forth)?;
        let limit_of_time: Option<f64> = crate::settings::settings().timeout;
        let done: Option<Basic> =
            crate::timeout::attempt_within(limit_of_time, || crate::core::function::doit(&written))?;
        let Some(done) = done.filter(|d| *d != written && !(is_limit(d) && d.has(&signed))) else {
            continue;
        };
        rule.insert(node.clone(), xreplace_evaluated(&done, &back)?);
    }
    if rule.is_empty() {
        return Ok(None);
    }
    let replaced: Basic = xreplace_evaluated(e, &rule)?;
    let _evaluating: EvaluatingNodes = EvaluatingNodes::enter(nodes);
    match limit_node(&replaced, z, z0, dir).and_then(|node| doit_with_rules(&node, deep)) {
        Ok(found) => Ok(Some(found)),
        Err(err) if refusal(&err) && depends_on_a_sign(&err) => Err(err),
        Err(err) => match softer::<Basic>(Err(err))? {
            Some(found) => Ok(Some(found)),
            None => limit_node(e, z, z0, dir).map(Some),
        },
    }
}

/// Whether the limit `value` holds a sign which its parameters decide: a
/// power of `oo` or of 0 with a parameter in the exponent (`oo**t`, `0**t`),
/// or `sign(u)` and `oo*u` for an expression `u` of real parameters
/// (`oo*sign(t)`; for complex ones they are a direction, not cases)
/// (`_signs_undecided`).
fn signs_undecided(value: &Basic) -> bool {
    let of_real_parameters = |node: &Basic| {
        let free: BTreeSet<Basic> = node.free_symbols();
        !free.is_empty() && free.iter().all(|s| yes(s, Predicate::extended_real))
    };
    has_any(value, &|node| {
        if node.is_pow() {
            let base: &Basic = &node.args()[0];
            return !node.args()[1].free_symbols().is_empty()
                && (is_infinity_or_zoo(base)
                    || (yes(base, Predicate::zero) && crate::core::assumptions::is_number(base)));
        }
        if node.is_function(Function::Sign) {
            return of_real_parameters(node);
        }
        node.is_mul() && node.args().iter().any(is_infinity_or_zoo) && of_real_parameters(node)
    })
}

/// The limit from both sides of the limits `right` and `left` from the two
/// sides: their common value, `zoo` for two infinities, `whole` (the
/// unevaluated limit) when one side is not found; `ValueError` when they
/// differ (`_two_sided`).
fn two_sided(whole: &Basic, right: &Basic, left: &Basic) -> R {
    if is_limit(right) || is_limit(left) {
        // (one side not found is no proof that the sides differ: limit(x*loggamma(1/x), x, 0, '+-') raised
        // "The limit does not exist" with the unevaluated limit from the left in the message; SymPy too)
        return Ok(whole.clone());
    }
    if right == left {
        return Ok(left.clone());
    }
    if yes(right, Predicate::infinite) && yes(left, Predicate::infinite) {
        return Ok(Basic::zoo());
    }
    Err(value_error(format!(
        "The limit does not exist since left hand limit = {} and right hand limit = {}",
        left, right
    )))
}

/// Whether the node is a `Piecewise` with `z` in a condition.
fn has_condition_in(node: &Basic, z: &Basic) -> bool {
    matches!(node.head(), Head::Piecewise) && node.args().iter().any(|pair| pair.args()[1].free_symbols().contains(z))
}

/// Whether the expression whose sign `error` asks for (its text after "sign
/// of") has no symbols (`_sign_of_a_number`).
fn sign_of_a_number(error: &PolyError) -> bool {
    let message: String = error.to_string();
    let Some(at) = message.find("sign of ") else {
        return false;
    };
    match crate::core::parsing::parse(message[at + "sign of ".len()..].trim(), true) {
        Ok(e) => is_expr(&e) && e.free_symbols().is_empty(),
        Err(_) => false,
    }
}

/// Whether `error` says that the limit depends on the sign of an expression
/// (`UnknownSignError`, Gruntz's "Result depends on the sign of ..."), which
/// the cases split (`_depends_on_a_sign`).
fn depends_on_a_sign(error: &PolyError) -> bool {
    crate::error::is_unknown_sign(error) || error.to_string().contains("depends on the sign")
}

/// The name of a symbol.
fn symbol_name(z: &Basic) -> String {
    match z.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => z.to_string(),
    }
}

/// Whether a condition holds at every point next to the limit point
/// ([`condition_near`]).
enum Near {
    /// It holds, or fails, there.
    Holds(bool),
    /// Not decided.
    Unknown,
    /// It depends on the sign of this expression of the parameters (Python's
    /// exception `_SignNeeded`).
    SignNeeded(Basic),
}

/// A dummy for `z` with the sign it has next to the real point `z0` on the
/// side `dir` (and its other assumptions: integer); `z` itself when the
/// point is not real or the sign is not known (`_signed_variable`).
fn signed_variable(z: &Basic, z0: &Basic, dir: &str) -> Basic {
    if has_sign(z) || (dir != "+" && dir != "-") {
        return z.clone();
    }
    let positive: bool = if matches!(z0.head(), Head::Infinity) {
        true
    } else if matches!(z0.head(), Head::NegativeInfinity) {
        false
    } else if yes(z0, Predicate::zero) {
        dir == "+"
    } else if yes(z0, Predicate::extended_positive) {
        true
    } else if yes(z0, Predicate::extended_negative) {
        false
    } else {
        return z.clone();
    };
    let sign: Predicate = if positive {
        Predicate::positive
    } else {
        Predicate::negative
    };
    let mut given: Vec<(Predicate, bool)> = Vec::new();
    if yes(z, Predicate::integer) {
        given.push((Predicate::integer, true));
    }
    given.push((sign, true));
    Dummy::new(&symbol_name(z), &given).0
}

/// Whether `condition` holds at every point next to `z0` on the side `dir`
/// ([`Near::Unknown`] when this is not decided): a relation by the limit of
/// the sign of the difference of its sides, which is that of their limits
/// where these differ (`x < a` is false next to `oo`, `Abs(x) < 1` true next
/// to 0) and that of the leading term where they are the same (`x > 0` true
/// next to 0 from the right). [`Near::SignNeeded`] when that limit is the
/// sign of an expression of the parameters (`x < t` next to 0)
/// (`_condition_near`).
fn condition_near(condition: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Near> {
    use super::basic::RelOp;
    match condition.head() {
        Head::BooleanTrue => return Ok(Near::Holds(true)),
        Head::BooleanFalse => return Ok(Near::Holds(false)),
        _ if !condition.free_symbols().contains(z) => return Ok(Near::Unknown),
        Head::And | Head::Or => {
            // an And is decided by a false part, an Or by a true one
            let decisive: bool = matches!(condition.head(), Head::Or);
            let (mut decided, mut unknown) = (false, false);
            for a in condition.args() {
                match condition_near(a, z, z0, dir)? {
                    Near::Holds(value) => decided = decided || value == decisive,
                    Near::Unknown => unknown = true,
                    needed @ Near::SignNeeded(_) => return Ok(needed),
                }
            }
            return Ok(if decided {
                Near::Holds(decisive)
            } else if unknown {
                Near::Unknown
            } else {
                Near::Holds(!decisive)
            });
        }
        Head::Not => {
            return Ok(match condition_near(&condition.args()[0], z, z0, dir)? {
                Near::Holds(value) => Near::Holds(!value),
                other => other,
            });
        }
        _ => {}
    }
    let Head::Relational(op) = condition.head() else {
        return Ok(Near::Unknown);
    };
    let difference: Basic = sub(&condition.args()[0], &condition.args()[1])?;
    if is(&difference, Predicate::extended_real) == Some(false) {
        return Ok(Near::Unknown);
    }
    let Some(found) = softer(sign_fn(&difference).and_then(|s| limit(&s, z, z0, dir)))? else {
        return Ok(Near::Unknown);
    };
    let Some(s) = [-1i64, 0, 1].into_iter().find(|s| is_number(&found, *s)) else {
        let (coefficient, rest) = crate::core::expr::as_coeff_mul(&found);
        if rest.is_function(Function::Sign)
            && !rest.free_symbols().is_empty()
            && (is_number(&coefficient, 1) || is_number(&coefficient, -1))
            && !matches!(op, RelOp::Eq | RelOp::Ne)
        {
            // (x < t next to 0: the sign of -t; an equation which holds there at isolated values of the
            // parameters, Eq(exp(a/x), 1) next to oo at a = 0, is left to the series: the limit stays)
            return Ok(Near::SignNeeded(rest.args()[0].clone()));
        }
        return Ok(Near::Unknown);
    };
    Ok(Near::Holds(match op {
        RelOp::Lt => s < 0,
        RelOp::Le => s <= 0,
        RelOp::Gt => s > 0,
        RelOp::Ge => s >= 0,
        RelOp::Eq => s == 0,
        RelOp::Ne => s != 0,
    }))
}

/// A condition next to the limit point ([`condition_near_with_parameters`]).
enum NearWithParameters {
    /// What is left of it there: `true`, `false` or a condition on the
    /// parameters.
    Is(Basic),
    /// Not decided.
    Unknown,
    /// It depends on the sign of this expression of the parameters.
    SignNeeded(Basic),
}

/// `condition` next to `z0` on the side `dir`: each relation with `z`
/// replaced by whether it holds there ([`condition_near`]) and the relations
/// of the parameters alone kept, so that `(x < 1) & (y > 0)` next to 0 is `y >
/// 0`; `Unknown` when a relation with `z` is not decided or a part with `z` is
/// not a relation. The limit of `Piecewise((sin(x)/x, (x < 1) & (y > 0) & (z >
/// 0)), (x, True))` at 0 was 0, the limit of the last piece, for every `y` and
/// `z` (sympy/sympy#32181 PC12) (`_condition_near_with_parameters`).
fn condition_near_with_parameters(
    condition: &Basic,
    z: &Basic,
    z0: &Basic,
    dir: &str,
) -> PolyResult<NearWithParameters> {
    use crate::core::logic::{and_, boolean, not_, or_};
    if !condition.free_symbols().contains(z) {
        return Ok(NearWithParameters::Is(condition.clone()));
    }
    match condition.head() {
        Head::And | Head::Or | Head::Not => {
            let mut parts: Vec<Basic> = Vec::new();
            for a in condition.args() {
                match condition_near_with_parameters(a, z, z0, dir)? {
                    NearWithParameters::Is(near) => parts.push(near),
                    other => return Ok(other),
                }
            }
            Ok(NearWithParameters::Is(match condition.head() {
                Head::Not => not_(&parts[0]),
                Head::And => and_(&parts),
                _ => or_(&parts),
            }))
        }
        Head::Relational(_) => Ok(match condition_near(condition, z, z0, dir)? {
            Near::Holds(holds) => NearWithParameters::Is(boolean(holds)),
            Near::Unknown => NearWithParameters::Unknown,
            Near::SignNeeded(expression) => NearWithParameters::SignNeeded(expression),
        }),
        _ => Ok(NearWithParameters::Unknown),
    }
}

/// `e` as one `Piecewise` (`piecewise_fold`) when it has a `Piecewise` with
/// `z` in its pieces and conditions on the parameters only, whose limit is
/// the `Piecewise` of the limits of the pieces; `None` otherwise
/// (`_cases_of_the_parameters`).
fn cases_of_the_parameters(e: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::piecewise::{has_piecewise, piecewise_fold};
    let is_case = |node: &Basic| matches!(node.head(), Head::Piecewise) && node.has(z) && !has_condition_in(node, z);
    if !has_any(e, &is_case) {
        return Ok(None);
    }
    let folded: Basic = piecewise_fold(e, Some(true))?;
    if !matches!(folded.head(), Head::Piecewise)
        || folded.args().len() < 2
        || has_condition_in(&folded, z)
        || folded.args().iter().any(|pair| has_piecewise(&pair.args()[0]))
    {
        return Ok(None);
    }
    Ok(Some(folded))
}

/// Whether the node is `floor`, `ceiling` or `frac`.
fn is_rounding(n: &Basic) -> bool {
    matches!(
        n.head(),
        Head::Function(Function::Floor | Function::Ceiling | Function::Frac)
    )
}

/// `e` with its `floor`, `ceiling` and `frac` of a real argument `a` which
/// tends to a point `a0` with parameters from one side written by their
/// values next to `z0`, which hold for every `a0`: from below `floor(a) =
/// ceiling(a0) - 1` and `ceiling(a) = ceiling(a0)`, from above `floor(a) =
/// floor(a0)` and `ceiling(a) = floor(a0) + 1`, and `frac(a) = a - floor(a)`.
/// `None` when there is no such function. The limit of `floor(x + t)` at 0
/// from the left was `floor(t)`, which is `t` at an integer `t`, where the
/// limit is `t - 1` (`_rounded_at_parameters`).
fn rounded_at_parameters(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::integers::{ceiling, floor};
    let real: Basic = Dummy::new("x", &[(Predicate::real, true)]).0;
    let one: Basic = Basic::one();
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.atoms(Some(&is_rounding)) {
        if !node.has(z) {
            continue;
        }
        let a: &Basic = &node.args()[0];
        if !yes(&subs(a, z, &real)?, Predicate::extended_real) {
            continue;
        }
        let ends = || -> PolyResult<Option<(Basic, Basic)>> {
            let a0: Basic = limit(a, z, z0, dir)?;
            if is_limit(&a0) || a0.has(z) || !yes(&a0, Predicate::extended_real) || !yes(&a0, Predicate::finite) {
                return Ok(None);
            }
            let side: Basic = limit(&sign_fn(&sub(a, &a0)?)?, z, z0, dir)?;
            Ok(Some((a0, side)))
        };
        let Some((a0, side)) = softer(ends())?.flatten() else {
            continue;
        };
        let above: bool = is_number(&side, 1);
        if !above && !is_number(&side, -1) {
            // the side from which the argument comes is the sign of an expression of real parameters (a*x at 0 from
            // the right: sign(a)): the limit depends on it, which cases=True splits (it raised "Not sure of the side
            // from which _w*a tends to 0", which the cases did not split)
            if let Some(undecided) = sign_argument(&side)? {
                return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", undecided)));
            }
            continue;
        }
        if a0.free_symbols().is_empty() {
            continue; // (the series has the rules of a number)
        }
        let below = || -> R {
            if above {
                floor(&a0)
            } else {
                sub(&ceiling(&a0)?, &one)
            }
        };
        let value: Basic = if node.is_function(Function::Floor) {
            below()?
        } else if node.is_function(Function::Ceiling) {
            if above {
                add2(&floor(&a0)?, &one)?
            } else {
                ceiling(&a0)?
            }
        } else {
            sub(a, &below()?)?
        };
        rules.insert(node.clone(), value);
    }
    if rules.is_empty() {
        return Ok(None);
    }
    crate::core::function::xreplace_evaluated(e, &rules).map(Some)
}

/// `u` for `side = sign(u)` or `-sign(u)` with `u` an expression of real
/// parameters; `None` otherwise (`_sign_argument`).
fn sign_argument(side: &Basic) -> PolyResult<Option<Basic>> {
    for candidate in [side.clone(), neg(side)?] {
        if candidate.is_function(Function::Sign) {
            let u: Basic = candidate.args()[0].clone();
            let free: BTreeSet<Basic> = u.free_symbols();
            if !free.is_empty() && free.iter().all(|s| yes(s, Predicate::extended_real)) {
                return Ok(Some(u));
            }
        }
    }
    Ok(None)
}

/// A piece of the `Piecewise` `node` of `e` with which `e` has the same limit
/// as with each of the others, when which of them holds next to `z0` depends
/// on the sign of an expression of the parameters (so that the limit does
/// not); `None` otherwise (`_same_whatever_the_sign`).
fn same_whatever_the_sign(e: &Basic, node: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let mut common: Option<Basic> = None;
    for pair in node.args() {
        let rule: HashMap<Basic, Basic> = [(node.clone(), pair.args()[0].clone())].into_iter().collect();
        let instance: R = crate::core::function::xreplace_evaluated(e, &rule);
        let Some(found) = softer(instance.and_then(|i| limit(&i, z, z0, dir)))? else {
            return Ok(None);
        };
        if is_limit(&found) || common.as_ref().is_some_and(|c| found != *c) {
            return Ok(None);
        }
        common = Some(found);
    }
    Ok(common.map(|_| node.args()[0].args()[0].clone()))
}

/// The rules of [`piecewise_near`] for the `Piecewise` nodes of `node`.
fn visit_pieces(
    e: &Basic,
    node: &Basic,
    z: &Basic,
    z0: &Basic,
    dir: &str,
    rules: &mut HashMap<Basic, Basic>,
) -> PolyResult<()> {
    if !node.free_symbols().contains(z) {
        return Ok(());
    }
    if !has_condition_in(node, z) {
        for a in node.args() {
            visit_pieces(e, a, z, z0, dir, rules)?;
        }
        return Ok(());
    }
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    let mut decided: bool = false;
    let mut left_early: bool = false;
    for pair in node.args() {
        let (value, condition) = (&pair.args()[0], &pair.args()[1]);
        if !condition.free_symbols().contains(z) {
            pieces.push((value.clone(), condition.clone()));
            if matches!(condition.head(), Head::BooleanTrue) {
                decided = true;
                left_early = true;
                break;
            }
            continue;
        }
        match condition_near_with_parameters(condition, z, z0, dir)? {
            NearWithParameters::SignNeeded(expression) => {
                if let Some(piece) = same_whatever_the_sign(e, node, z, z0, dir)? {
                    rules.insert(node.clone(), piece);
                    return Ok(());
                }
                return Err(crate::error::unknown_sign(format!(
                    "Not sure of sign of {}",
                    expression
                )));
            }
            NearWithParameters::Unknown => {
                left_early = true;
                break;
            }
            NearWithParameters::Is(near) if matches!(near.head(), Head::BooleanFalse) => {}
            NearWithParameters::Is(near) => {
                let holds: bool = matches!(near.head(), Head::BooleanTrue);
                pieces.push((value.clone(), near));
                if holds {
                    decided = true;
                    left_early = true;
                    break;
                }
            }
        }
    }
    if !left_early {
        // every condition decided next to z0, those on the parameters kept as cases
        decided = !pieces.is_empty();
    }
    if decided {
        rules.insert(
            node.clone(),
            crate::functions::elementary::piecewise::piecewise(&pieces)?,
        );
        return Ok(());
    }
    for pair in node.args() {
        visit_pieces(e, &pair.args()[0], z, z0, dir, rules)?;
    }
    Ok(())
}

/// `e` with each `Piecewise` whose conditions have the variable `z` written
/// as the piece which holds next to `z0` on the side `dir`
/// ([`condition_near_with_parameters`]; the conditions on the parameters only
/// are kept as cases); `None` when there is none or no piece is decided.
/// `limit(Piecewise((x, x < a), (x**2, True)), x, oo)` raised an invalid
/// comparison of `zoo`. `UnknownSignError` when the piece which holds depends
/// on the sign of an expression of the parameters and the limit with it too
/// (`Piecewise((1, x < t), (2, True))` next to 0: 1 for `t > 0`, 2 for `t <=
/// 0`, where the limit was 2) (`_piecewise_near`).
fn piecewise_near(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    visit_pieces(e, e, z, z0, dir, &mut rules)?;
    if rules.is_empty() {
        return Ok(None);
    }
    crate::core::function::xreplace_evaluated(e, &rules).map(Some)
}

/// The distances from the point at which [`values_are_noise`] evaluates, in
/// tenths (those of [`crate::series::branchcuts::contradicted`])
/// (`_NOISE_DISTANCES`).
const NOISE_DISTANCES: [i64; 4] = [307, 1003, 3027, 10004];

/// The two precisions (bits) of [`values_are_noise`] (`_NOISE_PRECISIONS`).
const NOISE_PRECISIONS: [usize; 2] = [160, 400];

/// Whether the values of `e` on the way to `z0` which the check of
/// [`crate::series::branchcuts::contradicted`] compares with a limit are
/// rounding noise: at some of its points the values at 160 and 400 bits differ
/// by more than a millionth of their size (`erf(z) - 1` at `z =
/// 1000*exp(I*pi/8)` is below `10**-400000`, and `1 - 1` at both precisions, a
/// different noise at each). Values which agree, or which cannot be computed,
/// are no noise (the check stands) (`_values_are_noise`).
pub fn values_are_noise(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    use crate::core::evalf::{numeric_value, parts as real_parts, real_int, Complex, Real};
    // (the square of the modulus: no root of a noise of any size)
    let squared = |v: &Complex| -> Real {
        let (re, im) = real_parts(v);
        &re * &re + &im * &im
    };
    let finite = |v: &Complex| -> bool {
        let (re, im) = real_parts(v);
        re.repr().is_finite() && im.repr().is_finite()
    };
    let scale: Real = real_int(&Int::from(10).pow(12), 64);
    for tenths in NOISE_DISTANCES {
        let point: Basic = match z0.head() {
            Head::Infinity => Basic::rational(Int::from(tenths), Int::from(10))?,
            Head::NegativeInfinity => Basic::rational(Int::from(-tenths), Int::from(10))?,
            _ => {
                let inverse: Basic = Basic::rational(Int::from(10), Int::from(tenths))?;
                if dir == "+" {
                    add2(z0, &inverse)?
                } else {
                    sub(z0, &inverse)?
                }
            }
        };
        let at: Basic = subs(e, z, &point)?;
        let values: Vec<Complex> = NOISE_PRECISIONS
            .iter()
            .filter_map(|prec| numeric_value(&at, *prec))
            .filter(finite)
            .collect();
        let [low, high] = &values[..] else {
            return Ok(false);
        };
        if squared(&(high - low)) * &scale > squared(high) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `e` is `zoo` times a function of `z` which cancels to 0
/// (`_zoo_times_zero`).
fn zoo_times_zero(e: &Basic, z: &Basic) -> PolyResult<bool> {
    let is_zoo = |a: &Basic| matches!(a.head(), Head::ComplexInfinity);
    if !e.is_mul() || !e.args().iter().any(is_zoo) {
        return Ok(false);
    }
    let factors: Vec<Basic> = e.args().iter().filter(|a| !is_zoo(a)).cloned().collect();
    let rest: Basic = crate::core::mul::mul(&factors)?;
    if !rest.has(z) {
        return Ok(false);
    }
    match crate::polys::polytools::cancel(&rest, &[]) {
        Ok(canceled) => Ok(is_number(&canceled, 0)),
        Err(PolyError::Type(_)) => Ok(false),
        Err(err) if caught(&err, true, true, false) => Ok(false),
        Err(err) => Err(err),
    }
}

/// `e` with its `Min` and `Max` which depend on `z` written with `Abs`
/// (`Min(a, b) = (a + b - Abs(a - b))/2`), valid for real arguments; `None`
/// when there are none or an argument is known not to be real
/// (`_min_max_as_abs`).
fn min_max_as_abs(e: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    let is_min_max = |n: &Basic| matches!(n.head(), Head::Function(Function::Min | Function::Max));
    let mut names: Vec<Function> = Vec::new();
    for node in e.preorder() {
        let Head::Function(f @ (Function::Min | Function::Max)) = node.head() else {
            continue;
        };
        if !node.has(z) {
            continue;
        }
        if node
            .args()
            .iter()
            .any(|a| !is_expr(a) || is(a, Predicate::extended_real) == Some(false))
        {
            return Ok(None);
        }
        if !names.contains(f) {
            names.push(*f);
        }
    }
    if names.is_empty() {
        return Ok(None);
    }
    let rewritten: Basic =
        crate::core::rewriting::rewrite(e, &names, "Abs", &crate::core::rewriting::RewriteHints::default())?;
    Ok(if !is_expr(&rewritten) || has_any(&rewritten, &is_min_max) {
        None
    } else {
        Some(rewritten)
    })
}

fn int_of(e: &Basic) -> PolyResult<Int> {
    match e.as_rational() {
        Some(r) => {
            let (p, q) = (numer(r), Int::from(denom(r)));
            // Python's int(p/q): truncation towards zero
            Ok(&p / &q)
        }
        None => Err(PolyError::Type(format!("an integer is expected, got {}", e))),
    }
}

fn positive_number(e: &Basic) -> PolyResult<bool> {
    is(e, Predicate::extended_positive)
        .ok_or_else(|| PolyError::Type(format!("cannot determine truth value of {} > 0", e)))
}

/// The limit of a power by those of its base and exponent
/// (`Limit.pow_heuristics`).
fn pow_heuristics(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    if !e.is_pow() {
        return Ok(None);
    }
    let (b1, e1) = (&e.args()[0], &e.args()[1]);
    if yes(b1, Predicate::zero) {
        // 0**g: 0 where re(g) > 0, zoo where re(g) < 0, by the limit of g and the side from which it comes
        // to 0 (not SymPy's exp(limit(g*log(0))), which is exp(Limit(zoo*x, ...)) and nan here; its limit
        // of 0**x at 1 was that, sympy/sympy#32055 LF20)
        return zero_to_the(e1, z, z0, dir);
    }
    if !b1.has(z) {
        return Ok(Some(exp(&limit(&mul2(e1, &log(b1)?)?, z, z0, dir)?)?));
    }
    let ex_lim: Basic = limit(e1, z, z0, "+")?;
    let base_lim: Basic = limit(b1, z, z0, "+")?;
    if is_number(&base_lim, 1) && matches!(ex_lim.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(Some(exp(&limit(&mul2(e1, &sub(b1, &Basic::one())?)?, z, z0, "+")?)?));
    }
    if matches!(base_lim.head(), Head::NegativeInfinity) && matches!(ex_lim.head(), Head::Infinity) {
        return Ok(Some(Basic::zoo()));
    }
    Ok(None)
}

thread_local! {
    /// How many limits are being computed inside one another (`_NESTING`).
    static NESTING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many quotients simplified by the heuristics are being examined
    /// inside one another (`_SIMPLIFIED`).
    static SIMPLIFIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Whether the rules of [`crate::series::limitrules`] are being applied
    /// to the limit asked for (`_RULES`).
    static RULES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether a limit of gamma functions of gamma functions is being
    /// computed by the usual route (no bounds tried again) (`_ENCLOSING`).
    static ENCLOSING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The seconds of the usual route for gamma functions of gamma functions at
/// `oo` ([`doit_nested_gammas`]; the `time_scale` of the settings multiplies
/// them).
const GAMMA_SECONDS: f64 = 10.0;
/// The seconds of the bounds after it.
const ENCLOSURE_SECONDS: f64 = 40.0;

/// The depth of limits inside one another at which Python's recursion ends
/// (`RecursionError`): a series which asks for the limit it is computed for
/// overflows the stack in Rust.
const DEEPEST: usize = 40;

/// The depth of [`NESTING`] restored when the limit is left, by an error or
/// an unwinding time limit too (Python's `finally`); the value is restored,
/// not decremented.
struct Nested(usize);

impl Nested {
    fn enter() -> (Nested, usize) {
        let outside: usize = NESTING.with(|n| n.replace(n.get() + 1));
        (Nested(outside), outside + 1)
    }
}

impl Drop for Nested {
    fn drop(&mut self) {
        NESTING.with(|n| n.set(self.0));
    }
}

/// The depth of [`SIMPLIFIED`], restored as that of [`Nested`].
struct Simplified(usize);

impl Simplified {
    fn enter() -> Simplified {
        Simplified(SIMPLIFIED.with(|n| n.replace(n.get() + 1)))
    }
}

impl Drop for Simplified {
    fn drop(&mut self) {
        SIMPLIFIED.with(|n| n.set(self.0));
    }
}

/// The flag [`RULES`] while the rules are applied, cleared as the depth of
/// [`Nested`] is restored.
struct WithRules;

impl WithRules {
    fn enter() -> WithRules {
        RULES.with(|r| r.set(true));
        WithRules
    }
}

impl Drop for WithRules {
    fn drop(&mut self) {
        RULES.with(|r| r.set(false));
    }
}

/// The depth of [`ENCLOSING`], restored as that of [`Nested`].
struct Enclosing(usize);

impl Enclosing {
    fn enter() -> Enclosing {
        Enclosing(ENCLOSING.with(|n| n.replace(n.get() + 1)))
    }
}

impl Drop for Enclosing {
    fn drop(&mut self) {
        ENCLOSING.with(|n| n.set(self.0));
    }
}

/// The limit with the cases of the poles of the gamma functions in the
/// parameters, and by the asymptotic forms and the moduli of
/// [`crate::series::limitrules`] when the algorithms below do not find it
/// (`Limit._doit_with_rules`).
fn doit_with_rules(node: &Basic, deep: bool) -> R {
    use crate::series::limitrules::{
        airy_ray_limit, dominant_modulus_limit, equivalent_limit, limit_by_gammas, modulus_limit, with_cases_at_poles,
        without_catalan,
    };
    let (expr, z, z0, dir) = parts(node);
    if matches!(z0.head(), Head::ComplexInfinity) || !expr.has(&z) {
        return doit(node, deep);
    }
    let nodes: Vec<Basic> = unevaluated_nodes(&expr, &z);
    if dir == "+-" {
        // each side by the steps below (the pieces which hold there, the nodes evaluated, the oscillations of the
        // limit asked for: sin(1/x)**2 + cos(1/x)**2 at 0 from both sides stayed unevaluated, each side is 1)
        let right: Basic = doit_with_rules(&limit_node(&expr, &z, &z0, "+")?, deep)?;
        let left: Basic = doit_with_rules(&limit_node(&expr, &z, &z0, "-")?, deep)?;
        return two_sided(node, &right, &left);
    }
    let near: Option<Basic> = match piecewise_near(&expr, &z, &z0, &dir)? {
        Some(near) => Some(near),
        None => rounded_at_parameters(&expr, &z, &z0, &dir)?,
    };
    if let Some(near) = near {
        let through: Basic = doit_with_rules(&limit_node(&near, &z, &z0, &dir)?, deep)?;
        return Ok(if is_limit(&through) { node.clone() } else { through });
    }
    if let Some(folded) = cases_of_the_parameters(&expr, &z)? {
        // the limit of each piece under its condition (the limit of Piecewise((x, Eq(t, 0)), (sin(x)/x, True))
        // at 0 stayed unevaluated)
        let mut pieces: Vec<(Basic, Basic)> = Vec::new();
        for pair in folded.args() {
            let value: Basic = doit_with_rules(&limit_node(&pair.args()[0], &z, &z0, &dir)?, deep)?;
            pieces.push((value, pair.args()[1].clone()));
        }
        return crate::functions::elementary::piecewise::piecewise(&pieces);
    }
    let e: Basic = without_catalan(&expr, &z, &z0)?;
    if let Some(cases) = with_cases_at_poles(&e, &z, &z0, &dir)? {
        return Ok(cases);
    }
    if dir != "+-" {
        let mut unbounded: bool = false;
        for double in e.atoms(Some(&|n: &Basic| n.is_function(Function::Factorial2))) {
            unbounded = unbounded || (double.has(&z) && !yes(&subs(&double.args()[0], &z, &z0)?, Predicate::finite));
        }
        if unbounded {
            // (the limits of the factors, oo and 0, gave 0 for factorial2(x)*factorial2(x - 1)/factorial(x),
            // which is 1 at the integers)
            return Ok(equivalent_limit(&e, &z, &z0, &dir)?.unwrap_or_else(|| node.clone()));
        }
    }
    let same: bool = e == expr;
    let searched: Basic = if same {
        node.clone()
    } else {
        limit_node(&e, &z, &z0, &dir)?
    };
    let mut refused: Option<PolyError> = None;
    let found: Basic = match doit(&searched, deep) {
        Ok(found) => found,
        Err(err) if refusal(&err) => {
            refused = Some(err);
            node.clone()
        }
        Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::Pole(_)) if !nodes.is_empty() => node.clone(),
        Err(err) => return Err(err),
    };
    if !is_limit(&found) {
        return Ok(found);
    }
    if !nodes.is_empty() {
        // the sums, products, integrals and limits evaluated (after the algorithms, which find the limits of
        // some integrals by their series, at once where the integrator takes seconds to give up)
        if let Some(evaluated) = unevaluated_in_the_variable(&expr, &z, &z0, &dir, deep)? {
            if !is_limit(&evaluated) {
                return Ok(evaluated);
            }
        }
    }
    if dir != "+-" {
        for rule in [
            modulus_limit,
            dominant_modulus_limit,
            equivalent_limit,
            limit_by_gammas,
            airy_ray_limit,
        ] {
            match rule(&e, &z, &z0, &dir) {
                Ok(Some(value)) => return Ok(value),
                Ok(None) | Err(PolyError::Type(_)) => {}
                Err(err) if caught(&err, true, true, true) => {}
                Err(err) => return Err(err),
            }
        }
    }
    match refused {
        // the sign of a number which is not real (exp(I/x) at 0, exp(I*x) at oo: "Result depends on the sign of I"):
        // no parameter decides it, the values turn on a circle; the limit stays. Once more with the sign the variable
        // has on the way, when its symbol has none: the series are found for a positive x (the limit of
        // x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1) at oo is 0 for a positive x, and Gruntz's algorithm asked for
        // the sign of 1 - 2*exp(I*pi/4) for a plain one)
        Some(err) if depends_on_a_sign(&err) && sign_of_a_number(&err) => {
            let signed: Basic = signed_variable(&z, &z0, &dir);
            if signed == z {
                return Ok(node.clone());
            }
            let through: Option<Basic> = softer(
                subs(&e, &z, &signed)
                    .and_then(|moved| limit_node(&moved, &signed, &z0, &dir))
                    .and_then(|moved| doit_with_rules(&moved, deep)),
            )?;
            Ok(through
                .filter(|found| !is_limit(found) && !found.has(&signed))
                .unwrap_or_else(|| node.clone()))
        }
        // (Gruntz's algorithm has no mrv set for a sum, product, integral or limit which is not evaluated:
        // limit(Sum(1/(k**k + x), (k, 1, oo)), x, 0) raised NotImplementedError; it stays)
        Some(err) if !nodes.is_empty() && !depends_on_a_sign(&err) => Ok(node.clone()),
        Some(err) => Err(err),
        None => Ok(if same { found } else { node.clone() }),
    }
}

/// `Limit.doit`: the limit, the node itself when it is not found.
pub fn doit(node: &Basic, deep: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    if let Some(d) = complex_direction(node) {
        return doit_in_direction(node, &d, deep, false);
    }
    if zoo_times_zero(&node.args()[0], &node.args()[1])? {
        // zoo times a function which cancels to 0 is nan at every point (the case c = 1 of sympy/sympy#5172, a
        // quotient 0/0, was searched for two minutes and left unevaluated)
        return Ok(Basic::nan());
    }
    if NESTING.with(|n| n.get()) == 0 && !RULES.with(|r| r.get()) {
        let _rules: WithRules = WithRules::enter();
        return doit_with_rules(node, deep);
    }
    let (_nested, depth) = Nested::enter();
    if depth > DEEPEST {
        return Err(PolyError::Recursion("maximum recursion depth exceeded".to_string()));
    }
    let (e, z, z0, dir) = parts(node);
    if depth > 1 {
        return doit_or_rewrite(node, deep, false);
    }
    // Min and Max of real arguments with Abs: Gruntz's algorithm has no mrv set for a function of several arguments
    // (limit(Min(x, x**2, x**3), x, 0) raised NotImplementedError, as in SymPy: sympy/sympy#30586)
    if let Some(without) = min_max_as_abs(&e, &z)? {
        let through: Basic = limit(&without, &z, &z0, &dir)?;
        // bounds of the rewritten form are found term by term, so they can be looser than those of the Min or Max
        // itself (Max(0, sin(x)) at oo: AccumBounds(-1/2, 1), not AccumBounds(0, 1)): those go to the general code
        // below, and so does a sum of bounds which is refused (the parts of Max(0, sin(x)) both oscillate)
        if !has_any(&through, &crate::core::accumbounds::is_bounds) && !(is_limit(&through) && has_waves(&e, &z)) {
            return Ok(if is_limit(&through) || through.has(&z) {
                node.clone()
            } else {
                through
            });
        }
    }
    let one_sided: bool = dir != "+-";
    if one_sided {
        if let Some(on_cut) = crate::series::branchcuts::limit_on_cut(&e, &z, &z0, &dir)? {
            return Ok(on_cut);
        }
        if yes(&z, Predicate::integer) {
            let kept: Basic = without_reciprocal_gammas(&e, &z, &z0)?;
            if kept != e {
                return limit(&kept, &z, &z0, &dir);
            }
        }
        if let Some(fewer) = fractional_parts_cancelled(&e, &z)? {
            // (floor(x) - x + frac(x) is 0: its limit was AccumBounds(-1, 1), the sum of the bounds of the terms)
            return limit(&fewer, &z, &z0, &dir);
        }
        if let Some((moved, distance)) = rounded_parts(&e, &z, &z0, &dir)? {
            let Some(moved) = moved else {
                return Ok(node.clone());
            };
            let through: Basic = limit(&moved, &distance, &Basic::zero(), "+")?;
            return Ok(if is_limit(&through) || through.has(&distance) {
                node.clone()
            } else {
                through
            });
        }
        if is(&z, Predicate::integer) != Some(true) {
            let Some(other) = crate::series::reflection::reflected(&e, &z, &z0, &dir)? else {
                return Ok(node.clone());
            };
            if other != e {
                let moved: Basic = limit_node(&other, &z, &z0, &dir)?;
                let through: PolyResult<Basic> = if has_waves(&other, &z) {
                    doit_with_waves(&moved, deep)
                } else {
                    doit_or_rewrite(&moved, deep, true)
                };
                return Ok(match soft(through)? {
                    Some(through) if !is_limit(&through) && !through.has(&z) => through,
                    _ => node.clone(),
                });
            }
        }
    }
    if yes(&z, Predicate::integer) && yes(&z0, Predicate::infinite) && periodic_waves(&e, &z)? {
        // a wave of a rational multiple of pi in an integer variable takes finitely many values, which are not those
        // of the phase over a period (sin(pi*n/3)**2 at oo is 0 or 3/4, its limit was AccumBounds(0, 1)): the bounds
        // of the terms by their residue classes
        return doit_as_a_sequence(node);
    }
    if ENCLOSING.with(|n| n.get()) == 0
        && yes(&z0, Predicate::infinite)
        && yes(&z0, Predicate::extended_real)
        && crate::series::enclosures::nested_gamma_functions(&e, &z)
    {
        return doit_nested_gammas(node, deep);
    }
    let mut found: Basic = if one_sided && has_waves(&e, &z) {
        doit_with_waves(node, deep)?
    } else {
        match doit_or_rewrite(node, deep, true) {
            Ok(found) => found,
            // (the series of catalan(x - 2) asks for this limit again)
            Err(PolyError::Recursion(_)) => return Ok(node.clone()),
            Err(err) if caught(&err, false, true, true) => {
                if !one_sided || crate::error::is_unknown_sign(&err) {
                    return Err(err);
                }
                match doit_with_exponential_waves(node)? {
                    Some(waved) => waved,
                    None => return Err(err),
                }
            }
            Err(err) => return Err(err),
        }
    };
    if one_sided && is_limit(&found) {
        // Bessel functions at infinity in the waves of Hankel's expansions (sqrt(x)*besselj(0, x) at oo accumulates
        // on [-sqrt(2/pi), sqrt(2/pi)]; it stayed unevaluated)
        if let Some(waves) = crate::series::oscillation::bessel_in_waves(&e, &z, &z0, &dir)? {
            let through: Option<Basic> =
                soft(limit_node(&waves, &z, &z0, &dir).and_then(|moved| doit_with_waves(&moved, false)))?;
            if let Some(through) = through.filter(|t| !is_limit(t) && !t.has(&z)) {
                found = through;
            }
        }
    }
    if one_sided && is_limit(&found) {
        if let Some(waved) = doit_with_exponential_waves(node)? {
            found = waved;
        }
    }
    if is_limit(&found) {
        return Ok(found);
    }
    let mut known: BTreeSet<Basic> = e.free_symbols();
    known.extend(z0.free_symbols());
    if function_at_infinity(&found) || !found.free_symbols().is_subset(&known) || {
        has_any(&found, &is_infinity_or_zoo) && no_factor(&finite_part(&found)?)?
    } {
        // (gamma(-oo), uppergamma(-oo, 1) and oo*0: no value)
        return Ok(node.clone());
    }
    if one_sided
        && has_any(&found, &|n| {
            matches!(n.head(), Head::Infinity | Head::NegativeInfinity | Head::AccumBounds)
        })
        && complex_waves(&e, &z, &z0, &dir)?
    {
        return Ok(node.clone()); // (the bounds of cos(x + I) are those of its modulus)
    }
    if has_any(&found, &crate::core::accumbounds::is_bounds)
        && yes(&z, Predicate::integer)
        && rounded_in_the_variable(&e, &z)
    {
        // the bounds of a real variable, which an integer one may not reach: Mod(n, 2) takes the values 0 and 1, its
        // bounds at oo are not AccumBounds(0, 2) (sympy/sympy#32055 LG6)
        return Ok(node.clone());
    }
    if one_sided
        && crate::series::branchcuts::contradicted(&e, &found, &z, &z0, &dir)?
        && !values_are_noise(&e, &z, &z0, &dir)?
    {
        // (values which are rounding noise contradict nothing: erf(z) - 1 at z = 1000*exp(I*pi/8) is 1 - 1 at 160 bits,
        // and the limit 0 of x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1) at oo, which Gruntz's algorithm proves, was
        // refused on those values)
        return Ok(node.clone());
    }
    match crate::series::branchcuts::undecided_cut(&e, &found, &z, &z0, &dir)? {
        // the value found is the limit from the other side of a cut for every sign of the points of the arguments
        // (asin(1 + v + I*x) at 0 from the right, v > 0, was asin(1 + v)): unevaluated
        Some(undecided) if matches!(undecided.head(), Head::NaN) => Ok(node.clone()),
        // an argument tends to a point which lies on a cut for some real values of the parameters, where the value
        // found is the limit from the other side (log(t + I*x) at 0 from the left was log(t)): the limit depends on
        // the sign of that point, which cases=True splits
        Some(undecided) => Err(crate::error::unknown_sign(format!("Not sure of sign of {}", undecided))),
        // the products and sums of bounds and numbers evaluated (x*(fresnelc(x) - 1/2) at oo was
        // AccumBounds(-1, 1)/pi)
        None => crate::series::oscillation::evaluated_bounds(&found),
    }
}

/// The limit with the exponentials of imaginary arguments which tend to an
/// infinity written in their waves (`cosh(x)` written in exponentials at
/// `oo*I`, `exp(I*x) + exp(-I*x)` at `oo`: both unevaluated before;
/// `AccumBounds(-1, 1)` and `AccumBounds(-2, 2)`); `None` when there is no such
/// exponential or no limit (`Limit._doit_with_exponential_waves`).
fn doit_with_exponential_waves(node: &Basic) -> PolyResult<Option<Basic>> {
    let (e, z, z0, dir) = parts(node);
    let Some((moved, t, at, side)) = exponentials_as_waves(&e, &z, &z0, &dir)? else {
        return Ok(None);
    };
    let through: Option<Basic> = soft(limit_node(&moved, &t, &at, side).and_then(|l| doit_with_waves(&l, false)))?;
    Ok(through.filter(|f| !is_limit(f) && !f.has(&t)))
}

/// The limit at an infinity in an integer variable by
/// [`crate::series::limitseq::limit_seq`] (the node itself when it is not
/// found) (`Limit._doit_as_a_sequence`).
fn doit_as_a_sequence(node: &Basic) -> R {
    let (e, z, z0, _) = parts(node);
    let n: Basic = Dummy::new(
        &symbol_name(&z),
        &[(Predicate::integer, true), (Predicate::positive, true)],
    )
    .0;
    let to: Basic = if matches!(z0.head(), Head::Infinity) {
        n.clone()
    } else {
        neg(&n)?
    };
    let moved: Basic = subs(&e, &z, &to)?;
    let found: Option<Basic> = crate::series::limitseq::limit_seq(&moved, Some(&n), 5)?;
    Ok(found.filter(|f| !f.has(&n)).unwrap_or_else(|| node.clone()))
}

/// `e` on the path of the limit, `z = z0 + t` or `z0 - t` with `t -> 0+` at a
/// finite point, `z = d*t` with `t -> oo` at the infinity `d*oo`, with every
/// exponential whose argument has an imaginary part in `t` written
/// `exp(re)*(cos(im) + I*sin(im))`; the expression, `t`, the point and the side
/// of `t`. `None` when there is no such exponential
/// (`_exponentials_as_waves`).
fn exponentials_as_waves(
    e: &Basic,
    z: &Basic,
    z0: &Basic,
    dir: &str,
) -> PolyResult<Option<(Basic, Basic, Basic, &'static str)>> {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    if matches!(z0.head(), Head::ComplexInfinity) {
        return Ok(None);
    }
    let (moved, at, side): (Basic, Basic, &'static str) = if yes(z0, Predicate::infinite) {
        let d: Basic = sign_fn(z0)?;
        if !crate::core::assumptions::is_number(&d) || is(&d, Predicate::zero) != Some(false) {
            return Ok(None);
        }
        (subs(e, z, &mul2(&d, &t)?)?, oo(), "-")
    } else if dir == "+" || dir == "-" {
        let there: Basic = if dir == "+" { add2(z0, &t)? } else { sub(z0, &t)? };
        (subs(e, z, &there)?, Basic::zero(), "+")
    } else {
        return Ok(None);
    };
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in moved.atoms(Some(&|n: &Basic| n.is_function(Function::Exp))) {
        let argument: &Basic = &node.args()[0];
        if !argument.has(&t) {
            continue;
        }
        let (real, imaginary) = crate::functions::elementary::complexes::real_imag_parts(argument)?;
        if imaginary.has(&t) {
            let turning: Basic = add2(&cos(&imaginary)?, &mul2(&Basic::imaginary_unit(), &sin(&imaginary)?)?)?;
            rule.insert(node.clone(), mul2(&exp(&real)?, &turning)?);
        }
    }
    if rule.is_empty() {
        return Ok(None);
    }
    Ok(Some((moved.xreplace(&rule), t, at, side)))
}

/// `e` with every `frac(u)` written `u - floor(u)` when this leaves fewer
/// integer parts of `z` (`floor(x) - x + frac(x)` is 0); `None` otherwise
/// (`_fractional_parts_cancelled`).
fn fractional_parts_cancelled(e: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    let nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| n.is_function(Function::Frac) && n.has(z)));
    if nodes.is_empty() {
        return Ok(None);
    }
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in nodes {
        let u: Basic = node.args()[0].clone();
        let value: Basic = sub(&u, &crate::functions::elementary::integers::floor(&u)?)?;
        rule.insert(node, value);
    }
    let rewritten: Basic = e.xreplace(&rule);
    let integer_parts = |f: &Basic| f.atoms(Some(&|n: &Basic| is_rounding(n) && n.has(z))).len();
    Ok((integer_parts(&rewritten) < integer_parts(e)).then_some(rewritten))
}

/// Whether a trigonometric function in `e` has an argument `a*z + b` with `a`
/// a rational multiple of `pi` (`_periodic_waves`).
fn periodic_waves(e: &Basic, z: &Basic) -> PolyResult<bool> {
    use crate::polys::polytools::Poly;
    for node in e.atoms(Some(&|n: &Basic| is_wave(n) && n.has(z))) {
        let slope: PolyResult<Option<Basic>> = Poly::new(&node.args()[0], std::slice::from_ref(z)).and_then(|p| {
            if p.degree(0)? == 1 {
                p.LC().map(Some)
            } else {
                Ok(None)
            }
        });
        match slope {
            Ok(Some(slope)) => {
                if yes(&div(&slope, &Basic::pi())?, Predicate::rational) {
                    return Ok(true);
                }
            }
            Ok(None) | Err(PolyError::Polys(..)) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(false)
}

/// Whether the node is `oo`, `-oo` or `zoo`.
fn is_infinity_or_zoo(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
    )
}

/// [`doit_or_rewrite`] for an expression with trigonometric functions of
/// the variable: the bounds which interval arithmetic finds are replaced by
/// the exact ones where these are known
/// ([`crate::series::oscillation::oscillation_limit`], `sin(x)**2 +
/// cos(x)**2` at infinity is 1, not `AccumBounds(0, 2)`), and are not an
/// answer where a pole at their end is crossed (`Limit._doit_with_waves`).
fn doit_with_waves(node: &Basic, deep: bool) -> R {
    use crate::core::accumbounds::is_bounds;
    use crate::series::oscillation::{
        bounds_are_values, evaluated_bounds, leaves_the_bounds, misses_the_waves, one_sided, oscillation_limit,
        sine_integrals_in_waves,
    };
    let (expr, z, z0, dir) = parts(node);
    let e: Basic = if deep {
        crate::core::function::doit(&expr)?
    } else {
        expr
    };
    if let Some(squeezed) = squeezed_power(&e, &z, &z0, &dir)? {
        return Ok(squeezed);
    }
    for p in e.atoms(Some(&|n: &Basic| {
        n.is_pow() && n.args()[0].has(&z) && has_waves(&n.args()[1], &z)
    })) {
        if !nonnegative_base(&p.args()[0], &z, &z0, &dir)? {
            // a negative base to an oscillating power is complex, with no bounds on the real line: x**sin(x) at -oo
            // was AccumBounds(0, oo), the limit of log(x)*sin(x) losing I*pi*sin(x); its value at sin(x) = 1/2 is
            // I*sqrt(-x)
            return Ok(node.clone());
        }
    }
    if let Some(waves) = sine_integrals_in_waves(&e, &z, &z0, &dir)? {
        // (the oscillations of Si(x) and cos(x) cancel in one phase: x*(Si(x) - pi/2) + cos(x) at oo is
        // -sin(x)/x there, the limit 0, which the terms by themselves, AccumBounds(-1, 1) each, did not give)
        let moved: Basic = limit_node(&waves, &z, &z0, &dir)?;
        let rewritten: PolyResult<Basic> = if has_waves(&waves, &z) {
            doit_with_waves(&moved, false)
        } else {
            doit_or_rewrite(&moved, false, true)
        };
        if let Some(rewritten) = soft(rewritten)? {
            if !is_limit(&rewritten) && !rewritten.has(&z) {
                return Ok(rewritten);
            }
        }
    }
    if let Head::Function(f) = e.head() {
        if e.args().len() == 1 && has_waves(&e.args()[0], &z) {
            // through the function (the series of atan(x*(sin(x) + 1)) at oo mixes the logarithms of the bounds)
            let inner: Option<Basic> =
                soft(limit_node(&e.args()[0], &z, &z0, &dir).and_then(|l| doit_with_waves(&l, false)))?;
            if let Some(inner) = inner {
                if matches!(inner.head(), Head::Infinity | Head::NegativeInfinity)
                    && matches!(f, Function::Atan | Function::Tanh | Function::Asinh)
                {
                    return crate::core::function::rebuild_evaluated(&e, vec![inner]);
                }
                if is_bounds(&inner) {
                    // (its value is proved, the poles in the argument too)
                    let over: Option<Basic> = if *f == Function::Exp {
                        Some(exp(&inner)?)
                    } else {
                        crate::functions::elementary::bounds::function_of_bounds(*f, std::slice::from_ref(&inner))?
                    };
                    if let Some(over) = over {
                        return Ok(over);
                    }
                }
            }
        }
    }
    if e.is_pow() && e.args()[1].has(&z) && e.args()[0].has(&z) && nonnegative_base(&e.args()[0], &z, &z0, &dir)? {
        // by the logarithm, as a limit asked for (with the oscillations of its own): (sin(x) + 1)**x accumulates on
        // AccumBounds(0, oo), x*log(sin(x) + 1) on the whole line; the series raised after 20 s, and took 90 s for
        // x**sin(x). (Not for a negative base, whose powers are complex: x**sin(x) at -oo was AccumBounds(0, oo), its
        // values at sin(x) = 1/2 are I*sqrt(-x))
        if let Some(power) = as_asked(&mul2(&e.args()[1], &log(&e.args()[0])?)?, &z, &z0, &dir)? {
            return exp(&power);
        }
    }
    let mut refused: Option<PolyError> = None;
    let found: Basic = match doit_or_rewrite(node, deep, true) {
        Ok(found) => found,
        Err(err) if refusal(&err) => {
            refused = Some(err);
            node.clone()
        }
        // (the series of erf(sin(x)) and besselj(0, sin(x)) at oo ask for this limit again)
        Err(PolyError::Recursion(_)) => node.clone(),
        Err(err) => return Err(err),
    };
    let mut missed: bool = false;
    if refused.is_none()
        && !is_limit(&found)
        && !has_any(&found, &is_bounds)
        && !leaves_the_bounds(&e, &found, &z, &z0, &dir)?
    {
        missed = misses_the_waves(&e, &found, &z, &z0, &dir)?;
        if !missed {
            return Ok(found);
        }
    }
    if let Some(exact) = oscillation_limit(&e, &z, &z0, &dir, !is_limit(&found) && !missed)? {
        return Ok(exact);
    }
    if e.is_pow() && e.args()[1].has(&z) && e.args()[0].has(&z) {
        // by the logarithm: (sin(x) + 2)**x accumulates on AccumBounds(1, oo), not on (0, oo)
        let power: Option<Basic> = soft(
            log(&e.args()[0])
                .and_then(|l| mul2(&e.args()[1], &l))
                .and_then(|p| limit(&p, &z, &z0, &dir)),
        )?;
        if let Some(power) = power {
            if !is_limit(&power) && !power.has(&z) {
                return exp(&power);
            }
        }
    }
    if let Some(err) = refused {
        return Err(err);
    }
    if is_limit(&found) {
        return Ok(found);
    }
    if !has_any(&found, &is_bounds) {
        return Ok(node.clone()); // (a pole which the value found leaves out)
    }
    let found: Basic = evaluated_bounds(&found)?;
    if leaves_the_bounds(&e, &found, &z, &z0, &dir)? {
        return Ok(node.clone());
    }
    if !bounds_are_values(&e, &found, &z, &z0, &dir)? {
        // bounds of interval arithmetic which are not the accumulation points (exp(sin(x))*cos(x) at oo had
        // AccumBounds(-E, E), the values are within +-1.46)
        return Ok(node.clone());
    }
    if is_bounds(&found) {
        return one_sided(&e, &found, &z, &z0, &dir);
    }
    Ok(found)
}

/// The limit of `e` at 0 when the coefficient of the leading term
/// `c*z**exponent` found for it is zero: that of `e - c*z**exponent`, where
/// the same terms cancel (`(sech(x + 1) - 1/cosh(1))/x` had the limit
/// `oo*sign(sech(1) - 1/cosh(1)) = 0` at 0, not `-sinh(1)/cosh(1)**2`)
/// (`Limit._without_leading_term`).
fn without_leading_term(node: &Basic, e: &Basic, z: &Basic, c: &Basic, exponent: &Basic, cdir: &Basic) -> R {
    if NESTING.with(|n| n.get()) > 12 {
        return Ok(node.clone());
    }
    let (_nested, _) = Nested::enter();
    let leading: Basic = crate::core::function::expand_method(&mul2(c, &pow(z, exponent)?)?)?;
    let side: &str = if is_number(cdir, -1) { "-" } else { "+" };
    let found: Basic = limit(&sub(e, &leading)?, z, &Basic::zero(), side)?;
    Ok(if is_limit(&found) || found.has(z) {
        node.clone()
    } else {
        found
    })
}

/// The limit at `oo` or `-oo` of gamma functions of gamma functions: by the
/// usual route within [`GAMMA_SECONDS`], then between elementary bounds
/// (`crate::series::enclosures::enclosed_limit`) within [`ENCLOSURE_SECONDS`],
/// then by the usual route without a time limit, as before the bounds.
/// Stirling's series of `loggamma(loggamma(x))` in Gruntz's algorithm took
/// minutes for `digamma` of it, and hours where the first terms cancel; the
/// bounds are slower on what the usual route finds at once
/// (`gamma(gamma(x))/gamma(x)`) and find nothing where the bounds of
/// `exp(exp(digamma(u)))` do not pinch the value (`Limit._doit_nested_gammas`).
fn doit_nested_gammas(node: &Basic, deep: bool) -> R {
    let (e, z, z0, _) = parts(node);
    let usual = || -> R {
        let _enclosing: Enclosing = Enclosing::enter();
        doit(node, deep)
    };
    // (each is a limit asked for anew, with the heuristics of the outermost one)
    let _anew: Nested = Nested(NESTING.with(|n| n.replace(0)));
    let first: Option<Basic> = crate::timeout::attempt_within(Some(GAMMA_SECONDS), usual)?;
    if let Some(found) = first.as_ref().filter(|f| !is_limit(f)) {
        return Ok(found.clone());
    }
    let squeezed: Option<Basic> = crate::timeout::attempt_within(Some(ENCLOSURE_SECONDS), || {
        crate::series::enclosures::enclosed_limit(&e, &z, &z0)
    })?
    .flatten();
    if let Some(squeezed) = squeezed {
        return Ok(squeezed);
    }
    if first.is_some() {
        return Ok(node.clone()); // (left unevaluated within its time)
    }
    // (an UnknownSignError, which attempt gives up on, is raised again here)
    usual()
}

/// The limit of `e` by Gruntz's algorithm, the node itself when it is not
/// found (no heuristics: the leading term found before was no value)
/// (`Limit._by_gruntz_only`).
fn by_gruntz_only(node: &Basic, e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    match gruntz(e, z, z0, dir).and_then(|r| signed_infinity(&r)) {
        Ok(r) if matches!(r.head(), Head::NaN) || r.has(z) => Ok(node.clone()),
        Ok(r) => Ok(r),
        Err(err) if !crate::error::is_unknown_sign(&err) && caught(&err, true, true, true) => Ok(node.clone()),
        Err(err) => Err(err),
    }
}

/// `e` in the distance `t > 0` from the point with `floor`, `ceiling` and
/// `frac` of complex arguments as those of their real and imaginary parts
/// (`None` when these are not known), and `t`; `None` without such
/// functions. Their rules have the direction of a real argument: the limit
/// of `floor(sqrt(x))` at 0 from the left was -1 (`_rounded_parts`).
fn rounded_parts(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<(Option<Basic>, Basic)>> {
    if !yes(z0, Predicate::real) || z0.has(z) {
        return Ok(None);
    }
    let nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        matches!(
            n.head(),
            Head::Function(
                Function::Floor | Function::Ceiling | Function::Frac | Function::Sign | Function::Abs | Function::Arg
            )
        ) && n.has(z)
    }));
    if nodes.is_empty() {
        return Ok(None);
    }
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let there: Basic = if dir == "+" { add2(z0, &t)? } else { sub(z0, &t)? };
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in nodes {
        let moved: Basic = subs(&node.args()[0], z, &there)?;
        if yes(&moved, Predicate::extended_real) {
            continue;
        }
        let (real, imaginary) = crate::functions::elementary::complexes::real_imag_parts(&moved)?;
        if is_number(&imaginary, 0) {
            continue;
        }
        let unknown = |p: &Basic| has_any(p, &|n| n.is_function(Function::Re) || n.is_function(Function::Im));
        if unknown(&real) || unknown(&imaginary) {
            if node.is_function(Function::Abs) || node.is_function(Function::Arg) {
                continue;
            }
            let single: BTreeSet<Basic> = std::iter::once(t.clone()).collect();
            if moved.free_symbols() == single {
                let near: Basic = subs(&moved, &t, &Basic::from_rational(rat(1, 1_000_000)))?;
                if let Some(value) = crate::core::evalf::numeric_value(&near, 100) {
                    if crate::core::evalf::parts(&value).1 != crate::core::evalf::Real::ZERO {
                        return Ok(Some((None, t))); // (floor(asin(x + 1)): 1 - I, not 1)
                    }
                }
            }
            continue;
        }
        let i: Basic = Basic::imaginary_unit();
        let size = || -> R {
            let two: Basic = Basic::int(2);
            pow(&add2(&pow(&real, &two)?, &pow(&imaginary, &two)?)?, &Basic::half())
        };
        if node.is_function(Function::Sign) {
            // (constant in the series: the limit of (sign(x + I) - I)/x at 0 was 0)
            let value: Basic = div(&add2(&real, &mul2(&i, &imaginary)?)?, &size()?)?;
            rules.insert(node, value);
            continue;
        }
        if node.is_function(Function::Abs) {
            // (the argument itself where its limit is real: the limit of (Abs(-1 + I*x) - 1)/x at 0 was -I)
            let value: Basic = size()?;
            rules.insert(node, value);
            continue;
        }
        if node.is_function(Function::Arg) {
            // (0 where the argument has a positive limit: the limit of arg(x + I*x**2)/x at 0 was 0)
            if yes(&imaginary, Predicate::nonzero) || yes(&real, Predicate::positive) {
                let half_angle: Basic =
                    crate::functions::elementary::inverse::atan(&div(&imaginary, &add2(&size()?, &real)?)?)?;
                rules.insert(node, mul2(&Basic::int(2), &half_angle)?);
            }
            continue;
        }
        let of_real: Basic = crate::core::function::rebuild_evaluated(&node, vec![real])?;
        let of_imaginary: Basic = crate::core::function::rebuild_evaluated(&node, vec![imaginary])?;
        rules.insert(node, add2(&of_real, &mul2(&i, &of_imaginary)?)?);
    }
    if rules.is_empty() {
        return Ok(None);
    }
    let written: Basic = crate::core::function::xreplace_evaluated(e, &rules)?;
    Ok(Some((Some(subs(&written, z, &there)?), t)))
}

/// The product `e` without its infinite factors (`_finite_part`).
fn finite_part(e: &Basic) -> R {
    let kept: Vec<Basic> = factors_of(e).into_iter().filter(|a| !is_infinity_or_zoo(a)).collect();
    crate::core::mul::mul(&kept)
}

/// Whether the number `c` is zero, or may be: with a derivative which has
/// no value (that of `lucas` at 0, which is 0) (`_no_factor`).
fn no_factor(c: &Basic) -> PolyResult<bool> {
    if hidden_zero(c)? {
        return Ok(true);
    }
    Ok(c.free_symbols().is_empty()
        && has_any(c, &|n| matches!(n.head(), Head::Derivative | Head::Subs))
        && !has_any(c, &|n| matches!(n.head(), Head::Undefined(_))))
}

/// Whether a function of `e` which did not evaluate has an infinite
/// argument (`_function_at_infinity`).
fn function_at_infinity(e: &Basic) -> bool {
    has_any(e, &|n| {
        let Head::Function(f) = n.head() else {
            return false;
        };
        crate::functions::package_of(*f) != crate::functions::Package::Other
            && n.args().iter().any(|a| is_infinity_or_zoo(a) || directed_infinity(a))
    })
}

/// `AccumBounds(-oo, oo)` when the product `e` is a factor which oscillates
/// and takes both signs in every period
/// ([`crate::series::oscillation::takes_both_signs`]) times the rest, which
/// tends to an infinity; `None` otherwise. (The bounds of the oscillating
/// factor, a sum of two oscillating terms, are not added to find it: the
/// limit of `log(x)*(Abs(sin(1/x)) - Abs(sin(1 + 1/x)))` at 0 came from them.)
/// (`_infinity_times_both_signs`)
fn infinity_times_both_signs(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    for factor in factors_of(e) {
        if !has_waves(&factor, z) || !factor.is_add() {
            continue;
        }
        let rest: Basic = div(e, &factor)?;
        if has_waves(&rest, z) {
            continue;
        }
        let Some(at) = softer(limit(&rest, z, z0, dir))? else {
            return Ok(None);
        };
        if matches!(at.head(), Head::Infinity | Head::NegativeInfinity)
            && crate::series::oscillation::takes_both_signs(&factor, z, z0, dir, true)?
        {
            return crate::core::accumbounds::accum_bounds(&Basic::negative_oo(), &oo()).map(Some);
        }
        return Ok(None);
    }
    Ok(None)
}

/// Whether a sum in `e` has two terms whose leading terms in `z` are bounds
/// (`AccumBounds`): the leading term of the sum adds them as if they were
/// independent, a bound of its values and not the values on which it
/// accumulates, the oscillations may cancel (the limit of `x*(Si(x) - pi/2) +
/// cos(x)` at `oo` was `AccumBounds(-2, 2)`, it is 0). `true` too when a
/// leading term is not found (`_bounds_of_several_terms`).
fn bounds_of_several_terms(e: &Basic, z: &Basic, cdir: &Basic) -> PolyResult<bool> {
    for node in e.atoms(Some(&|n: &Basic| n.is_add())) {
        if !node.has(z) {
            continue;
        }
        let mut oscillating: usize = 0;
        for term in node.args() {
            if !is_expr(term) || !term.has(z) {
                continue;
            }
            let Some(lead) = soft(as_leading_term(term, std::slice::from_ref(z), None, cdir))? else {
                return Ok(true);
            };
            if has_any(&lead, &crate::core::accumbounds::is_bounds) || rounds_without_bound(term, z, cdir)? {
                oscillating += 1;
            }
        }
        if oscillating >= 2 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `e` has `floor`, `ceiling`, `frac` or `Mod` of an argument which
/// is not bounded next to `z = 0`: its series has bounds below the leading
/// term (`floor(1/z) = 1/z + AccumBounds(-1, 0)`), so that a sum with another
/// such term adds bounds as if they were independent (`floor(x) - x +
/// frac(x)`, which is 0, had the limit `AccumBounds(-1, 1)` at `oo`)
/// (`_rounds_without_bound`).
fn rounds_without_bound(e: &Basic, z: &Basic, cdir: &Basic) -> PolyResult<bool> {
    for node in e.atoms(Some(&|n: &Basic| is_rounding(n) || n.is_function(Function::Mod))) {
        let argument: &Basic = &node.args()[0];
        if !argument.has(z) {
            continue;
        }
        let exponent: Option<Basic> = soft(
            as_leading_term(argument, std::slice::from_ref(z), None, cdir)
                .and_then(|lead| crate::solvers::solvers::as_coeff_exponent(&lead, z))
                .map(|(_, exponent)| exponent),
        )?;
        match exponent {
            Some(exponent) if is(&exponent, Predicate::negative) == Some(false) => {}
            _ => return Ok(true),
        }
    }
    Ok(false)
}

/// Whether `a` is an infinity in a direction off the real axis, `oo*I` or
/// `oo*exp(I*pi/4)` (a function there, `airyai(oo*I)`, is no value: the limit
/// of `airyai(I*x)` at `oo` was that) (`_directed_infinity`).
fn directed_infinity(a: &Basic) -> bool {
    let infinite = |f: &Basic| matches!(f.head(), Head::Infinity | Head::NegativeInfinity);
    a.is_mul()
        && a.args().iter().any(infinite)
        && a.args()
            .iter()
            .all(|f| infinite(f) || (is_expr(f) && crate::core::assumptions::is_number(f)))
}

/// The limit of `0**g` as `z` goes to `z0` from `dir`: `0` where the real
/// part of `g` is positive next to `z0`, `zoo` where it is negative; `None`
/// when that is not known (`g` tends to a point of real part 0 from an
/// undecided side, or oscillates) (`_zero_to_the`).
fn zero_to_the(g: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let real: Basic = crate::functions::elementary::complexes::re(g)?;
    let found: Basic = limit(&real, z, z0, dir)?;
    if is_limit(&found) || found.has(z) {
        return Ok(None);
    }
    if yes(&found, Predicate::extended_positive) {
        return Ok(Some(Basic::zero()));
    }
    if yes(&found, Predicate::extended_negative) {
        return Ok(Some(Basic::zoo()));
    }
    if !yes(&found, Predicate::zero) {
        return Ok(None);
    }
    let side: Basic = limit(&sign_fn(&real)?, z, z0, dir)?;
    if is_number(&side, 1) {
        return Ok(Some(Basic::zero()));
    }
    if is_number(&side, -1) {
        return Ok(Some(Basic::zoo()));
    }
    Ok(None)
}

/// Whether `e` has `floor`, `ceiling`, `frac` or `Mod` of an expression in
/// `z` (`_rounded_in_the_variable`).
fn rounded_in_the_variable(e: &Basic, z: &Basic) -> bool {
    has_any(e, &|n| (is_rounding(n) || n.is_function(Function::Mod)) && n.has(z))
}

/// Whether a function in `e` which is not elementary has an argument with a
/// pole at `z0` (`_special_function_at_infinity`).
fn special_function_at_infinity(e: &Basic, z: &Basic, z0: &Basic) -> PolyResult<bool> {
    for node in e.atoms(Some(&|n: &Basic| crate::functions::is_special_or_combinatorial(n))) {
        for a in node.args() {
            if a.has(z) && has_any(&subs(a, z, z0)?, &is_infinity_or_zoo) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether `e` has two nodes with `z`, one a root of a base which vanishes
/// at `z0` (`_roots_inside`).
fn roots_inside(e: &Basic, z: &Basic, z0: &Basic) -> PolyResult<bool> {
    if e.is_pow() {
        return Ok(false);
    }
    for node in e.atoms(Some(&|n: &Basic| n.is_pow())) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        if base.has(z) && !yes(exponent, Predicate::integer) && yes(&subs(base, z, z0)?, Predicate::zero) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the number `c` has a factor which is a sum cancelling to 400
/// bits without being 0 for the assumptions: `sech(1) - 1/cosh(1)`, the
/// coefficient of a leading term which is none (`hidden_zero`).
pub fn hidden_zero(c: &Basic) -> PolyResult<bool> {
    use crate::core::evalf::{numeric_value, parts as real_and_imaginary, real_rat, Complex, Real};
    if c.is_number_class() || !c.free_symbols().is_empty() || !crate::core::assumptions::is_number(c) {
        return Ok(false);
    }
    if c.is_mul() {
        for a in c.args() {
            if hidden_zero(a)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if c.is_pow() {
        return Ok(yes(&c.args()[1], Predicate::positive) && hidden_zero(&c.args()[0])?);
    }
    if c.is_function(Function::Sign) || c.is_function(Function::Abs) {
        return hidden_zero(&c.args()[0]);
    }
    if !c.is_add() {
        return Ok(false);
    }
    // (the squares of the moduli are compared)
    let square = |v: &Complex| -> Real {
        let (re_part, im_part) = real_and_imaginary(v);
        &re_part * &re_part + &im_part * &im_part
    };
    for prec in [120usize, 400] {
        let mut largest: Real = Real::ZERO;
        for a in c.args() {
            let Some(value) = numeric_value(a, prec) else {
                return Ok(false);
            };
            let size: Real = square(&value);
            if size > largest {
                largest = size;
            }
        }
        let Some(total) = numeric_value(c, prec) else {
            return Ok(false);
        };
        if largest == Real::ZERO {
            return Ok(false);
        }
        let tolerance: Rat = Rat::from(Int::ONE) / Rat::from(Int::ONE << (2 * (3 * prec / 4)));
        if square(&total) > largest * real_rat(&tolerance, prec) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether a trigonometric function of `z` occurs in `e` (`_has_waves`).
fn has_waves(e: &Basic, z: &Basic) -> bool {
    has_any(e, &|n| is_wave(n) && n.has(z))
}

/// Whether the node is one of the six trigonometric functions.
pub(crate) fn is_wave(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(Function::Sin | Function::Cos | Function::Tan | Function::Cot | Function::Sec | Function::Csc)
    )
}

/// The refusal kept while the rewritings are tried: `NotImplementedError`
/// (not a gap of the port).
fn refusal(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// `Limit._doit_or_rewrite`: [`doit_inner`], then the rewritings of the
/// functions which have no series at the point; the retries which are the
/// whole search again (the distance from the point as the variable, the
/// terms of a sum one by one) for the `outermost` limit only (in the limits
/// which these and the heuristics ask for they multiplied: 50 s for a limit
/// which is not found).
fn doit_or_rewrite(node: &Basic, deep: bool, outermost: bool) -> R {
    let (e, z, z0, dir) = parts(node);
    let mut refused: Option<PolyError> = None;
    let found: Basic = match doit_inner(node, deep) {
        Ok(found) => found,
        Err(err) if refusal(&err) => {
            // (Gruntz's algorithm has no mrv set for a function of several arguments, lowergamma(x, x))
            if dir == "+-" {
                return Err(err);
            }
            refused = Some(err);
            node.clone()
        }
        Err(err) => return Err(err),
    };
    let give_back = |refused: Option<PolyError>, found: Basic| -> R {
        match refused {
            Some(err) => Err(err),
            None => Ok(found),
        }
    };
    if is_limit(&found) && dir != "+-" {
        let e: Basic = if deep { crate::core::function::doit(&e)? } else { e };
        let e: Basic = elementary_hypergeometric(&e, &z, &z0, &dir)?;
        // the terms without the variable apart: with them the leading terms may cancel (the constant is the
        // opposite of the value of a hypergeometric function at its singular point), and the next term of
        // the rest is not always known
        if e.is_add() {
            let (constant, rest) = crate::core::expr::as_independent(&e, &z, true)?;
            if constant != Basic::zero() && rest != Basic::zero() && yes(&constant, Predicate::finite) {
                if let Some(through) = soft(limit(&rest, &z, &z0, &dir))? {
                    if !is_limit(&through) && !through.has(&z) && !matches!(through.head(), Head::NaN) {
                        return crate::core::add::add(&[constant, through]);
                    }
                }
            }
        }
        // the functions which are factors by equivalent ones first: a closed form may have a function whose
        // limit is not known (the limit of polylog(2, -x)/log(x)**2 at oo was 0)
        for rewritten in [
            hypergeometric_equivalents(&e, &z, &z0, &dir)?,
            hypergeometric_closed_form(&e, &z, &z0, &dir)?,
        ]
        .into_iter()
        .flatten()
        {
            // (the series of elliptic_k at 1, the closed form of a 2F1, is that of the function)
            let Some(through) = soft(limit(&rewritten, &z, &z0, &dir))? else {
                continue;
            };
            if !is_limit(&through) && !through.has(&z) {
                return Ok(through);
            }
        }
        if !outermost || no_series_whatever_the_variable(&e, &z) {
            return give_back(refused, found);
        }
        if yes(&z0, Predicate::finite)
            && yes(&z0, Predicate::real)
            && !z0.has(&z)
            && !(yes(&z0, Predicate::zero) && dir == "+" && yes(&z, Predicate::positive))
        {
            // in the positive distance t from the point: (1 - x)**(5/12) is t**(5/12), where the powers of
            // -x, x going to 0 from the left, have no leading term
            let distance: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
            let shifted: Basic = if dir == "+" {
                add2(&z0, &distance)?
            } else {
                sub(&z0, &distance)?
            };
            let moved: Basic = subs(&e, &z, &shifted)?;
            let through: Option<Basic> =
                soft(limit_node(&moved, &distance, &Basic::zero(), "+").and_then(|l| doit_inner(&l, false)))?;
            if let Some(through) = through {
                if !is_limit(&through) && !through.has(&distance) {
                    return Ok(through);
                }
            }
        }
        if e.is_add() {
            // term by term, when every term has a finite limit
            let mut total: Vec<Basic> = Vec::new();
            for term in e.args() {
                let through: Option<Basic> = soft(limit(term, &z, &z0, &dir))?;
                let Some(through) = through else {
                    return give_back(refused, found);
                };
                if is_limit(&through)
                    || through.has(&z)
                    || !crate::core::assumptions::is_number(&through)
                    || !yes(&through, Predicate::finite)
                {
                    return give_back(refused, found);
                }
                total.push(through);
            }
            return crate::core::add::add(&total);
        }
    }
    give_back(refused, found)
}

/// Whether `e` has a hypergeometric function (`_has_hypergeometric`).
fn has_hypergeometric(e: &Basic) -> bool {
    has_any(e, &|n| matches!(n.head(), Head::Hyper))
}

/// The modulus of a complex value given as a pair.
fn modulus(value: (f64, f64)) -> f64 {
    value.0.hypot(value.1)
}

/// Whether the sum `e` is proved to vanish identically next to `z0` on the
/// side `dir`: its value at a point on the way is 0 to the precision,
/// against its terms too (the test which costs little, about 1 ms, passed
/// by few sums), and then its closed form without hypergeometric functions
/// is zero by the structure theorem
/// ([`crate::simplify::structure::is_zero`], whose `true` is a proof) on an
/// interval which ends at `z0` (`_vanishes_on_the_way`).
///
/// The leading term of such a sum is looked for in expansions to the
/// orders 2, 3, 5, ..., 65 before it is taken for 0: 6 s for `x*hyper((1/2,
/// 1), (3/2,), x**2) - log((x + 1)/(1 - x))/2` at 1 from below (`atanh(x)`
/// minus itself).
pub fn vanishes_on_the_way(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    let single: BTreeSet<Basic> = std::iter::once(z.clone()).collect();
    if !e.is_add() || e.free_symbols() != single || (dir != "+" && dir != "-") {
        return Ok(false);
    }
    // (a point at some distance: next to a singular point the series of the functions converge slowly,
    // 37 s for hyper((1, 1, 1), (2, 2), x) at 999/1000)
    let step: Basic = Basic::from_rational(crate::numbers::rat(1, 16));
    let point: Basic;
    let region: Basic;
    if matches!(z0.head(), Head::Infinity) {
        point = Basic::int(10);
        region = crate::core::relational::gt(z, &Basic::int(8))?;
    } else if crate::core::assumptions::is_number(z0) && yes(z0, Predicate::real) && yes(z0, Predicate::finite) {
        let twice: Basic = mul2(&Basic::int(2), &step)?;
        if dir == "+" {
            point = add2(z0, &step)?;
            region = crate::core::logic::and_(&[
                crate::core::relational::gt(z, z0)?,
                crate::core::relational::lt(z, &add2(z0, &twice)?)?,
            ]);
        } else {
            point = sub(z0, &step)?;
            region = crate::core::logic::and_(&[
                crate::core::relational::lt(z, z0)?,
                crate::core::relational::gt(z, &sub(z0, &twice)?)?,
            ]);
        }
    } else {
        return Ok(false);
    }
    // at the precision of a float first: nearly every sum stops here
    let at: Basic = match subs(e, z, &point) {
        Ok(at) => at,
        Err(
            PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_)
            | PolyError::Recursion(_),
        ) => return Ok(false),
        Err(err) => return Err(err),
    };
    let Some(rough) = crate::core::evalf::numeric_value(&at, 64) else {
        return Ok(false);
    };
    let (re_part, im_part) = crate::core::evalf::parts(&rough);
    if modulus((re_part.to_f64().value(), im_part.to_f64().value())) > 1e-9 {
        return Ok(false);
    }
    let values: [(Basic, Basic); 1] = [(z.clone(), point.clone())];
    let Some(value) = crate::numeric::reliable_complex(e, 20, &values) else {
        return Ok(false);
    };
    if modulus(value) > 1e-15 {
        return Ok(false);
    }
    // small against its terms, not only small (exp(-x) + exp(-2*x) is not looked at further)
    let mut largest: f64 = 0.0;
    for term in e.args() {
        let Some(size) = crate::numeric::reliable_complex(term, 20, &values) else {
            return Ok(false);
        };
        largest = largest.max(modulus(size));
    }
    if largest == 0.0 || modulus(value) > 1e-15 * largest {
        return Ok(false);
    }
    let closed: Basic = if has_hypergeometric(e) {
        crate::simplify::hyperexpand::hyperexpand(e, false, crate::simplify::hyperexpand::Rewrite::Default, None)?
    } else {
        e.clone()
    };
    if has_any(&closed, &|n| {
        matches!(
            n.head(),
            Head::Hyper | Head::MeijerG | Head::NaN | Head::ComplexInfinity
        )
    }) {
        return Ok(false);
    }
    Ok(crate::simplify::structure::is_zero(&closed, &[region])? == Some(true))
}

/// Whether the search for the limit of `e` fails for a reason which
/// another variable or the terms taken one by one do not change: an
/// infinity or `nan` in `e` (the search stops at once), or a node with `z`
/// which has no expansion at all (an undefined function, an unevaluated
/// derivative, substitution, limit, sum, product or integral). The
/// retries of [`doit_or_rewrite`] are the whole search again, twice
/// (`_no_series_whatever_the_variable`).
pub fn no_series_whatever_the_variable(e: &Basic, z: &Basic) -> bool {
    if has_infinities(e) {
        return true;
    }
    e.preorder().iter().any(|node| {
        matches!(
            node.head(),
            Head::Undefined(_)
                | Head::Derivative
                | Head::Subs
                | Head::Limit
                | Head::Sum
                | Head::Product
                | Head::Integral
        ) && node.has(z)
    })
}

/// The errors after which a rewriting is given up: `NotImplementedError`
/// (not a gap of the port), `ValueError`, `PoleError`.
fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(None),
        Err(PolyError::Value(_) | PolyError::Pole(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn doit_inner(node: &Basic, deep: bool) -> R {
    let (mut e, mut z, mut z0, mut dir) = parts(node);
    if dir == "+-" {
        return two_sided(node, &limit(&e, &z, &z0, "+")?, &limit(&e, &z, &z0, "-")?);
    }
    if matches!(z0.head(), Head::ComplexInfinity) {
        return Err(PolyError::NotImplemented(
            "Limits at complex infinity are not implemented".to_string(),
        ));
    }
    if yes(&z0, Predicate::infinite) {
        let mut cdir_inf: Basic = sign_fn(&z0)?;
        cdir_inf = div(&cdir_inf, &crate::functions::elementary::complexes::abs_(&cdir_inf)?)?;
        if has_sign(&z) && (is_number(&cdir_inf, -1) || !yes(&z, Predicate::positive)) {
            // not SymPy's: the variable which goes to +oo is positive, and a negative z kept its assumption
            // (the limit of m + sqrt(m**2 + 1) at -oo was -oo for a negative m, and is 0)
            let ahead: Basic = if yes(&z, Predicate::integer) {
                Dummy::new("z", &[(Predicate::positive, true), (Predicate::integer, true)]).0
            } else {
                Dummy::new("z", &[(Predicate::positive, true)]).0
            };
            e = subs(&e, &z, &mul2(&cdir_inf, &ahead)?)?;
            z = ahead;
        } else {
            e = subs(&e, &z, &mul2(&cdir_inf, &z)?)?;
        }
        dir = "-".to_string();
        z0 = oo();
    }
    if deep {
        e = crate::core::function::doit(&e)?;
        z0 = crate::core::function::doit(&z0)?;
    }
    e = terminating_hypergeometric(&e, &z)?;
    e = elementary_hypergeometric(&e, &z, &z0, &dir)?;
    if e == z {
        return Ok(z0);
    }
    if !e.has(&z) {
        return Ok(e);
    }
    if matches!(z0.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if e.has(&Basic::zoo()) && !e.has(&Basic::nan()) {
        // not SymPy's, which keeps Limit(zoo*x, x, 0): an expression written with zoo which is zoo at
        // every point of the approach
        if let Some(undefined) = complex_infinity_on_the_way(&e, &z, &z0, &dir)? {
            return Ok(undefined);
        }
    }
    if has_infinities(&e) && has_infinite_value(&e) {
        return Ok(node.clone());
    }
    if NESTING.with(|n| n.get()) == 1 && has_hypergeometric(&e) && vanishes_on_the_way(&e, &z, &z0, &dir)? {
        // (for the limit which was asked for and a sum with a hypergeometric function only: the test took
        // more than half of the time of the limits when every sum of every inner limit went through it)
        return Ok(Basic::zero());
    }
    if matches!(z0.head(), Head::Infinity)
        && e.preorder().iter().any(|n| {
            matches!(
                n.head(),
                Head::Function(Function::Gamma | Function::Factorial | Function::Binomial | Function::LogGamma)
            )
        })
    {
        // a product of gamma functions by the first term of Stirling's
        // series: Gruntz's algorithm on exp(loggamma) took 12 s for
        // sqrt(n)*binomial(2*n, n)/4**n
        if let Some(stirling) = crate::series::stirling::stirling_limit(&e, &z)? {
            return Ok(stirling);
        }
        if let Some(stirling) = crate::series::stirling::stirling_sum_limit(&e, &z)? {
            return Ok(stirling);
        }
    } else if matches!(z0.head(), Head::Infinity)
        && !has_any(&e, &is_order)
        && crate::series::stirling::has_symbolic_powers(&e, &z)
    {
        // (x + 1)**p - x**p: the terms are ordered by the signs of the differences of their exponents, which
        // are asked for; Gruntz's algorithm stopped at "the terms are not ordered"
        if let Some(by_powers) = crate::series::stirling::stirling_sum_limit(&e, &z)? {
            return Ok(by_powers);
        }
    }
    if is_order(&e) {
        let (expr, limits) = crate::core::order::parts(&e);
        return crate::core::order::order(&limit(&expr, &z, &z0, "+")?, &limits);
    }
    let mut cdir: Basic = match dir.as_str() {
        "+" => Basic::one(),
        "-" => Basic::negative_one(),
        _ => Basic::zero(),
    };
    if e.preorder().iter().any(|n| n.is_float()) {
        e = crate::simplify::nsimplify::nsimplify(&e, &[], None, false, None, "base10")?;
        if let Some(prec) = z0.float_precision() {
            // the point read exactly as the floats of the expression are: x - 0.1 at 0.1 was 5.55e-18, the
            // expression's 0.1 made 1/10 and the point left at the binary value of 0.1; the limit is given back as a
            // float of the precision of the point
            let point: Basic = crate::simplify::nsimplify::nsimplify(&z0, &[], None, false, None, "base10")?;
            let through: Basic = doit_inner(&limit_node(&e, &z, &point, &dir)?, deep)?;
            if is_limit(&through) {
                return Ok(node.clone());
            }
            if crate::core::assumptions::is_number(&through) {
                let digits: usize = crate::core::float::prec_to_dps(prec) as usize;
                return crate::core::evalf::evalf(&through, digits, &[]);
            }
            return Ok(through);
        }
    }
    e = set_signs(&e, &z, &z0, &dir)?;
    if let Some(signed) = atan_direction(&e, &z, &z0, &dir)? {
        // an atan whose argument goes to oo or -oo by the sign of a real parameter: the values for both signs, joined
        // by sign(s) when finite, else the sign is asked for (UnknownSignError; cases=True splits both)
        return same_for_both_signs(&e, &z, &z0, &dir, &signed);
    }
    if oscillating_power_in_sum(&e, &z) {
        // the order of x**sin(x) swings between 1/x and x: the series code takes it as bounded (the leading term of
        // z**(-sin(1/z)) - 1/z at 0 was -1/z), and the limit of x**sin(x) - x at oo was -oo, where 0 is a value at
        // every x = pi/2 + 2*k*pi; that of x**(2*sin(x)) - x was -oo too
        return Ok(node.clone());
    }
    if dir == "-"
        && yes(&z0, Predicate::finite)
        && (special_function_at_infinity(&e, &z, &z0)? || roots_inside(&e, &z, &z0)?)
    {
        // the orders of the terms are compared from the right: airybi(-1/x) vanishes there, and the limit of
        // airybi(-1/x) + 1/x at 0 from the left was -oo; the series of (exp(sqrt(-x)) - 1)/x is I/sqrt(x) there,
        // and -I/sqrt(x) on the left, where the limit was oo
        let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
        let moved: Basic = subs(&e, &z, &sub(&z0, &t)?)?;
        let through: Basic = doit_inner(&limit_node(&moved, &t, &Basic::zero(), "+")?, false)?;
        return Ok(if !is_limit(&through) && !through.has(&t) {
            through
        } else {
            node.clone()
        });
    }
    if crate::core::meromorphic::is_meromorphic(&e, &z, &z0)? == Some(true) {
        let mz: Basic;
        let newe: Basic = if matches!(z0.head(), Head::Infinity) {
            // not SymPy's: 1/z in a variable of its own (with the assumptions of an integer z, sin(pi/z) became
            // sin(pi*z), which is 0: the limit of m*sin(pi/m) at oo for an integer m was 0, and that of
            // sin(pi/(2*m)) for an odd m was -I; SymPy has both)
            mz = Dummy::new("z", &[(Predicate::positive, true)]).0;
            cdir = neg(&cdir)?;
            subs(&e, &z, &div(&Basic::one(), &mz)?)?
        } else {
            mz = shifted_variable(&z, &z0, &dir);
            subs(&e, &z, &add2(&mz, &z0)?)?
        };
        match leadterm(&newe, &mz, None, &cdir) {
            Err(PolyError::Value(_)) => {}
            Err(err) => return Err(err),
            Ok((coeff, ex)) => {
                if positive_number(&ex)? {
                    return Ok(Basic::zero());
                }
                if is_number(&ex, 0) {
                    return Ok(coeff);
                }
                if hidden_zero(&coeff)? {
                    return without_leading_term(node, &newe, &mz, &coeff, &ex, &cdir);
                }
                if is_number(&cdir, 1) || (int_of(&ex)? % Int::from(2u8)) == Int::ZERO {
                    if let Some(swings) = unbounded_oscillation(&coeff)? {
                        return Ok(swings);
                    }
                    return mul2(&oo(), &sign_fn(&coeff)?);
                }
                if is_number(&cdir, -1) {
                    return mul2(&neg(&oo())?, &sign_fn(&coeff)?);
                }
                return Ok(Basic::zoo());
            }
        }
    }
    let (newe, newz): (Basic, Basic) = if matches!(z0.head(), Head::Infinity) {
        if e.is_mul() {
            e = crate::core::exprtools::factor_terms(&e, false, false, false, true)?;
        }
        let mut assumptions: Vec<(Predicate, bool)> = Vec::new();
        for p in [Predicate::positive, Predicate::negative, Predicate::real] {
            if let Some(v) = is(&z, p) {
                assumptions.push((p, v));
            }
        }
        let dummy: Basic = Dummy::new("z", &assumptions).0;
        // (from the right in 1/z; not SymPy's, which changes the direction of the attempt above again when that
        // failed: the limit of x*Subs(Derivative(f(x), x), x, 0) at oo was -oo*sign(...))
        cdir = Basic::one();
        (subs(&e, &z, &div(&Basic::one(), &dummy)?)?, dummy)
    } else {
        let newz: Basic = shifted_variable(&z, &z0, &dir);
        (subs(&e, &z, &add2(&newz, &z0)?)?, newz)
    };
    match leadterm(&newe, &newz, None, &cdir) {
        Err(err) if caught(&err, true, true, true) => {
            e = crate::simplify::powsimp::powsimp_default(&e)?;
            if e.is_pow() {
                if let Some(found) = pow_heuristics(&e, &z, &z0, &dir)? {
                    return Ok(found);
                }
            }
            let mut leftward: Option<(Basic, Basic)> = None;
            match as_leading_term(&newe, std::slice::from_ref(&newz), None, &cdir) {
                Ok(coeff) => {
                    // (Gruntz's algorithm refused the leading term: nothing is known from it)
                    let mut given_up: bool = false;
                    let has_exp = has_any(&coeff, &|n| {
                        matches!(n.head(), Head::Function(Function::Exp) | Head::Exp1)
                    });
                    if coeff != newe && has_exp {
                        let d: &str = if yes(
                            &crate::functions::elementary::complexes::re(&cdir)?,
                            Predicate::negative,
                        ) {
                            "-"
                        } else {
                            "+"
                        };
                        // not SymPy's: a sum with a term which has no leading term of the form c*x**e is no leading
                        // term, the other terms are cut and what they cancel is lost: sqrt(y*exp(-1/y) + y + 1) - 1
                        // for that expression minus sqrt(y + 1). The function itself, then
                        let whole: bool = sum_with(&coeff, &newz);
                        let through: PolyResult<Option<Basic>> =
                            gruntz(if whole { &newe } else { &coeff }, &newz, &Basic::zero(), d).and_then(|r| {
                                if !whole {
                                    Ok(Some(r))
                                } else if !matches!(r.head(), Head::NaN) && !r.has(&newz) {
                                    signed_infinity(&r).map(Some)
                                } else {
                                    Ok(None)
                                }
                            });
                        match through {
                            Ok(Some(found)) => return Ok(found),
                            Ok(None) => {}
                            Err(err) if caught(&err, true, true, true) => given_up = true,
                            Err(err) => return Err(err),
                        }
                    }
                    if !given_up && is_number(&cdir, -1) && coeff.has(&newz) && !matches!(z0.head(), Head::Infinity) {
                        // not SymPy's: from the left the leading term c*(-z)**ex of an exponent with
                        // parameters is no c*z**ex (leadterm refused it, and the limit of
                        // sqrt(1 - x)*polylog(q, x) at 1 stayed unevaluated without the sign of q - 1/2
                        // being asked): written in t = -z > 0
                        let positive: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
                        match subs(&coeff, &newz, &neg(&positive)?)
                            .and_then(|c| leadterm(&c, &positive, None, &Basic::zero()))
                        {
                            Ok(found) => {
                                if !(found.0.has(&positive)
                                    || found.1.free_symbols().is_empty()
                                    || has_infinities(&found.0))
                                {
                                    leftward = Some(found);
                                }
                            }
                            Err(err) if caught(&err, true, true, true) => leftward = None,
                            Err(err) => return Err(err),
                        }
                    }
                }
                Err(err) if caught(&err, true, true, true) => leftward = None,
                Err(err) => return Err(err),
            }
            if let Some((c, x)) = leftward {
                if yes(&x, Predicate::positive) {
                    return Ok(Basic::zero());
                }
                if yes(&x, Predicate::zero) {
                    return Ok(c);
                }
                if yes(&x, Predicate::negative) {
                    if let Some(swings) = unbounded_oscillation(&c)? {
                        return Ok(swings);
                    }
                    return mul2(&oo(), &sign_fn(&c)?);
                }
                return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", x)));
            }
        }
        Err(err) => return Err(err),
        Ok((coeff, ex)) => {
            if crate::core::accumbounds::is_bounds(&coeff) && is_number(&ex, 0) {
                if bounds_of_several_terms(&newe, &newz, &cdir)? {
                    return Ok(node.clone());
                }
                return Ok(coeff);
            }
            if has_infinities(&coeff) && has_infinite_value(&coeff) {
                if !matches!(z0.head(), Head::Infinity) {
                    return Ok(node.clone());
                }
                // a leading term with a function of an infinite argument, which is no value
                // (gamma(log(gamma(zoo))) for gamma(log(gamma(x))) at oo): Gruntz's algorithm, or nothing
                return by_gruntz_only(node, &e, &z, &z0, &dir);
            }
            if !coeff.has(&newz) {
                if yes(&ex, Predicate::positive) {
                    return Ok(Basic::zero());
                }
                if is_number(&ex, 0) {
                    return Ok(coeff);
                }
                if hidden_zero(&coeff)? {
                    return without_leading_term(node, &newe, &newz, &coeff, &ex, &cdir);
                }
                if yes(&ex, Predicate::negative) {
                    if is_number(&cdir, 1) {
                        if let Some(swings) = unbounded_oscillation(&coeff)? {
                            return Ok(swings);
                        }
                        return mul2(&oo(), &sign_fn(&coeff)?);
                    }
                    if is_number(&cdir, -1) {
                        let s: Basic = mul2(
                            &mul2(&neg(&oo())?, &sign_fn(&coeff)?)?,
                            &pow(&Basic::negative_one(), &add2(&Basic::one(), &ex)?)?,
                        )?;
                        return Ok(s);
                    }
                    return Ok(Basic::zoo());
                }
                if crate::core::assumptions::is_number(&ex)
                    && is(&ex, Predicate::extended_real) == Some(false)
                    && is(&coeff, Predicate::zero) == Some(false)
                {
                    // an exponent which is not real: the modulus of c*t**ex is |c|*t**re(ex) and its argument
                    // turns with im(ex)*log(t), so the limit is 0, zoo or none (on a circle) by the sign of re(ex)
                    // (the limit of x**(1 + I) at 0 raised "Not sure of sign of 1 + I")
                    let real_part: Basic = crate::functions::elementary::complexes::re(&ex)?;
                    if yes(&real_part, Predicate::positive) {
                        return Ok(Basic::zero());
                    }
                    if yes(&real_part, Predicate::negative) {
                        return Ok(Basic::zoo());
                    }
                    if yes(&real_part, Predicate::zero) {
                        return Ok(node.clone());
                    }
                }
                return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", ex)));
            }
        }
    }
    if yes(&z0, Predicate::finite) && !is_number(&cdir, 0) && crate::series::stirling::has_symbolic_powers(&e, &z) {
        // (1 + 1/x)**p - x**(-p) at 0 is (u + 1)**p - u**p at infinity
        let inverse: Basic = Dummy::new("u", &[(Predicate::positive, true)]).0;
        let moved: Basic = subs(&e, &z, &add2(&z0, &div(&cdir, &inverse)?)?)?;
        if crate::series::stirling::has_symbolic_powers(&moved, &inverse) {
            if let Some(by_powers) = crate::series::stirling::stirling_sum_limit(&moved, &inverse)? {
                return Ok(by_powers);
            }
        }
    }
    if yes(&z0, Predicate::extended_nonnegative) {
        e = crate::core::rewriting::rewrite(
            &e,
            &[Function::Factorial],
            "gamma",
            &crate::core::rewriting::RewriteHints::default(),
        )?;
    }
    let result: PolyResult<Basic> = gruntz(&e, &z, &z0, &dir)
        .and_then(|r| signed_infinity(&r))
        .and_then(|r| {
            if matches!(r.head(), Head::NaN) {
                Err(pole_error(""))
            } else {
                Ok(r)
            }
        });
    match result {
        Ok(r) => Ok(r),
        Err(PolyError::Pole(_)) | Err(PolyError::Value(_)) => match heuristics(&e, &z, &z0, &dir)? {
            Some(found) => Ok(found),
            None => Ok(node.clone()),
        },
        // (a coefficient which still oscillates in w: besselj(0, x - floor(x)) at oo raised; SymPy returned it with
        // its dummy w, sympy/sympy#32055 LG10)
        Err(err) if crate::error::is_no_leading_term(&err) => {
            Ok(heuristics(&e, &z, &z0, &dir)?.unwrap_or_else(|| node.clone()))
        }
        // a function with the variable in a tuple of parameters (hyper,
        // meijerg) or of an unbounded argument: Gruntz's algorithm has no
        // mrv set for it, and the limit is not found
        Err(PolyError::NotImplemented(m))
            if !m.starts_with(crate::error::NOT_PORTED_PREFIX)
                && (variable_in_parameters(&e, &z) || unbounded_hypergeometric(&e, &z, &z0, &dir)?) =>
        {
            if matches!(z0.head(), Head::Infinity)
                && is(&z, Predicate::positive) != Some(true)
                && variable_in_parameters(&e, &z)
            {
                // at +oo the variable is positive: sqrt(1/z)*sqrt(z), the
                // coefficient of the leading term of sqrt(x)*(hyper((1,),
                // (sqrt(x),), 1) - 1), is 1 for a positive symbol only
                let positive: Basic = Dummy::new(&symbol_name(&z), &[(Predicate::positive, true)]).0;
                let moved: Basic = crate::core::subs::subs(&e, &z, &positive)?;
                let retried: Basic = doit(&limit_node(&moved, &positive, &z0, &dir)?, false)?;
                if !retried.has(&positive) {
                    return Ok(retried);
                }
            }
            Ok(node.clone())
        }
        Err(err) => Err(err),
    }
}

/// `e` with the hypergeometric functions which are polynomials (an upper
/// parameter is a nonpositive integer) and whose parameters do not depend
/// on `z` written as these polynomials (`_terminating_hypergeometric`).
fn terminating_hypergeometric(e: &Basic, z: &Basic) -> R {
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for h in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Hyper))) {
        if h.args()[0].has(z) || h.args()[1].has(z) {
            continue;
        }
        let mut value: Option<Basic> = crate::functions::special::hyper::terminating_value(&h)?;
        if value.is_none() && !h.has(z) {
            // the value at 1 in the form of the constant term of the expansion there, which it cancels:
            // the limit of (hyper((1/3, 1/2), (2,), x) - hyper((1/3, 1/2), (2,), 1))/(1 - x) at 1 was
            // oo*sign(...) of a difference which is zero
            value = crate::functions::special::hyper::value_at_one(&h)?;
        }
        if let Some(value) = value {
            if value != h {
                rules.insert(h, value);
            }
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// The limit of `coeff*t` as `t` tends to `+oo` when `coeff` is a positive
/// or negative number times the set `AccumBounds(a, b)` of the values a
/// bounded continuous oscillation keeps taking: `oo` or `-oo` when the set
/// lies on one side of 0, else the set of the accumulation points,
/// `AccumBounds(-oo, oo)` when 0 lies inside (`_unbounded_oscillation`).
///
/// `limit(x*cos(x), x, oo)` was `oo*sign(AccumBounds(-1, 1))` (SymPy 1.14
/// answers the same), `limit(x*(cos(x) + 2), x, oo)` was
/// `oo*sign(AccumBounds(1, 3))`, which is `oo`.
fn unbounded_oscillation(coeff: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::accumbounds::{accum_bounds, is_bounds};
    let made: Vec<Basic> = if coeff.is_mul() {
        coeff.args().to_vec()
    } else {
        vec![coeff.clone()]
    };
    let bounds: Vec<&Basic> = made.iter().filter(|f| is_bounds(f)).collect();
    if bounds.len() != 1 {
        return Ok(None);
    }
    let others: Vec<Basic> = made.iter().filter(|f| !is_bounds(f)).cloned().collect();
    let rest: Basic = crate::core::mul::mul(&others)?;
    if !crate::core::assumptions::is_number(&rest) || !yes(&rest, Predicate::finite) {
        return Ok(None);
    }
    let (mut low, mut high) = (bounds[0].args()[0].clone(), bounds[0].args()[1].clone());
    if yes(&rest, Predicate::negative) {
        (low, high) = (neg(&high)?, neg(&low)?);
    } else if !yes(&rest, Predicate::positive) {
        return Ok(None);
    }
    if yes(&low, Predicate::positive) {
        return Ok(Some(oo()));
    }
    if yes(&high, Predicate::negative) {
        return Ok(Some(Basic::negative_oo()));
    }
    if yes(&low, Predicate::negative) && yes(&high, Predicate::positive) {
        return Ok(Some(accum_bounds(&Basic::negative_oo(), &oo())?));
    }
    if yes(&low, Predicate::zero) && yes(&high, Predicate::positive) {
        return Ok(Some(accum_bounds(&Basic::zero(), &oo())?));
    }
    if yes(&high, Predicate::zero) && yes(&low, Predicate::negative) {
        return Ok(Some(accum_bounds(&Basic::negative_oo(), &Basic::zero())?));
    }
    Ok(None)
}

/// `oo*sign(c)` and `-oo*sign(c)` with `c` the values of a bounded
/// oscillation (Gruntz's algorithm on `exp(x)*cos(x)`) as
/// [`unbounded_oscillation`] writes them (`_signed_infinity`).
fn signed_infinity(r: &Basic) -> R {
    let factors: Vec<Basic> = if r.is_mul() { r.args().to_vec() } else { vec![r.clone()] };
    if factors.len() != 2 {
        return Ok(r.clone());
    }
    for (infinite, other) in [(&factors[0], &factors[1]), (&factors[1], &factors[0])] {
        if matches!(infinite.head(), Head::Infinity | Head::NegativeInfinity) && other.is_function(Function::Sign) {
            if let Some(swings) = unbounded_oscillation(&other.args()[0])? {
                return if matches!(infinite.head(), Head::Infinity) {
                    Ok(swings)
                } else {
                    neg(&swings)
                };
            }
        }
    }
    Ok(r.clone())
}

/// Whether a function of `e` has `z` in an argument which is not an
/// expression, the parameter tuples of `hyper` and `meijerg`
/// (`_variable_in_parameters`).
fn variable_in_parameters(e: &Basic, z: &Basic) -> bool {
    // the functions whose arguments are not all expressions: the parameter tuples of hyper and meijerg,
    // the (expression, condition) pairs of a Piecewise (Python's test is on any Function node)
    e.preorder().iter().any(|node| match node.head() {
        Head::Hyper | Head::MeijerG | Head::FoxH => node.args()[..2].iter().any(|a| a.has(z)),
        Head::Piecewise => node.args().iter().any(|pair| pair.has(z)),
        _ => false,
    })
}

/// Whether the node is an `Expr` of the Python (not a Boolean, a set, a
/// tuple or a pair of a piecewise).
fn is_expr(e: &Basic) -> bool {
    !(crate::core::logic::is_boolean(e)
        || crate::sets::sets::is_set(e)
        || matches!(e.head(), Head::Tuple | Head::ExprCondPair))
}

/// Whether every part of `e` without the variable is known to be finite
/// (`gamma(1 - j)/x` with an integer `j` is not: where the gamma function
/// has a pole it is `zoo` whatever `x`, and its limit at infinity says
/// nothing of its values) (`_finite_constants`).
fn finite_constants(e: &Basic, z: &Basic) -> bool {
    if !e.free_symbols().contains(z) {
        return !is_expr(e) || yes(e, Predicate::finite);
    }
    e.args().iter().all(|a| finite_constants(a, z))
}

/// Whether `oo`, `-oo`, `zoo` or `nan` is written in `e` elsewhere than in
/// the limits of a sum or product (the constant `Sum(f(n), (n, 1, oo))` of
/// an expansion is a number: with it as the coefficient of a leading term
/// the limit stayed unevaluated) (`_has_infinite_value`).
fn has_infinite_value(e: &Basic) -> bool {
    if matches!(
        e.head(),
        Head::NaN | Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
    ) {
        return true;
    }
    if crate::concrete::expr_with_limits::is_expr_with_limits(e) {
        return has_infinite_value(&e.args()[0]);
    }
    e.args().iter().any(has_infinite_value)
}

/// `zoo` when `e`, in which `zoo` is written (the value of a function at a
/// pole in a parameter: `gamma(1 - a)*f(x)` at `a = 2`), is `zoo` at every
/// point of the approach of `z` to `z0`, so that this is its limit: `zoo`
/// itself, `zoo` times factors which are finite and not 0 there
/// (`zoo*log(x)` at 1, where the logarithm has the limit 0 without taking
/// the value), one such term plus terms which are finite there. `None` when
/// this is not established (two infinite terms, a factor which may vanish
/// on the way) (`_complex_infinity_on_the_way`).
fn complex_infinity_on_the_way(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let is_zoo = |a: &Basic| matches!(a.head(), Head::ComplexInfinity);
    let zoo: Basic = Basic::zoo();
    if is_zoo(e) {
        return Ok(Some(zoo));
    }
    if e.is_mul() {
        let (infinite, others): (Vec<Basic>, Vec<Basic>) = e.args().iter().cloned().partition(is_zoo);
        if infinite.len() != 1 || !e.args().iter().all(is_expr) {
            return Ok(None);
        }
        let finite: bool = finite_on_the_way(&crate::core::mul::mul(&others)?, z, z0, dir, true)?;
        return Ok(finite.then_some(zoo));
    }
    if e.is_add() {
        let (with_infinity, others): (Vec<Basic>, Vec<Basic>) = e.args().iter().cloned().partition(|a| a.has(&zoo));
        if with_infinity.len() != 1 || !e.args().iter().all(is_expr) {
            return Ok(None);
        }
        if complex_infinity_on_the_way(&with_infinity[0], z, z0, dir)?.is_none() {
            return Ok(None);
        }
        let finite: bool = finite_on_the_way(&crate::core::add::add(&others)?, z, z0, dir, false)?;
        return Ok(finite.then_some(zoo));
    }
    Ok(None)
}

/// Whether `e` is known to be finite (and, with `nonzero`, not 0) at the
/// points next to `z0` on the approach: an expression without the variable
/// by its assumptions; one with it when it has a limit there (its
/// singularities are then away from the point), and for `nonzero` a limit
/// which is not 0, or a leading term, or factors and bases of powers of
/// which this holds (`_finite_on_the_way`).
fn finite_on_the_way(e: &Basic, z: &Basic, z0: &Basic, dir: &str, nonzero: bool) -> PolyResult<bool> {
    if has_infinities(e) {
        return Ok(false);
    }
    if !e.has(z) {
        return Ok(yes(e, Predicate::finite) && (!nonzero || is(e, Predicate::zero) == Some(false)));
    }
    if !finite_constants(e, z) {
        return Ok(false);
    }
    if nonzero && e.is_mul() {
        for a in e.args() {
            if !is_expr(a) || !finite_on_the_way(a, z, z0, dir, true)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if nonzero && e.is_pow() && !e.args()[1].has(z) && yes(&e.args()[1], Predicate::finite) {
        return finite_on_the_way(&e.args()[0], z, z0, dir, true);
    }
    if nonzero && e.is_function(Function::Exp) {
        // (no value of the exponential is 0)
        return finite_on_the_way(&e.args()[0], z, z0, dir, false);
    }
    let value: Basic = match limit(e, z, z0, dir) {
        Ok(value) => value,
        Err(err) if caught(&err, true, false, true) => return Ok(false),
        Err(err) => return Err(err),
    };
    if is_limit(&value) || value.has(z) || value.has(&Basic::nan()) {
        return Ok(false);
    }
    let zero: Option<bool> = is(&value, Predicate::zero);
    if !nonzero || zero == Some(false) {
        return Ok(true);
    }
    if zero != Some(true) {
        return Ok(false);
    }
    // the limit 0: a leading term says that the value 0 is not taken next to the point
    let (newz, shifted): (Basic, Basic) = if matches!(z0.head(), Head::Infinity | Head::NegativeInfinity) {
        let newz: Basic = Dummy::new("z", &[(Predicate::positive, true)]).0;
        let sign: Basic = Basic::int(if matches!(z0.head(), Head::Infinity) { 1 } else { -1 });
        let shifted: Basic = subs(e, z, &div(&sign, &newz)?)?;
        (newz, shifted)
    } else {
        let newz: Basic = shifted_variable(z, z0, dir);
        let shifted: Basic = subs(e, z, &add2(&newz, z0)?)?;
        (newz, shifted)
    };
    let cdir: Basic = Basic::int(if dir == "-" && newz == *z { -1 } else { 1 });
    match leadterm(&shifted, &newz, None, &cdir) {
        Ok((coeff, _)) => Ok(is(&coeff, Predicate::zero) == Some(false)
            && !has_any(&coeff, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))),
        Err(err) if caught(&err, true, true, true) => Ok(false),
        Err(err) => Err(err),
    }
}

/// Whether `e` has a hypergeometric function whose argument is not known
/// to stay finite as `z` tends to `z0` (`_unbounded_hypergeometric`).
fn unbounded_hypergeometric(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    for h in e.preorder() {
        if !matches!(h.head(), Head::Hyper | Head::MeijerG) || !h.args()[2].has(z) {
            continue;
        }
        match limit(&h.args()[2], z, z0, dir) {
            Ok(at) => {
                if is(&at, Predicate::finite) != Some(true) {
                    return Ok(true);
                }
                if matches!(h.head(), Head::Hyper)
                    && h.args()[0].args().len() == h.args()[1].args().len() + 1
                    && is_number(&at, 1)
                {
                    // the singular point of the function, where it has no series
                    return Ok(true);
                }
            }
            Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(true),
            Err(PolyError::Value(_) | PolyError::Pole(_)) => return Ok(true),
            Err(err) => return Err(err),
        }
    }
    Ok(false)
}

/// The time of one numerical value of a hypergeometric function on the
/// way to the limit point (`_NUMERIC_SECONDS`).
const NUMERIC_SECONDS: f64 = 3.0;

fn timed_value(e: &Basic, at: &[(Basic, Basic)]) -> PolyResult<Option<(f64, f64)>> {
    Ok(crate::timeout::attempt_within(Some(NUMERIC_SECONDS), || {
        Ok(crate::numeric::reliable_complex(e, 20, at))
    })?
    .flatten())
}

/// Three points on the way of the variable to `z0` from `dir`
/// (`_approach_points`).
fn approach_points(z0: &Basic, dir: &str) -> PolyResult<Option<Vec<Basic>>> {
    let sign: i64 = if dir == "-" { -1 } else { 1 };
    if matches!(z0.head(), Head::Infinity) {
        return Ok(Some(vec![Basic::int(7), Basic::int(23), Basic::int(61)]));
    }
    if matches!(z0.head(), Head::NegativeInfinity) {
        return Ok(Some(vec![Basic::int(-7), Basic::int(-23), Basic::int(-61)]));
    }
    if is(z0, Predicate::finite) == Some(true) && z0.free_symbols().is_empty() {
        let mut v: Vec<Basic> = Vec::new();
        for d in [8i64, 32, 128] {
            let step: Basic = Basic::rational(Int::from(sign), Int::from(d))?;
            v.push(crate::core::add::add(&[z0.clone(), step])?);
        }
        return Ok(Some(v));
    }
    Ok(None)
}

fn tends_to_one(argument: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    if crate::core::logic::is_boolean(argument) || !argument.has(z) {
        return Ok(false);
    }
    Ok(soft(limit(argument, z, z0, dir))?.is_some_and(|at| is_number(&at, 1)))
}

fn real_positive_at(e: &Basic, z: &Basic, points: &[Basic]) -> bool {
    points.iter().all(|point| {
        crate::numeric::reliable_complex(e, 20, &[(z.clone(), point.clone())])
            .is_some_and(|(re, im)| im == 0.0 && re > 0.0)
    })
}

/// `e` with the hypergeometric functions whose parameters depend on `z`
/// written in elementary terms where they are for every parameter
/// (`hyper((a,), (), w) = (1 - w)**(-a)` where `w < 1` on the way, Gauss's
/// sum where `c - a - b > 0` on the way and in the limit), and the complete
/// elliptic integrals whose argument tends to 1 as the hypergeometric
/// functions they are (`_elementary_hypergeometric`).
fn elementary_hypergeometric(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    use crate::functions::special::gamma_functions::gamma;
    use crate::functions::special::hyper::{hyper_ap, hyper_bq, hyper_node};
    let Some(points) = approach_points(z0, dir)? else {
        return Ok(e.clone());
    };
    let positive_on_the_way =
        |d: &Basic| -> bool { d.free_symbols().iter().all(|s| s == z) && real_positive_at(d, z, &points) };
    let half: Basic = Basic::from_rational(rat(1, 2));
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for k in e.preorder() {
        let elliptic: bool = k.is_function(Function::EllipticK) || k.is_function(Function::EllipticE);
        if !elliptic || k.args().len() != 1 || rules.contains_key(&k) || !tends_to_one(&k.args()[0], z, z0, dir)? {
            continue;
        }
        let first: Basic = if k.is_function(Function::EllipticK) {
            half.clone()
        } else {
            Basic::from_rational(rat(-1, 2))
        };
        let h: Basic = hyper_node(vec![first, half.clone()], vec![Basic::one()], k.args()[0].clone());
        rules.insert(
            k.clone(),
            crate::core::mul::mul(&[div(&Basic::pi(), &Basic::int(2))?, h])?,
        );
    }
    for h in e.preorder() {
        if !matches!(h.head(), Head::Hyper) || rules.contains_key(&h) {
            continue;
        }
        let (ap, bq, w) = (hyper_ap(&h), hyper_bq(&h), &h.args()[2]);
        if !ap.iter().chain(bq).any(|a| a.has(z)) {
            continue;
        }
        if ap.len() == 1 && bq.is_empty() {
            let rest: Basic = crate::core::add::sub(&Basic::one(), w)?;
            if positive_on_the_way(&rest) {
                rules.insert(
                    h.clone(),
                    crate::core::power::pow(&rest, &crate::core::mul::neg(&ap[0])?)?,
                );
            }
        } else if ap.len() == 2 && bq.len() == 1 && is_number(w, 1) {
            let (a, b, c) = (&ap[0], &ap[1], &bq[0]);
            let excess: Basic = crate::core::add::sub(&crate::core::add::sub(c, a)?, b)?;
            if !positive_on_the_way(&excess) {
                continue;
            }
            let Some(at) = soft(limit(&excess, z, z0, dir))? else {
                continue;
            };
            if matches!(at.head(), Head::Infinity) || (!at.has(z) && yes(&at, Predicate::nonnegative)) {
                let value: Basic = div(
                    &crate::core::mul::mul(&[gamma(c)?, gamma(&excess)?])?,
                    &crate::core::mul::mul(&[
                        gamma(&crate::core::add::sub(c, a)?)?,
                        gamma(&crate::core::add::sub(c, b)?)?,
                    ])?,
                )?;
                rules.insert(h.clone(), value);
            }
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, &rules)
}

/// `e` with the hypergeometric functions which are factors of it (or bases
/// of factors with a real exponent free of `z`) replaced by functions
/// equivalent to them as `z` tends to `z0`, when their argument tends to 1
/// from below, to `-oo` or to `+oo` and they have one; a polylogarithm of
/// a positive order whose argument tends to `-oo` likewise; `None` when no
/// factor is replaced (`_hypergeometric_equivalents`).
fn hypergeometric_equivalents(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    use crate::functions::special::hyper as hy;
    let Some(points) = approach_points(z0, dir)? else {
        return Ok(None);
    };
    let single: BTreeSet<Basic> = std::iter::once(z.clone()).collect();
    if e.free_symbols() != single {
        return Ok(None);
    }
    let made: Vec<Basic> = if e.is_mul() { e.args().to_vec() } else { vec![e.clone()] };
    let mut factors: Vec<Basic> = Vec::new();
    let mut equivalents: Vec<Basic> = Vec::new();
    let mut replaced: bool = false;
    let mut waves: bool = false;
    let with_gamma: bool = has_any(e, &|n| n.is_function(Function::Gamma));
    for factor in made {
        let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
        let real_exponent: bool = !exponent.has(z) && yes(&exponent, Predicate::real);
        if let Some(moving) = moving_gamma_equivalent(&base, z, z0, dir, with_gamma)? {
            if real_exponent {
                factors.push(crate::core::power::pow(&moving, &exponent)?);
                replaced = true;
                equivalents.push(factors[factors.len() - 1].clone());
                continue;
            }
        }
        if base.is_function(Function::PolyLog) && real_exponent {
            // polylog(s, -t) ~ -log(t)**s/gamma(s + 1) as t -> oo for a positive number s (DLMF 25.12.12)
            let (order, argument) = (&base.args()[0], &base.args()[1]);
            if order.free_symbols().is_empty() && yes(order, Predicate::positive) && argument.has(z) {
                let Some(at) = soft(limit(argument, z, z0, dir))? else {
                    return Ok(None);
                };
                if matches!(at.head(), Head::NegativeInfinity) {
                    use crate::functions::elementary::exponential::log;
                    let lead: Basic = crate::core::mul::neg(&div(
                        &crate::core::power::pow(&log(&crate::core::mul::neg(argument)?)?, order)?,
                        &crate::functions::special::gamma_functions::gamma(&crate::core::add::add(&[
                            order.clone(),
                            Basic::one(),
                        ])?)?,
                    )?)?;
                    factors.push(crate::core::power::pow(&lead, &exponent)?);
                    replaced = true;
                    continue;
                }
            }
        }
        let hyper_factor: bool = matches!(base.head(), Head::Hyper)
            && base.args()[2].has(z)
            && !base.args()[..2].iter().any(|a| a.has(z))
            && real_exponent;
        if !hyper_factor {
            factors.push(factor);
            continue;
        }
        let argument: &Basic = &base.args()[2];
        let Some(at) = soft(limit(argument, z, z0, dir))? else {
            return Ok(None);
        };
        let behaviour: Option<Basic> = if matches!(at.head(), Head::NegativeInfinity) {
            let t: Basic = crate::core::mul::neg(argument)?;
            let mut behaviour: Option<Basic> = hy::behaviour_at_minus_infinity(&base, &t)?;
            let positive_integer: bool = exponent.as_rational().is_some_and(|r| r.is_int() && *r > Rat::ZERO)
                && matches!(
                    exponent.head(),
                    Head::Rational {
                        integer_class: true,
                        ..
                    }
                );
            if behaviour.is_none() && positive_integer {
                // the waves lead: the function is wave + o(envelope), and so is its product with the other
                // factors when none of them is unbounded on a bounded range (see below)
                behaviour = hy::wave_at_minus_infinity(&base, &t)?;
                waves = waves || behaviour.is_some();
            }
            behaviour
        } else if matches!(at.head(), Head::Infinity) {
            hy::behaviour_at_plus_infinity(&base, argument)?
        } else if is_number(&at, 1) {
            // from below: 1 - argument is positive on the way
            let rest: Basic = crate::core::add::sub(&Basic::one(), argument)?;
            if real_positive_at(&rest, z, &points) {
                hy::behaviour_at_one(&base, &rest)?
            } else {
                None
            }
        } else {
            None
        };
        match behaviour {
            None => factors.push(factor),
            Some(b) => {
                factors.push(crate::core::power::pow(&b, &exponent)?);
                replaced = true;
                equivalents.push(factors[factors.len() - 1].clone());
            }
        }
    }
    if waves {
        for factor in &factors {
            if !equivalents.contains(factor) && !is_exp_log(factor, z) {
                // a factor like 1/cos(2*sqrt(z)) would cancel the wave, and not the rest of the function
                return Ok(None);
            }
        }
    }
    Ok(if replaced {
        Some(crate::core::mul::mul(&factors)?)
    } else {
        None
    })
}

/// Whether `e` is built from `z` and constants by the arithmetic
/// operations, real constant powers, `exp` and `log` (a function of a Hardy
/// field in `z`: it is monotone from some point on) (`_is_exp_log`).
fn is_exp_log(e: &Basic, z: &Basic) -> bool {
    if !e.has(z) || e == z {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(|a| is_exp_log(a, z));
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        return !exponent.has(z) && yes(exponent, Predicate::real) && is_exp_log(base, z);
    }
    if e.is_function(Function::Exp) || e.is_function(Function::Log) {
        return is_exp_log(&e.args()[0], z);
    }
    false
}

/// The limit of `e` as `z` tends to `z0`, `None` where it raises
/// `NotImplementedError`, `ValueError` or `PoleError`.
fn soft_limit(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    soft(limit(e, z, z0, dir))
}

/// The coefficients `(P, Q)` of `hyper((k,), (b,), w) = P*hyper((1,), (b,),
/// w) + Q` in the relation between three functions contiguous in the
/// upper parameter.
struct Contiguous {
    p: Basic,
    q: Basic,
}

/// A function equivalent to `f` as `z` tends to `z0` (the quotient tends
/// to 1) when `f` is an incomplete gamma function `lowergamma(a, w)` or
/// `uppergamma(a, w)` whose two arguments tend to `+oo`, by the uniform
/// behaviour of the regularised functions: with `tau` the limit of `(w -
/// a)/sqrt(2*a)`, finite or infinite,
///
/// `lowergamma(a, w)/gamma(a) -> (1 + erf(tau))/2`, `uppergamma(a, w)/gamma(a) -> (1 - erf(tau))/2`
///
/// (the central limit theorem for the gamma distribution; DLMF
/// 8.12.3-8.12.7); `gamma(a)` times the limit when it is not 0, the tail
/// `w**a*exp(-w)/|w - a|` when `tau` is infinite on the side of the tail.
/// Kummer's `hyper((n,), (b,), w)` with `b` and `w` tending to `+oo`
/// likewise, by `(b - 1)*exp(w)*w**(1 - b)*lowergamma(b - 1, w)` (DLMF
/// 13.6.5) and the relation between three functions contiguous in the
/// upper parameter for a positive integer `n` (DLMF 13.3.1). `None` for
/// another function or when the limit is 0 or unknown
/// (`_moving_gamma_equivalent`).
///
/// `with_gamma`: the tail as `gamma(a)` times an exp-log function
/// (Stirling's formula for the quotient), for an expression which has
/// gamma functions: `gamma(a)` cancels the one of the regularised
/// function, where Gruntz's algorithm took 12 s to compare `(x - x**(3/
/// 4))**x*exp(x**(3/4) - x)` with `gamma(x)`.
fn moving_gamma_equivalent(f: &Basic, z: &Basic, z0: &Basic, dir: &str, with_gamma: bool) -> PolyResult<Option<Basic>> {
    use crate::functions::special::error_functions::erf;
    use crate::functions::special::gamma_functions::gamma;
    let mut lower: bool = true;
    let mut kummer: i64 = 0;
    let (a, w): (Basic, Basic) = if matches!(f.head(), Head::Hyper) {
        let (ap, bq) = (f.args()[0].args(), f.args()[1].args());
        if ap.len() != 1 || bq.len() != 1 {
            return Ok(None);
        }
        let top: &Basic = &ap[0];
        let integer_class: bool = matches!(
            top.head(),
            Head::Rational {
                integer_class: true,
                ..
            }
        );
        if top.free_symbols().is_empty()
            && (yes(top, Predicate::positive) && !integer_class
                || yes(top, Predicate::negative) && is(top, Predicate::integer) == Some(false))
        {
            return moving_kummer_equivalent(top, &bq[0], &f.args()[2], z, z0, dir);
        }
        let Some(value) = top.as_rational().filter(|_| {
            matches!(
                top.head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            )
        }) else {
            return Ok(None);
        };
        let Some(value) = i64::try_from(&numer(value)).ok().filter(|v| (1..=32).contains(v)) else {
            return Ok(None);
        };
        kummer = value;
        (sub(&bq[0], &Basic::one())?, f.args()[2].clone())
    } else if f.is_function(Function::LowerGamma) || f.is_function(Function::UpperGamma) {
        lower = f.is_function(Function::LowerGamma);
        (f.args()[0].clone(), f.args()[1].clone())
    } else {
        return Ok(None);
    };
    let single: BTreeSet<Basic> = std::iter::once(z.clone()).collect();
    let mut symbols: BTreeSet<Basic> = a.free_symbols();
    symbols.extend(w.free_symbols());
    if !a.has(z) || !w.has(z) || symbols != single {
        return Ok(None);
    }
    let infinite = |e: &Basic| -> PolyResult<Option<bool>> {
        Ok(soft_limit(e, z, z0, dir)?.map(|l| matches!(l.head(), Head::Infinity)))
    };
    match infinite(&a)? {
        None => return Ok(None),
        Some(false) => return Ok(None),
        Some(true) => {}
    }
    match infinite(&w)? {
        None => return Ok(None),
        Some(false) => return Ok(None),
        Some(true) => {}
    }
    let two_a: Basic = mul2(&Basic::int(2), &a)?;
    let scaled: Basic = div(&sub(&w, &a)?, &pow(&two_a, &Basic::half())?)?;
    let Some(tau) = soft_limit(&scaled, z, z0, dir)? else {
        return Ok(None);
    };
    let tau_infinite: bool = matches!(tau.head(), Head::Infinity | Head::NegativeInfinity);
    if is_limit(&tau) || tau.has(z) || !((yes(&tau, Predicate::finite) && yes(&tau, Predicate::real)) || tau_infinite) {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let tail: bool = if lower {
        matches!(tau.head(), Head::NegativeInfinity)
    } else {
        matches!(tau.head(), Head::Infinity)
    };
    let mut equivalent: Basic = if tail {
        // the tail: the integral of exp(-|w - a|*t) over (0, oo)
        let gap: Basic = if lower { sub(&a, &w)? } else { sub(&w, &a)? };
        if with_gamma && kummer == 0 {
            // w**a*exp(-w)/gamma(a) is equivalent to sqrt(a/(2*pi))*exp(a - w + a*log(w/a))
            let root: Basic = pow(&div(&a, &mul2(&Basic::int(2), &Basic::pi())?)?, &Basic::half())?;
            let power: Basic = exp(&add2(&sub(&a, &w)?, &mul2(&a, &log(&div(&w, &a)?)?)?)?)?;
            div(&crate::core::mul::mul(&[gamma(&a)?, root, power])?, &gap)?
        } else {
            div(&mul2(&pow(&w, &a)?, &exp(&neg(&w)?)?)?, &gap)?
        }
    } else {
        let share: Basic = if lower {
            div(&add2(&one, &erf(&tau)?)?, &Basic::int(2))?
        } else {
            div(&sub(&one, &erf(&tau)?)?, &Basic::int(2))?
        };
        if !yes(&share, Predicate::positive) {
            return Ok(None);
        }
        mul2(&gamma(&a)?, &share)?
    };
    if kummer == 0 {
        return Ok(Some(equivalent));
    }
    // hyper((1,), (a + 1,), w) = a*exp(w)*w**(-a)*lowergamma(a, w) (DLMF 13.6.5)
    // (with Stirling's formula for gamma(a), sqrt(2*pi/a)*(a/e)**a: no gamma function is left)
    equivalent = if matches!(tau.head(), Head::NegativeInfinity) {
        div(&a, &sub(&a, &w)?)?
    } else {
        let root: Basic = pow(&mul2(&mul2(&Basic::int(2), &Basic::pi())?, &a)?, &Basic::half())?;
        let power: Basic = exp(&add2(&sub(&w, &a)?, &mul2(&a, &log(&div(&a, &w)?)?)?)?)?;
        div(&mul2(&mul2(&root, &power)?, &add2(&one, &erf(&tau)?)?)?, &Basic::int(2))?
    };
    if kummer == 1 {
        return Ok(Some(equivalent));
    }
    // hyper((n,), (b,), w) = P*hyper((1,), (b,), w) + Q by the relation between three functions contiguous in
    // the upper parameter, k*M(k + 1) = (2*k - b + w)*M(k) + (b - k)*M(k - 1), M(0) = 1 (DLMF 13.3.1)
    let b: Basic = add2(&a, &one)?;
    let mut before: Contiguous = Contiguous {
        p: Basic::zero(),
        q: Basic::one(),
    };
    let mut current: Contiguous = Contiguous {
        p: Basic::one(),
        q: Basic::zero(),
    };
    for k in 1..kummer {
        let kk: Basic = Basic::int(k);
        let slope: Basic = add2(&sub(&Basic::int(2 * k), &b)?, &w)?;
        let back: Basic = sub(&b, &kk)?;
        let following: Contiguous = Contiguous {
            p: div(&add2(&mul2(&slope, &current.p)?, &mul2(&back, &before.p)?)?, &kk)?,
            q: div(&add2(&mul2(&slope, &current.q)?, &mul2(&back, &before.q)?)?, &kk)?,
        };
        before = current;
        current = following;
    }
    let leading: Basic = mul2(&crate::core::function::expand_method(&current.p)?, &equivalent)?;
    let total: Basic = add2(&leading, &crate::core::function::expand_method(&current.q)?)?;
    // equivalent to the function when the term which is known up to a factor tending to 1 is not
    // cancelled: it stays within a constant multiple of the sum
    let Some(weight) = soft_limit(&div(&leading, &total)?, z, z0, dir)? else {
        return Ok(None);
    };
    if is_limit(&weight) || weight.has(z) || !yes(&weight, Predicate::finite) {
        return Ok(None);
    }
    Ok(Some(total))
}

/// A function equivalent to Kummer's `hyper((a,), (b,), w)` as `z` tends
/// to `z0` for a positive number `a` when `b` and `w` tend to `+oo`, from
/// Laplace's method on Euler's integral (DLMF 13.4.1)
///
/// `gamma(b)/(gamma(a)*gamma(b - a))*Integral(exp(w*t)*t**(a - 1)*(1 - t)**(b - a - 1), (t, 0, 1))`,
///
/// whose exponent `w*t + beta*log(1 - t)`, `beta = b - a - 1`, has its
/// maximum at `t = 1 - beta/w`. With `sigma` the limit of `(w -
/// b)/sqrt(b)` (the place of the maximum in units of its width):
///
/// - `sigma = -oo`: the end `t = 0` leads, `(b/(b - w))**a`;
/// - `sigma` finite: the maximum is at the end within its width, and with
///   `t = s/sqrt(beta)` the integral is that of `s**(a - 1)*exp(sigma*s -
///   s**2/2)` over `(0, oo)` (a parabolic cylinder function, here by its
///   two series): `b**(a/2)/gamma(a)*2**(a/2 - 1)*(gamma(a/2)*hyper((a/2,),
///   (1/2,), sigma**2/2) + sqrt(2)*sigma*gamma((a + 1)/2)*hyper(((a +
///   1)/2,), (3/2,), sigma**2/2))`;
/// - `sigma = +oo`: the maximum is inside, `b**a/gamma(a)*(1 - b/w)**(a -
///   1)*exp(w - beta + beta*log(beta/w))*sqrt(2*pi*b)/w`
///
/// (`gamma(b)/gamma(b - a)` is equivalent to `b**a`; DLMF 13.8 for the
/// expansions of which these are the first terms). For `a = 1` these are
/// the equivalents of [`moving_gamma_equivalent`]. `hyper((1/3,), (x,), x)`
/// is equivalent to `2**(-5/6)*gamma(1/6)/gamma(1/3)*x**(1/6)` (its limit at
/// infinity stayed unevaluated). `None` when `sigma` is not found
/// (`_moving_kummer_equivalent`). When `w` tends to `-oo` the integrand
/// decreases from `t = 0` whatever `b` does, and the equivalent is the
/// first one, `(b/(b - w))**a`.
///
/// A negative number `a` which is not an integer has the same three
/// equivalents: they are analytic in `a` (the second one is
/// `b**(a/2)*exp(sigma**2/4)*D(-a, -sigma)` with the parabolic cylinder
/// function `D`), and the relation between the functions contiguous in
/// `a` (DLMF 13.3.1), `(b - a)*M(a - 1) = a*M(a + 1) - (2*a - b +
/// w)*M(a)`, carries them from `a + 1` and `a + 2` to `a` wherever the
/// equivalent found is not 0: the second one has zeros in `sigma` for `a
/// < 0` (`None` at them), the third one has the sign of `1/gamma(a)`, and
/// beside it the end `t = 0` gives `(b/(b - w))**a`, smaller by
/// `sigma**(2*a - 1)*exp(sigma**2/2)`. `hyper((-1/3,), (x,), x)` is
/// equivalent to `2**(-7/6)*gamma(-1/6)/gamma(-1/3)/x**(1/6)` (checked
/// against `mpmath.hyp1f1` like the others).
fn moving_kummer_equivalent(
    a: &Basic,
    b: &Basic,
    w: &Basic,
    z: &Basic,
    z0: &Basic,
    dir: &str,
) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma;
    use crate::functions::special::hyper::hyper;
    let single: BTreeSet<Basic> = std::iter::once(z.clone()).collect();
    let mut symbols: BTreeSet<Basic> = b.free_symbols();
    symbols.extend(w.free_symbols());
    if !b.has(z) || !w.has(z) || symbols != single {
        return Ok(None);
    }
    /// What the limits of `b`, `w` and `sigma` say: `sigma`, or that `w`
    /// tends to `-oo`.
    enum Found {
        Sigma(Basic),
        Decreasing,
    }
    let find = || -> PolyResult<Option<Found>> {
        if !matches!(limit(b, z, z0, dir)?.head(), Head::Infinity) {
            return Ok(None);
        }
        let argument: Basic = limit(w, z, z0, dir)?;
        if matches!(argument.head(), Head::NegativeInfinity) {
            return Ok(Some(Found::Decreasing));
        }
        if !matches!(argument.head(), Head::Infinity) {
            return Ok(None);
        }
        Ok(Some(Found::Sigma(limit(
            &div(&sub(w, b)?, &pow(b, &Basic::half())?)?,
            z,
            z0,
            dir,
        )?)))
    };
    let sigma: Basic = match soft(find())? {
        Some(Some(Found::Sigma(sigma))) => sigma,
        Some(Some(Found::Decreasing)) => {
            // exp(w*t) decreases too: the end t = 0 leads as for sigma = -oo (hyper((1/3,), (x,), -x) tends
            // to 2**(-1/3); its limit stayed unevaluated)
            return Ok(Some(pow(&div(b, &sub(b, w)?)?, a)?));
        }
        _ => return Ok(None),
    };
    let one: Basic = Basic::one();
    if matches!(sigma.head(), Head::NegativeInfinity) {
        return Ok(Some(pow(&div(b, &sub(b, w)?)?, a)?));
    }
    if matches!(sigma.head(), Head::Infinity) {
        let beta: Basic = sub(&sub(b, a)?, &one)?;
        return Ok(Some(div(
            &crate::core::mul::mul(&[
                div(&pow(b, a)?, &gamma(a)?)?,
                pow(&sub(&one, &div(b, w)?)?, &sub(a, &one)?)?,
                exp(&add2(&sub(w, &beta)?, &mul2(&beta, &log(&div(&beta, w)?)?)?)?)?,
                pow(&mul2(&mul2(&Basic::int(2), &Basic::pi())?, b)?, &Basic::half())?,
            ])?,
            w,
        )?));
    }
    if is_limit(&sigma) || sigma.has(z) || !(yes(&sigma, Predicate::finite) && yes(&sigma, Predicate::real)) {
        return Ok(None);
    }
    let half: Basic = div(a, &Basic::int(2))?;
    if is_number(&sigma, 0) {
        return Ok(Some(div(
            &crate::core::mul::mul(&[pow(b, &half)?, pow(&Basic::int(2), &sub(&half, &one)?)?, gamma(&half)?])?,
            &gamma(a)?,
        )?));
    }
    let one_half: Basic = Basic::half();
    let argument: Basic = div(&pow(&sigma, &Basic::int(2))?, &Basic::int(2))?;
    let upper: Basic = add2(&half, &one_half)?;
    let integral: Basic = mul2(
        &pow(&Basic::int(2), &sub(&half, &one)?)?,
        &add2(
            &mul2(
                &gamma(&half)?,
                &hyper(std::slice::from_ref(&half), std::slice::from_ref(&one_half), &argument)?,
            )?,
            &crate::core::mul::mul(&[
                pow(&Basic::int(2), &Basic::half())?,
                sigma.clone(),
                gamma(&upper)?,
                hyper(
                    std::slice::from_ref(&upper),
                    &[Basic::from_rational(crate::numbers::rat(3, 2))],
                    &argument,
                )?,
            ])?,
        )?,
    )?;
    if !yes(a, Predicate::positive) {
        // the integral is positive for a > 0; its continuation has zeros in sigma
        match crate::numeric::reliable_complex(&integral, 30, &[]) {
            Some((re, im)) if re.hypot(im) >= 1e-20 => {}
            _ => return Ok(None),
        }
    }
    Ok(Some(div(&mul2(&pow(b, &half)?, &integral)?, &gamma(a)?)?))
}

/// `e` with its hypergeometric functions of `z` (in the argument only)
/// replaced by their closed forms, when `hyperexpand` has one for each
/// without hypergeometric functions and the closed form has the values of
/// the function at three points on the way of `z` to `z0`; `None` otherwise
/// (`_hypergeometric_closed_form`: the limit of `hyper((1, 1), (2,), -x)` at
/// infinity is that of `log(x + 1)/x`).
fn hypergeometric_closed_form(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let mut functions: Vec<Basic> = Vec::new();
    for h in e.preorder() {
        if matches!(h.head(), Head::Hyper | Head::MeijerG) && h.has(z) && !functions.contains(&h) {
            functions.push(h);
        }
    }
    let single: std::collections::BTreeSet<Basic> = std::iter::once(z.clone()).collect();
    if functions.is_empty() || e.free_symbols() != single {
        return Ok(None);
    }
    let Some(points) = approach_points(z0, dir)? else {
        return Ok(None);
    };
    let mut closed_forms: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for h in &functions {
        if h.args()[..2].iter().any(|t| t.has(z)) {
            return Ok(None);
        }
        let closed: Basic =
            crate::simplify::hyperexpand::hyperexpand(h, false, crate::simplify::hyperexpand::Rewrite::Default, None)?;
        let bad: bool = closed.preorder().iter().any(|n| {
            matches!(
                n.head(),
                Head::Hyper
                    | Head::MeijerG
                    | Head::NaN
                    | Head::ComplexInfinity
                    | Head::Infinity
                    | Head::NegativeInfinity
            )
        });
        if bad {
            return Ok(None);
        }
        let elliptic: bool = closed
            .preorder()
            .iter()
            .any(|n| n.is_function(Function::EllipticK) || n.is_function(Function::EllipticE));
        if elliptic && tends_to_one(&h.args()[2], z, z0, dir)? {
            // (the limit writes these as the hypergeometric function again, see elementary_hypergeometric)
            return Ok(None);
        }
        for point in &points {
            let at: Vec<(Basic, Basic)> = vec![(z.clone(), point.clone())];
            // (within a time: mpmath sums a 3F2 beyond 1 by extrapolation, for minutes)
            let value = timed_value(h, &at)?;
            let other = timed_value(&closed, &at)?;
            let (Some(v), Some(o)) = (value, other) else {
                return Ok(None);
            };
            if (v.0 - o.0).hypot(v.1 - o.1) > 1e-9 * (1.0 + v.0.hypot(v.1)) {
                return Ok(None);
            }
        }
        closed_forms.insert(h.clone(), closed);
    }
    Ok(Some(e.xreplace(&closed_forms)))
}

/// `Abs`, `sign`, `arg` and `Heaviside` of arguments of known sign at the
/// point replaced (`set_signs`).
fn set_signs(expr: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    if expr.args().is_empty() {
        return Ok(expr.clone());
    }
    let mut expr: Basic = expr.clone();
    let newargs: Vec<Basic> = expr
        .args()
        .iter()
        .map(|a| set_signs(a, z, z0, dir))
        .collect::<PolyResult<_>>()?;
    if newargs.as_slice() != expr.args() {
        expr = crate::core::function::rebuild_evaluated(&expr, newargs)?;
    }
    let kind = match expr.head() {
        Head::Function(Function::Abs) => 0,
        Head::Function(Function::Sign) => 1,
        Head::Function(Function::Arg) => 2,
        Head::Function(Function::Heaviside) => 3,
        _ => return Ok(expr),
    };
    let inner: Basic = expr.args()[0].clone();
    let mut sig: Basic = match limit(&inner, z, z0, dir) {
        Ok(v) => v,
        Err(PolyError::NotImplemented(m)) if !m.starts_with("not ported") => return Ok(expr),
        Err(err) => return Err(err),
    };
    if yes(&sig, Predicate::zero) {
        sig = match limit(&div(&Basic::one(), &inner)?, z, z0, dir) {
            Ok(v) => v,
            Err(PolyError::NotImplemented(m)) if !m.starts_with("not ported") => return Ok(expr),
            Err(err) => return Err(err),
        };
    }
    if yes(&sig, Predicate::extended_real)
        && yes(&sig, Predicate::extended_nonzero)
        && known_not_real(&inner, z, z0, dir)?
    {
        // not SymPy's: of a limit which is real the function is not (-1 + I*x at 0): Abs(-1 + I*x) is not
        // 1 - I*x, and arg(x + I*x**2) is not 0
        return Ok(expr);
    }
    if yes(&sig, Predicate::extended_real) {
        if yes(&sig, Predicate::extended_negative) {
            return match kind {
                0 => neg(&inner),
                1 => Ok(Basic::negative_one()),
                3 => Ok(Basic::zero()),
                _ => Ok(Basic::pi()),
            };
        }
        if yes(&sig, Predicate::extended_positive) {
            return match kind {
                0 => Ok(inner),
                1 | 3 => Ok(Basic::one()),
                _ => Ok(Basic::zero()),
            };
        }
    }
    Ok(expr)
}

/// A sum in the variable, the point and the direction of its limit.
type Factoring = (Basic, Basic, Basic, String);

thread_local! {
    /// The sums which [`heuristics`] is taking the limit of as products of their factors (`_FACTORING`).
    static FACTORING: std::cell::RefCell<std::collections::HashSet<Factoring>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

/// An entry of [`FACTORING`], taken out when the limit is left, by an error
/// or an unwinding time limit too (Python's `finally`).
struct FactoringEntry(Factoring);

impl FactoringEntry {
    /// The entry put in, `None` when it is there already.
    fn enter(key: Factoring) -> Option<FactoringEntry> {
        let new: bool = FACTORING.with(|f| f.borrow_mut().insert(key.clone()));
        new.then_some(FactoringEntry(key))
    }
}

impl Drop for FactoringEntry {
    fn drop(&mut self) {
        FACTORING.with(|f| f.borrow_mut().remove(&self.0));
    }
}

/// The limit from the limits of the arguments (`heuristics`; `None` when
/// they do not decide it).
pub fn heuristics(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let mut rv: Option<Basic> = None;
    if matches!(z0.head(), Head::Infinity) {
        // (an integer z in a dummy without that assumption, which 1/z has not: sin(pi/z) became sin(pi*z) = 0,
        // so that the limit of m*sin(pi/m) for an integer m was 0, not pi)
        let inverse: Basic = if yes(z, Predicate::integer) {
            let name: String = symbol_name(z);
            if yes(z, Predicate::positive) {
                Dummy::new(&name, &[(Predicate::positive, true)]).0
            } else {
                Dummy::new(&name, &[]).0
            }
        } else {
            z.clone()
        };
        let moved: Basic = subs(e, z, &div(&Basic::one(), &inverse)?)?;
        let found: Basic = limit(&moved, &inverse, &Basic::zero(), "+")?;
        if is_limit(&found) {
            return Ok(None);
        }
        rv = Some(found);
    } else if e.is_mul() || e.is_add() || e.is_pow() || matches!(e.head(), Head::Function(_)) {
        let mut r: Vec<Basic> = Vec::new();
        if e.is_mul() && has_waves(e, z) {
            if let Some(swung) = infinity_times_both_signs(e, z, z0, dir)? {
                return Ok(Some(swung));
            }
        }
        for a in e.args() {
            let lim: Basic = limit(a, z, z0, dir)?;
            if matches!(lim.head(), Head::Infinity | Head::NegativeInfinity)
                && is_wave(e)
                && leaves_the_real_axis(a, z, z0, dir)?
            {
                // (cos(log(x)) at 0 from the left: the values cos(log(-x) + I*pi); a bound of the modulus, for the
                // products with a function which vanishes)
                return match wave_bound(e, z, z0, dir)? {
                    Some(bound) => Ok(Some(crate::core::accumbounds::accum_bounds(&neg(&bound)?, &bound)?)),
                    None => Ok(None),
                };
            }
            if let (Head::Function(f), true) = (e.head(), crate::core::accumbounds::is_bounds(&lim)) {
                // (bounds with an infinite end too: atan(x*sin(x)) accumulates on atan(AccumBounds(-oo, oo)))
                let mut over: Option<Basic> = None;
                if e.args().len() == 1 {
                    over = crate::functions::elementary::bounds::function_of_bounds(*f, std::slice::from_ref(&lim))?;
                }
                if over.is_none() && *f == Function::Exp {
                    over = Some(exp(&lim)?);
                }
                if over.is_some() {
                    return Ok(over);
                }
            }
            if has_any(&lim, &|n| matches!(n.head(), Head::Infinity)) && is(&lim, Predicate::finite).is_none() {
                if e.is_add() {
                    let mut m: Basic = crate::core::exprtools::factor_terms(e, false, false, false, true)?;
                    if !m.is_mul() {
                        m = crate::polys::rationaltools::together(&m, false, true)?;
                    }
                    if !m.is_mul() {
                        m = crate::polys::polytools::factor(e, &[], false, true)?;
                    }
                    if m.is_mul() {
                        // not SymPy's, which goes round without end: the product m has no limit by its
                        // factors, ratsimp below expands it into this sum again, whose limit factors it
                        // again (log(n)*(Abs(sin(1/n)) - Abs(sin(1 + 1/n))) at 0; limit_seq of
                        // Abs(sin(n))*log(n)/n did not return)
                        let key: Factoring = (e.clone(), z.clone(), z0.clone(), dir.to_string());
                        let Some(_entry) = FactoringEntry::enter(key) else {
                            return Ok(None);
                        };
                        return heuristics(&m, z, z0, dir);
                    }
                    return Ok(None);
                }
                return Ok(None);
            }
            if is_limit(&lim) || matches!(lim.head(), Head::NaN) {
                return Ok(None);
            }
            r.push(lim);
        }
        let with_bounds = |b: &&Basic| has_any(b, &crate::core::accumbounds::is_bounds);
        if r.iter().filter(with_bounds).count() >= 2 {
            if e.is_add() {
                // (the exact bounds when the terms are written in one phase: sin(1/x) + cos(1/x) at 0)
                if let Some(exact) = crate::series::oscillation::oscillation_limit(e, z, z0, dir, true)? {
                    return Ok(Some(exact));
                }
            }
            // the bounds of two arguments combined as if they were independent: a bound of the values, not the
            // values on which the expression accumulates (the oscillations may cancel: x*(Si(x) - pi/2) + cos(x)
            // at oo had AccumBounds(-2, 2), the limit is 0; sin(x) + cos(x) accumulates on [-sqrt(2), sqrt(2)])
            return Ok(None);
        }
        if e.is_pow()
            && r.len() == 2
            && is(&r[1], Predicate::zero) == Some(true)
            && (is(&r[0], Predicate::zero) == Some(true)
                || is(&r[0], Predicate::infinite) == Some(true)
                || has_any(&r[0], &|n| matches!(n.head(), Head::Infinity)))
        {
            // not SymPy's: oo**0 and 0**0 are 1 by evaluation, no limit: lucas(1/z)**z at 0, and so the limit of
            // lucas(n)**(1/n) at oo, was 1 for GoldenRatio (SymPy has the same)
            return Ok(None);
        }
        if !r.is_empty() {
            let mut value: Basic = crate::core::function::rebuild_evaluated(e, r.clone())?;
            if function_at_infinity(&value) {
                // (zeta(-oo) is no value: limit(zeta(1/x), x, 0, '+-') raised "does not exist" with it)
                return Ok(None);
            }
            if matches!(e.head(), Head::Function(_)) && value.head().same_head(e.head()) {
                if r.iter().any(crate::core::accumbounds::is_bounds) {
                    return Ok(None); // (besselj(0, AccumBounds(-1, 1)))
                }
                // the node at a singular point is no finite constant: jn(s, 0), by which x*jn(s, x) had the limit 0
                let mut shifted: Vec<Basic> = Vec::new();
                for (a, b) in e.args().iter().zip(&r) {
                    shifted.push(if a == b { b.clone() } else { add2(b, z)? });
                }
                let near: Basic = crate::core::function::rebuild_evaluated(e, shifted)?;
                if crate::functions::regular_form(&near, z)?.is_some() {
                    return Ok(None);
                }
            }
            if matches!(value.head(), Head::NaN) && e.is_mul() && r.iter().any(crate::core::accumbounds::is_bounds) {
                // the bounds apart, the limit of the rest simplified
                let mut r2: Vec<Basic> = Vec::new();
                let mut e2: Vec<Basic> = Vec::new();
                for (ii, rval) in r.iter().enumerate() {
                    if crate::core::accumbounds::is_bounds(rval) {
                        r2.push(rval.clone());
                    } else {
                        e2.push(e.args()[ii].clone());
                    }
                }
                if !e2.is_empty() {
                    let e3: Basic = crate::simplify::simplify::simplify(
                        &crate::core::mul::mul(&e2)?,
                        &crate::simplify::simplify::Options::default(),
                    )?;
                    let lim3: Basic = limit(&e3, z, z0, dir)?;
                    value = mul2(&lim3, &crate::core::mul::mul(&r2)?)?;
                }
            }
            if matches!(value.head(), Head::NaN) {
                let rat_e: Basic = match crate::simplify::ratsimp::ratsimp(e) {
                    Ok(v) => v,
                    Err(PolyError::Polys(..)) => return Ok(None),
                    Err(err) => return Err(err),
                };
                if matches!(rat_e.head(), Head::NaN) || rat_e == *e || SIMPLIFIED.with(|n| n.get()) >= 3 {
                    // (the simplified quotients of (airyai(sqrt(x)) - c)/sqrt(x), c another form of airyai(0),
                    // were simplified again without end)
                    return Ok(None);
                }
                let _simplified: Simplified = Simplified::enter();
                return Ok(Some(limit(&rat_e, z, z0, dir)?));
            }
            rv = Some(value);
        }
    }
    Ok(rv)
}

// -- the tractable form

fn tractable_hyperbolic(f: Function, arg: &Basic) -> PolyResult<Option<Basic>> {
    let pos: Basic = exp(arg)?;
    let negv: Basic = exp(&neg(arg)?)?;
    let two: Basic = Basic::int(2);
    Ok(match f {
        Function::Sinh => Some(div(&sub(&pos, &negv)?, &two)?),
        Function::Cosh => Some(div(&add2(&pos, &negv)?, &two)?),
        Function::Tanh => Some(div(&sub(&pos, &negv)?, &add2(&pos, &negv)?)?),
        Function::Coth => Some(div(&add2(&pos, &negv)?, &sub(&pos, &negv)?)?),
        Function::Sech | Function::Csch => {
            let rf: Function = if f == Function::Sech {
                Function::Cosh
            } else {
                Function::Sinh
            };
            let reciprocal: Basic = Basic::new(Head::Function(rf), vec![arg.clone()]);
            match tractable_hyperbolic(rf, arg)? {
                Some(t) if t != crate::core::function::doit(&reciprocal)? => Some(div(&Basic::one(), &t)?),
                _ => None,
            }
        }
        _ => None,
    })
}

/// `e.rewrite('tractable', deep=True)` (or `'intractable'`) without the
/// limit variable (`rewrite_tractable(e, None)`).
pub fn rewrite_tractable(e: &Basic, intractable: bool) -> R {
    rewrite_tractable_at(e, None, intractable)
}

fn gamma_rewrite(e: &Basic) -> R {
    crate::core::rewriting::rewrite(e, &[], "gamma", &crate::core::rewriting::RewriteHints::default())
}

/// SymPy's `_eval_rewrite_as_tractable` of the gamma function, the
/// factorials written with it, `harmonic`, `uppergamma`, `besseli`,
/// `besselk` and `fibonacci` (`args` already rewritten): `None` for the
/// other nodes and where SymPy's rule gives none (`_tractable_special`,
/// `_tractable_error_and_bessel`).
fn tractable_special(e: &Basic, f: Function, args: &[Basic], limitvar: Option<&Basic>) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::{gamma, loggamma, lowergamma, polygamma};
    let exp = crate::functions::elementary::exponential::exp;
    let tractable = |b: &Basic, var: Option<&Basic>| rewrite_tractable_at(b, var, false);
    // (the forms at an argument going to infinity first: SymPy's of uppergamma has lowergamma)
    let at_infinity = || crate::functions::special::tractable::tractable_at_infinity(e, args, limitvar);
    if !matches!(
        f,
        Function::Gamma
            | Function::RisingFactorial
            | Function::FallingFactorial
            | Function::Binomial
            | Function::Harmonic
    ) {
        if let Some(found) = at_infinity()? {
            return Ok(Some(found));
        }
    }
    Ok(match f {
        // PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:gamma._eval_rewrite_as_tractable
        Function::Gamma => {
            if limitvar.is_some_and(|v| !args[0].has(v)) && !yes(&args[0], Predicate::positive) {
                // (not in SymPy: a constant gamma(-1/3) became exp(loggamma(-1/3)), an exponential, which counts
                // as positive, and limit(exp(x)*gamma(-1/3), x, oo) was oo; SymPy 1.14 too, sympy-extras#25)
                return Ok(Some(crate::core::function::rebuild_evaluated(e, args.to_vec())?));
            }
            Some(exp(&loggamma(&args[0])?)?)
        }
        // PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:RisingFactorial._eval_rewrite_as_tractable,
        // FallingFactorial._eval_rewrite_as_tractable
        Function::RisingFactorial | Function::FallingFactorial => {
            let (x, k) = (&args[0], &args[1]);
            let rising: bool = f == Function::RisingFactorial;
            // (not SymPy's for an x with the variable, whose gamma(x) stayed as it is below, a constant for the
            // algorithm: the limit of rf(x, x)*gamma(x)/gamma(2*x) at oo was oo, and is 1)
            if let Some(var) = limitvar.filter(|v| !x.has(v)) {
                let k_lim: Basic = subs(k, var, &Basic::oo())?;
                let one: Basic = Basic::one();
                if matches!(k_lim.head(), Head::Infinity) {
                    if rising {
                        return Ok(Some(div(&tractable(&gamma(&add2(x, k)?)?, limitvar)?, &gamma(x)?)?));
                    }
                    let top: Basic = crate::core::mul::mul(&[
                        pow(&Basic::negative_one(), k)?,
                        tractable(&gamma(&sub(k, x)?)?, limitvar)?,
                    ])?;
                    return Ok(Some(div(&top, &gamma(&neg(x)?)?)?));
                }
                if matches!(k_lim.head(), Head::NegativeInfinity) {
                    if rising {
                        let top: Basic =
                            crate::core::mul::mul(&[pow(&Basic::negative_one(), k)?, gamma(&sub(&one, x)?)?])?;
                        let bottom: Basic = tractable(&gamma(&add2(&sub(&neg(k)?, x)?, &one)?)?, limitvar)?;
                        return Ok(Some(div(&top, &bottom)?));
                    }
                    let bottom: Basic = tractable(&gamma(&add2(&sub(x, k)?, &one)?)?, limitvar)?;
                    return Ok(Some(div(&gamma(&add2(x, &one)?)?, &bottom)?));
                }
            }
            let node: Basic = crate::core::function::rebuild_evaluated(e, args.to_vec())?;
            Some(tractable(&gamma_rewrite(&node)?, limitvar)?)
        }
        // PORTED FROM SYMPY: sympy/functions/combinatorial/factorials.py:binomial._eval_rewrite_as_tractable
        Function::Binomial => {
            let node: Basic = crate::core::function::rebuild_evaluated(e, args.to_vec())?;
            Some(tractable(&gamma_rewrite(&node)?, None)?)
        }
        // PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:harmonic._eval_rewrite_as_tractable
        Function::Harmonic => {
            let n: &Basic = &args[0];
            let m: Basic = if args.len() > 1 { args[1].clone() } else { Basic::one() };
            let one: Basic = Basic::one();
            if m == one {
                let value: Basic = add2(
                    &polygamma(&Basic::zero(), &add2(n, &one)?)?,
                    &Basic::atom(Head::EulerGamma),
                )?;
                Some(tractable(&value, limitvar)?)
            } else if yes(&m, Predicate::integer) && yes(&m, Predicate::positive) {
                let m1: Basic = sub(&m, &one)?;
                let difference: Basic = sub(&polygamma(&m1, &one)?, &polygamma(&m1, &add2(n, &one)?)?)?;
                let value: Basic = div(
                    &crate::core::mul::mul(&[pow(&Basic::negative_one(), &m)?, difference])?,
                    &gamma(&m)?,
                )?;
                Some(tractable(&value, limitvar)?)
            } else {
                at_infinity()?
            }
        }
        // PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:uppergamma._eval_rewrite_as_tractable
        // PORTED FROM SYMPY: sympy/functions/special/error_functions.py:erf._eval_rewrite_as_tractable
        Function::Erf => {
            use crate::functions::special::error_functions::erfs;
            let z: &Basic = &args[0];
            let gauss: Basic = exp(&neg(&pow(z, &Basic::int(2))?)?)?;
            if let Some(var) = limitvar {
                let at: Basic = limit(z, var, &Basic::oo(), "+")?;
                if matches!(at.head(), Head::NegativeInfinity) {
                    return Ok(Some(add2(
                        &Basic::negative_one(),
                        &crate::core::mul::mul(&[erfs(&neg(z)?)?, gauss])?,
                    )?));
                }
            }
            Some(sub(&Basic::one(), &crate::core::mul::mul(&[erfs(z)?, gauss])?)?)
        }
        // PORTED FROM SYMPY: erfc._eval_rewrite_as_tractable, erfi._eval_rewrite_as_tractable
        // (self.rewrite(erf).rewrite("tractable", deep=True))
        Function::Erfc | Function::Erfi => {
            let as_erf: Basic =
                crate::core::rewriting::rewrite(e, &[], "erf", &crate::core::rewriting::RewriteHints::default())?;
            Some(tractable(&as_erf, limitvar)?)
        }
        // PORTED FROM SYMPY: sympy/functions/special/error_functions.py:Ei._eval_rewrite_as_tractable
        Function::Ei => Some(crate::core::mul::mul(&[
            exp(&args[0])?,
            crate::functions::special::error_functions::eis(&args[0])?,
        ])?),
        // PORTED FROM SYMPY: sympy/functions/special/error_functions.py:li._eval_rewrite_as_tractable
        Function::LogIntegral => Some(crate::core::mul::mul(&[
            args[0].clone(),
            crate::functions::special::error_functions::eis(&log(&args[0])?)?,
        ])?),
        // PORTED FROM SYMPY: Li._eval_rewrite_as_tractable (self.rewrite(li).rewrite("tractable", deep=True))
        Function::OffsetLogIntegral => {
            let as_li: Basic =
                crate::core::rewriting::rewrite(e, &[], "li", &crate::core::rewriting::RewriteHints::default())?;
            Some(tractable(&as_li, None)?)
        }
        // not SymPy's (sympy-extras#25): for a positive integer order and a
        // positive argument, E_1(z) = -exp(-z)*eis(-z) and E_n(z) =
        // (exp(-z) - z*E_(n-1)(z))/(n - 1)
        Function::Expint => {
            let (nu, z) = (&args[0], &args[1]);
            match nu
                .as_rational()
                .filter(|q| q.is_int())
                .and_then(|q| i64::try_from(crate::numbers::numer(q)).ok())
            {
                Some(order) if order >= 1 && is(z, Predicate::positive) == Some(true) => {
                    let mut factor: Basic = neg(&crate::functions::special::error_functions::eis(&neg(z)?)?)?;
                    for k in 2..=order {
                        factor = div(
                            &sub(&Basic::one(), &crate::core::mul::mul(&[z.clone(), factor])?)?,
                            &Basic::int(k - 1),
                        )?;
                    }
                    Some(crate::core::mul::mul(&[exp(&neg(z)?)?, factor])?)
                }
                _ => None,
            }
        }
        Function::UpperGamma => Some(sub(&exp(&loggamma(&args[0])?)?, &lowergamma(&args[0], &args[1])?)?),
        // PORTED FROM SYMPY: sympy/functions/special/bessel.py:besseli._eval_rewrite_as_tractable,
        // besselk._eval_rewrite_as_tractable
        Function::BesselI | Function::BesselK => {
            let (nu, z) = (&args[0], &args[1]);
            if !yes(z, Predicate::extended_real) {
                return Ok(None);
            }
            let (helper, sign) = if f == Function::BesselI {
                (Function::BesselIs, z.clone())
            } else {
                (Function::BesselKs, neg(z)?)
            };
            let scaled: Basic = crate::functions::apply_function(helper, &[nu.clone(), z.clone()])?;
            Some(crate::core::mul::mul(&[exp(&sign)?, scaled])?)
        }
        // not SymPy's (no tractable form there, sympy/sympy#10804): at an argument going to oo, airyai(z) =
        // exp(-zeta)*_airyais(z) and airybi(z) = exp(zeta)*_airybis(z), zeta = 2/3*z**(3/2), the helpers
        // varying as powers of z; airybi(x) was of the comparability class of x, and the limit of
        // airybi(x)*x**(1/4)*exp(-2*x**(3/2)/3) at oo was 0
        Function::AiryAi | Function::AiryBi => {
            let z: &Basic = &args[0];
            let Some(var) = limitvar else {
                return Ok(None);
            };
            if !matches!(limit(z, var, &Basic::oo(), "+")?.head(), Head::Infinity) {
                return Ok(None);
            }
            let (helper, sign) = if f == Function::AiryAi {
                (Function::AiryAis, -2)
            } else {
                (Function::AiryBis, 2)
            };
            let power: Basic = pow(z, &Basic::from_rational(crate::numbers::rat(3, 2)))?;
            let zeta: Basic = crate::core::mul::mul(&[Basic::from_rational(crate::numbers::rat(sign, 3)), power])?;
            Some(crate::core::mul::mul(&[
                exp(&zeta)?,
                crate::functions::special::bessel::airy_scaled(helper, z),
            ])?)
        }
        // PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:fibonacci._eval_rewrite_as_tractable
        Function::Fibonacci if args.len() == 1 => {
            let n: &Basic = &args[0];
            let phi: Basic = Basic::atom(Head::GoldenRatio);
            let phi_n: Basic = pow(&phi, n)?;
            let cosine: Basic =
                crate::functions::elementary::trigonometric::cos(&crate::core::mul::mul(&[Basic::pi(), n.clone()])?)?;
            let top: Basic = sub(&phi_n, &div(&cosine, &phi_n)?)?;
            Some(div(&top, &pow(&Basic::int(5), &div(&Basic::one(), &Basic::int(2))?)?)?)
        }
        _ => None,
    })
}

/// `exp(argument)` with `gamma(z)**c` for each term `c*loggamma(z)` with an
/// integer `c`, true on every branch (`_exponential_of_loggamma`).
fn exponential_of_loggamma(argument: &Basic) -> R {
    let mut factors: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(argument) {
        let (c, node) = crate::core::expr::as_coeff_mul(&term);
        if node.is_function(Function::LogGamma) && crate::core::expr::is_integer_class(&c) {
            factors.push(pow(
                &crate::functions::special::gamma_functions::gamma(&node.args()[0])?,
                &c,
            )?);
        } else {
            rest.push(term);
        }
    }
    let mut product: Vec<Basic> = vec![exp(&crate::core::add::add(&rest)?)?];
    product.extend(factors);
    crate::core::mul::mul(&product)
}

/// SymPy's `_eval_rewrite_as_intractable` of `loggamma`, `_besseli` and
/// `_besselk` (`args` already rewritten).
fn intractable_special(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    let exp = crate::functions::elementary::exponential::exp;
    Ok(match f {
        // PORTED FROM SYMPY: sympy/functions/special/gamma_functions.py:loggamma._eval_rewrite_as_intractable
        // (not SymPy's without a positive argument, where loggamma is another branch: the limit of
        // loggamma(x - 1/2) at 0 was log(2*sqrt(pi)) + I*pi, and loggamma(-1/2) has the imaginary part -pi)
        Function::LogGamma if yes(&args[0], Predicate::positive) => {
            Some(log(&crate::functions::special::gamma_functions::gamma(&args[0])?)?)
        }
        Function::LogGamma => Some(crate::functions::special::gamma_functions::loggamma(&args[0])?),
        Function::Exp if has_any(&args[0], &|n| n.is_function(Function::LogGamma)) => {
            Some(exponential_of_loggamma(&args[0])?)
        }
        Function::Erfs | Function::Eis => Some(crate::functions::special::error_functions::helper_intractable(
            f, &args[0],
        )?),
        Function::AiryAis | Function::AiryBis => {
            Some(crate::functions::special::bessel::airy_scaled_intractable(f, &args[0])?)
        }
        Function::BesselIs => {
            let value: Basic = crate::functions::apply_function(Function::BesselI, args)?;
            Some(crate::core::mul::mul(&[exp(&neg(&args[1])?)?, value])?)
        }
        Function::BesselKs => {
            let value: Basic = crate::functions::apply_function(Function::BesselK, args)?;
            Some(crate::core::mul::mul(&[exp(&args[1])?, value])?)
        }
        _ => crate::functions::special::tractable::rewrite_intractable(f, args)?,
    })
}

/// `e.rewrite('tractable', deep=True, limitvar=...)` (or `'intractable'`):
/// the hyperbolic functions in exponentials, the inverse trigonometric and
/// hyperbolic functions in logarithms, the gamma function as
/// `exp(loggamma)` and the factorials, harmonic numbers, Bessel functions
/// through it (`rewrite_tractable`).
pub fn rewrite_tractable_at(e: &Basic, limitvar: Option<&Basic>, intractable: bool) -> R {
    if !intractable && limitvar.is_some_and(|v| !e.has(v)) && is_expr(e) {
        // not SymPy's: a constant has the sign its own form shows (atan(2) as logarithms of complex numbers
        // had none, and limit(exp(-x*atan(2)), x, oo) raised NotImplementedError)
        return Ok(e.clone());
    }
    let args: Vec<Basic> = e
        .args()
        .iter()
        .map(|a| rewrite_tractable_at(a, limitvar, intractable))
        .collect::<PolyResult<_>>()?;
    if let Head::Function(f) = e.head() {
        if !intractable {
            if matches!(
                f,
                Function::Sinh | Function::Cosh | Function::Tanh | Function::Coth | Function::Sech | Function::Csch
            ) {
                if let Some(r) = tractable_hyperbolic(*f, &args[0])? {
                    return Ok(r);
                }
            } else if super::series_inverse::is_inverse(*f) {
                let node: Basic = crate::core::function::rebuild_evaluated(e, args.clone())?;
                return crate::core::rewriting::rewrite(
                    &node,
                    &[],
                    "log",
                    &crate::core::rewriting::RewriteHints::default(),
                );
            }
        }
        if !intractable {
            if let Some(r) = tractable_special(e, *f, &args, limitvar)? {
                return Ok(r);
            }
        } else if let Some(r) = intractable_special(*f, &args)? {
            return Ok(r);
        }
    }
    if args.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::rebuild_evaluated(e, args)
}

// -- Gruntz's algorithm

fn is_exp(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(Function::Exp)) || (e.is_pow() && matches!(e.args()[0].head(), Head::Exp1))
}

fn exponent(e: &Basic) -> R {
    if matches!(e.head(), Head::Function(Function::Exp)) {
        return Ok(e.args()[0].clone());
    }
    if e.is_pow() {
        return Ok(e.args()[1].clone());
    }
    Err(PolyError::Type(format!("an exponential is expected, got {}", e)))
}

/// `'<'`, `'='` or `'>'`: the growth of `a` against `b` (`compare`).
fn compare(a: &Basic, b: &Basic, x: &Basic) -> PolyResult<char> {
    let la: Basic = if is_exp(a) { exponent(a)? } else { log(a)? };
    let lb: Basic = if is_exp(b) { exponent(b)? } else { log(b)? };
    let c: Basic = limitinf(&div(&la, &lb)?, x)?;
    if is_number(&c, 0) {
        return Ok('<');
    }
    if yes(&c, Predicate::infinite) {
        return Ok('>');
    }
    Ok('=')
}

/// The mrv set: the most rapidly varying subexpressions with their
/// dummies (insertion order), and the rewrites of the dummies
/// (`SubsSet`).
#[derive(Clone, Debug, Default)]
pub(crate) struct SubsSet {
    items: Vec<(Basic, Basic)>,
    rewrites: Vec<(Basic, Basic)>,
}

impl SubsSet {
    fn get(&mut self, key: &Basic) -> Basic {
        if let Some((_, v)) = self.items.iter().find(|(k, _)| k == key) {
            return v.clone();
        }
        let d: Basic = Dummy::new("Dummy", &[]).0;
        self.items.push((key.clone(), d.clone()));
        d
    }
    fn set(&mut self, key: Basic, var: Basic) {
        match self.items.iter().position(|(k, _)| *k == key) {
            Some(i) => self.items[i].1 = var,
            None => self.items.push((key, var)),
        }
    }
    pub(crate) fn contains(&self, key: &Basic) -> bool {
        self.items.iter().any(|(k, _)| k == key)
    }
    fn set_rewrite(&mut self, var: Basic, r: Basic) {
        match self.rewrites.iter().position(|(k, _)| *k == var) {
            Some(i) => self.rewrites[i].1 = r,
            None => self.rewrites.push((var, r)),
        }
    }
    fn rewrite_of(&self, var: &Basic) -> Option<&Basic> {
        self.rewrites.iter().find(|(k, _)| k == var).map(|(_, r)| r)
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    fn do_subs(&self, e: &Basic) -> Basic {
        let mut e: Basic = e.clone();
        for (expr, var) in &self.items {
            let rule: HashMap<Basic, Basic> = [(var.clone(), expr.clone())].into_iter().collect();
            e = e.xreplace(&rule);
        }
        e
    }
    fn meets(&self, s2: &SubsSet) -> bool {
        self.items.iter().any(|(k, _)| s2.contains(k))
    }
    fn union(&self, s2: &SubsSet, exps: Option<Basic>) -> (SubsSet, Option<Basic>) {
        let mut res: SubsSet = self.clone();
        let mut exps: Option<Basic> = exps;
        let mut tr: HashMap<Basic, Basic> = HashMap::new();
        for (expr, var) in &s2.items {
            if self.contains(expr) {
                let mine: Basic = res.get(expr);
                if let Some(e) = exps.as_ref() {
                    let rule: HashMap<Basic, Basic> = [(var.clone(), mine.clone())].into_iter().collect();
                    exps = Some(e.xreplace(&rule));
                }
                tr.insert(var.clone(), mine);
            } else {
                res.items.push((expr.clone(), var.clone()));
            }
        }
        for (var, rewr) in &s2.rewrites {
            res.set_rewrite(var.clone(), rewr.xreplace(&tr));
        }
        (res, exps)
    }
}

fn rebuild_assoc(e: &Basic, args: &[Basic]) -> R {
    if e.is_add() {
        crate::core::add::add(args)
    } else {
        crate::core::mul::mul(args)
    }
}

fn as_two_terms(e: &Basic) -> (Basic, Basic) {
    let rest: Vec<Basic> = e.args()[1..].to_vec();
    let tail: Basic = if e.is_add() {
        if rest.len() == 1 {
            rest[0].clone()
        } else {
            crate::core::add::raw_add(rest)
        }
    } else if rest.len() == 1 {
        rest[0].clone()
    } else {
        crate::core::mul::raw_mul(rest)
    };
    (e.args()[0].clone(), tail)
}

/// Whether `e` is a function without a tractable form which, at a first
/// argument going to an infinity, varies faster than any power of it: [`mrv`]
/// puts a function in the comparability class of its argument, which is wrong
/// for these (not SymPy's: SymPy's limit of `bernoulli(2*k)/factorial(2*k)` at
/// `oo` is 0, sympy/sympy#6909; `bell(k)*exp(-k)` and
/// `subfactorial(k)/factorial(k)` were 0 too, not `oo` and `exp(-1)`). The
/// Airy functions at an argument going to `oo` are rewritten with their
/// helpers first; one left here has a complex argument
/// (`_grows_beyond_its_argument`).
fn grows_beyond_its_argument(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let Head::Function(f) = e.head() else {
        return Ok(false);
    };
    let airy: bool = crate::functions::special::bessel::is_airy(*f);
    let fast: bool = airy
        || matches!(
            f,
            Function::Andre
                | Function::Bell
                | Function::Bernoulli
                | Function::Euler
                | Function::Genocchi
                | Function::Lucas
                | Function::Motzkin
                | Function::Partition
                | Function::Tribonacci
                | Function::Subfactorial
        );
    let Some(first) = e.args().first().filter(|a| fast && is_expr(a) && a.has(x)) else {
        return Ok(false);
    };
    let limit_of_first: Basic = limitinf(first, x)?;
    if airy {
        // at -oo they oscillate with a decaying amplitude, as sin and cos, which Gruntz's algorithm leaves alone
        return Ok(matches!(limit_of_first.head(), Head::Infinity));
    }
    Ok(yes(&limit_of_first, Predicate::infinite))
}

/// The limit of an argument with `x` at `oo`; `None` for an argument without
/// `x` or whose limit is not found (`_limit_of_argument`).
fn limit_of_argument(argument: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !is_expr(argument) || !argument.has(x) {
        return Ok(None);
    }
    soft(limitinf(argument, x))
}

/// Whether `e` is a function which, at an argument going to an infinity
/// there, is not of the comparability class of the argument ([`mrv`] puts a
/// function without a tractable form in it): not SymPy's, which gave wrong
/// limits for them (`x*exp(-x/sqrt(2))*ber(0, x)`,
/// `exp(-x)*sqrt(x)*struvel(0, x)`: 0).
///
/// - The functions which grow or decay exponentially at a real infinite
///   argument (Kelvin, modified Struve, Whittaker, parabolic cylinder,
///   Mittag-Leffler, Wright, Marcum, multivariate gamma, Stieltjes constants,
///   Riemann xi, double factorial; the modified Bessel functions, the
///   hyperbolic integrals and the generalised exponential integrals which
///   have no tractable form there), whatever argument goes to an infinity.
/// - The functions whose expansions at infinity hold along the real axis only
///   (the Bessel, Hankel, spherical Bessel, Anger, Weber, Struve functions,
///   the sine, cosine and Fresnel integrals, the Airy functions): at an
///   argument going to a non-real infinity (`besselj(0, (1 + I)*x)` grows as
///   `exp(x)`), or at an order going to an infinity (`besselj(x, 1)` decays as
///   `1/gamma(x)`).
///
/// `mrv` raises `PoleError` for them, and the limit stays unevaluated
/// (docs/conventions.md, "Limits of functions of unknown growth")
/// (`_off_its_asymptotics`).
fn off_its_asymptotics(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let exponential: bool = matches!(
        e.head(),
        Head::Function(
            Function::KelvinBer
                | Function::KelvinBei
                | Function::KelvinKer
                | Function::KelvinKei
                | Function::StruveL
                | Function::WhittakerM
                | Function::WhittakerW
                | Function::ParabolicCylinderD
                | Function::ParabolicCylinderV
                | Function::MittagLeffler
                | Function::WrightPhi
                | Function::MarcumQ
                | Function::MultiGamma
                | Function::Stieltjes
                | Function::RiemannXi
                | Function::Shi
                | Function::Chi
                | Function::Expint
                | Function::Factorial2
                | Function::BesselI
                | Function::BesselK
        )
    );
    let real_axis: bool = matches!(
        e.head(),
        Head::Function(
            Function::BesselJ
                | Function::BesselY
                | Function::Hankel1
                | Function::Hankel2
                | Function::SphericalJ
                | Function::SphericalY
                | Function::SphericalHankel1
                | Function::SphericalHankel2
                | Function::AngerJ
                | Function::WeberE
                | Function::StruveH
                | Function::Si
                | Function::Ci
                | Function::FresnelS
                | Function::FresnelC
                | Function::AiryAi
                | Function::AiryAiPrime
                | Function::AiryBi
                | Function::AiryBiPrime
        )
    );
    if !exponential && !real_axis {
        return Ok(false);
    }
    let last: usize = e.args().len() - 1;
    for (index, argument) in e.args().iter().enumerate() {
        let Some(found) = limit_of_argument(argument, x)?.filter(|f| yes(f, Predicate::infinite)) else {
            continue;
        };
        if exponential || index != last || !matches!(found.head(), Head::Infinity | Head::NegativeInfinity) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The kinds of the limit of an argument ([`limit_kind`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Finite,
    Plus,
    Minus,
    /// An infinity off the real axis.
    Complex,
    Bounded,
    Unknown,
}

/// The growth of a function at its arguments ([`growth`]): a power of an
/// argument going to an infinity, or bounded by one without being a power
/// (with zeros, or no limit), or neither known.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Growth {
    Power,
    Oscillating,
    Refused,
}

/// The ranges which make a block of oscillating functions safe when they do
/// not dominate it ([`oscillation_off_polynomials`]): away from 0, for the
/// argument of a function or the base of a constant power; bounded, for an
/// exponent of `exp`; none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ranged {
    Away,
    Bounded,
    None,
}

/// Whether the node is a function applied to arguments (`Application`).
fn is_application(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(_) | Head::Undefined(_))
}

/// Whether the node is an `Exp` or a `Log`.
fn is_exp_or_log(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(Function::Exp | Function::Log))
}

/// The kind of the limit `found` of an argument (`None`: not found), and for
/// a non-real infinity its direction (`I` for `I*oo`; `None` for `zoo`)
/// (`_limit_kind`).
fn limit_kind(found: Option<&Basic>) -> PolyResult<(Kind, Option<Basic>)> {
    let Some(found) = found else {
        return Ok((Kind::Unknown, None));
    };
    let infinite = |f: &Basic| matches!(f.head(), Head::Infinity | Head::NegativeInfinity);
    Ok(match found.head() {
        Head::AccumBounds => {
            let bounded: bool = found.args().iter().all(|end| yes(end, Predicate::finite));
            (if bounded { Kind::Bounded } else { Kind::Unknown }, None)
        }
        Head::Infinity => (Kind::Plus, None),
        Head::NegativeInfinity => (Kind::Minus, None),
        _ if yes(found, Predicate::infinite) => {
            let mut direction: Option<Basic> = None;
            if found.is_mul() {
                let mut rest: Vec<Basic> = found.args().iter().filter(|f| !infinite(f)).cloned().collect();
                if rest.len() + 1 == found.args().len() {
                    let negative: bool = found.args().iter().any(|f| matches!(f.head(), Head::NegativeInfinity));
                    rest.insert(0, Basic::int(if negative { -1 } else { 1 }));
                    direction = Some(crate::core::mul::mul(&rest)?);
                }
            }
            (Kind::Complex, direction)
        }
        _ if yes(found, Predicate::finite) => (Kind::Finite, None),
        _ => (Kind::Unknown, None),
    })
}

/// Whether the function `e` varies as a power of (or of the logarithm of) its
/// argument number `index`, which goes to an infinity of the given kind, the
/// other arguments fixed: an asymptotic expansion in powers and logarithms of
/// it holds there (Gruntz's thesis, chapter 5, the functions "tractable" at
/// that point; DLMF for each expansion). [`mrv`] puts such a function in the
/// comparability class of its argument (`_varies_as_a_power`).
fn varies_as_a_power(e: &Basic, index: usize, kind: Kind, direction: Option<&Basic>, x: &Basic) -> bool {
    let Head::Function(f) = e.head() else {
        return false;
    };
    let args: &[Basic] = e.args();
    let last: usize = args.len() - 1;
    if args.iter().enumerate().any(|(i, a)| i != index && a.has(x)) {
        return false;
    }
    match f {
        // |z|, z/|z|, ...: of a power of z along any ray
        Function::Abs | Function::Sign | Function::Arg | Function::Conjugate | Function::Re | Function::Im => {
            return true;
        }
        // the helpers of the tractable forms, written for this (their own asymptotic series)
        _ if is_scaled_helper(*f) => return true,
        // W_k(z) = log(z) + 2*pi*I*k - log(log(z) + 2*pi*I*k) + ... as |z| goes to oo on every branch (Corless et
        // al., "On the Lambert W function", 1996, (4.20))
        Function::LambertW => return index == 0,
        _ => {}
    }
    if kind == Kind::Unknown || kind == Kind::Bounded {
        return false;
    }
    match f {
        // Stirling's series, |arg z| < pi (DLMF 5.11.1, 5.11.2, 5.15.8)
        Function::LogGamma | Function::DiGamma | Function::TriGamma | Function::PolyGamma => {
            index == last
                && (kind == Kind::Plus
                    || (kind == Kind::Complex
                        && direction.is_some_and(|d| {
                            !yes(d, Predicate::extended_negative) && is(d, Predicate::zero) == Some(false)
                        })))
        }
        // K(m) ~ log(16*(-m))/(2*sqrt(-m)), E(m) ~ sqrt(-m) as m goes to -oo (DLMF 19.12.1, 19.12.2 after the
        // imaginary modulus transformation 19.7.5)
        Function::EllipticK | Function::EllipticE if args.len() == 1 => kind == Kind::Minus,
        // s_(mu, nu)(z) ~ z**(mu - 1) (DLMF 11.9.9)
        Function::LommelS1 | Function::LommelS2 => index == last && kind == Kind::Plus,
        // zeta(s, a) ~ a**(1 - s)/(s - 1) as a goes to oo (DLMF 25.11.43)
        Function::Zeta if args.len() == 2 => index == 1 && kind == Kind::Plus,
        // Li_s(-z) ~ -log(z)**s/gamma(s + 1) as z goes to oo (DLMF 25.12.12, Wood's inversion formula)
        Function::PolyLog => index == 1 && kind == Kind::Minus,
        // a polynomial in its last argument for an integer degree; for another degree c*(2*z)**n + ... as z goes to
        // +oo (DLMF 14.8.12, 18.5.7, 12.9.1), but the Laguerre functions grow as exp(z) (DLMF 13.7.2)
        Function::Legendre
        | Function::ChebyshevT
        | Function::ChebyshevU
        | Function::Gegenbauer
        | Function::Jacobi
        | Function::Hermite
        | Function::HermiteProb
        | Function::AssocLegendre
        | Function::Laguerre
        | Function::AssocLaguerre => {
            if index != last {
                return false;
            }
            let integral: bool = yes(&args[0], Predicate::integer) && yes(&args[0], Predicate::nonnegative);
            match kind {
                Kind::Minus => integral,
                Kind::Plus => integral || !matches!(f, Function::Laguerre | Function::AssocLaguerre),
                _ => false,
            }
        }
        // constant (or a power) for an argument large enough
        Function::Heaviside | Function::DiracDelta | Function::SingularityFunction | Function::Atan2 => {
            matches!(kind, Kind::Plus | Kind::Minus)
        }
        _ => false,
    }
}

/// Whether the function is a helper of the tractable forms (`TractableHelper`,
/// `_erfs`, `_eis`, `_besseli`, `_besselk`, the scaled Airy functions).
fn is_scaled_helper(f: Function) -> bool {
    crate::functions::special::tractable::is_tractable_helper(f)
        || matches!(
            f,
            Function::Erfs
                | Function::Eis
                | Function::BesselIs
                | Function::BesselKs
                | Function::AiryAis
                | Function::AiryBis
        )
}

/// Whether the function `e` stays within powers of its argument number
/// `index` without varying as one: it has zeros or no limit there, as
/// `sin(x)`, `frac(x)`, `besselj(0, x)`, `totient(x)` or `lowergamma(x, -1)`
/// (and `floor(x)`, a power, of which `x - floor(x)` is not). Gruntz's
/// algorithm is not made for them (they are in no Hardy field); [`mrv`] takes
/// them in the class of their argument, which is right where they are
/// multiplied and added only: in a polynomial in them with coefficients of the
/// Hardy field the leading term of the expansion in `w` bounds the rest
/// ([`limitinf`] refuses them elsewhere, [`oscillation_off_polynomials`])
/// (`_oscillates_within_powers`).
fn oscillates_within_powers(e: &Basic, index: usize, kind: Kind, x: &Basic) -> bool {
    let Head::Function(f) = e.head() else {
        return false;
    };
    let args: &[Basic] = e.args();
    if args.iter().enumerate().any(|(i, a)| i != index && a.has(x)) {
        return false;
    }
    let on_the_axis: bool = matches!(kind, Kind::Plus | Kind::Minus);
    let real: bool =
        on_the_axis || (matches!(kind, Kind::Bounded | Kind::Unknown) && yes(&args[index], Predicate::extended_real));
    if !real {
        return false;
    }
    match f {
        Function::Sin
        | Function::Cos
        | Function::Sinc
        | Function::Frac
        | Function::Floor
        | Function::Ceiling
        | Function::Mod => true,
        Function::Si | Function::Ci | Function::FresnelS | Function::FresnelC => on_the_axis,
        // c*z**(-1/2)*cos(z - phi) + ... along the real axis (DLMF 10.17.3, 10.17.4, 10.17.5, 10.49, 11.6.1, 11.11)
        Function::BesselJ
        | Function::BesselY
        | Function::Hankel1
        | Function::Hankel2
        | Function::SphericalJ
        | Function::SphericalY
        | Function::SphericalHankel1
        | Function::SphericalHankel2
        | Function::StruveH
        | Function::AngerJ
        | Function::WeberE => index == args.len() - 1 && on_the_axis,
        // oscillating with the amplitude z**(-1/4) (or z**(1/4)) at -oo (DLMF 9.7.9 - 9.7.12)
        Function::AiryAi | Function::AiryBi | Function::AiryAiPrime | Function::AiryBiPrime => kind == Kind::Minus,
        // integers between 0 (or -1) and a power of the argument
        Function::Mobius
        | Function::LegendreSymbol
        | Function::JacobiSymbol
        | Function::KroneckerSymbol
        | Function::KroneckerDelta
        | Function::PrimePi
        | Function::Totient
        | Function::DivisorSigma
        | Function::UDivisorSigma
        | Function::PrimeNu
        | Function::PrimeOmega
        | Function::ReducedTotient => kind == Kind::Plus,
        // lowergamma(a, z) = z**a*exp(-z)*sum(z**k/rf(a, k + 1), (k, 0, oo)) (DLMF 8.7.1), about z**a*exp(-z)/a as a
        // goes to oo: for a fixed z in [-1, 0) its modulus is within powers of a, and z**a turns (the sign (-1)**a at
        // the integers; subfactorial(n)/factorial(n), written with lowergamma(n + 1, -1), has the limit exp(-1))
        Function::LowerGamma => {
            index == 0
                && kind == Kind::Plus
                && args[1]
                    .as_rational()
                    .is_some_and(|z| *z >= rat(-1, 1) && *z < rat(0, 1))
        }
        _ => false,
    }
}

/// The growth of the function `e` at `x = oo` when an argument does not tend
/// to a finite limit; `None` when they all do.
///
/// Not SymPy's, which puts every function without a tractable form in the
/// comparability class of its argument: wrong for one which grows or decays
/// faster than any power of it, or oscillates. SymPy's limit of
/// `bernoulli(2*k)/factorial(2*k)` at `oo` is 0 (sympy/sympy#6909), of
/// `bell(k)*exp(-k)` 0 (`oo`), of `x*exp(-x/sqrt(2))*ber(0, x)` and
/// `exp(-x)*sqrt(x)*struvel(0, x)` 0; here `factorial(x)*exp(-x)`,
/// `catalan(x)*x**(3/2)/4**x`, `chebyshevt(x, 2)*exp(-x)`, `legendre(x,
/// 2)*exp(-x)`, `exp_polar(2*x)*exp(-x)` and `mathieuc(1, 1, x)*exp(-x/4)`
/// were 0 too (`oo`, `1/sqrt(pi)`, `oo`, `oo`, `oo`, none). Now a function is
/// in the class of an argument going to an infinity only where an asymptotic
/// expansion of power type is known for it ([`varies_as_a_power`]), or as an
/// oscillating function bounded by powers ([`oscillates_within_powers`]);
/// `PoleError` is raised for the others, and the limit stays unevaluated
/// (docs/conventions.md, "Limits of functions of unknown growth"). The
/// functions with a tractable form (gamma, erf, Ei, besseli, the Airy functions
/// at `oo`, the zeta functions of an order going to `oo`, ...) have been
/// rewritten in it before (`_growth`).
fn growth(e: &Basic, x: &Basic) -> PolyResult<Option<Growth>> {
    let moving: Vec<(usize, &Basic)> = e
        .args()
        .iter()
        .enumerate()
        .filter(|(_, a)| is_expr(a) && a.has(x))
        .collect();
    if moving.len() > 1 {
        // (several arguments with x: mrv writes the function in functions of one argument, or refuses,
        // mrv_of_several_arguments)
        return Ok(None);
    }
    let Some(&(index, argument)) = moving.first() else {
        return Ok(None);
    };
    let (mut kind, direction) = limit_kind(limit_of_argument(argument, x)?.as_ref())?;
    if kind == Kind::Unknown && bounded_by_its_form(argument, x) && of_a_hardy_field(argument, x)? {
        // (an argument of a Hardy field has a limit, finite when it is bounded, which the series did not find:
        // atan2(0, x**2 - 1)/2 at x = -1 from the right, in the modulus of sqrt(x**2 - 1); the limit of
        // x/Abs(sqrt(x**2 - 1)) there, -oo, was refused)
        kind = Kind::Finite;
    }
    if kind == Kind::Finite {
        return Ok(None);
    }
    if kind != Kind::Bounded && varies_as_a_power(e, index, kind, direction.as_ref(), x) {
        return Ok(Some(Growth::Power));
    }
    if oscillates_within_powers(e, index, kind, x) {
        return Ok(Some(Growth::Oscillating));
    }
    if kind == Kind::Bounded && continuous_on_the_line(e) {
        // (arguments which oscillate in a bounded set: an oscillating function inside, which limitinf accepts in them
        // when they are bounded away from 0 or dominated by the rest, oscillation_off_polynomials; the function,
        // continuous on the real line, is bounded there. Not tan(2 + sin(x)), which has poles)
        return Ok(Some(Growth::Oscillating));
    }
    Ok(Some(Growth::Refused))
}

/// Whether `e` is bounded by its form: finite constants, sums, products and
/// nonnegative integer powers of bounded expressions, and `atan`, `atan2`,
/// `tanh`, `sin`, `cos`, `erf`, `sign` and `frac` of real arguments
/// (`_bounded_by_its_form`).
fn bounded_by_its_form(e: &Basic, x: &Basic) -> bool {
    if !e.has(x) {
        return yes(e, Predicate::finite);
    }
    match e.head() {
        Head::Add | Head::Mul => e.args().iter().all(|a| is_expr(a) && bounded_by_its_form(a, x)),
        Head::Pow => {
            e.args()[1].as_rational().is_some_and(|p| p.is_int() && *p >= rat(0, 1))
                && bounded_by_its_form(&e.args()[0], x)
        }
        Head::Function(
            Function::Atan
            | Function::Atan2
            | Function::Tanh
            | Function::Sin
            | Function::Cos
            | Function::Erf
            | Function::Sign
            | Function::Frac,
        ) => real_arguments(e),
        _ => false,
    }
}

/// Whether all the arguments of `e` are real expressions.
fn real_arguments(e: &Basic) -> bool {
    e.args().iter().all(|a| is_expr(a) && yes(a, Predicate::extended_real))
}

/// Whether `e` is a function continuous (or with jumps only, and bounded) on
/// bounded sets of the real line, all its arguments real: `sin`, `cos`,
/// `atan`, `tanh`, `erf`, `Si`, the Fresnel integrals, `frac`, `floor`,
/// `ceiling`, `Abs`, `sign` (`_continuous_on_the_line`).
fn continuous_on_the_line(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Function(
            Function::Sin
                | Function::Cos
                | Function::Sinc
                | Function::Atan
                | Function::Tanh
                | Function::Erf
                | Function::Si
                | Function::FresnelS
                | Function::FresnelC
                | Function::Frac
                | Function::Floor
                | Function::Ceiling
                | Function::Abs
                | Function::Sign
        )
    ) && real_arguments(e)
}

/// A function of `e` which oscillates at `x = oo` ([`growth`]) where its
/// zeros or its growth may change the limit, or which has no known growth;
/// `None` when there is none. [`mrv`] takes an oscillating function as a
/// function of the class of its argument, right in a polynomial in it only:
/// `exp(-x)/sin(x)`, `exp(-x)/besselj(0, x)`, `exp(-x)/(x - floor(x))` and
/// `exp(-x)/(Si(x) - pi/2)` had the limit 0 (they have none), and `x**sin(x)`
/// took minutes.
///
/// An oscillating function is accepted where only sums, products and powers
/// with nonnegative integer exponents are above it (a polynomial position),
/// and in an argument `A` of another function or power (`log(A)`,
/// `A**(1/x)`) when it is bounded and `A` is a polynomial in such functions
/// whose part free of them, `A0`, dominates every other term: `t*B/A0` tends
/// to 0 for each term ([`dominated`]). Then `A = A0*(1 + o(1))` uniformly, and
/// the expansion of the outer function in `A` is that of a function of the
/// Hardy field: `fibonacci(n)**(1/n)`, with `fibonacci(n)` written
/// `(GoldenRatio**n - cos(pi*n)/GoldenRatio**n)/sqrt(5)`, has the limit
/// `GoldenRatio` (`_oscillation_off_polynomials`).
fn oscillation_off_polynomials(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !has_any(e, &|node| is_application(node) && !is_exp_or_log(node) && node.has(x)) {
        return Ok(None);
    }
    let mut top: Vec<Basic> = Vec::new();
    scan_oscillations(e, &mut top, 0, x)
}

/// The function looked for in `node`, at a polynomial position of the current
/// block, inside `depth` blocks; the oscillating functions met there are
/// collected (`scan` of `_oscillation_off_polynomials`).
fn scan_oscillations(node: &Basic, oscillating: &mut Vec<Basic>, depth: usize, x: &Basic) -> PolyResult<Option<Basic>> {
    if !node.has(x) {
        return Ok(None);
    }
    if node.is_add() || node.is_mul() {
        for a in node.args() {
            if let Some(found) = scan_oscillations(a, oscillating, depth, x)? {
                return Ok(Some(found));
            }
        }
        return Ok(None);
    }
    if node.is_pow() {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let whole: bool =
            yes(exponent, Predicate::integer) && yes(exponent, Predicate::nonnegative) && !exponent.has(x);
        let found: Option<Basic> = if whole {
            scan_oscillations(base, oscillating, depth, x)?
        } else {
            let ranged: Ranged = if exponent.has(x) { Ranged::None } else { Ranged::Away };
            scan_block(base, depth, ranged, x)?
        };
        return match found {
            Some(found) => Ok(Some(found)),
            None => scan_block(exponent, depth, Ranged::None, x),
        };
    }
    if is_application(node) && !is_exp_or_log(node) {
        match growth(node, x)? {
            Some(Growth::Refused) => return Ok(Some(node.clone())),
            Some(Growth::Oscillating) if is_expr(node) => oscillating.push(node.clone()),
            _ => {}
        }
    }
    let ranged: Ranged = if node.is_function(Function::Exp) {
        Ranged::Bounded
    } else if is_application(node) {
        Ranged::Away
    } else {
        Ranged::None
    };
    for argument in node.args() {
        if let Some(found) = scan_block(argument, depth, ranged, x)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// The function looked for in `a`, at a position which is not polynomial,
/// inside `depth` blocks; `ranged`: the range which will do when `a` is not
/// dominated (`block` of `_oscillation_off_polynomials`).
fn scan_block(a: &Basic, depth: usize, ranged: Ranged, x: &Basic) -> PolyResult<Option<Basic>> {
    if !a.has(x) {
        return Ok(None);
    }
    let mut oscillating: Vec<Basic> = Vec::new();
    if let Some(found) = scan_oscillations(a, &mut oscillating, depth + 1, x)? {
        return Ok(Some(found));
    }
    if oscillating.is_empty() || !is_expr(a) {
        return Ok(None);
    }
    if depth > 0 {
        // (in a block in a block: log(1 + sin(x)/x) is dominated by 1 and is sin(x)/x, which vanishes, in a
        // denominator)
        return Ok(Some(oscillating.swap_remove(0)));
    }
    for node in &oscillating {
        if !bounded_oscillation(node, x)? {
            return Ok(Some(node.clone()));
        }
    }
    if dominated(a, &oscillating, x)? {
        return Ok(None);
    }
    if ranged != Ranged::None && away_from_zero(a, &oscillating, x, ranged == Ranged::Away)? {
        return Ok(None);
    }
    Ok(Some(oscillating.swap_remove(0)))
}

/// Whether `e` is `g/sin(h)**k` (or with `cos`), `k` a positive odd integer,
/// `h` real and going to an infinity, `g` free of oscillating functions but
/// positive powers of `cos(h)` (of `sin(h)`), and not zero: near every zero of
/// `sin(h)`, where it changes sign, `e` goes to `oo` on one side and to `-oo`
/// on the other (`g` has a sign there, being of a Hardy field), and the limit
/// is `AccumBounds(-oo, oo)` (`exp(-x)/sin(x)`, `x/sin(x)`,
/// `exp(x)/sin(exp(x))`, all of them `AccumBounds(-oo, oo)` in SymPy's
/// `limit`) (`_over_a_sine`).
fn over_a_sine(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let is_sine = |f: &Basic| f.is_function(Function::Sin) || f.is_function(Function::Cos);
    let mut sines: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in factors_of(e) {
        let odd_pole: bool = factor.is_pow()
            && is_sine(&factor.args()[0])
            && factor.args()[1]
                .as_rational()
                .is_some_and(|k| k.is_int() && *k < rat(0, 1) && !(k / rat(2, 1)).is_int());
        if odd_pole {
            sines.push(factor.args()[0].clone());
        } else {
            rest.push(factor);
        }
    }
    let [sine] = sines.as_slice() else {
        return Ok(false);
    };
    let argument: &Basic = &sine.args()[0];
    if !yes(argument, Predicate::extended_real)
        || !matches!(
            limit_kind(limit_of_argument(argument, x)?.as_ref())?.0,
            Kind::Plus | Kind::Minus
        )
    {
        return Ok(false);
    }
    // (a positive power of the other function of the same argument is 1 or -1 at the zeros of the sine:
    // sin(pi*x)*gamma(x + 1)/(cos(pi*x)*gamma(x + 1/2)), the reflection of gamma(1/2 - x)/gamma(-x))
    let other: Function = if sine.is_function(Function::Sin) {
        Function::Cos
    } else {
        Function::Sin
    };
    let is_other = |f: &Basic| f.is_function(other) && f.args()[0] == *argument;
    rest.retain(|factor| {
        !is_other(factor)
            && !(factor.is_pow()
                && is_other(&factor.args()[0])
                && factor.args()[1]
                    .as_rational()
                    .is_some_and(|k| k.is_int() && *k > rat(0, 1)))
    });
    let g: Basic = crate::core::mul::mul(&rest)?;
    // (not hyper((1,), (1/2, 3/2), -x), whose waves could cancel the zeros of the sine)
    Ok(of_a_hardy_field(&g, x)? && vanishes(&g, x)? == Some(false))
}

/// Whether `g` is built of sums, products, powers, exponentials, logarithms
/// and functions which vary as powers of their arguments ([`growth`]) or whose
/// arguments have finite limits: a function of a Hardy field, which has a sign
/// for `x` large enough when it is not zero (`_of_a_hardy_field`).
fn of_a_hardy_field(g: &Basic, x: &Basic) -> PolyResult<bool> {
    for node in g.preorder() {
        if !node.has(x) || node.is_add() || node.is_mul() || node.is_pow() || node.is_symbol() || is_exp_or_log(&node) {
            continue;
        }
        if !is_application(&node) || !matches!(growth(&node, x)?, None | Some(Growth::Power)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the oscillating function `e` ([`growth`]) is bounded at `x = oo`:
/// `sin`, `cos`, `frac`, `Mod` with a modulus free of `x`, `Si`, the Fresnel
/// integrals of a real argument; `Ci`, the Bessel and Hankel functions of an
/// argument going to an infinity of the real line (DLMF 6.12, 10.17.3 -
/// 10.17.6), the Airy functions at `-oo` (DLMF 9.7.9, 9.7.11), the symbols of
/// Legendre, Jacobi and Kronecker and `mobius` (values in `{-1, 0, 1}`). Not
/// `floor`, `besselj` of a bounded argument which may be a pole, or `totient`
/// (`_bounded_oscillation`).
fn bounded_oscillation(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let args: &[Basic] = e.args();
    let (Some(last), Head::Function(f)) = (args.last(), e.head()) else {
        return Ok(false);
    };
    let real = |a: &Basic| yes(a, Predicate::extended_real);
    match f {
        Function::Sin
        | Function::Cos
        | Function::Sinc
        | Function::Frac
        | Function::Si
        | Function::FresnelS
        | Function::FresnelC => return Ok(real(&args[0])),
        Function::Mod => {
            return Ok(args.len() == 2
                && !args[1].has(x)
                && is(&args[1], Predicate::zero) == Some(false)
                && real(&args[0])
                && real(&args[1]));
        }
        Function::Mobius
        | Function::LegendreSymbol
        | Function::JacobiSymbol
        | Function::KroneckerSymbol
        | Function::KroneckerDelta => return Ok(true),
        _ => {}
    }
    let kind: Kind = limit_kind(limit_of_argument(last, x)?.as_ref())?.0;
    Ok(match f {
        Function::Ci
        | Function::BesselJ
        | Function::BesselY
        | Function::Hankel1
        | Function::Hankel2
        | Function::SphericalJ
        | Function::SphericalY
        | Function::SphericalHankel1
        | Function::SphericalHankel2 => {
            matches!(kind, Kind::Plus | Kind::Minus) && args[..args.len() - 1].iter().all(|a| !a.has(x))
        }
        Function::AiryAi | Function::AiryBi => kind == Kind::Minus,
        _ => false,
    })
}

/// A polynomial in oscillating functions ([`polynomial_in`]).
struct InOscillations {
    /// The functions and the dummies standing for them.
    stand_ins: Vec<(Basic, Basic)>,
    /// The part free of them.
    a0: Basic,
    /// The other terms: the coefficient free of them, the monomial in the
    /// dummies.
    pairs: Vec<(Basic, Basic)>,
}

/// `a` as a polynomial in the functions `oscillating`: the dummies standing
/// for them, the part free of them, `a0`, and the other terms as pairs
/// (coefficient free of them, monomial in the dummies); `None` when `a0` is
/// not of a Hardy field or there are more than 64 terms (`_polynomial_in`).
fn polynomial_in(a: &Basic, oscillating: &[Basic], x: &Basic) -> PolyResult<Option<InOscillations>> {
    let mut stand_ins: Vec<(Basic, Basic)> = Vec::new();
    for node in oscillating {
        if !stand_ins.iter().any(|(known, _)| known == node) {
            stand_ins.push((node.clone(), Dummy::new("t", &[]).0));
        }
    }
    let forth: HashMap<Basic, Basic> = stand_ins.iter().cloned().collect();
    let replaced: Basic = a.xreplace(&forth);
    let zeros: HashMap<Basic, Basic> = stand_ins.iter().map(|(_, t)| (t.clone(), Basic::zero())).collect();
    let a0: Basic = replaced.xreplace(&zeros);
    let depends = |e: &Basic| stand_ins.iter().any(|(_, t)| e.has(t));
    if !is_expr(&replaced) || !is_expr(&a0) || depends(&a0) || !of_a_hardy_field(&a0, x)? {
        return Ok(None);
    }
    let others: Basic = crate::core::function::expand_method(&add2(&replaced, &neg(&a0)?)?)?;
    let terms: Vec<Basic> = crate::core::expr::terms_of(&others);
    if terms.len() > 64 {
        return Ok(None);
    }
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for term in &terms {
        let (moving, free): (Vec<Basic>, Vec<Basic>) = factors_of(term).into_iter().partition(|f| depends(f));
        pairs.push((crate::core::mul::mul(&free)?, crate::core::mul::mul(&moving)?));
    }
    Ok(Some(InOscillations { stand_ins, a0, pairs }))
}

/// Whether `a`, a polynomial in the functions `oscillating`, all of them
/// `sin`, `cos` or `frac` (of known ranges), is bounded and (`away`) bounded
/// away from 0 at `x = oo`: its part free of them and their coefficients have
/// finite limits, and the polynomial of those limits on the ranges, in
/// interval arithmetic, does not contain 0 (`2 + sin(x)`; `exp(-x)/(2 +
/// sin(x))` has the limit 0; `exp(sin(x))` is bounded and positive)
/// (`_away_from_zero`).
fn away_from_zero(a: &Basic, oscillating: &[Basic], x: &Basic, away: bool) -> PolyResult<bool> {
    use crate::core::accumbounds::{ab_mul, bounds_node, is_bounds};
    let Some(split) = polynomial_in(a, oscillating, x)? else {
        return Ok(false);
    };
    let mut ranges: HashMap<Basic, Basic> = HashMap::new();
    for (node, t) in &split.stand_ins {
        let range: Basic = if node.is_function(Function::Sin) || node.is_function(Function::Cos) {
            bounds_node(&Basic::negative_one(), &Basic::one())
        } else if node.is_function(Function::Frac) {
            bounds_node(&Basic::zero(), &Basic::one())
        } else {
            return Ok(false);
        };
        ranges.insert(t.clone(), range);
    }
    let sum = || -> PolyResult<Option<Basic>> {
        let mut total: Basic = limitinf(&split.a0, x)?;
        if !yes(&total, Predicate::finite) {
            return Ok(None);
        }
        for (coefficient, monomial) in &split.pairs {
            let c: Basic = limitinf(coefficient, x)?;
            if !yes(&c, Predicate::finite) {
                return Ok(None);
            }
            let over: Basic = monomial.xreplace(&ranges);
            let product: Basic = if is_bounds(&over) {
                ab_mul(&over, &c)?
            } else if is_bounds(&c) {
                ab_mul(&c, &over)?
            } else {
                mul2(&c, &over)?
            };
            total = add2(&total, &product)?;
        }
        Ok(Some(total))
    };
    let Some(total) = soft(sum())?.flatten() else {
        return Ok(false);
    };
    if split.stand_ins.iter().any(|(_, t)| total.has(t)) {
        return Ok(false);
    }
    if is_bounds(&total) {
        let (lowest, highest) = (&total.args()[0], &total.args()[1]);
        return Ok(if away {
            yes(lowest, Predicate::extended_positive) || yes(highest, Predicate::extended_negative)
        } else {
            yes(lowest, Predicate::finite) && yes(highest, Predicate::finite)
        });
    }
    Ok(yes(&total, Predicate::finite) && (!away || is(&total, Predicate::zero) == Some(false)))
}

/// Whether `a`, a polynomial in the bounded functions `oscillating`, is
/// `a0*(1 + o(1))` at `x = oo`, `a0` its part free of them: every term
/// `B*t1**k1*...` of the rest has `limitinf(B/a0) = 0` (the functions are
/// bounded, so the terms are uniformly `o(a0)`). `false` when `a0` is 0, a
/// limit is not 0 or is not found, or the rest has more than 64 terms
/// (`_dominated`).
fn dominated(a: &Basic, oscillating: &[Basic], x: &Basic) -> PolyResult<bool> {
    let Some(split) = polynomial_in(a, oscillating, x)? else {
        return Ok(false);
    };
    if vanishes(&split.a0, x)? != Some(false) {
        return Ok(false);
    }
    for (coefficient, _) in &split.pairs {
        let found: PolyResult<Basic> = div(coefficient, &split.a0)
            .and_then(|q| crate::polys::polytools::cancel(&q, &[]))
            .and_then(|q| limitinf(&q, x));
        match soft(found)? {
            Some(found) if is_number(&found, 0) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// The mrv set of `e` and `e` with its elements replaced by their
/// dummies (`mrv`).
pub(crate) fn mrv(e: &Basic, x: &Basic) -> PolyResult<(SubsSet, Basic)> {
    let e: Basic = crate::simplify::powsimp::powsimp(
        e,
        true,
        crate::simplify::powsimp::Combine::Exp,
        false,
        &crate::simplify::powsimp::count_ops,
    )?;
    if !e.has(x) {
        return Ok((SubsSet::default(), e));
    }
    if e == *x {
        let mut s = SubsSet::default();
        let v: Basic = s.get(x);
        return Ok((s, v));
    }
    if e.is_mul() || e.is_add() {
        let (i, d) = crate::core::expr::as_independent(&e, x, e.is_add())?;
        if (e.is_add() && !d.is_add()) || (e.is_mul() && !d.is_mul()) {
            let (s, expr) = mrv(&d, x)?;
            return Ok((s, rebuild_assoc(&e, &[i, expr])?));
        }
        let (a, b) = as_two_terms(&d);
        let (s1, e1) = mrv(&a, x)?;
        let (s2, e2) = mrv(&b, x)?;
        return mrv_max1(&s1, &s2, &rebuild_assoc(&e, &[i, e1, e2])?, x);
    }
    if e.is_pow() && !is_exp(&e) {
        let mut ep: Basic = Basic::one();
        let mut b1: Basic = e.clone();
        let mut cur: Basic = e.clone();
        while cur.is_pow() {
            b1 = cur.args()[0].clone();
            ep = mul2(&ep, &cur.args()[1])?;
            cur = b1.clone();
        }
        if is_number(&b1, 1) {
            return Ok((SubsSet::default(), b1));
        }
        if ep.has(x) {
            return mrv(&exp(&mul2(&ep, &log(&b1)?)?)?, x);
        }
        let (s, expr) = mrv(&b1, x)?;
        return Ok((s, pow(&expr, &ep)?));
    }
    if matches!(e.head(), Head::Function(Function::Log)) {
        let (s, expr) = mrv(&e.args()[0], x)?;
        return Ok((s, log(&expr)?));
    }
    if is_exp(&e) {
        let ex: Basic = exponent(&e)?;
        if matches!(ex.head(), Head::Function(Function::Log)) {
            return mrv(&ex.args()[0], x);
        }
        let li: Basic = limitinf(&ex, x)?;
        if factors_of(&li).iter().any(|f| yes(f, Predicate::infinite)) {
            let mut s1 = SubsSet::default();
            let e1v: Basic = s1.get(&e);
            let (s2, e2) = mrv(&ex, x)?;
            let (mut su, _) = s1.union(&s2, None);
            let ee2: Basic = exp(&e2)?;
            su.set_rewrite(e1v.clone(), ee2.clone());
            return mrv_max3(&s1, &e1v, &s2, &ee2, &su, &e1v, x);
        }
        let (s, expr) = mrv(&ex, x)?;
        return Ok((s, exp(&expr)?));
    }
    if matches!(e.head(), Head::Undefined(_)) {
        return Err(value_error(
            "MRV set computation for UndefinedFunction is not allowed".to_string(),
        ));
    }
    if matches!(e.head(), Head::Function(_)) {
        if grows_beyond_its_argument(&e, x)?
            || crate::functions::special::tractable::unbounded_order(&e, x)?
            || off_its_asymptotics(&e, x)?
        {
            // (limitinf refuses every function which is not known to vary as a power of its argument,
            // oscillation_off_polynomials, before mrv; aseries, which calls mrv directly, these only)
            return Err(PolyError::Pole(format!("{} varies faster than its argument", e)));
        }
        let found: Vec<(SubsSet, Basic)> = e.args().iter().map(|a| mrv(a, x)).collect::<PolyResult<_>>()?;
        let nonempty: Vec<&SubsSet> = found.iter().filter(|(s, _)| !s.is_empty()).map(|(s, _)| s).collect();
        if nonempty.len() > 1 {
            return mrv_of_several_arguments(&e, x);
        }
        if nonempty.len() != 1 {
            return Err(several_variables());
        }
        let s: SubsSet = nonempty[0].clone();
        let ss = SubsSet::default();
        let args: Vec<Basic> = found.iter().map(|(_, r)| ss.do_subs(r)).collect();
        return Ok((s, crate::core::function::rebuild_evaluated(&e, args)?));
    }
    if matches!(e.head(), Head::Hyper | Head::MeijerG | Head::FoxH | Head::Piecewise) {
        // a function of SymPy which is not an application of the core: its
        // arguments which are not expressions (the parameter tuples) are
        // free of x and kept
        let is_expression =
            |a: &Basic| !(crate::core::logic::is_boolean(a) || matches!(a.head(), Head::Tuple | Head::ExprCondPair));
        let mut found: Vec<(SubsSet, Basic)> = Vec::new();
        for argument in e.args() {
            if is_expression(argument) {
                // not SymPy's: a hypergeometric function of an unbounded
                // argument is no function of the comparability class of its
                // argument (hyper((1,), (2,), x) grows as exp(x)/x)
                if argument.has(x)
                    && matches!(e.head(), Head::Hyper | Head::MeijerG)
                    && is(&limitinf(argument, x)?, Predicate::finite) != Some(true)
                {
                    return Err(PolyError::NotImplemented(format!(
                        "Don't know how to calculate the mrv of '{}'",
                        e
                    )));
                }
                found.push(mrv(argument, x)?);
            } else if argument.has(x) {
                return Err(PolyError::NotImplemented(format!(
                    "Don't know how to calculate the mrv of '{}'",
                    e
                )));
            } else {
                found.push((SubsSet::default(), argument.clone()));
            }
        }
        let nonempty: Vec<&SubsSet> = found.iter().filter(|(s, _)| !s.is_empty()).map(|(s, _)| s).collect();
        if nonempty.len() != 1 {
            return Err(several_variables());
        }
        let s: SubsSet = nonempty[0].clone();
        let ss = SubsSet::default();
        let args: Vec<Basic> = found
            .iter()
            .map(|(_, r)| if is_expression(r) { ss.do_subs(r) } else { r.clone() })
            .collect();
        return Ok((s, crate::core::function::rebuild_evaluated(&e, args)?));
    }
    if matches!(e.head(), Head::Derivative) {
        return Err(PolyError::NotImplemented(
            "MRV set computation for derivatives not implemented yet.".to_string(),
        ));
    }
    // neither an Application nor a Function in Python: SymPy's last case
    Err(PolyError::NotImplemented(format!(
        "Don't know how to calculate the mrv of '{}'",
        e
    )))
}

fn several_variables() -> PolyError {
    PolyError::NotImplemented("MRV set computation for functions in several variables not implemented.".to_string())
}

/// The mrv set of a function with several arguments which depend on `x`,
/// through its form in functions of one argument (sympy/sympy#30641:
/// `exp(x)*erf2(exp(-x), 2*exp(-x))` is `exp(x)*(erf(2*exp(-x)) -
/// erf(exp(-x)))`). Not the maximum of the sets of the arguments in general:
/// the series of a function in several moving arguments is not always right
/// (that of `lowergamma(x, x)` gave the limit 0 to `lowergamma(x,
/// x)/gamma(x)`, which is 1/2) (`_mrv_of_several_arguments`).
fn mrv_of_several_arguments(e: &Basic, x: &Basic) -> PolyResult<(SubsSet, Basic)> {
    use crate::functions::special::error_functions::erf;
    use crate::functions::special::gamma_functions::gamma;
    if let [a, b] = e.args() {
        let form: Option<Basic> = if e.is_function(Function::Erf2) {
            Some(sub(&erf(b)?, &erf(a)?)?)
        } else if e.is_function(Function::Beta) {
            Some(div(&mul2(&gamma(a)?, &gamma(b)?)?, &gamma(&add2(a, b)?)?)?)
        } else {
            None
        };
        if let Some(form) = form {
            // (the form in its tractable functions, as limitinf writes the expression: gamma(x)**2/gamma(2*x), whose
            // gamma functions were of the class of x, made the limit of beta(x, x)*4**x*sqrt(x) at oo oo, not
            // 2*sqrt(pi))
            return mrv(&rewrite_tractable_at(&form, Some(x), false)?, x);
        }
    }
    Err(several_variables())
}

/// `f` with each `log(w**k*r)`, `k` a number, written `k*logw + log(r)`: `w**k`
/// is positive, so that the rule of the logarithm of a product holds whatever
/// `r` is, and `logw` is `log(w)` in the variable of the limit. The series takes
/// `logx` for `log(w)` only where `log(w)` stands by itself; in `log((w +
/// 1)/w)` the logarithm of `w` stayed, and the limit in `w` of an exponent
/// which had it took the variable for a constant, `x + log(w)/w` for `-oo`,
/// where `log(w) = -x` makes it 0: the limit of `-x + (x + 1)**(x +
/// 1)*exp(-1)/x**x` at `oo` was `oo`, and it is 1/2 (`_logarithms_of_w_apart`).
fn logarithms_of_w_apart(f: &Basic, w: &Basic, logw: &Basic) -> R {
    let apart = |e: &Basic| -> PolyResult<(Basic, Vec<Basic>)> {
        let mut k: Basic = Basic::zero();
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors_of(e) {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            if base == *w && exponent.is_number_class() && yes(&exponent, Predicate::extended_real) {
                k = add2(&k, &exponent)?;
            } else {
                rest.push(factor);
            }
        }
        Ok((k, rest))
    };
    let query = |t: &Basic| t.is_function(Function::Log) && t.args()[0].has(w);
    let split = |t: &Basic| -> R {
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&t.args()[0])?;
        let (kn, rn) = apart(&numerator)?;
        let (kd, rd) = apart(&denominator)?;
        let k: Basic = sub(&kn, &kd)?;
        if is_number(&k, 0) {
            return Ok(t.clone());
        }
        let rest: Basic = div(&crate::core::mul::mul(&rn)?, &crate::core::mul::mul(&rd)?)?;
        add2(&mul2(&k, logw)?, &log(&rest)?)
    };
    let found: Basic = crate::core::function::replace_where(f, &query, &split)?;
    Ok(if is_expr(&found) { found } else { f.clone() })
}

/// `f` with each `exp(a*s + r)`, `logw = c*s` for a symbol `s` and `r` free of
/// `s`, written `w**(a/c)*exp(r)`: the power of `w` which the exponential hides.
/// The series takes `s` for a constant, so that `exp(s + 1 - log(w + 1)/w)` with
/// `logw = -s`, which is of the order of `1/w`, counted as of the order of 1 in
/// `-w*exp(s + 1 - log(w + 1)/w) + w + 1`, and the terms which cancel were not
/// seen (the limit of `-x + (x + 1)**(x + 1)*exp(-1)/x**x` at `oo` was `oo`; it
/// is 1/2) (`_exponentials_of_logw_apart`).
fn exponentials_of_logw_apart(f: &Basic, w: &Basic, logw: &Basic) -> R {
    let (c, s) = crate::core::expr::as_coeff_mul(logw);
    if !s.is_symbol() || is(&c, Predicate::zero) != Some(false) || !c.is_rational_class() {
        return Ok(f.clone());
    }
    let query = |t: &Basic| t.is_function(Function::Exp) && t.has(&s) && t.has(w);
    let split = |t: &Basic| -> R {
        let q: Basic = crate::core::function::expand_method(&t.args()[0])?;
        if !q.has(&s) {
            return Ok(t.clone());
        }
        let (r, a) = crate::core::expr::as_independent(&q, &s, true)?;
        let a: Basic = crate::polys::polytools::cancel(&div(&a, &s)?, &[])?;
        if !a.free_symbols().is_empty() || !a.is_rational_class() || r.has(&s) || !plain_at_zero(&r, w)? {
            return Ok(t.clone());
        }
        mul2(&pow(w, &div(&a, &c)?)?, &exp(&r)?)
    };
    let found: Basic = crate::core::function::replace_where(f, &query, &split)?;
    Ok(if is_expr(&found) { found } else { f.clone() })
}

/// Whether every function of `w` in `r` has an argument finite at `w = 0`
/// (`log(w + 1)`, not `digamma(1/w)`): `r` has then no power of `w` hidden in a
/// function of `log(w)`. With `exp(-x + exp(digamma(digamma(1/w))))`, `log(w) =
/// -x`, written `w*exp(exp(digamma(digamma(1/w))))`, the exponential, of the
/// order of `1/w`, was a coefficient of `w` in the series, and the limit of
/// `(2*x*sqrt(E) - 2*E*exp(exp(digamma(digamma(x)))) - E)/x` at `oo` was
/// `2*sqrt(E)`, not 0 (`_plain_at_zero`).
fn plain_at_zero(r: &Basic, w: &Basic) -> PolyResult<bool> {
    for node in r.preorder() {
        if !is_application(&node) || !node.has(w) {
            continue;
        }
        for argument in node.args() {
            if is_expr(argument) && argument.has(w) {
                let at: Basic = subs(argument, w, &Basic::zero())?;
                if !is_expr(&at) || !yes(&at, Predicate::finite) {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// `f` with each power `(w**k*r)**e` with a symbolic exponent written
/// `w**(k*e)*r**e` when `r` is finite and not zero at `w = 0` (generically,
/// for the parameters in it): `w > 0` and a real `k` make `w**k` positive,
/// and the product rule of the powers holds with a positive factor whatever
/// `r` is. Without it `w**(q + 1)*(1/(w*(3 - 2*w)))**(q + 1)` had no leading
/// term (sympy/sympy#5172, the case `c > 1`); with `r` required positive at 0
/// the case of a parameter of unknown sign, `r = 2/(s + 1)`, had none either
/// (`_powers_of_w_apart`).
fn powers_of_w_apart(f: &Basic, w: &Basic) -> R {
    let apart = |e: &Basic| -> PolyResult<(Basic, Vec<Basic>)> {
        let mut k: Basic = Basic::zero();
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors_of(e) {
            let (base, exponent) = crate::core::expr::as_base_exp(&factor)?;
            if base == *w && exponent.is_number_class() {
                k = add2(&k, &exponent)?;
            } else {
                rest.push(factor);
            }
        }
        Ok((k, rest))
    };
    let query = |t: &Basic| t.is_pow() && t.args()[0].has(w) && !t.args()[1].free_symbols().is_empty();
    let split = |t: &Basic| -> R {
        let (base, exponent) = (&t.args()[0], &t.args()[1]);
        if exponent.has(w) {
            return Ok(t.clone());
        }
        let (numerator, denominator) = crate::core::expr::as_numer_denom(base)?;
        let (kn, rn) = apart(&numerator)?;
        let (kd, rd) = apart(&denominator)?;
        let k: Basic = sub(&kn, &kd)?;
        if is_number(&k, 0) {
            return Ok(t.clone());
        }
        let rest: Basic = div(&crate::core::mul::mul(&rn)?, &crate::core::mul::mul(&rd)?)?;
        let at: Basic = subs(&rest, w, &Basic::zero())?;
        if !is_expr(&at)
            || is(&at, Predicate::finite) == Some(false)
            || yes(&at, Predicate::zero)
            || has_any(&at, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
        {
            return Ok(t.clone());
        }
        mul2(&pow(w, &mul2(&k, exponent)?)?, &pow(&rest, exponent)?)
    };
    let found: Basic = crate::core::function::replace_where(f, &query, &split)?;
    if !is_expr(&found) || found == *f {
        return Ok(f.clone());
    }
    // the powers of w multiplied out (w**(q + 1)*(w**(-q - 1)*a + w**(-q - 1)*b) is a + b)
    crate::simplify::powsimp::powsimp(
        &crate::core::function::expand_mul(&found, true)?,
        false,
        crate::simplify::powsimp::Combine::Exp,
        false,
        &crate::simplify::powsimp::count_ops,
    )
}

fn mrv_max3(
    f: &SubsSet,
    expsf: &Basic,
    g: &SubsSet,
    expsg: &Basic,
    union: &SubsSet,
    expsboth: &Basic,
    x: &Basic,
) -> PolyResult<(SubsSet, Basic)> {
    if f.is_empty() {
        return Ok((g.clone(), expsg.clone()));
    }
    if g.is_empty() {
        return Ok((f.clone(), expsf.clone()));
    }
    if f.meets(g) {
        return Ok((union.clone(), expsboth.clone()));
    }
    match compare(&f.items[0].0, &g.items[0].0, x)? {
        '>' => Ok((f.clone(), expsf.clone())),
        '<' => Ok((g.clone(), expsg.clone())),
        _ => Ok((union.clone(), expsboth.clone())),
    }
}

fn mrv_max1(f: &SubsSet, g: &SubsSet, exps: &Basic, x: &Basic) -> PolyResult<(SubsSet, Basic)> {
    let (u, b) = f.union(g, Some(exps.clone()));
    let b: Basic = b.ok_or_else(|| value_error("the union lost the expression".to_string()))?;
    mrv_max3(f, &g.do_subs(exps), g, &f.do_subs(exps), &u, &b, x)
}

/// `found`, the sign of the constant `e`, as a number where it did not
/// evaluate: `sign(I*(log(1 - 2*I) - log(1 + 2*I)))`, that of `atan(2)` in
/// logarithms, by which `limit(exp(-x*atan(2)), x, oo)` raised
/// NotImplementedError (in SymPy too). The imaginary part must be 0 or
/// cancel to 400 bits (`_sign_of_constant`).
fn sign_of_constant(e: &Basic, found: Basic) -> R {
    use crate::core::evalf::{numeric_value, parts as real_and_imaginary, real_rat, Real};
    if !has_any(&found, &|n| n.is_function(Function::Sign))
        || !e.free_symbols().is_empty()
        || !crate::core::assumptions::is_number(e)
    {
        return Ok(found);
    }
    let (real, imaginary) = crate::functions::elementary::complexes::real_imag_parts(e)?;
    if has_parts(&real)
        || has_parts(&imaginary)
        || !(yes(&imaginary, Predicate::zero) || hidden_zero(&imaginary)?)
        || yes(&real, Predicate::zero)
        || hidden_zero(&real)?
    {
        return Ok(found);
    }
    let Some(value) = numeric_value(&real, 120) else {
        return Ok(found);
    };
    let (re_part, im_part) = real_and_imaginary(&value);
    // (the squares of the moduli are compared: 1e-25)
    let square: Real = &re_part * &re_part + &im_part * &im_part;
    let tolerance: Rat = Rat::from(Int::ONE) / Rat::from(Int::from(10u8).pow(50));
    if square < real_rat(&tolerance, 120) {
        return Ok(found);
    }
    Ok(if re_part > Real::ZERO {
        Basic::one()
    } else {
        Basic::negative_one()
    })
}

/// The errors `NotImplementedError` and `PoleError` as `None`.
fn unsettled<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(err) if caught(&err, false, true, true) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Whether `exp(exponent)` is known not to be a positive number for `x`
/// large enough: the exponent has an imaginary part which depends on `x`
/// (`_turns`).
fn turns(exponent: &Basic, x: &Basic) -> PolyResult<bool> {
    if yes(exponent, Predicate::extended_real) {
        return Ok(false);
    }
    let p: Basic = if yes(x, Predicate::positive) {
        x.clone()
    } else {
        Dummy::new("p", &[(Predicate::positive, true)]).0
    };
    let (_, mut imaginary) = crate::functions::elementary::complexes::real_imag_parts(&subs(exponent, x, &p)?)?;
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in imaginary.atoms(Some(&|n: &Basic| n.is_function(Function::Arg))) {
        // (the logarithm of a real function: its sign near infinity)
        let w: &Basic = &node.args()[0];
        if w.has(&p) && yes(w, Predicate::extended_real) {
            let Some(side) = unsettled(gsign(w, &p))? else {
                return Ok(false);
            };
            let value: Basic = if is_number(&side, 1) {
                Basic::zero()
            } else if is_number(&side, -1) {
                Basic::pi()
            } else {
                return Ok(false);
            };
            rules.insert(node, value);
        }
    }
    if !rules.is_empty() {
        imaginary = crate::core::function::xreplace_evaluated(&imaginary, &rules)?;
    }
    if has_parts(&imaginary) || yes(&imaginary, Predicate::zero) {
        return Ok(false);
    }
    if !imaginary.has(&p) {
        // (exp(x + I) has the argument 1)
        return Ok(crate::core::assumptions::is_number(&imaginary) && is(&imaginary, Predicate::zero) == Some(false));
    }
    // (exp(exp(x) + I/x) comes to the positive axis)
    Ok(unsettled(limitinf(&imaginary, &p))?.is_some_and(|end| !yes(&end, Predicate::zero)))
}

/// The sign of `e` for `x` large enough (`sign`).
pub(crate) fn gsign(e: &Basic, x: &Basic) -> R {
    if yes(e, Predicate::positive) {
        return Ok(Basic::one());
    }
    if yes(e, Predicate::negative) {
        return Ok(Basic::negative_one());
    }
    if yes(e, Predicate::zero) {
        return Ok(Basic::zero());
    }
    if !e.has(x) {
        return sign_of_constant(e, sign_fn(&crate::simplify::simplify::logcombine(e, false)?)?);
    }
    if e == x {
        return Ok(Basic::one());
    }
    if e.is_mul() {
        let (constant, moving) = crate::core::expr::as_independent(e, x, false)?;
        // (the factors without x in one: the sign of I*(log(1 - 2*I) - log(1 + 2*I)) is known, of the factors not)
        let (a, b) = if is_number(&constant, 1) || is_number(&moving, 1) {
            as_two_terms(e)
        } else {
            (constant, moving)
        };
        let sa: Basic = gsign(&a, x)?;
        if is_number(&sa, 0) {
            return Ok(Basic::zero());
        }
        let found: Basic = mul2(&sa, &gsign(&b, x)?)?;
        if has_any(&found, &|n| n.is_function(Function::Sign)) && e.has(&Basic::imaginary_unit()) {
            let expanded: Basic = crate::core::function::expand_method(e)?;
            if *e != expanded {
                // (the leading coefficients of the factors are imaginary constants, that of the product is real)
                let c0: Basic = crate::polys::polytools::factor(&mrv_leadterm(&expanded, x)?.0, &[], false, true)?;
                if c0 != *e {
                    return gsign(&c0, x);
                }
            }
        }
        return Ok(found);
    }
    if is_exp(e) {
        if turns(&exponent(e)?, x)? {
            // not SymPy's, for which every exponential is positive: the limit of exp(x**2 + I*x) at oo was oo
            return Err(PolyError::NotImplemented(format!("{} has no sign", e)));
        }
        return Ok(Basic::one());
    }
    if e.is_pow() {
        let s: Basic = gsign(&e.args()[0], x)?;
        if is_number(&s, 1) {
            return Ok(Basic::one());
        }
        if e.args()[1].is_integer_value() {
            return pow(&s, &e.args()[1]);
        }
    } else if matches!(e.head(), Head::Function(Function::Log)) && yes(&e.args()[0], Predicate::positive) {
        return gsign(&sub(&e.args()[0], &Basic::one())?, x);
    }
    let (c0, _) = mrv_leadterm(e, x)?;
    gsign(&c0, x)
}

thread_local! {
    /// The limits found inside the outermost [`limitinf`] which is running, and how many are running inside one another.
    static LIMITS_AT_INFINITY: std::cell::RefCell<(usize, HashMap<(Basic, Basic), Basic>)> =
        std::cell::RefCell::new((0, HashMap::new()));
}

/// The depth in [`LIMITS_AT_INFINITY`], restored when the limit is left, by an
/// error or an unwinding time limit too; the limits are forgotten with the
/// outermost one (they depend on the settings).
struct AtInfinity(usize);

impl AtInfinity {
    fn enter() -> AtInfinity {
        LIMITS_AT_INFINITY.with(|m| {
            let mut m = m.borrow_mut();
            m.0 += 1;
            AtInfinity(m.0 - 1)
        })
    }
}

impl Drop for AtInfinity {
    fn drop(&mut self) {
        LIMITS_AT_INFINITY.with(|m| {
            let mut m = m.borrow_mut();
            m.0 = self.0;
            if self.0 == 0 {
                m.1.clear();
            }
        });
    }
}

/// The limit of `e` as `x` goes to `oo` (`limitinf`). Python's is cached: the
/// growth of each function asks for the limit of its argument, in which the
/// functions are examined again.
pub(crate) fn limitinf(e: &Basic, x: &Basic) -> R {
    if !e.has(x) {
        return Ok(e.clone());
    }
    let _running: AtInfinity = AtInfinity::enter();
    // (floats of different precisions are equal)
    let key: Option<(Basic, Basic)> = (!has_any(e, &|n| n.is_float())).then(|| (e.clone(), x.clone()));
    if let Some(known) = key
        .as_ref()
        .and_then(|k| LIMITS_AT_INFINITY.with(|m| m.borrow().1.get(k).cloned()))
    {
        return Ok(known);
    }
    let found: Basic = limitinf_of(e, x)?;
    if let Some(key) = key {
        LIMITS_AT_INFINITY.with(|m| m.borrow_mut().1.insert(key, found.clone()));
    }
    Ok(found)
}

/// [`limitinf`] of an expression with `x`.
fn limitinf_of(e: &Basic, x: &Basic) -> R {
    let old: Basic = e.clone();
    let mut e: Basic = bound_apart(e, x)?;
    let mut x: Basic = x.clone();
    if has_any(&e, &is_order) {
        e = crate::core::order::remove_o(&crate::core::function::expand_method(&e)?)?;
    }
    if !yes(&x, Predicate::positive) || yes(&x, Predicate::integer) {
        let p: Basic = Dummy::new("p", &[(Predicate::positive, true)]).0;
        e = subs(&e, &x, &p)?;
        x = p;
    }
    e = without_max_min(&gamma_forms(&e, &x)?, &x)?;
    refuse_an_atan_direction(&e, &x)?;
    let rewritten: Basic = rewrite_tractable_at(&e, Some(&x), false)?;
    e = crate::simplify::powsimp::powdenest(&rewritten, false, false)?;
    if let Some(off) = oscillation_off_polynomials(&e, &x)? {
        if over_a_sine(&e, &x)? {
            return crate::core::accumbounds::accum_bounds(&Basic::negative_oo(), &oo());
        }
        return Err(PolyError::Pole(format!(
            "{} oscillates or varies faster than any power of its argument",
            off
        )));
    }
    let (c0, e0) = if crate::core::accumbounds::is_bounds(&e) {
        let lo = mrv_leadterm(&e.args()[0], &x)?;
        let hi = mrv_leadterm(&e.args()[1], &x)?;
        if lo != hi {
            return Err(PolyError::NotImplemented(String::new()));
        }
        lo
    } else {
        mrv_leadterm(&e, &x)?
    };
    if let Some(off) = oscillation_off_polynomials(&c0, &x)? {
        // (the expansion made a coefficient with an oscillating function in a denominator: exp(-x)*tan(pi/2 +
        // sin(x)/x) has the coefficient -x/sin(x) at w = exp(-x), unbounded; the limit is not 0)
        return Err(PolyError::Pole(format!(
            "{} oscillates in the leading coefficient {}",
            off, c0
        )));
    }
    let sig: Basic = gsign(&e0, &x)?;
    if is_number(&sig, 1) {
        return Ok(Basic::zero());
    }
    if is_number(&sig, -1) {
        if hidden_zero(&c0)? {
            return Err(value_error(format!("The coefficient {} of the leading term is 0", c0)));
        }
        for (key, _) in &mrv(&e, &x)?.0.items {
            if is_exp(key) && turns(&exponent(key)?, &x)? {
                // not SymPy's: the modulus tends to infinity and the argument turns (exp(x**2 + I*x), for which the
                // answer was oo; (-x)**x, whose limit is zoo)
                return Err(PolyError::NotImplemented(format!("the argument of {} has no limit", e)));
            }
        }
        let i: Basic = Basic::imaginary_unit();
        let a: Basic = crate::core::symbol::Wild::new("a", vec![i.clone()], vec![], &[]).0;
        if crate::core::matching::match_pattern(&c0, &mul2(&i, &a)?, &[], false)?.is_some() {
            if c0.has(&x) {
                // not SymPy's, which returned c0*oo with c0 in x: the limit of I*exp(x)*(1 - x) at oo was
                // oo*I*(1 - _p) (sympy/sympy#32055 LG8); the sign of the real factor next to oo
                let s: Basic = gsign(&crate::core::function::expand_method(&div(&c0, &i)?)?, &x)?;
                if !(is_number(&s, 1) || is_number(&s, -1)) {
                    return Err(PolyError::NotImplemented(format!("the sign of {} is not known", c0)));
                }
                return mul2(&mul2(&i, &s)?, &oo());
            }
            return mul2(&c0, &oo());
        }
        let s: Basic = gsign(&c0, &x)?;
        if is_number(&s, 0) {
            return Err(value_error("Leading term should not be 0".to_string()));
        }
        return mul2(&s, &oo());
    }
    if is_number(&sig, 0) {
        let c: Basic = if c0 == old {
            crate::polys::polytools::cancel(&c0, &[])?
        } else {
            c0
        };
        return limitinf(&c, &x);
    }
    Err(value_error(format!("{} could not be evaluated", sig)))
}

/// `UnknownSignError` when the argument of an `atan` in `e` tends to
/// `oo*sign(s)`, `s` a real expression of the parameters of a sign which their
/// assumptions do not decide: the leading term of `atan(a*x)`, `I*log(-I*a)/2 -
/// I*log(I*a)/2`, is `pi/2` or `-pi/2` by the sign of `a` and was not recognised
/// as either, so that the limit of `x*(atan(a*x) - pi/2)` was
/// `oo*sign(I*log(-I*a) - I*log(I*a) - pi)`, wrong for `a > 0`
/// (`gruntz._atan_direction`).
fn refuse_an_atan_direction(e: &Basic, x: &Basic) -> PolyResult<()> {
    for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Atan))) {
        let Some(u) = of_real_parameters(&node, x) else {
            continue;
        };
        let found: Basic = match limitinf(u, x) {
            Ok(found) => found,
            Err(err) if caught(&err, true, true, true) => continue,
            Err(err) => return Err(err),
        };
        if let Some(s) = signed_infinity_of(&found)? {
            return Err(crate::error::unknown_sign(format!(
                "Result depends on the sign of {}",
                s
            )));
        }
    }
    Ok(())
}

/// `e` with the factorials, Catalan numbers and beta functions of an argument
/// with `x` written with the gamma function, which has a tractable form:
/// `factorial(z) = gamma(z + 1)`, `catalan(z) = gamma(2*z + 1)/(gamma(z +
/// 1)*gamma(z + 2))` (DLMF 26.5.1 and the duplication formula 5.5.5, which
/// give SymPy's `4**z*gamma(z + 1/2)/(sqrt(pi)*gamma(z + 2))` off the
/// integers), `beta(a, b) = gamma(a)*gamma(b)/gamma(a + b)` (DLMF 5.12.1);
/// identities of meromorphic functions. (Not SymPy's: the limit of
/// `factorial(x)/(sqrt(2*pi*x)*(x/E)**x)` at `oo` was 0, and is 1.)
/// (`_gamma_forms`)
fn gamma_forms(e: &Basic, x: &Basic) -> R {
    use crate::functions::special::gamma_functions::gamma;
    let is_kind = |node: &Basic| {
        matches!(
            node.head(),
            Head::Function(Function::Factorial | Function::Catalan | Function::Beta)
        )
    };
    if !has_any(e, &|node| is_kind(node) && node.has(x)) {
        return Ok(e.clone());
    }
    let form = |node: &Basic| -> R {
        if !node.has(x) {
            return Ok(node.clone());
        }
        let args: &[Basic] = node.args();
        let one: Basic = Basic::one();
        if node.is_function(Function::Factorial) {
            return gamma(&add2(&args[0], &one)?);
        }
        if node.is_function(Function::Catalan) {
            let (z, two): (&Basic, Basic) = (&args[0], Basic::int(2));
            return div(
                &gamma(&add2(&mul2(&two, z)?, &one)?)?,
                &mul2(&gamma(&add2(z, &one)?)?, &gamma(&add2(z, &two)?)?)?,
            );
        }
        if let [a, b] = args {
            return div(&mul2(&gamma(a)?, &gamma(b)?)?, &gamma(&add2(a, b)?)?);
        }
        Ok(node.clone())
    };
    crate::core::function::replace_where(e, &is_kind, &form)
}

/// `e` with each `Max` or `Min` of arguments with `x` replaced by the
/// argument which is the largest (smallest) for `x` large enough, by the signs
/// of their differences at `oo` (Gruntz's thesis treats `max` and `min` so,
/// chapter 8: `max(x, exp(x))/log(min(exp(-x), exp(-exp(x))))` tends to -1).
/// `NotImplementedError` when a sign is not known (parameters of unknown sign,
/// oscillating differences) (`_without_max_min`).
fn without_max_min(e: &Basic, x: &Basic) -> R {
    let is_kind = |node: &Basic| matches!(node.head(), Head::Function(Function::Max | Function::Min));
    if !has_any(e, &|node| is_kind(node) && node.has(x)) {
        return Ok(e.clone());
    }
    let chosen = |node: &Basic| -> R {
        if !node.has(x) {
            return Ok(node.clone());
        }
        let args: Vec<Basic> = node
            .args()
            .iter()
            .map(|a| without_max_min(a, x))
            .collect::<PolyResult<_>>()?;
        let mut best: Basic = args[0].clone();
        for a in &args[1..] {
            let s: Basic = gsign(&sub(a, &best)?, x)?;
            let (above, below) = (is_number(&s, 1), is_number(&s, -1));
            if !above && !below && !is_number(&s, 0) {
                return Err(PolyError::NotImplemented(format!(
                    "the order of {} and {} at oo is not known",
                    a, best
                )));
            }
            if (above && node.is_function(Function::Max)) || (below && node.is_function(Function::Min)) {
                best = a.clone();
            }
        }
        Ok(best)
    };
    crate::core::function::replace_where(e, &is_kind, &chosen)
}

/// `e` with another variable in the nodes which bind `x`: no exponential is
/// a variable of a derivative (the limit of `x*Subs(Derivative(f(x), x), x,
/// 0)` at 0 raised `TypeError`) (`_bound_apart`).
fn bound_apart(e: &Basic, x: &Basic) -> R {
    use crate::core::traversal::{bound_symbols, rename_bound};
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for node in e.preorder() {
        if bound_symbols(&node).contains(x) && !node.free_symbols().contains(x) {
            let apart: Basic = match x.head() {
                Head::Symbol(d) | Head::Dummy(d, _) => Dummy::new(&d.name, &d.given).0,
                _ => Dummy::new(&x.to_string(), &[]).0,
            };
            let renamed: Basic = rename_bound(&node, &HashMap::from([(x.clone(), apart)]))?;
            rules.insert(node, renamed);
        }
    }
    Ok(if rules.is_empty() {
        e.clone()
    } else {
        e.xreplace(&rules)
    })
}

/// `e` with `x` replaced by `exp(x)`, not where `x` is bound (`_moved_up`).
fn moved_up(e: &Basic, x: &Basic, up: &HashMap<Basic, Basic>) -> R {
    Ok(bound_apart(e, x)?.xreplace(up))
}

fn moveup2(s: &SubsSet, x: &Basic) -> PolyResult<SubsSet> {
    let up: HashMap<Basic, Basic> = [(x.clone(), exp(x)?)].into_iter().collect();
    let mut r = SubsSet::default();
    for (expr, var) in &s.items {
        r.set(moved_up(expr, x, &up)?, var.clone());
    }
    for (var, expr) in &s.rewrites {
        r.set_rewrite(var.clone(), moved_up(expr, x, &up)?);
    }
    Ok(r)
}

/// `e` without its terms which are exactly 0 for every large value of the
/// integer variable `z`: the products with `1/gamma(a)`, `a` an integer
/// which tends to `-oo`, and other factors which are finite (the limit of
/// `gamma(n + 1)/(gamma(k)*gamma(n - k + 2))`, the antidifference of a sum
/// of binomials) (`_without_reciprocal_gammas`).
fn without_reciprocal_gammas(e: &Basic, z: &Basic, z0: &Basic) -> R {
    if !matches!(z0.head(), Head::Infinity | Head::NegativeInfinity) {
        return Ok(e.clone());
    }
    let end = |a: &Basic| -> R {
        // of an argument linear in the variable, whose limit is the sign of its slope
        let slope: Basic = crate::core::function::diff(a, &[(z.clone(), 1)])?;
        if slope.has(z) || !yes(&slope, Predicate::extended_real) {
            return Ok(Basic::nan());
        }
        let ahead: Basic = if matches!(z0.head(), Head::Infinity) {
            slope
        } else {
            neg(&slope)?
        };
        Ok(if yes(&ahead, Predicate::positive) {
            oo()
        } else if yes(&ahead, Predicate::negative) {
            Basic::negative_oo()
        } else {
            Basic::nan()
        })
    };
    let zero = |f: &Basic| -> PolyResult<bool> {
        if !f.is_pow() || !f.args()[0].is_function(Function::Gamma) {
            return Ok(false);
        }
        let argument: &Basic = &f.args()[0].args()[0];
        Ok(yes(&f.args()[1], Predicate::negative)
            && !f.args()[1].has(z)
            && yes(argument, Predicate::integer)
            && matches!(end(argument)?.head(), Head::NegativeInfinity))
    };
    let finite = |f: &Basic| -> PolyResult<bool> {
        for node in f.atoms(Some(&|n: &Basic| {
            matches!(n.head(), Head::Function(_) | Head::Undefined(_))
        })) {
            if !node.has(z) || node.is_function(Function::Exp) {
                continue;
            }
            if !(node.is_function(Function::Gamma) || node.is_function(Function::Log))
                || !matches!(end(&node.args()[0])?.head(), Head::Infinity)
            {
                return Ok(false);
            }
        }
        Ok(!has_infinities(f))
    };
    let mut terms: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(e) {
        let mut vanishing: bool = false;
        let mut others: Vec<Basic> = Vec::new();
        for f in factors_of(&term) {
            if zero(&f)? {
                vanishing = true;
            } else {
                others.push(f);
            }
        }
        let mut dropped: bool = vanishing;
        for f in &others {
            dropped = dropped && finite(f)?;
        }
        if !dropped {
            terms.push(term);
        }
    }
    crate::core::add::add(&terms)
}

/// Whether the assumptions of `z` say something of its sign (`_has_sign`).
fn has_sign(z: &Basic) -> bool {
    [
        Predicate::positive,
        Predicate::negative,
        Predicate::nonnegative,
        Predicate::nonpositive,
    ]
    .iter()
    .any(|p| is(z, *p).is_some())
}

/// Whether a sum with `z` occurs in `e` (`_sum_with`).
fn sum_with(e: &Basic, z: &Basic) -> bool {
    has_any(e, &|n| n.is_add() && n.has(z))
}

/// `(im, t, p)`: the imaginary part of `a` on the way of `z` to `z0` in a
/// positive variable `t` which goes to `p` (0 or `oo`); `im` is `None` when
/// it is not known (`imaginary_part_on_the_way`).
fn imaginary_part_on_the_way(a: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<(Option<Basic>, Basic, Basic)> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let (way, point): (Basic, Basic) = match z0.head() {
        Head::Infinity => (t.clone(), oo()),
        Head::NegativeInfinity => (neg(&t)?, oo()),
        _ if dir == "-" => (sub(z0, &t)?, Basic::zero()),
        _ => (add2(z0, &t)?, Basic::zero()),
    };
    let moved: Basic = subs(a, z, &way)?;
    if yes(&moved, Predicate::extended_real) {
        return Ok((Some(Basic::zero()), t, point));
    }
    let (_, imaginary) = crate::functions::elementary::complexes::real_imag_parts(&moved)?;
    let unknown: bool = has_parts(&imaginary);
    Ok((if unknown { None } else { Some(imaginary) }, t, point))
}

/// Whether `re` or `im` of something unknown occurs in `e`.
fn has_parts(e: &Basic) -> bool {
    has_any(e, &|n| n.is_function(Function::Re) || n.is_function(Function::Im))
}

/// Whether the imaginary part of `a` is known not to tend to 0 as `z` tends
/// to `z0` (`leaves_the_real_axis`).
pub fn leaves_the_real_axis(a: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    if yes(a, Predicate::extended_real) {
        return Ok(false);
    }
    let (imaginary, t, point) = imaginary_part_on_the_way(a, z, z0, dir)?;
    let Some(imaginary) = imaginary else {
        return Ok(false);
    };
    if yes(&imaginary, Predicate::zero) {
        return Ok(false);
    }
    let Some(end) = soft(limit(&imaginary, &t, &point, "+"))? else {
        return Ok(true);
    };
    let zero: Option<bool> = is(&end, Predicate::zero);
    Ok(zero != Some(true) && (end.free_symbols().is_empty() || zero.is_some()))
}

/// A bound of the modulus of the sine or cosine `node` whose argument goes
/// to an infinity with a bounded imaginary part: `cosh(c)` for the limit `c`
/// of this; `None` for the other functions and arguments (`wave_bound`).
pub fn wave_bound(node: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    if !node.is_function(Function::Sin) && !node.is_function(Function::Cos) {
        return Ok(None);
    }
    let (imaginary, t, point) = imaginary_part_on_the_way(&node.args()[0], z, z0, dir)?;
    let Some(imaginary) = imaginary else {
        return Ok(None);
    };
    let Some(end) = soft(limit(&imaginary, &t, &point, "+"))? else {
        return Ok(None);
    };
    if crate::core::assumptions::is_number(&end) && yes(&end, Predicate::finite) && !has_any(&end, &is_limit) {
        return crate::functions::elementary::hyperbolic::cosh(&end).map(Some);
    }
    Ok(None)
}

/// Whether `e` has a trigonometric function whose argument goes to an
/// infinity off the real axis (`_complex_waves`).
fn complex_waves(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    for node in e.atoms(Some(&|n: &Basic| is_wave(n))) {
        let a: &Basic = &node.args()[0];
        if !a.has(z) || yes(a, Predicate::extended_real) {
            continue;
        }
        let Some(end) = soft(limit(a, z, z0, dir))? else {
            continue;
        };
        if matches!(end.head(), Head::Infinity | Head::NegativeInfinity) && leaves_the_real_axis(a, z, z0, dir)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `a` is known to have an imaginary part at a point near `z0` on
/// the side `dir` (`_known_not_real`).
fn known_not_real(a: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<bool> {
    use crate::core::evalf::{numeric_value, parts as real_and_imaginary, real_rat, Real};
    let single: BTreeSet<Basic> = std::iter::once(z.clone()).collect();
    if a.free_symbols() != single || yes(a, Predicate::extended_real) {
        return Ok(false);
    }
    let (imaginary, _, _) = imaginary_part_on_the_way(a, z, z0, dir)?;
    if imaginary.is_some_and(|i| is_number(&i, 0)) {
        return Ok(false);
    }
    let near: Basic = Basic::from_rational(rat(1, 1_000_000));
    let way: Basic = match z0.head() {
        Head::Infinity => Basic::int(1_000_000),
        Head::NegativeInfinity => Basic::int(-1_000_000),
        _ if dir == "-" => sub(z0, &near)?,
        _ => add2(z0, &near)?,
    };
    let Some(value) = numeric_value(&subs(a, z, &way)?, 100) else {
        return Ok(false);
    };
    // (the squares of the moduli are compared)
    let (re_part, im_part) = real_and_imaginary(&value);
    let im_square: Real = &im_part * &im_part;
    let square: Real = &re_part * &re_part + &im_square;
    let tolerance: Rat = Rat::from(Int::ONE) / Rat::from(Int::ONE << 160);
    Ok(im_square > square * real_rat(&tolerance, 100))
}

/// The variable `h` of `z = z0 + h`, which goes to `0` from `dir`
/// (`_shifted_variable`): `z` itself when its assumptions say nothing of
/// its sign, otherwise a dummy of the sign of the direction (not in SymPy:
/// the shifted `z` kept the assumptions of `z`, sympy-extras#25).
fn shifted_variable(z: &Basic, z0: &Basic, dir: &str) -> Basic {
    if !has_sign(z) {
        return z.clone();
    }
    if is(z, Predicate::extended_real) == Some(true)
        && is(z0, Predicate::extended_real) == Some(true)
        && (dir == "+" || dir == "-")
    {
        let p: Predicate = if dir == "+" {
            Predicate::positive
        } else {
            Predicate::negative
        };
        return Dummy::new("h", &[(p, true)]).0;
    }
    Dummy::new("h", &[]).0
}

/// `s` for a limit `oo*sign(s)` or `-oo*sign(s)` in which `s` is a real
/// expression of the parameters whose sign their assumptions do not decide
/// (`a*x` at `oo` for a real `a`); `None` for another value
/// (`signed_infinity_of`).
pub fn signed_infinity_of(value: &Basic) -> PolyResult<Option<Basic>> {
    if !value.is_mul() || value.args().len() != 2 {
        return Ok(None);
    }
    let infinite: usize = value
        .args()
        .iter()
        .filter(|t| matches!(t.head(), Head::Infinity | Head::NegativeInfinity))
        .count();
    let signs: Vec<&Basic> = value.args().iter().filter(|t| t.is_function(Function::Sign)).collect();
    if infinite != 1 || signs.len() != 1 {
        return Ok(None);
    }
    let s: &Basic = &signs[0].args()[0];
    if !is_expr(s) {
        return Ok(None);
    }
    // (x/a at oo is oo*sign(1/a): the sign of its base, which is asked for as that of 1/a, so that no case a = 0 is
    // made, where the problem is not defined)
    let base: Basic = reciprocal_base(s);
    if base.free_symbols().is_empty()
        || !yes(&base, Predicate::extended_real)
        || is(&base, Predicate::extended_nonnegative).is_some()
        || is(&base, Predicate::extended_nonpositive).is_some()
    {
        return Ok(None);
    }
    Ok(Some(s.clone()))
}

/// Whether `e` has a power of a function of `z` with a trigonometric function
/// of `z` in the exponent (`x**sin(x)`) inside a sum, whose leading term is then
/// no leading term: the order of the power swings with the exponent
/// (`_oscillating_power_in_sum`).
fn oscillating_power_in_sum(e: &Basic, z: &Basic) -> bool {
    let powers: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
        n.is_pow() && n.args()[0].has(z) && has_waves(&n.args()[1], z)
    }));
    !powers.is_empty() && has_any(e, &|s| s.is_add() && powers.iter().any(|p| s.has(p)))
}

/// The limit of a sum `c*B**h + R` in which `B` tends to `oo` or `-oo` and
/// the exponent `h` oscillates between the real bounds `m` and `M`
/// (`x**sin(x) + x` at `oo`), `R` and the constant `c != 0` without such a
/// power; `None` when it is not found so.
///
/// On the way `|B**h| = |B|**h` lies between `|B|**m` and `|B|**M` (`|B| > 1`,
/// `h` real), so the power is negligible beside an `R` tending to an infinity
/// with `|B|**M/R -> 0`: the limit is that of `R` (`x**sin(x) - x**2` at `oo`
/// and at `-oo`, where the power takes complex values). Where `B` is real and
/// tends to `oo` and `c` is real the sum lies between `R + c*B**m` and `R +
/// c*B**M` (in the order of the sign of `c`): the limit is `oo` when the lower
/// one tends to `oo`, `-oo` when the upper one tends to `-oo`, and their common
/// limit when they have the same (`x**sin(x) + x` at `oo` is at least `x +
/// 1/x`). The series, which took the power for a bounded one, are not asked:
/// the limit of `x**sin(x) - x` at `oo`, whose values accumulate on `[-oo, 0]`,
/// is not found (`_squeezed_power`).
fn squeezed_power(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    use crate::core::accumbounds::is_bounds;
    if !e.is_add() || (!yes(z0, Predicate::infinite) && dir != "+" && dir != "-") {
        return Ok(None);
    }
    let swings = |t: &Basic| has_any(t, &|p| p.is_pow() && p.args()[0].has(z) && has_waves(&p.args()[1], z));
    let (terms, rest): (Vec<Basic>, Vec<Basic>) = e.args().iter().cloned().partition(swings);
    let [term] = &terms[..] else {
        return Ok(None);
    };
    let (c, power) = crate::core::expr::as_independent(term, z, false)?;
    if !power.is_pow() || is(&c, Predicate::zero) != Some(false) || !yes(&c, Predicate::finite) {
        return Ok(None);
    }
    let (base, h) = (&power.args()[0], &power.args()[1]);
    let rest: Basic = crate::core::add::add(&rest)?;
    let Some(bounds) = softer(limit(h, z, z0, dir))? else {
        return Ok(None);
    };
    let Some(growth) = softer(limit(base, z, z0, dir))? else {
        return Ok(None);
    };
    let Some(whole) = softer(limit(&rest, z, z0, dir))? else {
        return Ok(None);
    };
    let upwards: bool = matches!(growth.head(), Head::Infinity);
    if !is_bounds(&bounds) || !(upwards || matches!(growth.head(), Head::NegativeInfinity)) {
        return Ok(None);
    }
    let (low, high) = (&bounds.args()[0], &bounds.args()[1]);
    let finite_number = |b: &Basic| crate::core::assumptions::is_number(b) && yes(b, Predicate::finite);
    if !finite_number(low) || !finite_number(high) {
        return Ok(None);
    }
    let modulus: Basic = if upwards { base.clone() } else { neg(base)? };
    if matches!(whole.head(), Head::Infinity | Head::NegativeInfinity) {
        let ratio = || -> R { limit(&div(&pow(&modulus, high)?, &rest)?, z, z0, dir) };
        match softer(ratio())? {
            None => return Ok(None),
            Some(ratio) if is_number(&ratio, 0) => return Ok(Some(whole)),
            Some(_) => {}
        }
    }
    let real_base = || -> PolyResult<bool> {
        let on_the_way: Basic = subs(base, z, &signed_variable(z, z0, dir))?;
        Ok(yes(&on_the_way, Predicate::extended_real))
    };
    if !upwards || !yes(&c, Predicate::extended_real) || softer(real_base())? != Some(true) {
        // (the bounds of the power hold for a real base: (x + I)**sin(x) has no order between them)
        return Ok(None);
    }
    let (below, above) = if yes(&c, Predicate::positive) {
        (low, high)
    } else {
        (high, low)
    };
    let bound = |exponent: &Basic| -> R { limit(&add2(&rest, &mul2(&c, &pow(base, exponent)?)?)?, z, z0, dir) };
    let Some(lower) = softer(bound(below))? else {
        return Ok(None);
    };
    let Some(upper) = softer(bound(above))? else {
        return Ok(None);
    };
    if matches!(lower.head(), Head::Infinity) {
        return Ok(Some(lower));
    }
    if matches!(upper.head(), Head::NegativeInfinity) {
        return Ok(Some(upper));
    }
    if lower == upper && finite_number(&lower) && !has_any(&lower, &is_bounds) {
        return Ok(Some(lower));
    }
    Ok(None)
}

/// `b` for `s = 1/b`, `s` itself otherwise (`_reciprocal_base`).
fn reciprocal_base(s: &Basic) -> Basic {
    if s.is_pow() && s.args()[1] == Basic::negative_one() {
        s.args()[0].clone()
    } else {
        s.clone()
    }
}

/// The argument of the `atan` `node` when `z` is in it and its other symbols,
/// one at least, are real.
fn of_real_parameters<'a>(node: &'a Basic, z: &Basic) -> Option<&'a Basic> {
    let u: &Basic = &node.args()[0];
    let free: BTreeSet<Basic> = u.free_symbols();
    if !is_expr(u) || !free.contains(z) || free.len() < 2 {
        return None;
    }
    free.iter()
        .all(|p| p == z || yes(p, Predicate::extended_real))
        .then_some(u)
}

/// The real expression `s` of the parameters, of a sign which their assumptions
/// do not decide, when the argument of an `atan` in `e` tends to `oo*sign(s)`
/// (`atan(a*x)` at `oo`, `pi/2` for `a > 0` and `-pi/2` for `a < 0`); `None`
/// when there is none (`limits._atan_direction`).
///
/// The leading term of such an `atan` is written with logarithms,
/// `I*log(-I*a)/2 - I*log(I*a)/2`, right for every real `a` but not recognised
/// as `pi/2` or `-pi/2`: the limit of `x*(atan(a*x) - pi/2)` at `oo` was
/// `oo*sign(I*log(-I*a)/2 - I*log(I*a)/2 - pi/2)`, which is wrong for `a > 0`
/// (it is `-1/a`).
fn atan_direction(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<Option<Basic>> {
    let mut nodes: Vec<Basic> = e.atoms(Some(&|n: &Basic| n.is_function(Function::Atan)));
    nodes.sort_by_cached_key(|n| n.to_string());
    for node in &nodes {
        let Some(u) = of_real_parameters(node, z) else {
            continue;
        };
        let found: Basic = match limit(u, z, z0, dir) {
            Ok(found) => found,
            Err(PolyError::Type(_)) => continue,
            Err(err) if caught(&err, true, true, true) => continue,
            Err(err) => return Err(err),
        };
        if let Some(s) = signed_infinity_of(&found)? {
            return Ok(Some(s));
        }
    }
    Ok(None)
}

/// The limit of `e` for `s > 0` and for `s < 0`, `s` linear in one real
/// parameter `a` (or its reciprocal): each found with `a = r + p` and `a = r -
/// p` for a positive `p` (`r` the root of `s`) and written back in `a`. The same
/// expression for both signs is the limit (`atan(a*x) - atan(a*x + 1)` at `oo`
/// is 0, `x*(atan(a*x) - pi*sign(a)/2)` is `-1/a`); two finite values `v` and `w`
/// are `(v + w)/2 + sign(s)*(v - w)/2`, which holds for every real `a` with `s`
/// not 0 (`atan(a*x)` at `oo` is `pi*sign(a)/2`: the sign which `cases=True`
/// splits); an infinite one raises `UnknownSignError` for the sign of `s`
/// (`x*(atan(a*x) - pi/2)` is `-1/a` for `a > 0` and `-oo` for `a < 0`), as does
/// an `s` of another form (`_same_for_both_signs`).
fn same_for_both_signs(e: &Basic, z: &Basic, z0: &Basic, dir: &str, s: &Basic) -> R {
    let asked = || crate::error::unknown_sign(format!("Result depends on the sign of {}", s));
    let base: Basic = reciprocal_base(s);
    let free: BTreeSet<Basic> = base.free_symbols();
    let (Some(a), 1) = (free.iter().next(), free.len()) else {
        return Err(asked());
    };
    let slope: Basic = crate::core::function::diff(&base, &[(a.clone(), 1)])?;
    let Some(positive_slope) = slope
        .as_rational()
        .filter(|q| slope.is_rational_class() && !q.is_zero())
        .map(|q| *q > Rat::ZERO)
    else {
        return Err(asked());
    };
    let root: Basic = crate::core::function::expand_method(&sub(a, &div(&base, &slope)?)?)?;
    if root.has(a) {
        return Err(asked());
    }
    let p: Basic = Dummy::new("p", &[(Predicate::positive, true)]).0;
    let mut values: Vec<Basic> = Vec::new();
    for side in [1i64, -1] {
        let signed: Basic = mul2(&Basic::int(side), &p)?;
        let moved: Basic = subs(e, a, &add2(&root, &signed)?)?;
        let found: Basic = match limit(&moved, z, z0, dir) {
            Ok(found) => found,
            Err(PolyError::Type(_)) => return Err(asked()),
            Err(err) if caught(&err, true, true, true) => return Err(asked()),
            Err(err) => return Err(err),
        };
        if found.has(z) || has_any(&found, &is_limit) {
            return Err(asked());
        }
        values.push(subs(&found, &p, &mul2(&Basic::int(side), &sub(a, &root)?)?)?);
    }
    let difference: Basic = sub(&values[0], &values[1])?;
    if values[0] == values[1]
        || is_number(
            &crate::polys::polytools::cancel(&crate::core::function::expand_method(&difference)?, &[])?,
            0,
        )
    {
        return Ok(values.swap_remove(0));
    }
    if values
        .iter()
        .any(|v| has_infinities(v) || has_any(v, &crate::core::accumbounds::is_bounds))
    {
        return Err(asked());
    }
    // (a = root + p makes base = slope*p, of the sign of the slope)
    let (positive, negative): (&Basic, &Basic) = if positive_slope {
        (&values[0], &values[1])
    } else {
        (&values[1], &values[0])
    };
    let two: Basic = Basic::int(2);
    add2(
        &div(&add2(positive, negative)?, &two)?,
        &div(&mul2(&sign_fn(&base)?, &sub(positive, negative)?)?, &two)?,
    )
}

/// Whether `f` has a power of `w` whose exponent is not a number
/// (`_has_symbolic_power`).
fn has_symbolic_power(f: &Basic, w: &Basic) -> bool {
    f.preorder()
        .iter()
        .any(|t| t.is_pow() && t.args()[0] == *w && !t.args()[1].free_symbols().is_empty())
}

/// Whether a function in `f`, singular at `w = 0`, is a sum with such a
/// power there (`dirichlet_eta(s, w)` is `w**(-s) + ...`)
/// (`_has_function_of_symbolic_power`).
fn has_function_of_symbolic_power(f: &Basic, w: &Basic) -> PolyResult<bool> {
    for t in f.preorder() {
        if !matches!(t.head(), Head::Function(_)) || !t.has(w) {
            continue;
        }
        if let Some(regular) = crate::functions::regular_form(&t, w)? {
            if has_symbolic_power(&regular, w) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `(c0, e0)`: the leading term `c0*w**e0` of `e` in the most rapidly
/// varying `w` going to zero (`mrv_leadterm`).
fn mrv_leadterm(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    if !e.has(x) {
        return Ok((e.clone(), Basic::zero()));
    }
    let (mut omega, mut exps) = mrv(e, x)?;
    if omega.is_empty() {
        return Ok((exps, Basic::zero()));
    }
    if omega.contains(x) {
        omega = moveup2(&omega, x)?;
        let up: HashMap<Basic, Basic> = [(x.clone(), exp(x)?)].into_iter().collect();
        exps = moved_up(&exps, x, &up)?;
    }
    let w: Basic = Dummy::new("w", &[(Predicate::positive, true)]).0;
    let (f0, logw) = rewrite(&exps, &omega, x, &w)?;
    let query = |t: &Basic| t.is_pow() && t.has(x);
    let value = |t: &Basic| -> R { exp(&mul2(&log(&t.args()[0])?, &t.args()[1])?) };
    let replaced: Basic = crate::core::function::replace_where(&f0, &query, &value)?;
    let apart: Basic = logarithms_of_w_apart(&powers_of_w_apart(&replaced, &w)?, &w, &logw)?;
    let f: Basic = exponentials_of_logw_apart(&apart, &w, &logw)?;
    let lt: (Basic, Basic) = match leadterm(&f, &w, Some(&logw), &Basic::zero()) {
        Ok(v) => v,
        Err(err @ PolyError::NotImplemented(_)) if caught(&err, true, true, true) && has_symbolic_power(&f, &w) => {
            // not SymPy's: the series below writes a power w**c with a
            // symbolic c as exp(c*log(w)) and orders the terms by the other
            // powers of w (sympy/sympy#31017, W7)
            return Err(err);
        }
        Err(error) if caught(&error, true, true, true) => {
            let n0: i64 = 1;
            let mut series: Basic = crate::core::order::order(&Basic::one(), &[])?;
            let mut incr: i64 = 1;
            while is_order(&series) {
                if n0 + incr > 128 {
                    // SymPy's loop has no end: the expansion of a function
                    // which is exponentially small in w (expint(2, 1/w)) is
                    // O(w**n) for every n
                    return Err(PolyError::Pole(format!(
                        "the expansion of {} in {} vanishes to every order",
                        f, w
                    )));
                }
                series = eval_nseries(&f, &w, n0 + incr, Some(&logw), &Basic::zero())?;
                incr *= 2;
            }
            let series: Basic = crate::core::order::remove_o(&crate::core::function::expand_method(&series)?)?;
            if matches!(error, PolyError::NotImplemented(_)) && has_function_of_symbolic_power(&f, &w)? {
                // the same with the power in the expansion of a function: w*dirichlet_eta(s, w) had the
                // limit 0 for every s, its term w**(1 - s) aside
                return Err(error);
            }
            match leadterm(&series, &w, Some(&logw), &Basic::zero()) {
                Ok(v) => v,
                Err(err) if caught(&err, true, true, true) => {
                    let mut l = crate::solvers::solvers::as_coeff_exponent(&f, &w)?;
                    if l.0.has(&w) {
                        let (fb, fe) = crate::core::expr::as_base_exp(&f)?;
                        let base = crate::solvers::solvers::as_coeff_exponent(&fb, &w)?;
                        l = (pow(&base.0, &fe)?, mul2(&base.1, &fe)?);
                    }
                    l
                }
                Err(err) => return Err(err),
            }
        }
        Err(err) => return Err(err),
    };
    let c0: Basic = subs(&lt.0, &log(&w)?, &logw)?;
    if c0.has(&w) {
        // (-w**(-pi/4) as a coefficient: the limit had the dummy w in it)
        return Err(crate::error::no_leading_term(format!(
            "{} has no leading term in {}",
            f, w
        )));
    }
    let mut e0: Basic = lt.1;
    let mut c0: Basic = tractable_again(&c0, x)?;
    if vanishes(&c0, x)? == Some(true) {
        // not SymPy's: the leading coefficient is an exact zero which the series did not see (log(6) - log(2) -
        // log(3), log(2*x) - log(x) - log(2)): the first coefficient which is not, from a longer series
        if vanishes(e, x)? == Some(true) {
            return Ok((Basic::zero(), Basic::zero()));
        }
        (c0, e0) = first_term_not_zero(&f, &w, &logw, x, &e0)?;
    }
    with_hidden_powers(c0, e0, &logw, x, &f, &w)
}

/// The coefficient `c0` with the functions of `x` which the series wrote back
/// in their intractable form (the derivatives of the helpers,
/// `exp(x)*besselk(0, x)` for that of `_besselk(0, x)`) in the tractable one
/// again, the exponentials combined: `exp(x)*besselk(0, x)`, a product of two
/// functions of the class of `w` whose powers cancel, is `_besselk(0, x)`.
/// (The limit of `exp(2*x)*(besselk(0, x - exp(-x)) - besselk(0,
/// x))*sqrt(2*x/pi)` at `oo` was refused, the terms "not ordered"; it is 1.)
/// (`_tractable_again`)
fn tractable_again(c0: &Basic, x: &Basic) -> R {
    use crate::simplify::powsimp::{count_ops, powsimp, Combine};
    if !c0.has(x) || !has_any(c0, &|n| n.is_function(Function::Exp)) {
        return Ok(c0.clone());
    }
    let again: Basic = rewrite_tractable_at(c0, Some(x), false)?;
    if !is_expr(&again) || again == *c0 {
        return Ok(c0.clone());
    }
    powsimp(&again, false, Combine::Exp, false, &count_ops)
}

/// The value of the number `c` to 120 bits; `None` when it is not found
/// (`_numeric`).
fn numeric(c: &Basic) -> PolyResult<Option<crate::core::evalf::Complex>> {
    use crate::core::evalf::numeric_value;
    if let Some(found) = numeric_value(c, 120) {
        return Ok(Some(found));
    }
    // (the helpers in the functions they stand for: _besselk(1, 7/3), which has no numerical value of its own, is
    // exp(7/3)*besselk(1, 7/3))
    let mut helpers: HashMap<Basic, Basic> = HashMap::new();
    for node in c.atoms(Some(&is_application)) {
        let Head::Function(f) = node.head() else {
            continue;
        };
        if is_scaled_helper(*f) {
            if let Some(form) = intractable_special(*f, node.args())? {
                helpers.insert(node.clone(), form);
            }
        }
    }
    if helpers.is_empty() {
        return Ok(None);
    }
    Ok(numeric_value(&c.xreplace(&helpers), 120))
}

/// Whether `c`, a number or a function of `x > 0`, is zero: `true` when proved
/// (by the structure theorem, [`crate::simplify::structure::is_zero`]),
/// `false` when it is not (its value at two points is found and clearly not 0,
/// or it is proved not zero), `None` when its values cancel to 400 bits, or are
/// not found, and nothing proves it zero (an exact zero coefficient taken as
/// nonzero gives a wrong limit, so the callers refuse then).
///
/// The other symbols (parameters) are given values too, the same at both
/// points: a coefficient which is zero for some values of them only (`a - 1`)
/// is not zero, limits being generic (docs/conventions.md, "Limits are
/// generic") (`_vanishes`).
fn vanishes(c: &Basic, x: &Basic) -> PolyResult<Option<bool>> {
    if let Some(known) = is(c, Predicate::zero) {
        return Ok(Some(known));
    }
    let mut parameters: Vec<Basic> = c.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_key(|s| s.to_string());
    let mut values: HashMap<Basic, Basic> = HashMap::new();
    for (i, symbol) in parameters.iter().enumerate() {
        let i: i64 = i as i64;
        let value: Basic = if yes(symbol, Predicate::integer) {
            Basic::int(3 + i)
        } else {
            Basic::from_rational(rat(13 + 5 * i, 5))
        };
        let value: Basic = if yes(symbol, Predicate::nonpositive) {
            neg(&value)?
        } else {
            value
        };
        values.insert(symbol.clone(), value);
    }
    let moving: bool = c.has(x);
    let points: Vec<Option<Basic>> = if moving {
        vec![
            Some(Basic::from_rational(rat(7, 3))),
            Some(Basic::from_rational(rat(31, 7))),
        ]
    } else {
        vec![None]
    };
    // (a parameter which is the variable of a derivative, as in the coefficient Derivative(lerchphi(1, p, 3), p) of a
    // helper written out in a series: no number replaces it there, and the TypeError ended the limit; known bugs,
    // batch 39)
    let differentiated: bool = has_any(c, &|n| {
        matches!(n.head(), Head::Derivative)
            && crate::core::function::derivative_orders(n)
                .iter()
                .any(|(s, _)| values.contains_key(s))
    });
    let fixed: Basic = if differentiated {
        let pairs: Vec<(Basic, Basic)> = parameters
            .iter()
            .filter_map(|s| values.get(s).map(|v| (s.clone(), v.clone())))
            .collect();
        crate::core::subs::subs_mapping(c, &pairs)?
    } else {
        c.xreplace(&values)
    };
    for point in &points {
        let mut at: Basic = fixed.clone();
        if let Some(point) = point {
            at = subs(&at, x, point)?;
        }
        if !is_expr(&at) || yes(&at, Predicate::zero) {
            continue;
        }
        // (not zero when its value is found and does not cancel; a value not found decides nothing)
        if crate::core::assumptions::is_number(&at) && numeric(&at)?.is_some() && !hidden_zero(&at)? {
            return Ok(Some(false));
        }
    }
    let known: Vec<Basic> = if moving {
        vec![crate::core::relational::gt(x, &Basic::zero())?]
    } else {
        Vec::new()
    };
    crate::simplify::structure::is_zero(c, &known)
}

/// The first term `c*w**k`, `k > e0`, of the series of `f` in `w` (`log(w)`
/// written `logw`) whose coefficient is not zero ([`vanishes`]), the series
/// taken to higher and higher orders. `NotImplementedError` when a coefficient
/// may be zero without a proof, the exponents are not ordered, or the
/// coefficients have powers of `w` in them (exponentials of `logw`, whose order
/// is not that of the series), or no term is found to order 64
/// (`_first_term_not_zero`).
fn first_term_not_zero(f: &Basic, w: &Basic, logw: &Basic, x: &Basic, e0: &Basic) -> PolyResult<(Basic, Basic)> {
    use crate::core::function::{expand_with, Hints};
    use crate::solvers::solvers::as_coeff_exponent;
    let not_ordered = || PolyError::NotImplemented(format!("the terms of {} are not ordered", f));
    let log_w: Basic = log(w)?;
    let mut n: i64 = 4;
    while n <= 64 {
        let series: Basic = match eval_nseries(f, w, n, Some(logw), &Basic::zero()) {
            Ok(series) => series,
            Err(err) if caught(&err, true, false, true) => {
                return Err(PolyError::NotImplemented(format!(
                    "no series of {} in {}: {}",
                    f, w, err
                )));
            }
            Err(err) => return Err(err),
        };
        let cut: Option<Basic> = match crate::core::order::get_o(&series)?.filter(is_order) {
            Some(o) => Some(as_coeff_exponent(&crate::core::order::parts(&o).0, w)?.1),
            None => None,
        };
        // (exponentials kept whole: exp(-x)*exp(exp(digamma(x))) is not two hidden powers of w, exp(-x +
        // exp(digamma(x))) none)
        let hints: Hints = Hints {
            power_exp: false,
            ..Hints::DEFAULT
        };
        let expanded: Basic = expand_with(&crate::core::order::remove_o(&series)?, true, hints)?;
        let mut groups: std::collections::BTreeMap<Rat, Vec<Basic>> = std::collections::BTreeMap::new();
        for term in crate::core::expr::terms_of(&expanded) {
            let (coefficient, exponent) = as_coeff_exponent(&term, w)?;
            let coefficient: Basic = tractable_again(&subs(&coefficient, &log_w, logw)?, x)?;
            let Some(k) = exponent.as_rational().filter(|_| !coefficient.has(w)) else {
                return Err(not_ordered());
            };
            groups.entry(k.clone()).or_default().push(coefficient);
        }
        for c in groups.values().flatten() {
            if has_hidden_power(c, logw, x)? {
                return Err(not_ordered());
            }
        }
        for (k, terms) in &groups {
            let exponent: Basic = Basic::from_rational(k.clone());
            if let Some(cut) = &cut {
                if !yes(&sub(cut, &exponent)?, Predicate::positive) {
                    break;
                }
            }
            let coefficient: Basic = crate::core::add::add(terms)?;
            match vanishes(&coefficient, x)? {
                Some(true) => {}
                Some(false) if yes(&sub(&exponent, e0)?, Predicate::positive) => return Ok((coefficient, exponent)),
                _ => {
                    // (a term before the leading one which does not cancel: the leading term was not the first)
                    return Err(PolyError::NotImplemented(format!(
                        "the coefficient {} of {} may be zero",
                        coefficient, f
                    )));
                }
            }
        }
        n *= 2;
    }
    Err(PolyError::NotImplemented(format!(
        "the series of {} in {} vanishes to order 64",
        f, w
    )))
}

/// Whether `c` has an exponential whose exponent is of the order of `logw` (a
/// power of `w` in a coefficient) (`_has_hidden_power`).
fn has_hidden_power(c: &Basic, logw: &Basic, x: &Basic) -> PolyResult<bool> {
    use crate::simplify::powsimp::{count_ops, powsimp, Combine};
    let combined: Basic = powsimp(c, true, Combine::Exp, false, &count_ops)?;
    for node in combined.atoms(Some(&|n: &Basic| n.is_function(Function::Exp) && n.has(x))) {
        let ratio: Basic = crate::polys::polytools::cancel(&div(&exponent(&node)?, logw)?, &[])?;
        if !ratio.has(x) {
            return Ok(true);
        }
        match soft(limitinf(&ratio, x))? {
            Some(k) if yes(&k, Predicate::zero) => {}
            _ => return Ok(true),
        }
    }
    Ok(false)
}

/// The leading term `c0*w**e0` with the factors `exp(k*log(w))` of `c0`,
/// `k` a number or an expression in the parameters, in the exponent: they
/// vary as rapidly as `w`. `NotImplemented` when `c0` has other such
/// exponentials, or `f`, the function of `w`, a sum with a power `w**k`,
/// `k` not rational: the terms are not in their order (`5*w**p + (w + 1)**p
/// - 1` begins with `5*w**p` or with `p*w`). (With `e0 = 0` the algorithm
/// goes on with `c0`, and orders them.)
///
/// (the bug: `x**p` is `exp(p*x)` once `x` is written `exp(x)`, a
/// coefficient of the powers of `w = exp(-x)`, and `exp(loggamma(x + p) -
/// loggamma(x)) - x**p` had the leading term `p*(p - 1)/2*exp(p*x)*w` and
/// the limit 0 for every `p > 0`)
///
/// A factor `exp(a)` whose exponent is `k*log(w) + r` with `r` of a lower
/// order (the limit `k` of `a/log(w)` finite and not zero) is
/// `w**k*exp(r)`: `exp(1 - x)`, `E*w` with `log(w) = -x`, which the series of
/// `loggamma(1 + 1/w)` leaves in the coefficient (the limit of `(x**x/gamma(x
/// + 1))**(1/x)` at `oo` was `oo`, the leading term `exp(1 - x)/w`, and is
/// `E`; SymPy 1.14 too) (`_with_hidden_powers`).
fn with_hidden_powers(
    c0: Basic,
    e0: Basic,
    logw: &Basic,
    x: &Basic,
    f: &Basic,
    w: &Basic,
) -> PolyResult<(Basic, Basic)> {
    let power = |node: &Basic| -> PolyResult<Option<Basic>> {
        if !node.is_function(Function::Exp) || !node.has(x) {
            return Ok(None);
        }
        let ratio: Basic = crate::polys::polytools::cancel(&div(&exponent(node)?, logw)?, &[])?;
        if !ratio.has(x) {
            return Ok(Some(ratio));
        }
        Ok(soft(limitinf(&ratio, x))?
            .filter(|k| !k.has(x) && yes(k, Predicate::finite) && is(k, Predicate::zero) == Some(false)))
    };
    let has_power = |e: &Basic| -> PolyResult<bool> {
        for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Exp))) {
            if power(&node)?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    };
    let is_prefix = |part: &Basic| part.is_pow() && part.args()[0] == *w;
    let parts: Vec<Basic> = crate::core::expr::factors_of(f);
    let hidden: bool = has_power(&c0)?;
    let ordered: bool = is_number(&e0, 0);
    let symbolic_prefix: bool = parts
        .iter()
        .any(|part| is_prefix(part) && !part.args()[1].free_symbols().is_empty());
    if (!ordered && hidden || !hidden && symbolic_prefix)
        && parts
            .iter()
            .any(|part| !is_prefix(part) && has_any(part, &|n| is_prefix(n) && !n.args()[1].is_rational_class()))
    {
        return Err(PolyError::NotImplemented(format!("the terms of {} are not ordered", f)));
    }
    if ordered || !hidden {
        return Ok((c0, e0));
    }
    let mut e0: Basic = e0;
    let mut factors: Vec<Basic> = Vec::new();
    let together: Basic = crate::core::exprtools::factor_terms(&c0, false, false, false, true)?;
    for factor in crate::core::expr::factors_of(&together) {
        match power(&factor)? {
            None => factors.push(factor),
            Some(k) => {
                e0 = add2(&e0, &k)?;
                let left: Basic = sub(&exponent(&factor)?, &mul2(&k, logw)?)?;
                factors.push(exp(&crate::core::function::expand_method(&left)?)?);
            }
        }
    }
    let rest: Basic = crate::core::mul::mul(&factors)?;
    if has_power(&rest)? {
        return Err(PolyError::NotImplemented(format!(
            "the terms of {} are not ordered",
            c0
        )));
    }
    Ok((rest, e0))
}

fn heights(omega: &[(Basic, Basic)], rewrites: &SubsSet) -> Vec<(Basic, i64)> {
    let before: Vec<(Basic, Vec<Basic>)> = omega
        .iter()
        .map(|(_, v)| {
            let mut b: Vec<Basic> = Vec::new();
            if let Some(r) = rewrites.rewrite_of(v) {
                for (_, v2) in omega {
                    if r.has(v2) {
                        b.push(v2.clone());
                    }
                }
            }
            (v.clone(), b)
        })
        .collect();
    fn ht(v: &Basic, before: &[(Basic, Vec<Basic>)]) -> i64 {
        let deps: &Vec<Basic> = &before.iter().find(|(k, _)| k == v).expect("an element").1;
        deps.iter().map(|u| ht(u, before)).sum::<i64>() + 1
    }
    omega.iter().map(|(_, v)| (v.clone(), ht(v, &before))).collect()
}

/// `e` rewritten in terms of the most rapidly varying `wsym`, with the
/// value of `log(wsym)` (`rewrite`).
pub(crate) fn rewrite(e: &Basic, omega_set: &SubsSet, x: &Basic, wsym: &Basic) -> PolyResult<(Basic, Basic)> {
    if omega_set.is_empty() {
        return Err(value_error("Length cannot be 0".to_string()));
    }
    if omega_set.items.iter().any(|(t, _)| !is_exp(t)) {
        return Err(value_error("Value should be exp".to_string()));
    }
    let mut omega: Vec<(Basic, Basic)> = omega_set.items.clone();
    let hs: Vec<(Basic, i64)> = heights(&omega, omega_set);
    let height = |v: &Basic| hs.iter().find(|(k, _)| k == v).expect("a height").1;
    omega.sort_by_key(|a| std::cmp::Reverse(height(&a.1)));
    let mut sig: Basic = Basic::zero();
    let mut g: Basic = omega[0].0.clone();
    for (gg, _) in &omega {
        g = gg.clone();
        sig = gsign(&exponent(gg)?, x)?;
        if !is_number(&sig, 1) && !is_number(&sig, -1) && !has_any(&sig, &crate::core::accumbounds::is_bounds) {
            return Err(PolyError::NotImplemented(format!(
                "Result depends on the sign of {}",
                sig
            )));
        }
    }
    let wsym: Basic = if is_number(&sig, 1) {
        div(&Basic::one(), wsym)?
    } else {
        wsym.clone()
    };
    let g_exp: Basic = exponent(&g)?;
    let mut o2: Vec<(Basic, Basic)> = Vec::new();
    let mut denominators: Vec<Int> = Vec::new();
    let mut exponents: HashMap<Basic, Basic> = HashMap::new();
    for (f, var) in &omega {
        exponents.insert(var.clone(), exponent(f)?);
    }
    for (f, var) in &omega {
        let c: Basic = limitinf(&div(&exponent(f)?, &g_exp)?, x)?;
        if let Some(r) = c.as_rational() {
            denominators.push(Int::from(denom(r)));
        }
        let mut arg: Basic = exponent(f)?;
        if let Some(r) = omega_set.rewrite_of(var) {
            if !is_exp(r) {
                return Err(value_error("Value should be exp".to_string()));
            }
            arg = r.args()[0].clone();
            // not SymPy's: the logarithm of another element of omega is its exponent, a function of x, so that
            // the part c*g_exp cancels in the exponent below; left as log(v) it became log(1/w) next to the x
            // of c*g_exp, and the series took exp(x - log(1/w)), which is 1, for exp(x) times w (sympy/sympy#32055
            // LG4: the limit of x**(1 + 1/x) - x - log(x) at oo was oo, and is 0)
            let logs: HashMap<Basic, Basic> = arg
                .atoms(Some(&|n: &Basic| n.is_function(Function::Log)))
                .into_iter()
                .filter_map(|n| exponents.get(&n.args()[0]).cloned().map(|at| (n, at)))
                .collect();
            if !logs.is_empty() {
                arg = crate::core::function::expand_method(&sub(&arg.xreplace(&logs), &mul2(&c, &g_exp)?)?)?;
                o2.push((var.clone(), mul2(&exp(&arg)?, &pow(&wsym, &c)?)?));
                continue;
            }
        }
        o2.push((
            var.clone(),
            mul2(&exp(&sub(&arg, &mul2(&c, &g_exp)?)?)?, &pow(&wsym, &c)?)?,
        ));
    }
    let mut f: Basic = crate::simplify::powsimp::powsimp(
        e,
        true,
        crate::simplify::powsimp::Combine::Exp,
        false,
        &crate::simplify::powsimp::count_ops,
    )?;
    for (a, b) in &o2 {
        let rule: HashMap<Basic, Basic> = [(a.clone(), b.clone())].into_iter().collect();
        f = f.xreplace(&rule);
    }
    for (_, var) in &omega {
        if f.has(var) {
            return Err(value_error(format!("the rewrite left {}", var)));
        }
    }
    let mut logw: Basic = g_exp.clone();
    if is_number(&sig, 1) {
        logw = neg(&logw)?;
    }
    let mut all: Vec<Int> = vec![Int::ONE];
    all.extend(denominators);
    let exponent_v: Int = crate::core::intfunc::ilcm(&all);
    let ex: Basic = Basic::integer(exponent_v);
    f = crate::core::subs::subs_mapping(&f, &[(wsym.clone(), pow(&wsym, &ex)?)])?;
    logw = div(&logw, &ex)?;
    let normal = |t: &Basic| -> R { crate::simplify::radsimp::normal(t) };
    let normalised: Basic = crate::core::traversal::bottom_up(&f, &normal, false)?;
    Ok((normalised, logw))
}

/// `NotImplementedError` unless every Order term of `e` which depends on `z`
/// is an Order in `z` alone at `z0` whose expression tends to 0 there:
/// [`limitinf`] drops the Order terms, which is only right for those (not
/// SymPy's: SymPy's `gruntz(O(1/x, (x, oo)), x, 0)` and `gruntz(O(1, x), x, 0)`
/// are 0, sympy/sympy#2865; an Order at another point says nothing about the
/// function near `z0`, and `O(1)` is any bounded function) (`_check_orders`).
fn check_orders(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> PolyResult<()> {
    let has_order = |n: &Basic| has_any(n, &|t| matches!(t.head(), Head::Order));
    if !has_order(e) {
        return Ok(());
    }
    for o in e.preorder() {
        if !matches!(o.head(), Head::Order) || !o.has(z) {
            continue;
        }
        let (expr, at) = crate::core::order::parts(&o);
        if at.len() != 1 || at[0].0 != *z || at[0].1 != *z0 {
            return Err(PolyError::NotImplemented(format!(
                "{} is not an Order at {} = {}",
                o, z, z0
            )));
        }
        if has_order(&expr) || !is_number(&gruntz(&expr, z, z0, dir)?, 0) {
            return Err(PolyError::NotImplemented(format!(
                "{} does not tend to 0 at {} = {}",
                o, z, z0
            )));
        }
    }
    Ok(())
}

/// `e` with the factors `gamma(u)**c*gamma(v)**c` of a product, `u` and `v`
/// constants which are not real and add up to an integer (conjugates `1 +
/// I*b`, `1 - I*b`), reduced by the reflection formula `gamma(z)*gamma(1 - z) =
/// pi/sin(pi*z)` (DLMF 5.5.3, by `gammasimp`): the limit of the product of `1 +
/// 1/k**2` was `1/(gamma(1 - I)*gamma(1 + I))`, which is `sinh(pi)/pi`. The
/// other factors, and the gamma functions of real arguments, are left as they
/// are (`_reflected_gamma_pairs`).
fn reflected_gamma_pairs(e: &Basic) -> R {
    let is_gamma = |n: &Basic| n.is_function(Function::Gamma);
    if !e.is_mul() || !has_any(e, &is_gamma) {
        return Ok(e.clone());
    }
    let mut factors: Vec<Basic> = e.args().to_vec();
    let mut done: bool = false;
    for i in 0..factors.len() {
        let (base, exponent) = crate::core::expr::as_base_exp(&factors[i])?;
        if !is_gamma(&base)
            || !crate::core::expr::is_integer_class(&exponent)
            || !base.args()[0].free_symbols().is_empty()
            || is(&base.args()[0], Predicate::extended_real) != Some(false)
        {
            continue;
        }
        let u: &Basic = &base.args()[0];
        for j in i + 1..factors.len() {
            let (other, other_exponent) = crate::core::expr::as_base_exp(&factors[j])?;
            if !is_gamma(&other) || other_exponent != exponent {
                continue;
            }
            let total: Basic = crate::core::function::expand_method(&add2(u, &other.args()[0])?)?;
            if !crate::core::expr::is_integer_class(&total) {
                continue;
            }
            let reduced: Basic = crate::simplify::gammasimp::gammasimp(&mul2(&base, &other)?)?;
            if has_any(&reduced, &is_gamma) {
                continue;
            }
            factors[i] = pow(&crate::core::function::expand_method(&reduced)?, &exponent)?;
            factors[j] = Basic::one();
            done = true;
            break;
        }
    }
    if done {
        crate::core::mul::mul(&factors)
    } else {
        Ok(e.clone())
    }
}

/// The limit at `x = oo` of `e`, which the algorithm did not find, without
/// its terms (in the tractable form) whose modulus tends to 0: 0 when that of
/// `e` does; `None` when there is no such term or the rest has no limit
/// either. (`erf((1 + I)*x)` is `1 - _erfs(z)*exp(-z**2)`, whose second term
/// turns without end and tends to 0.) (`_without_vanishing_terms`)
fn without_vanishing_terms(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if vanishing_modulus(e, x)? {
        return Ok(Some(Basic::zero()));
    }
    let rewritten: Basic = rewrite_tractable_at(e, Some(x), false)?;
    if !is_expr(&rewritten) {
        return Ok(None);
    }
    let terms: Vec<Basic> = crate::core::expr::terms_of(&crate::core::function::expand_method(&rewritten)?);
    if terms.len() < 2 {
        return Ok(None);
    }
    let mut kept: Vec<Basic> = Vec::new();
    for t in &terms {
        if !vanishing_modulus(t, x)? {
            kept.push(t.clone());
        }
    }
    if kept.len() == terms.len() {
        return Ok(None);
    }
    soft(limitinf(&crate::core::add::add(&kept)?, x))
}

/// Whether the modulus of `e`, not known to be real, tends to 0 at `x = oo`:
/// then `e` does (`gamma(I*x)`, whose exponential of a complex exponent has no
/// sign for the algorithm, and whose modulus is `exp((loggamma(I*x) +
/// loggamma(-I*x))/2)`) (`_vanishing_modulus`).
fn vanishing_modulus(e: &Basic, x: &Basic) -> PolyResult<bool> {
    if yes(e, Predicate::extended_real) {
        return Ok(false);
    }
    // (the node, as the class `Abs` of the Python: `abs_` expands the modulus of erf(c*x) - 1 to the square root of a sum
    // of products, whose terms have no sign for the algorithm)
    let modulus: Basic = Basic::new(Head::Function(Function::Abs), vec![e.clone()]);
    Ok(soft(limitinf(&modulus, x))?.is_some_and(|end| is_number(&end, 0)))
}

/// The limit of `e` as `z` goes to `z0` from `dir` by Gruntz's algorithm
/// (`gruntz`). Not SymPy's: an Order term in `z` which is not taken at `z0`, or
/// which does not tend to 0 there, raises `NotImplementedError`.
///
/// A function which varies faster than its argument and has no tractable form
/// (`bernoulli`, `bell`, `subfactorial`, ...) raises `PoleError` at an
/// argument going to an infinity, so that `limit` leaves the limit
/// unevaluated (docs/conventions.md, "Limits of functions of unknown
/// growth"). So does a function which grows exponentially in its argument
/// (Kelvin, Struve L, Whittaker, ...) or is taken off the rays of its
/// asymptotic series, unless it has a tractable form there (incomplete gamma,
/// Shi/Chi, Struve, the zeta functions of an order going to `oo`, `polylog` at
/// `-oo`); when the sign of a complex exponent is unknown but the modulus goes
/// to 0 the limit is 0; in the result, the gamma functions of a pair of
/// complex constants adding up to an integer are replaced by the reflection
/// formula (docs/conventions.md, "Limits of special functions").
pub fn gruntz(e: &Basic, z: &Basic, z0: &Basic, dir: &str) -> R {
    if !z.is_symbol() {
        return Err(PolyError::NotImplemented(
            "Second argument must be a Symbol".to_string(),
        ));
    }
    check_orders(e, z, z0, dir)?;
    let ahead: Basic = if has_sign(z) && !yes(z, Predicate::positive) {
        // not SymPy's: the variable of limitinf goes to +oo, and kept the assumption of a negative z
        Dummy::new("z", &[(Predicate::positive, true)]).0
    } else {
        z.clone()
    };
    let i: Basic = Basic::imaginary_unit();
    let e0: Basic = if matches!(z0.head(), Head::Infinity) || *z0 == mul2(&i, &oo())? {
        subs(e, z, &ahead)?
    } else if matches!(z0.head(), Head::NegativeInfinity) || *z0 == mul2(&neg(&i)?, &oo())? {
        subs(e, z, &neg(&ahead)?)?
    } else if dir == "-" {
        subs(e, z, &sub(z0, &div(&Basic::one(), &ahead)?)?)?
    } else if dir == "+" {
        subs(e, z, &add2(z0, &div(&Basic::one(), &ahead)?)?)?
    } else {
        return Err(PolyError::NotImplemented("dir must be '+' or '-'".to_string()));
    };
    let r: Basic = match limitinf(&e0, &ahead) {
        Ok(r) => r,
        Err(err) if refusal(&err) => match without_vanishing_terms(&e0, &ahead)? {
            Some(without) => without,
            None => return Err(err),
        },
        Err(err) => return Err(err),
    };
    reflected_gamma_pairs(&rewrite_tractable(&r, true)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    /// The limits which differ from the expected ones: `(expression, point,
    /// direction, limit)`, an error as its class.
    fn differences(cases: &[(&str, &str, &str, &str)]) -> Vec<String> {
        let mut wrong: Vec<String> = Vec::new();
        for (text, point, dir, expected) in cases {
            let e: Basic = parse(text, true).unwrap();
            let z: Basic = parse("x", true).unwrap();
            let found: String = match limit(&e, &z, &parse(point, true).unwrap(), dir) {
                Ok(value) => value.to_string(),
                Err(PolyError::NotImplemented(m)) => format!("NotImplemented {}", crate::error::without_marker(&m)),
                Err(PolyError::Value(_)) => "Value".to_string(),
                Err(err) => format!("{:?}", err),
            };
            if found != *expected {
                wrong.push(format!("{text} at {point}{dir}: {found}, not {expected}"));
            }
        }
        wrong
    }

    #[test]
    fn unevaluated_nodes_in_the_variable() {
        assert_eq!(
            differences(&[
                ("Sum(x**k/factorial(k), (k, 0, oo))", "0", "+", "1"),
                ("Integral(sin(s)/s, (s, 0, x))", "oo", "-", "pi/2"),
                ("Sum(1/k**2, (k, 1, x))", "oo", "-", "pi**2/6"),
                ("Product(1 + 1/k**2, (k, 1, x))", "oo", "-", "sinh(pi)/pi"),
            ]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn pieces_next_to_the_point() {
        assert_eq!(
            differences(&[
                ("Piecewise((x + 1, x > 0), (x - 1, True))", "0", "+", "1"),
                ("Piecewise((x + 1, x > 0), (x - 1, True))", "0", "-", "-1"),
                (
                    "Piecewise((1/x, Eq(a, 1)), (x, True))",
                    "oo",
                    "-",
                    "Piecewise((0, Eq(a, 1)), (oo, True))"
                ),
                ("Piecewise((1, x**2 < 1), (2, True))", "oo", "-", "2"),
            ]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn limits_from_both_sides() {
        assert_eq!(
            differences(&[
                ("1/x", "0", "+-", "zoo"),
                ("sign(x)", "0", "+-", "Value"),
                ("x*loggamma(1/x)", "0", "+-", "Limit(x*loggamma(1/x), x, 0, dir='+-')"),
                ("sin(x)/x", "0", "+-", "1"),
            ]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn gruntz_algorithm() {
        assert_eq!(
            differences(&[
                ("(x**x/gamma(x + 1))**(1/x)", "oo", "-", "E"),
                (
                    "besselj(0, x*(1 + I))",
                    "oo",
                    "-",
                    "Limit(besselj(0, x*(1 + I)), x, oo, dir='-')"
                ),
                ("besselj(x, 1)", "oo", "-", "Limit(besselj(x, 1), x, oo, dir='-')"),
                ("zeta(-x)", "oo", "-", "Limit(zeta(-x), x, oo, dir='-')"),
                ("(1 + 1/x)**x", "-oo", "+", "E"),
            ]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn waves_and_rays() {
        assert_eq!(
            differences(&[
                ("x*(Si(x) - pi/2) + cos(x)", "oo", "-", "0"),
                ("x*Ci(x) - sin(x)", "oo", "-", "0"),
                ("x*(Si(x) - pi/2) + sin(x)", "oo", "-", "AccumBounds(-sqrt(2), sqrt(2))"),
                ("x*sin(x)", "oo", "-", "AccumBounds(-oo, oo)"),
                ("x*(sin(x) + 2)", "oo", "-", "oo"),
                ("airyai(I*x)", "oo", "-", "zoo"),
                ("airyaiprime(x*(2 + I))", "oo", "-", "0"),
            ]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn error_functions_on_a_ray() {
        // (the sign of the exponent is not known, the modulus tends to 0; `abs_` expanded that modulus. The Python
        // refuses the first for an x not known to be positive)
        assert_eq!(
            differences(&[
                (
                    "exp(x)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1)",
                    "oo",
                    "-",
                    "NotImplemented the sign of -2*(-1)**(1/4)/_p is not known"
                ),
                ("exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1)", "oo", "-", "0"),
                ("x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1)", "oo", "-", "0"),
            ]),
            Vec::<String>::new()
        );
        let p: Basic = Dummy::new("p", &[(Predicate::positive, true)]).0;
        let e: Basic = parse("exp(x)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1)", true)
            .unwrap()
            .xreplace(&[(parse("x", true).unwrap(), p.clone())].into_iter().collect());
        assert_eq!(limit(&e, &p, &oo(), "-").unwrap(), Basic::zero());
    }

    #[test]
    fn heuristics_in_a_variable_of_their_own() {
        let m: Basic =
            crate::core::symbol::Symbol::new("m", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let x: Basic = parse("x", true).unwrap();
        let e: Basic = parse("x*sin(pi/x)", true)
            .unwrap()
            .xreplace(&[(x, m.clone())].into_iter().collect());
        assert_eq!(heuristics(&e, &m, &oo(), "-").unwrap(), Some(Basic::pi()));
    }
}
