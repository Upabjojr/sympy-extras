//! Port of `sympy_extras/core/order.py` (SymPy's `Order`): the node
//! `O(expr, (x, point), ...)`, `Head::Order` with the arguments
//! `(expr, Tuple(x, point), ...)`; its evaluated constructor [`order`]
//! (the leading term in the variables, at zero after moving the point),
//! [`contains`], the substitution of a variable, and the order terms in
//! sums, products and powers (`Add.flatten`, `Mul.flatten`,
//! `Order._eval_power`).
//!
//! The limits of `contains` are read off a ratio `c*x**k*log(x)**m` and
//! taken by [`crate::core::limits`] otherwise.

use super::basic::{Basic, Function, Head, RelOp};
use super::series::{as_leading_term, is_order};
use crate::core::assumptions::Predicate;
use crate::core::expr::{factors_of, is};
use crate::core::symbol::Dummy;
use crate::error::{value_error, PolyError, PolyResult};

/// SymPy's `NotImplementedError` of the orders it does not support (the
/// Python raises it too: not a gap of the port).
fn unsupported(message: &str) -> PolyError {
    PolyError::NotImplemented(message.to_string())
}
use crate::numbers::*;

type R = PolyResult<Basic>;

fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}
fn is_zero_number(e: &Basic) -> bool {
    e.is_number_class() && *e == Basic::zero()
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

/// The raw node `Order(expr, *limits)`; without limits, the free symbols
/// of `expr` (sorted) at zero (`Order.__init__`).
pub fn node(expr: &Basic, limits: &[(Basic, Basic)]) -> Basic {
    let mut args: Vec<Basic> = vec![expr.clone()];
    if limits.is_empty() {
        let mut symbols: Vec<Basic> = expr.free_symbols().into_iter().collect();
        symbols.sort_by_cached_key(crate::core::sorting::sort_key);
        args.extend(symbols.into_iter().map(|s| tuple(vec![s, Basic::zero()])));
    } else {
        args.extend(limits.iter().map(|(s, p)| tuple(vec![s.clone(), p.clone()])));
    }
    Basic::new(Head::Order, args)
}

/// The expression and the `(variable, point)` pairs of an order term.
pub fn parts(e: &Basic) -> (Basic, Vec<(Basic, Basic)>) {
    let limits: Vec<(Basic, Basic)> = e.args()[1..]
        .iter()
        .map(|t| (t.args()[0].clone(), t.args()[1].clone()))
        .collect();
    (e.args()[0].clone(), limits)
}

/// `O(e)` as Python prints it.
pub fn print(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let (expr, limits) = parts(e);
    if limits.iter().all(|(_, p)| is_zero_number(p)) {
        // O(expr) is read back with the free symbols of expr as its variables: a variable which expr has not is
        // printed, O(1, x)
        let free: std::collections::BTreeSet<Basic> = expr.free_symbols().into_iter().collect();
        let variables: std::collections::BTreeSet<Basic> = limits.iter().map(|(s, _)| s.clone()).collect();
        if limits.len() <= 1 && variables == free {
            return format!("O({})", doprint(&expr));
        }
        let vars: Vec<String> = limits.iter().map(|(s, _)| doprint(s)).collect();
        return format!("O({}, {})", doprint(&expr), vars.join(", "));
    }
    let vars: Vec<String> = limits
        .iter()
        .map(|(s, p)| format!("({}, {})", doprint(s), doprint(p)))
        .collect();
    format!("O({}, {})", doprint(&expr), vars.join(", "))
}

/// The node rebuilt from new arguments, evaluated (`Order._evaluated`).
pub fn evaluated(args: &[Basic]) -> R {
    let limits: Vec<(Basic, Basic)> = args[1..]
        .iter()
        .map(|t| {
            if !matches!(t.head(), Head::Tuple) || t.args().len() != 2 {
                return Err(PolyError::Type(format!("a tuple is expected, got {}", t)));
            }
            Ok((t.args()[0].clone(), t.args()[1].clone()))
        })
        .collect::<PolyResult<_>>()?;
    order(&args[0], &limits)
}

/// The evaluated order term, as SymPy's `Order` constructor gives it
/// (`order`): the variables at zero when none is given.
pub fn order(expr: &Basic, given: &[(Basic, Basic)]) -> R {
    for (s, _) in given {
        if !s.is_symbol() {
            return Err(PolyError::Type(format!("Variables are not symbols, got {}", s)));
        }
    }
    order_inner(expr, given, !given.is_empty())
}

/// `O(e, x)`: the order term in one variable at zero.
pub fn order_at_zero(expr: &Basic, x: &Basic) -> R {
    order(expr, &[(x.clone(), Basic::zero())])
}

fn is_infinity_times_i(p: &Basic, negative: bool) -> bool {
    p.is_mul()
        && p.args().len() == 2
        && matches!(
            (p.args()[0].head(), negative),
            (Head::Infinity, false) | (Head::NegativeInfinity, true)
        )
        && matches!(p.args()[1].head(), Head::ImaginaryUnit)
}

/// `as_independent(*symbols, as_Add=False)[1]`: the factors depending on
/// one of the symbols, by the free symbols (`k` bound in `Subs(..., k, 0)` is
/// not a dependence: `O(k*Subs(Derivative(f(k), k), k, 0))` is `O(k)`).
fn dependent_part(e: &Basic, symbols: &[Basic]) -> R {
    let depends = |f: &Basic| {
        let free = f.free_symbols();
        symbols.iter().any(|s| free.contains(s))
    };
    if e.is_mul() {
        let dep: Vec<Basic> = e.args().iter().filter(|f| depends(f)).cloned().collect();
        return mul(&dep);
    }
    Ok(if depends(e) { e.clone() } else { Basic::one() })
}

fn expand_power_base(e: &Basic) -> R {
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    crate::core::function::expand_with(e, true, hints)
}

fn expand_log(e: &Basic) -> R {
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: true,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    crate::core::function::expand_with(e, true, hints)
}

fn order_expr(e: &Basic) -> R {
    if !is_order(e) {
        return Err(PolyError::Type(format!("an order term is expected, got {}", e)));
    }
    Ok(e.args()[0].clone())
}

fn order_inner(expr: &Basic, given: &[(Basic, Basic)], explicit: bool) -> R {
    let mut expr: Basic = expr.clone();
    let (mut variables, mut point): (Vec<Basic>, Vec<Basic>) = if !explicit {
        if is_order(&expr) {
            parts(&expr).1.into_iter().unzip()
        } else {
            let mut v: Vec<Basic> = expr.free_symbols().into_iter().collect();
            v.sort_by_cached_key(crate::core::sorting::sort_key);
            let n: usize = v.len();
            (v, vec![Basic::zero(); n])
        }
    } else {
        given.iter().cloned().unzip()
    };
    for (i, v) in variables.iter().enumerate() {
        if variables[..i].contains(v) {
            return Err(value_error(format!(
                "Variables are supposed to be unique symbols, got {:?}",
                variables
            )));
        }
    }
    if is_order(&expr) {
        let expr_vp: Vec<(Basic, Basic)> = parts(&expr).1;
        let mut new_vp: Vec<(Basic, Basic)> = expr_vp.clone();
        for (v, p) in variables.iter().zip(&point) {
            match new_vp.iter().find(|(k, _)| k == v) {
                Some((_, q)) => {
                    if p != q {
                        return Err(unsupported("Mixing Order at different points is not supported."));
                    }
                }
                None => new_vp.push((v.clone(), p.clone())),
            }
        }
        if new_vp.len() == expr_vp.len() {
            return Ok(expr);
        }
        (variables, point) = new_vp.into_iter().unzip();
    }
    if matches!(expr.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if variables.iter().any(|x| point.iter().any(|p| p.has(x))) {
        return Err(value_error(format!("Got {:?} as a point.", point)));
    }
    if !variables.is_empty() {
        if point.iter().any(|p| *p != point[0]) {
            return Err(unsupported(
                "Multivariable orders at different points are not supported.",
            ));
        }
        let p0: Basic = point[0].clone();
        let mut s: Vec<(Basic, Basic)> = Vec::new();
        let mut rs: Vec<(Basic, Basic)> = Vec::new();
        let mut dummies: Vec<Basic> = Vec::new();
        let mut ahead: Vec<(Basic, Basic)> = Vec::new();
        let positive_infinity: bool = matches!(p0.head(), Head::Infinity) || is_infinity_times_i(&p0, false);
        let negative_infinity: bool = matches!(p0.head(), Head::NegativeInfinity) || is_infinity_times_i(&p0, true);
        for k in &variables {
            if !(positive_infinity || negative_infinity || !is_zero_number(&p0)) {
                break;
            }
            // (positive at the infinities, not in SymPy: the variable goes to 0 from the right; without it
            // sqrt(x)*sqrt(x + 1) - x had the leading term x*(sqrt(x)*sqrt(1/x) - 1) at oo, which is 0, and its
            // order was O(0))
            let d: Basic = if positive_infinity || negative_infinity {
                Dummy::new("Dummy", &[(Predicate::positive, true)]).0
            } else {
                Dummy::new("Dummy", &[]).0
            };
            if positive_infinity {
                let large: Basic = Dummy::new("Dummy", &[(Predicate::positive, true)]).0;
                s.push((k.clone(), pow(&d, &Basic::negative_one())?));
                rs.push((d.clone(), pow(&large, &Basic::negative_one())?));
                ahead.push((large, k.clone()));
            } else if negative_infinity {
                s.push((k.clone(), crate::core::mul::neg(&pow(&d, &Basic::negative_one())?)?));
                rs.push((d.clone(), crate::core::mul::neg(&pow(k, &Basic::negative_one())?)?));
            } else {
                s.push((k.clone(), add(&[d.clone(), p0.clone()])?));
                rs.push((d.clone(), sub(k, &p0)?));
            }
            dummies.push(d);
        }
        let ps: Vec<Basic> = if s.is_empty() {
            point.clone()
        } else {
            vec![Basic::zero(); point.len()]
        };
        if !s.is_empty() {
            expr = crate::core::subs::subs_mapping(&expr, &s)?;
        }
        if expr.is_add() {
            expr = crate::polys::polytools::factor(&expr, &[], false, true)?;
        }
        let args: Vec<Basic> = if s.is_empty() {
            variables.clone()
        } else {
            dummies.clone()
        };
        if variables.len() > 1 {
            // SymPy expands (x*(x + y)).as_leading_term(x, y) is x*y, the
            // wrong order term
            expr = crate::core::function::expand_method(&expr)?;
        }
        let pts: Vec<(Basic, Basic)> = args.iter().cloned().zip(ps.iter().cloned()).collect();
        let given_expr: Basic = expr.clone();
        let mut old_expr: Option<Basic> = None;
        while old_expr.as_ref() != Some(&expr) {
            old_expr = Some(expr.clone());
            if expr.is_add() {
                // the leading term of the whole sum first: the orders of the terms of exp(x) - 1 are both O(1),
                // which loses the cancellation (O(exp(x) - 1) was O(1), sympy/sympy#31925) (without parameters
                // only: the leading term of n**a + n**b depends on the sign of a - b, which as_leading_term does
                // not ask)
                if args.len() == 1 && expr.free_symbols().iter().all(|s| args.contains(s)) {
                    let lead: Option<Basic> = match as_leading_term(&expr, &args, None, &Basic::zero()) {
                        Ok(lead) => Some(lead),
                        Err(PolyError::Pole(_) | PolyError::Value(_)) => None,
                        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => None,
                        Err(err) => return Err(err),
                    };
                    if let Some(lead) = lead.filter(|l| !l.is_add() && !is_order(l) && !yes(l, Predicate::zero)) {
                        expr = lead;
                        continue;
                    }
                }
                let lst = extract_leading_order(&expr, &args, None)?;
                let leading: Vec<Basic> = lst.iter().map(|(_, f)| f.args()[0].clone()).collect();
                expr = add(&leading)?;
            } else if !is_zero_number(&expr) {
                match as_leading_term(&expr, &args, None, &Basic::zero()) {
                    Ok(lt) => expr = lt,
                    Err(PolyError::Pole(_)) => {
                        let applications = |e: &Basic| matches!(e.head(), Head::Function(_) | Head::Undefined(_));
                        if applications(&expr) || expr.args().iter().all(applications) {
                            // an expression of functions only cannot be
                            // simplified further
                        } else {
                            let mut orders: Vec<Basic> = Vec::new();
                            for a in expr.args() {
                                let lt: Basic = match as_leading_term(a, &args, None, &Basic::zero()) {
                                    Ok(v) => v,
                                    Err(PolyError::Pole(_)) => a.clone(),
                                    Err(e) => return Err(e),
                                };
                                let free = lt.free_symbols();
                                orders.push(if !args.iter().any(|v| free.contains(v)) {
                                    // a factor free of the variables is O(1): an
                                    // order term in its own symbols may be 0
                                    // (Subs(Derivative(chebyshevt(xi, a), xi), xi, 0)
                                    // at a = 0, issue #78)
                                    order(&Basic::one(), &pts)?
                                } else if !args.contains(&lt) {
                                    order(&lt, &[])?
                                } else {
                                    order(&lt, &pts)?
                                });
                            }
                            if expr.is_add() {
                                let mut new_expr: Basic = order(&add(&orders)?, &pts)?;
                                if new_expr.is_add() {
                                    let inner: Vec<Basic> =
                                        new_expr.args().iter().map(order_expr).collect::<PolyResult<_>>()?;
                                    new_expr = order(&add(&inner)?, &pts)?;
                                }
                                expr = order_expr(&new_expr)?;
                            } else if expr.is_mul() {
                                let inner: Vec<Basic> = orders.iter().map(order_expr).collect::<PolyResult<_>>()?;
                                expr = mul(&inner)?;
                            } else if expr.is_pow() {
                                let log_base: Basic = crate::functions::elementary::exponential::log(&expr.args()[0])?;
                                expr = crate::functions::elementary::exponential::exp(&mul(&[
                                    expr.args()[1].clone(),
                                    log_base,
                                ])?)?;
                            }
                        }
                    }
                    Err(e) => return Err(e),
                }
                if unbounded_oscillation(&expr) || moving_bounds(&expr, &args) {
                    // 1/sin(x) at oo is not O(1), and x*tan(x) is not O(x) (they were); bounds which move with
                    // the variable are no leading term (floor(sqrt(n)) at n = oo, whose accumulation bounds in
                    // 1/n could not be written back in n: sympy/sympy#31933)
                    expr = given_expr;
                    break;
                }
                // a symbol with zero=True
                expr = if yes(&expr, Predicate::zero) {
                    Basic::zero()
                } else {
                    dependent_part(&expr, &args)?
                };
                expr = expand_power_base(&expr)?;
                expr = expand_log(&expr)?;
                if args.len() == 1 {
                    expr = combine_exponents(&expr, &args[0])?;
                }
            }
        }
        if !rs.is_empty() {
            expr = crate::core::subs::subs_mapping(&expr, &rs)?;
        }
        if !ahead.is_empty() {
            // (log(1/x) is -log(x): the sign is dropped)
            let larges: Vec<Basic> = ahead.iter().map(|(large, _)| large.clone()).collect();
            let back: std::collections::HashMap<Basic, Basic> = ahead.into_iter().collect();
            expr = crate::core::function::xreplace_evaluated(&dependent_part(&expr, &larges)?, &back)?;
        }
    }
    if is_order(&expr) {
        expr = expr.args()[0].clone();
    }
    if yes(&expr, Predicate::zero) {
        return Ok(Basic::zero());
    }
    if !variables.iter().any(|v| expr.has(v)) {
        expr = Basic::one();
    }
    let vp: Vec<(Basic, Basic)> = variables.iter().cloned().zip(point.iter().cloned()).collect();
    variables.sort_by_cached_key(crate::core::sorting::sort_key);
    if variables.is_empty() {
        return Ok(Basic::new(Head::Order, vec![expr]));
    }
    let limits: Vec<(Basic, Basic)> = variables
        .iter()
        .map(|v| {
            (
                v.clone(),
                vp.iter().find(|(k, _)| k == v).expect("a variable").1.clone(),
            )
        })
        .collect();
    Ok(node(&expr, &limits))
}

/// Whether `e`, a leading term, has accumulation bounds with an infinite end:
/// the function has no bound near the point (`_unbounded_oscillation`).
fn unbounded_oscillation(e: &Basic) -> bool {
    e.preorder().iter().any(|b| {
        matches!(b.head(), Head::AccumBounds)
            && (matches!(b.args()[1].head(), Head::Infinity) || matches!(b.args()[0].head(), Head::NegativeInfinity))
    })
}

/// Whether `e` has accumulation bounds whose ends depend on the variables
/// (`_moving_bounds`).
fn moving_bounds(e: &Basic, variables: &[Basic]) -> bool {
    e.preorder()
        .iter()
        .any(|b| matches!(b.head(), Head::AccumBounds) && variables.iter().any(|v| b.has(v)))
}

/// The factors `x**q`, `(-x)**q`, `(x**r)**q` and `(-x**r)**q` with real
/// exponents made powers of `x` (`_combine_exponents`).
fn combine_exponents(expr: &Basic, x: &Basic) -> R {
    let mut margs: Vec<Basic> = factors_of(&dependent_part(expr, std::slice::from_ref(x))?);
    let minus_x: Basic = crate::core::mul::neg(x)?;
    let is_x = |b: &Basic| *b == *x || *b == minus_x;
    for t in margs.iter_mut() {
        if !t.is_pow() {
            continue;
        }
        let (b, q) = (t.args()[0].clone(), t.args()[1].clone());
        if is_x(&b) && yes(&q, Predicate::real) && !q.has(x) {
            *t = pow(x, &q)?;
        } else if b.is_pow() && !b.args()[1].has(x) {
            let (b2, r) = (&b.args()[0], &b.args()[1]);
            if is_x(b2) && yes(r, Predicate::real) {
                *t = pow(x, &mul(&[r.clone(), q.clone()])?)?;
            }
        } else if b.is_mul() && b.args()[0] == Basic::negative_one() {
            let nb: Basic = crate::core::mul::neg(&b)?;
            if nb.is_pow() && !nb.args()[1].has(x) {
                let (b2, r) = (&nb.args()[0], &nb.args()[1]);
                if is_x(b2) && yes(r, Predicate::real) {
                    *t = pow(x, &mul(&[r.clone(), q.clone()])?)?;
                }
            }
        }
    }
    mul(&margs)
}

/// The terms of the leading order of a sum with their order terms
/// (`Add.extract_leading_order`).
pub fn extract_leading_order(e: &Basic, symbols: &[Basic], point: Option<&[Basic]>) -> PolyResult<Vec<(Basic, Basic)>> {
    let pts: Vec<Basic> = match point {
        Some(p) if !p.is_empty() => p.to_vec(),
        _ => vec![Basic::zero(); symbols.len()],
    };
    let limits: Vec<(Basic, Basic)> = symbols.iter().cloned().zip(pts).collect();
    let mut lst: Vec<(Basic, Basic)> = Vec::new();
    for ef in e.args() {
        let found: Basic = order(ef, &limits)?;
        if !is_order(&found) {
            return Err(PolyError::Type(format!("the order of {} is {}", ef, found)));
        }
        let mut absorbed: bool = false;
        for (_, o) in &lst {
            if contains(o, &found)? == Some(true) && *o != found {
                absorbed = true;
                break;
            }
        }
        if absorbed {
            continue;
        }
        let mut new_lst: Vec<(Basic, Basic)> = vec![(ef.clone(), found.clone())];
        for (t, o) in &lst {
            if contains(&found, o)? == Some(true) && *o != found {
                continue;
            }
            new_lst.push((t.clone(), o.clone()));
        }
        lst = new_lst;
    }
    Ok(lst)
}

// -- contains

/// `Limit(ratio, s, point) != 0` for the ratios `c*s**k` (the others by
/// their limit).
fn limit_is_nonzero(ratio: &Basic, s: &Basic, point: &Basic) -> PolyResult<Option<bool>> {
    if yes(point, Predicate::finite) && !is_zero_number(point) && point.preorder().iter().any(|n| n.is_float()) {
        // the limit at a float point rationalises it, and x - 0.1 at x = 1/10 is 5.6e-18: moved to 0 (the series of
        // exp(x) at 0.1 was O((x - 0.1)**3, (x, 0.1)), every term found O((x - 0.1)**3) there)
        let t: Basic = Dummy::new("t", &[]).0;
        let moved: Basic = crate::core::subs::subs(ratio, s, &add(&[t.clone(), point.clone()])?)?;
        return limit_is_nonzero(&moved, &t, &Basic::zero());
    }
    if ratio.preorder().iter().any(|n| matches!(n.head(), Head::AccumBounds)) {
        // (a factor AccumBounds(-oo, oo) free of s has no sign: O(1, x) did not contain x*AccumBounds(-oo, oo) for
        // the power of x alone, and the order of tan(x) - x at oo was O(x))
        return limit_fallback(ratio, s, point);
    }
    if !ratio.has(s) {
        return Ok(Some(!is_zero_number(ratio)));
    }
    // the ratios c*s**k*log(s)**m (c free of s): the power of s decides,
    // the power of log(s) when there is none
    let mut k: Rat = Rat::ZERO;
    let mut m: Rat = Rat::ZERO;
    let log_s: Basic = crate::functions::elementary::exponential::log(s)?;
    for f in factors_of(ratio) {
        if !f.has(s) {
            continue;
        }
        let (b, e) = crate::core::expr::as_base_exp(&f)?;
        let Some(r) = e.as_rational().cloned() else {
            return limit_fallback(ratio, s, point);
        };
        if b == *s {
            k += r;
        } else if b == log_s {
            m += r;
        } else {
            return limit_fallback(ratio, s, point);
        }
    }
    let at_infinity: bool = matches!(point.head(), Head::Infinity);
    if !at_infinity && !is_zero_number(point) {
        return limit_fallback(ratio, s, point);
    }
    // at zero the vanishing direction is k > 0 (log(s) -> -oo grows), at
    // infinity k < 0
    let deciding: Rat = if !k.is_zero() { k.clone() } else { m.clone() };
    if deciding.is_zero() {
        return Ok(Some(true));
    }
    let vanishes: bool = if at_infinity {
        rat_is_negative(&deciding)
    } else if !k.is_zero() {
        !rat_is_negative(&k)
    } else {
        rat_is_negative(&m)
    };
    Ok(Some(!vanishes))
}

fn limit_fallback(ratio: &Basic, s: &Basic, point: &Basic) -> PolyResult<Option<bool>> {
    // Limit(ratio, s, point).doit() != 0, None when it is not found
    let found: R =
        crate::core::limits::limit_node(ratio, s, point, "+").and_then(|l| crate::core::limits::doit(&l, true));
    let value: Basic = match found {
        Ok(value) => value,
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            let jumps: bool = ratio.preorder().iter().any(|n| {
                matches!(
                    n.head(),
                    Head::AccumBounds | Head::Function(Function::Floor | Function::Ceiling | Function::Frac)
                )
            });
            if jumps {
                // Gruntz's algorithm has no leading term of a function which jumps (floor(sqrt(n)) at n = oo:
                // O(sqrt(n), (n, oo)).contains(1/(1 + floor(sqrt(n)) - sqrt(n))) raised, sympy/sympy#31933);
                // undecided. The other refusals propagate: Gruntz's algorithm relies on them
                // (test_exponentials_of_one_class_with_symbolic_ratio)
                return Ok(None);
            }
            return Err(PolyError::NotImplemented(m));
        }
        Err(err) => return Err(err),
    };
    if matches!(value.head(), Head::Limit) {
        return Ok(None);
    }
    if matches!(value.head(), Head::AccumBounds) {
        // the ratio oscillates: the order term contains the expression when the ratio stays away from 0 (not
        // SymPy's, for which any limit but 0 meant True: O(exp(-3*x), (x, oo)) contained sin(exp(x)), whose
        // ratio accumulates on AccumBounds(-oo, oo), and the aseries of Ci(x) was O(x**(-3), (x, oo)))
        if yes(&value.args()[0], Predicate::extended_positive) || yes(&value.args()[1], Predicate::extended_negative) {
            return Ok(Some(true));
        }
        // or when the inverse ratio is bounded (exp(-4*x)*sin(exp(x)) in O(exp(-3*x), (x, oo)))
        let reciprocal: Basic = pow(ratio, &Basic::negative_one())?;
        let inverse: Basic =
            crate::core::limits::doit(&crate::core::limits::limit_node(&reciprocal, s, point, "+")?, true)?;
        let bounded: bool = match inverse.head() {
            Head::AccumBounds => {
                yes(&inverse.args()[0], Predicate::finite) && yes(&inverse.args()[1], Predicate::finite)
            }
            Head::Limit => false,
            _ => yes(&inverse, Predicate::finite),
        };
        return Ok(if bounded { Some(true) } else { None });
    }
    if is(&value, Predicate::zero).is_none() && has_infinity(&value) {
        // oo**(-a - 3), the limit of x**(-3)/x**a at oo, is 0, 1 or oo as a symbol decides: undecided (not
        // SymPy's, for which any limit but 0 meant True: x**a + O(x**(-3), (x, oo)) was O(x**(-3), (x, oo)),
        // and the series at oo of every product with x**a a bare order term, sympy/sympy#32055 LO1, LO2)
        return Ok(None);
    }
    Ok(Some(!is_zero_number(&value)))
}

/// `e.has(oo, -oo, zoo)`.
fn has_infinity(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    })
}

/// Whether `point` can be the point of an order term in `var`: a finite
/// expression or a signed infinity, not `oo*sign(y)`, `nan`, `zoo` or an
/// unevaluated limit (`_definite_point`).
fn definite_point(point: &Basic, var: &Basic) -> bool {
    if point.has(var) {
        return false;
    }
    if matches!(point.head(), Head::Infinity | Head::NegativeInfinity) {
        return true;
    }
    is(point, Predicate::finite) != Some(false)
        && !has_infinity(point)
        && !point
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NaN | Head::Limit))
}

/// The symbol of `new` (which has several, and not `old`) that alone moves
/// `old` to `p0`, with its point: the one symbol `s` for which `old = new`
/// solved for `s` has a definite limit as `old` goes to `p0` (`y` for `p*y`
/// with a positive `p` at `oo`, `y` going to `oo`; `p` goes to `oo*sign(y)`,
/// which is not definite); `None` when there is no such symbol or several
/// (`_variable_of_replacement`).
fn variable_of_replacement(old: &Basic, new: &Basic, p0: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let mut symbols: Vec<Basic> = new.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    symbols.sort_by_cached_key(crate::core::sorting::sort_key);
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for s in symbols {
        let d: Basic = Dummy::new("Dummy", &[]).0;
        let solved: PolyResult<Option<Basic>> = (|| {
            let equation: Basic = sub(old, &crate::core::subs::subs(new, &s, &d)?)?;
            match solve_for(&equation, &d)? {
                Some(solution) => Ok(Some(crate::core::series::limit_lite(&solution, old, p0)?)),
                None => Ok(None),
            }
        })();
        let point: Basic = match solved {
            Ok(Some(point)) => point,
            Ok(None) => continue,
            Err(err) if crate::core::series::caught(&err, true, true, true, true) => continue,
            Err(err) => return Err(err),
        };
        if definite_point(&point, &s) && !point.has(old) {
            found.push((s, point));
        }
    }
    Ok(if found.len() == 1 { found.pop() } else { None })
}

/// Whether `e` is `0` when all its symbols are (`_vanishes_at_zero`).
fn vanishes_at_zero(e: &Basic) -> PolyResult<bool> {
    let zeros: Vec<(Basic, Basic)> = e.free_symbols().into_iter().map(|s| (s, Basic::zero())).collect();
    Ok(is_zero_number(&crate::core::subs::subs_mapping(e, &zeros)?))
}

/// Whether `ratio` tends to 0 when the variables go to the point together, on
/// the diagonal and where each in turn is the square of the others, although
/// it does not in each variable alone: `(x + y)/(x*y)` at infinity, for which
/// `O(x + y, (x, oo), (y, oo))` contained `x*y` (SymPy too)
/// (`_smaller_together`).
fn smaller_together(ratio: &Basic, symbols: &[Basic], point: &Basic) -> PolyResult<bool> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let ahead = |v: &Basic| -> R {
        match point.head() {
            Head::Infinity => Ok(v.clone()),
            Head::NegativeInfinity => crate::core::mul::neg(v),
            _ => add(&[point.clone(), v.clone()]),
        }
    };
    let way: Basic = ahead(&t)?;
    let fast: Basic = ahead(&pow(&t, &Basic::int(2))?)?;
    if ratio.free_symbols().iter().any(|s| !symbols.contains(s)) {
        return Ok(false);
    }
    let end: Basic = if yes(point, Predicate::infinite) {
        Basic::oo()
    } else {
        Basic::zero()
    };
    for faster in std::iter::once(None).chain(symbols.iter().map(Some)) {
        let rule: std::collections::HashMap<Basic, Basic> = symbols
            .iter()
            .map(|s| (s.clone(), if Some(s) == faster { fast.clone() } else { way.clone() }))
            .collect();
        match crate::core::function::xreplace_evaluated(ratio, &rule).and_then(|r| limit_is_nonzero(&r, &t, &end)) {
            Ok(Some(false)) => {}
            Ok(_) | Err(PolyError::Value(_) | PolyError::Pole(_)) => return Ok(false),
            Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => return Ok(false),
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn power_rule(o: &Basic, other_expr: &Basic, point: &Basic) -> PolyResult<Option<bool>> {
    let (mine, limits) = parts(o);
    let symbol: &Basic = &limits[0].0;
    let other: Basic = dependent_part(other_expr, std::slice::from_ref(symbol))?;
    // only for exponents free of the variable: n**(2 + 1/n) is O(n**2) at oo although its exponent is larger
    // (sympy/sympy#31923)
    if other.is_pow()
        && other.args()[0] == *symbol
        && mine.is_pow()
        && mine.args()[0] == *symbol
        && !other.args()[1].has(symbol)
        && !mine.args()[1].has(symbol)
    {
        let difference: Basic = sub(&mine.args()[1], &other.args()[1])?;
        let mut rv: Option<bool> = None;
        if yes(point, Predicate::zero) {
            rv = is(&difference, Predicate::nonpositive);
        }
        if yes(point, Predicate::infinite) {
            rv = is(&difference, Predicate::nonnegative);
        }
        if rv.is_some() {
            return Ok(rv);
        }
    }
    Ok(None)
}

/// Whether `O(f)` contains `g` in several variables going to `0` (or all to
/// `oo`) together, for a quotient `g/f` which is a monomial `c*x**a*y**b*...`
/// (`c` free of the variables): bounded, so contained, when every exponent is
/// nonnegative (nonpositive at `oo`); `False` when every one is of the other
/// sign, one of them strictly (`f/g` bounded, `g` unbounded); `None` for
/// exponents of both signs (`y/x`) or of unknown sign, and for other
/// quotients (`O(x**2*y, x, y)` contains `x**3*y**2`: the ratio was asked of
/// the limits in each variable alone, `1/x` and `1/y`, which have no sign)
/// (`_monomial_rule`).
fn monomial_rule(quotient: &Basic, symbols: &[Basic], point: &Basic) -> PolyResult<Option<bool>> {
    let at_zero: bool = if yes(point, Predicate::zero) {
        true
    } else if matches!(point.head(), Head::Infinity) {
        false
    } else {
        return Ok(None);
    };
    let has_symbols = |e: &Basic| symbols.iter().any(|s| e.has(s));
    let mut exponents: Vec<Basic> = vec![Basic::zero(); symbols.len()];
    let combined: Basic = crate::simplify::powsimp::powsimp(
        quotient,
        false,
        crate::simplify::powsimp::Combine::All,
        false,
        &crate::simplify::powsimp::count_ops,
    )?;
    for factor in factors_of(&combined) {
        if !has_symbols(&factor) {
            if is(&factor, Predicate::zero) != Some(false) {
                return Ok(None);
            }
            continue;
        }
        let (base, exponent): (Basic, Basic) = if factor.is_pow() && !has_symbols(&factor.args()[1]) {
            (factor.args()[0].clone(), factor.args()[1].clone())
        } else {
            (factor.clone(), Basic::one())
        };
        let Some(place) = symbols.iter().position(|s| *s == base) else {
            return Ok(None);
        };
        exponents[place] = add(&[exponents[place].clone(), exponent])?;
    }
    if exponents.iter().any(|e| !yes(e, Predicate::extended_real)) {
        return Ok(None);
    }
    // bounded in each variable: nonnegative exponents at 0, nonpositive ones at oo
    let (bounded, other, strictly): (Predicate, Predicate, Predicate) = if at_zero {
        (Predicate::nonnegative, Predicate::nonpositive, Predicate::negative)
    } else {
        (Predicate::nonpositive, Predicate::nonnegative, Predicate::positive)
    };
    if exponents.iter().all(|e| yes(e, bounded)) {
        return Ok(Some(true));
    }
    if exponents.iter().all(|e| yes(e, other)) && exponents.iter().any(|e| yes(e, strictly)) {
        return Ok(Some(false));
    }
    Ok(None)
}

/// `other in O(...)`: [`contains`] as a truth value, `TypeError` when it is
/// not decided (SymPy's `in`; `Order.__contains__`).
// PORTED FROM SYMPY: sympy/series/order.py:Order.__contains__
pub fn is_in(o: &Basic, other: &Basic) -> PolyResult<bool> {
    contains(o, other)?.ok_or_else(|| PolyError::Type("contains did not evaluate to a bool".to_string()))
}

/// `True` when `expr` belongs to the order term `o`, `False` when `o`
/// belongs to `expr`, `None` when it cannot be decided (`Order.contains`).
///
/// When the answer depends on the sign of an expression of symbols which their
/// assumptions do not decide (`O(x**a, x)` and `x**b`: the sign of `re(a -
/// b)`), the unknown sign (a `NotImplementedError`) is raised rather than
/// `None`: the leading terms of sums and Gruntz's algorithm refuse by it
/// (`log(n**a + n**b)/log(n)` at `oo`) where `None` would let them go on with
/// a term which may not be the leading one.
///
/// In several variables, which go to the point together, a quotient
/// `expr/self` which is a monomial is decided by the signs of its exponents; a
/// sum is not decided by its terms alone (`x*y` is in `O(x**2 + y**2, x, y)`,
/// in neither `O(x**2, x, y)` nor `O(y**2, x, y)`).
pub fn contains(o: &Basic, expr: &Basic) -> PolyResult<Option<bool>> {
    if yes(expr, Predicate::zero) {
        return Ok(Some(true));
    }
    if matches!(expr.head(), Head::NaN) {
        return Ok(Some(false));
    }
    let (mine, limits) = parts(o);
    let point: Basic = limits.first().map(|(_, p)| p.clone()).unwrap_or_else(Basic::zero);
    let variables: Vec<Basic> = limits.iter().map(|(s, _)| s.clone()).collect();
    if is_order(expr) {
        let (theirs, their_limits) = parts(expr);
        if their_limits.iter().any(|(_, p)| *p != point) || limits.iter().any(|(_, p)| *p != point) {
            return Ok(None);
        }
        if theirs == mine {
            // O(1) + O(1), O(1) + O(1, x), ...
            return Ok(Some(expr.args()[1..].iter().all(|t| o.args()[1..].contains(t))));
        }
        if theirs.is_add() && (yes(&point, Predicate::zero) || yes(&point, Predicate::infinite)) {
            // (at another point the terms of x - 1 are not of its order: O(sqrt(x - 1), (x, 1)) did not contain it)
            for t in theirs.args() {
                if contains(o, t)? != Some(true) {
                    return Ok(Some(false));
                }
            }
            return Ok(Some(true));
        }
        if mine.is_add() && yes(&point, Predicate::zero) {
            let mut found: Vec<Option<bool>> = Vec::new();
            for t in mine.args() {
                let ot: Basic = order_inner(t, &limits, true)?;
                found.push(if is_order(&ot) { contains(&ot, expr)? } else { None });
            }
            if found.contains(&Some(true)) {
                return Ok(Some(true));
            }
            // in several variables a sum is larger than each of its terms where they take turns: x*y is in O(x**2 +
            // y**2, x, y) and in neither O(x**2, x, y) nor O(y**2, x, y) (False was returned)
            let none_has_it: bool = variables.len() == 1 && found.iter().all(|f| *f == Some(false));
            return Ok(if none_has_it { Some(false) } else { None });
        }
        let their_variables: Vec<Basic> = their_limits.iter().map(|(s, _)| s.clone()).collect();
        let common: Vec<Basic> = if !variables.is_empty() && !their_variables.is_empty() {
            variables
                .iter()
                .filter(|s| their_variables.contains(s))
                .cloned()
                .collect()
        } else if !variables.is_empty() {
            variables.clone()
        } else {
            their_variables.clone()
        };
        if common.is_empty() {
            return Ok(None);
        }
        if moving_bounds(&mine, &common) || moving_bounds(&theirs, &common) {
            // (the leading term of floor(1/sqrt(x)) at 0 is accumulation bounds in x, which have no inverse when
            // their ends are not known real: order(floor(sqrt(n)) - sqrt(n), (n, oo)) raised ValueError,
            // sympy/sympy#31933)
            return Ok(None);
        }
        if mine.is_pow() && variables.len() == 1 && variables == their_variables {
            if let Some(rv) = power_rule(o, &theirs, &point)? {
                return Ok(Some(rv));
            }
        }
        let same_variables = |own: &[Basic]| own.len() == common.len() && own.iter().all(|s| common.contains(s));
        if common.len() > 1 && same_variables(&variables) && same_variables(&their_variables) {
            let quotient: Basic = mul(&[theirs.clone(), pow(&mine, &Basic::negative_one())?])?;
            if let Some(rv) = monomial_rule(&quotient, &common, &point)? {
                return Ok(Some(rv));
            }
        }
        let ratio: Basic = crate::simplify::powsimp::powsimp(
            &mul(&[mine.clone(), pow(&theirs, &Basic::negative_one())?])?,
            true,
            crate::simplify::powsimp::Combine::Exp,
            false,
            &crate::simplify::powsimp::count_ops,
        )?;
        let mut r: Option<bool> = None;
        for s in &common {
            let l: Option<bool> = limit_is_nonzero(&ratio, s, &point)?;
            if l.is_none() {
                // undecided in one variable: undecided (the limit of y/x is oo*sign(y) as x goes to 0, 0 as y does,
                // and O(x*y**2).contains(O(x**2*y)) was False, the second limit only being used)
                return Ok(None);
            }
            match r {
                None => r = l,
                Some(v) if Some(v) != l => return Ok(None),
                _ => {}
            }
        }
        if r == Some(true) && common.len() > 1 && smaller_together(&ratio, &common, &point)? {
            return Ok(Some(false));
        }
        return Ok(r);
    }
    if mine.is_pow() && variables.len() == 1 {
        if let Some(rv) = power_rule(o, expr, &point)? {
            return Ok(Some(rv));
        }
    }
    let obj: Basic = order_inner(expr, &limits, true)?;
    if !is_order(&obj) {
        return Ok(None);
    }
    contains(o, &obj)
}

// -- substitution

/// `Order._subs` for the substitution of a variable; `None` for the
/// generic substitution of the arguments.
///
/// A substitution of the variable by an expression of other symbols takes the
/// one symbol which alone moves the variable to its point (`y` for `p*y` with a
/// positive `p`), and raises `NotImplementedError` when the point is decided by
/// the sign of a symbol (`x*y` at `oo`) or the symbol is not known (see
/// docs/conventions.md, "Order terms after a substitution").
pub fn subs(o: &Basic, old: &Basic, new: &Basic) -> PolyResult<Option<Basic>> {
    if o == old {
        return Ok(Some(new.clone()));
    }
    if !old.is_symbol() {
        return Ok(None);
    }
    let (expr, limits) = parts(o);
    let Some(i) = limits.iter().position(|(s, _)| s == old) else {
        return Ok(None);
    };
    let newexpr: Basic = crate::core::subs::subs(&expr, old, new)?;
    let mut newvars: Vec<Basic> = limits.iter().map(|(s, _)| s.clone()).collect();
    let mut newpt: Vec<Basic> = limits.iter().map(|(_, p)| p.clone()).collect();
    if new.is_symbol() {
        newvars[i] = new.clone();
    } else {
        let syms = new.free_symbols();
        if syms.len() == 1 || syms.contains(old) {
            let var: Basic = if syms.contains(old) {
                limits[i].0.clone()
            } else {
                syms.iter().next().expect("a symbol").clone()
            };
            if let Some(no) = get_o(new)? {
                if is_order(&no) {
                    let op: Basic = parts(&no).1[0].1.clone();
                    if crate::core::series::limit_lite(&no.args()[0], &var, &op)? == limits[i].1 {
                        return Ok(Some(order(&newexpr, &[(var, op)])?));
                    }
                }
            }
            let mut p: Basic = crate::core::subs::subs(new, &var, &limits[i].1)?;
            if p != limits[i].1 {
                let d: Basic = Dummy::new("Dummy", &[]).0;
                let equation: Basic = sub(old, &crate::core::subs::subs(new, &var, &d)?)?;
                let Some(solution) = solve_for(&equation, &d)? else {
                    return Ok(None);
                };
                p = match linear_value(&solution, old, &limits[i].1)? {
                    Some(value) => value,
                    None => crate::core::series::limit_lite(&solution, old, &limits[i].1)?,
                };
                if !definite_point(&p, &var) {
                    // O(1/x**2, (x, oo)).subs(x, x*y): x goes to oo*sign(y), a point which the sign of y
                    // decides; the order term became 0 (SymPy raised ValueError on the nan it made of it,
                    // sympy/sympy#32055 LO15)
                    return Err(unsupported(&format!(
                        "the point of {} after replacing {} by {} is not known: {}",
                        o, old, new, p
                    )));
                }
            }
            newvars[i] = var;
            newpt[i] = p;
        } else if syms.is_empty() {
            // a constant: the variable goes away, as SymPy has it (O(x - 1, (x, 1)) at x = 1 is the order of
            // 0, which is 0, sympy/sympy#31282 O10)
            newvars.remove(i);
            newpt.remove(i);
        } else if let Some((var, p)) = variable_of_replacement(old, new, &limits[i].1)? {
            // O(1/x, (x, oo)).subs(x, p*y) for a positive p is O(1/y, (y, oo)): y is the only symbol
            // which moves x to its point alone. SymPy dropped the point and made an order at 0 in p and
            // y, which absorbed the terms of every series at oo with a symbolic rate (sympy/sympy#32055 LO4)
            newvars[i] = var;
            newpt[i] = p;
        } else if is_zero_number(&limits[i].1) && vanishes_at_zero(new)? {
            // O(x).subs(x, y*z): the order as y and z go to 0 together, as SymPy gives it
            newvars.remove(i);
            newpt.remove(i);
        } else {
            return Err(unsupported(&format!(
                "the point of {} after replacing {} by {} is not known",
                o, old, new
            )));
        }
    }
    let mut merged: Vec<(Basic, Basic)> = Vec::new();
    for (v, p) in newvars.into_iter().zip(newpt) {
        // (a variable replaced by one of the others, or by a function of it: one entry; SymPy's constructor raises
        // "Variables are supposed to be unique symbols" for O(x*y, x, y).subs(x, y))
        match merged.iter().find(|(k, _)| *k == v) {
            Some((_, q)) if *q != p => {
                return Err(unsupported("Mixing Order at different points is not supported."));
            }
            Some(_) => {}
            None => merged.push((v, p)),
        }
    }
    Ok(Some(order(&newexpr, &merged)?))
}

/// The value at a finite point `p0` of a `solution` linear in `old` (`old +
/// 0.1` for the shift `x -> x - 0.1` of a series at `0.1`), by substitution;
/// `None` otherwise. The limit which the other solutions take rationalises the
/// floats: the point `0.1` became `1/10`, where every term in `x - 0.1` is
/// `O(1)`, and the series of `sqrt(1 - x**2)` at `0.1` was `O(1, (x, 1/10))`
/// (sympy/sympy#23727) (`_linear_value`).
fn linear_value(solution: &Basic, old: &Basic, p0: &Basic) -> PolyResult<Option<Basic>> {
    if !yes(p0, Predicate::finite) {
        return Ok(None);
    }
    let slope: Basic = crate::core::function::diff(solution, &[(old.clone(), 1)])?;
    if slope.has(old) || is(&slope, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let value: Basic = crate::core::subs::subs(solution, old, p0)?;
    Ok(if yes(&value, Predicate::finite) {
        Some(value)
    } else {
        None
    })
}

/// A solution of `equation == 0` for `d` (`_solve_for`): directly when
/// it is linear in `d`, the first one of SymPy's `solveset` for a
/// rational equation; the other equations wait for `solveset`.
pub fn solve_for(equation: &Basic, d: &Basic) -> PolyResult<Option<Basic>> {
    let slope: Basic = crate::core::function::derivative(equation, d)?;
    if !slope.has(d) && is(&slope, Predicate::zero) == Some(false) {
        let rest: Basic = crate::core::subs::subs(equation, d, &Basic::zero())?;
        return Ok(Some(mul(&[
            Basic::negative_one(),
            rest,
            pow(&slope, &Basic::negative_one())?,
        ])?));
    }
    if let Some((solutions, _)) = crate::polys::rationalsolve::solveset_rational(equation, d)? {
        if let Some(first) = solutions.first() {
            return Ok(Some(first.clone()));
        }
    }
    let Some(solutions) = solutions_over_complexes(equation, d)? else {
        return Ok(None);
    };
    if let Some(found) = solveset_first(&solutions) {
        return Ok(found);
    }
    // several solutions: the first of the native finite set (ordered as
    // SymPy's FiniteSet); nothing for the other sets (a ConditionSet, a
    // union of images), as SymPy's Order finds none
    solveset_first_of_many(&solutions, equation, d)
}

/// The native `solveset(Eq(equation, 0), d, Complexes)`, `None` where it
/// raises NotImplementedError, ValueError or TypeError (a "not ported"
/// error goes through).
fn solutions_over_complexes(equation: &Basic, d: &Basic) -> PolyResult<Option<Basic>> {
    let relation: Basic = crate::core::relational::eq(equation, &Basic::zero())?;
    match crate::solvers::solveset::solveset(&relation, d, &Basic::atom(Head::Complexes)) {
        Ok(found) => Ok(Some(generic(&found, d)?)),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(None),
        Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn under_inequations(condition: &Basic) -> bool {
    let inequation = |c: &Basic| matches!(c.head(), Head::Relational(RelOp::Ne));
    if matches!(condition.head(), Head::And) {
        condition.args().iter().all(inequation)
    } else {
        inequation(condition)
    }
}

/// The solutions for generic values of the parameters: a part under
/// inequations `Ne(c, 0)` on the parameters alone is taken without them, a
/// part under an equation `Eq(c, 0)` on them is dropped from a union
/// (`exp(-d) = k` is solved under `Ne(k, 0)`, `d*exp(d) = k` has the case
/// `Eq(k, 0)`: SymPy's `solveset`, whose first solution `Order` takes, has
/// neither). Other conditions (`-pi < im(k) <= pi` for `log(d) = k`) are kept
/// (`_generic`).
fn generic(solutions: &Basic, d: &Basic) -> R {
    let on_parameters = |s: &Basic| matches!(s.head(), Head::ConditionSet) && !s.args()[1].free_symbols().contains(d);
    match solutions.head() {
        Head::Union => {
            let mut kept: Vec<Basic> = Vec::new();
            for part in solutions.args() {
                if on_parameters(part) && matches!(part.args()[1].head(), Head::Relational(RelOp::Eq)) {
                    continue;
                }
                kept.push(generic(part, d)?);
            }
            if kept.is_empty() {
                return Ok(solutions.clone());
            }
            crate::sets::sets::union(&kept)
        }
        Head::ConditionSet if on_parameters(solutions) && under_inequations(&solutions.args()[1]) => {
            generic(&solutions.args()[2], d)
        }
        Head::ImageSet => {
            // an image over the integers at which inequations hold
            // (ConditionSet(_n, Ne(log(k) + 2*I*pi*_n, 0), Integers) for
            // exp(1/d) = k): over the integers
            let bases: Vec<Basic> = solutions.args()[2..]
                .iter()
                .map(|base| {
                    if matches!(base.head(), Head::ConditionSet) && under_inequations(&base.args()[1]) {
                        base.args()[2].clone()
                    } else {
                        base.clone()
                    }
                })
                .collect();
            crate::sets::fancysets::image_set(&solutions.args()[0], &solutions.args()[1], &bases)
        }
        _ => Ok(solutions.clone()),
    }
}

fn elements_of_complement(solutions: &Basic) -> Option<Vec<Basic>> {
    let (kept, removed) = (&solutions.args()[0], &solutions.args()[1]);
    if !matches!(kept.head(), Head::FiniteSet) || !matches!(removed.head(), Head::FiniteSet) {
        return None;
    }
    Some(
        kept.args()
            .iter()
            .filter(|a| !removed.args().contains(a))
            .cloned()
            .collect(),
    )
}

/// `Some(s)` with `s` the first solution as SymPy's `Order` takes it: the
/// element of a finite set (only when it is alone), the elements of a
/// complement of finite sets, the value at `n = 0` of an image of the
/// integers; `None` when the set is not of these kinds
/// (`_solveset_first`).
fn solveset_first(solutions: &Basic) -> Option<Option<Basic>> {
    match solutions.head() {
        Head::EmptySet => Some(None),
        Head::Complement => {
            let left: Vec<Basic> = elements_of_complement(solutions)?;
            if left.len() > 1 {
                return None;
            }
            Some(left.first().filter(|e| !crate::sets::sets::is_set(e)).cloned())
        }
        Head::FiniteSet => {
            if solutions.args().len() > 1 {
                return None;
            }
            match solutions.args().first() {
                None => Some(None),
                Some(only) if !crate::sets::sets::is_set(only) => Some(Some(only.clone())),
                Some(_) => None,
            }
        }
        Head::ImageSet => {
            let (variables, image) = (&solutions.args()[0], &solutions.args()[1]);
            let bases: &[Basic] = &solutions.args()[2..];
            if variables.args().len() != 1 || bases.len() != 1 || !matches!(bases[0].head(), Head::Integers) {
                return None;
            }
            if matches!(image.head(), Head::Tuple) {
                return None;
            }
            crate::core::subs::subs(image, &variables.args()[0], &Basic::zero())
                .ok()
                .map(Some)
        }
        _ => None,
    }
}

/// The first element of a finite set (or a complement of finite sets) of
/// several elements, in the order of SymPy's `FiniteSet`; the only
/// solution of the native `solve` for a `ConditionSet`; `None` for any
/// other set (`_solveset_first_of_many`).
fn solveset_first_of_many(solutions: &Basic, equation: &Basic, d: &Basic) -> PolyResult<Option<Basic>> {
    let elements: Vec<Basic> = match solutions.head() {
        Head::Complement => elements_of_complement(solutions).unwrap_or_default(),
        Head::FiniteSet => solutions.args().to_vec(),
        Head::ConditionSet => {
            // what the native solveset leaves unsolved: the native solve's
            // solutions
            let found = match crate::solvers::solvers::solve_equation_cases(equation, d, false) {
                Ok(found) => found,
                Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => None,
                Err(PolyError::Value(_)) | Err(PolyError::Type(_)) | Err(PolyError::ZeroDivision(_)) => None,
                Err(e) => return Err(e),
            };
            match found {
                Some(found) if found.len() == 1 => found,
                _ => Vec::new(),
            }
        }
        _ => Vec::new(),
    };
    Ok(elements.into_iter().next().filter(|e| !crate::sets::sets::is_set(e)))
}

// -- order terms in sums, products and powers

/// `removeO`: the sum without its order terms.
pub fn remove_o(e: &Basic) -> R {
    if is_order(e) {
        return Ok(Basic::zero());
    }
    if !e.is_add() {
        return Ok(e.clone());
    }
    let kept: Vec<Basic> = e.args().iter().filter(|t| !is_order(t)).cloned().collect();
    add(&kept)
}

/// `getO`: the order term of a sum, `None` when there is none.
pub fn get_o(e: &Basic) -> PolyResult<Option<Basic>> {
    if is_order(e) {
        return Ok(Some(e.clone()));
    }
    if !e.is_add() {
        return Ok(None);
    }
    let orders: Vec<Basic> = e.args().iter().filter(|t| is_order(t)).cloned().collect();
    if orders.is_empty() {
        return Ok(None);
    }
    Ok(Some(add(&orders)?))
}

/// Whether the factor `f` of an order term is a number, a power of a symbol
/// or a power of a logarithm (plus a number) (`_power_or_log`).
fn power_or_log(f: &Basic) -> PolyResult<bool> {
    let is_log = |e: &Basic| e.is_function(crate::core::basic::Function::Log);
    if crate::core::assumptions::is_number(f) {
        return Ok(true);
    }
    let mut f: Basic = f.clone();
    while f.is_pow() {
        f = f.args()[0].clone();
    }
    if f.is_mul() {
        for a in f.args() {
            if !power_or_log(a)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if f.is_add() {
        // (log(x) + 1)
        if !f.preorder().iter().any(is_log) {
            return Ok(false);
        }
        for a in f.args() {
            if crate::core::assumptions::is_number(a) || is_log(a) {
                continue;
            }
            if !a.is_mul() {
                return Ok(false);
            }
            for b in a.args() {
                if !crate::core::assumptions::is_number(b) && !is_log(&crate::core::expr::as_base_exp(b)?.0) {
                    return Ok(false);
                }
            }
        }
        return Ok(true);
    }
    Ok(f.is_symbol() || is_log(&f))
}

/// `getn`: the order of the order term (`2` for `O(x**2)`), `None` when
/// there is none.
pub fn getn(e: &Basic) -> PolyResult<Option<Basic>> {
    let Some(o) = get_o(e)? else { return Ok(None) };
    if is_order(&o) {
        let oe: &Basic = &o.args()[0];
        if *oe == Basic::one() {
            return Ok(Some(Basic::zero()));
        }
        if oe.is_symbol() {
            return Ok(Some(Basic::one()));
        }
        if matches!(oe.head(), Head::Function(crate::core::basic::Function::Log)) {
            return Ok(Some(Basic::zero()));
        }
        if oe.is_pow() {
            if matches!(oe.args()[0].head(), Head::Function(crate::core::basic::Function::Log)) {
                // (a power of log(x) is of order x**0: O(1/log(x)) was of order -1, in SymPy too, and the
                // Taylor terms of atan(1/log(x)) stopped at the first, 0)
                return Ok(Some(Basic::zero()));
            }
            return Ok(Some(oe.args()[1].clone()));
        }
        let mut known: bool = oe.is_mul();
        if known {
            for oi in oe.args() {
                if !power_or_log(oi)? {
                    // (not SymPy's for another factor: the order of O(x**2*exp(1/x)) was 2, and the residue of
                    // x**2*exp(1/x) at 0 was 0)
                    known = false;
                    break;
                }
            }
        }
        if known {
            for oi in oe.args() {
                if oi.is_symbol() {
                    return Ok(Some(Basic::one()));
                }
                if oi.is_pow() {
                    let syms: Vec<Basic> = oi.atoms(Some(&|n: &Basic| n.is_symbol()));
                    if syms.len() == 1 {
                        let v: Basic = syms[0].clone();
                        let positive: Basic =
                            crate::core::subs::subs(oi, &v, &Dummy::new("x", &[(Predicate::positive, true)]).0)?;
                        if positive.is_pow() && positive.args()[0].is_symbol() {
                            // (with its sign: O(log(x)/x) was of order 1,
                            // and series dropped the terms up to it)
                            if positive.args()[1].as_rational().is_some() {
                                return Ok(Some(positive.args()[1].clone()));
                            }
                        }
                    }
                }
            }
            let mut logarithms: bool = true;
            for oi in oe.args() {
                let base: Basic = crate::core::expr::as_base_exp(oi)?.0;
                if !matches!(base.head(), Head::Function(crate::core::basic::Function::Log))
                    && !crate::core::assumptions::is_number(oi)
                {
                    logarithms = false;
                    break;
                }
            }
            if logarithms {
                return Ok(Some(Basic::zero()));
            }
        }
    }
    // Python's NotImplementedError, which its callers catch (no part of
    // the port is missing here)
    Err(PolyError::NotImplemented(format!("not sure of order of {}", o)))
}

/// Whether the order term is known to contain `term`: not when the limit
/// which decides it depends on the sign of a symbolic exponent (`O(w**3)`
/// and `w**a`: the term is kept) (`_absorbs`).
fn absorbs(o: &Basic, term: &Basic) -> PolyResult<bool> {
    match contains(o, term) {
        Ok(found) => Ok(found == Some(true)),
        Err(PolyError::NotImplemented(message)) if !message.starts_with("not ported") => Ok(false),
        // (bounds with an end which is not known to be real at the point: floor(1/x) + O(x**3))
        Err(PolyError::Value(_)) if term.preorder().iter().any(crate::core::accumbounds::is_bounds) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Whether the order term at a finite point which is not 0 contains the sum
/// of the terms, which vanishes there though its terms do not (`x - 1` in
/// `O(x - 1, (x, 1))`: SymPy tests the terms one by one and keeps them)
/// (`_absorbs_the_sum`).
fn absorbs_the_sum(o: &Basic, constant: &Basic, terms: &[Basic]) -> PolyResult<bool> {
    let (_, limits) = parts(o);
    if terms.is_empty() || limits.len() != 1 {
        return Ok(false);
    }
    let (x, point) = &limits[0];
    if !yes(point, Predicate::finite) || is(point, Predicate::zero) != Some(false) {
        return Ok(false);
    }
    let mut all: Vec<Basic> = vec![constant.clone()];
    all.extend(terms.iter().cloned());
    let total: Basic = add(&all)?;
    if !total.is_add() || !total.has(x) {
        return Ok(false);
    }
    let there: Basic = crate::core::function::expand_method(&crate::core::subs::subs(&total, x, point)?)?;
    if !yes(&there, Predicate::zero) {
        return Ok(false);
    }
    absorbs(o, &total)
}

/// A sum with order terms (`Add.flatten`, `_with_orders`): the order
/// terms contained in others dropped, then the terms contained in an
/// order term.
pub fn sum_with_orders(stack: &[Basic]) -> R {
    let mut flat: Vec<Basic> = Vec::new();
    for a in stack {
        if a.is_add() {
            flat.extend(a.args().iter().cloned());
        } else {
            flat.push(a.clone());
        }
    }
    let mut order_factors: Vec<Basic> = Vec::new();
    let mut others: Vec<Basic> = Vec::new();
    for o in flat {
        if is_order(&o) {
            if yes(&o.args()[0], Predicate::zero) {
                continue;
            }
            let mut inside: bool = false;
            for o1 in &order_factors {
                if absorbs(o1, &o)? {
                    inside = true;
                    break;
                }
            }
            if inside {
                continue;
            }
            let mut kept: Vec<Basic> = vec![o.clone()];
            for o1 in &order_factors {
                if !absorbs(&o, o1)? {
                    kept.push(o1.clone());
                }
            }
            order_factors = kept;
        } else {
            others.push(o);
        }
    }
    let rest: Basic = add(&others)?;
    if matches!(rest.head(), Head::NaN) {
        return Ok(rest);
    }
    let mut coeff: Basic = Basic::zero();
    let mut newseq: Vec<Basic> = Vec::new();
    let rest_terms: Vec<Basic> = if rest.is_add() {
        rest.args().to_vec()
    } else {
        vec![rest.clone()]
    };
    for t in rest_terms {
        if t.is_number_class() {
            coeff = t;
        } else {
            newseq.push(t);
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for t in newseq {
        let mut inside: bool = false;
        for o in &order_factors {
            if absorbs(o, &t)? {
                inside = true;
                break;
            }
        }
        if !inside {
            terms.push(t);
        }
    }
    for o in &order_factors {
        if absorbs(o, &coeff)? {
            coeff = Basic::zero();
            break;
        }
    }
    for o in &order_factors {
        if absorbs_the_sum(o, &coeff, &terms)? {
            order_factors.sort_by(|a, b| a.compare_key().cmp(b.compare_key()));
            return Ok(crate::core::add::raw_add(order_factors));
        }
    }
    terms.extend(order_factors.iter().cloned());
    terms.sort_by(|a, b| a.compare_key().cmp(b.compare_key()));
    if !is_zero_number(&coeff) {
        terms.insert(0, coeff);
    }
    Ok(crate::core::add::raw_add(terms))
}

fn as_expr_variables(
    o: &Basic,
    order_symbols: Option<Vec<(Basic, Basic)>>,
) -> PolyResult<(Basic, Vec<(Basic, Basic)>)> {
    let (expr, limits) = parts(o);
    let Some(order_symbols) = order_symbols else {
        return Ok((expr, limits));
    };
    let point: Vec<Basic> = limits.iter().map(|(_, p)| p.clone()).collect();
    if !order_symbols.iter().all(|(_, p)| *p == order_symbols[0].1) && !point.iter().all(|p| *p == point[0]) {
        return Err(unsupported(&format!(
            "Order at points other than 0 or oo not supported, got {:?} as a point.",
            point
        )));
    }
    if !order_symbols.is_empty() && !point.is_empty() && order_symbols[0].1 != point[0] {
        return Err(unsupported("Multiplying Order at different points is not supported."));
    }
    let mut merged: Vec<(Basic, Basic)> = order_symbols.clone();
    for (s, p) in limits {
        if !merged.iter().any(|(k, _)| *k == s) {
            merged.push((s, p));
        }
    }
    merged.sort_by_cached_key(|(s, _)| crate::core::sorting::sort_key(s));
    Ok((expr, merged))
}

/// A product with order factors (`Mul.flatten`, `_with_orders`): the
/// product of their expressions in the order term of their merged
/// variables.
pub fn product_with_orders(factors: &[Basic]) -> R {
    let mut order_symbols: Option<Vec<(Basic, Basic)>> = None;
    let mut plain: Vec<Basic> = Vec::new();
    let mut flat: Vec<Basic> = Vec::new();
    for f in factors {
        if f.is_mul() {
            flat.extend(f.args().iter().cloned());
        } else {
            flat.push(f.clone());
        }
    }
    for f in flat {
        if is_order(&f) {
            let (e, symbols) = as_expr_variables(&f, order_symbols.take())?;
            order_symbols = Some(symbols);
            plain.push(e);
        } else {
            plain.push(f);
        }
    }
    let product: Basic = mul(&plain)?;
    match order_symbols {
        None => Ok(product),
        Some(symbols) => order(&product, &symbols),
    }
}

/// A power with an order term (`Order._eval_power`): `O(f)**e` is
/// `O(f**e)` for a nonnegative number `e`, `O(f)**O(1)` is `O(f)`; the
/// others stay unevaluated.
pub fn order_power(base: &Basic, exp: &Basic) -> R {
    if exp.is_number_class() && is_zero_number(exp) {
        return Ok(Basic::one());
    }
    if is_order(base) {
        let (expr, limits) = parts(base);
        if exp.is_number_class() && yes(exp, Predicate::nonnegative) {
            return order(&pow(&expr, exp)?, &limits);
        }
        if *exp == order(&Basic::one(), &[])? {
            return Ok(base.clone());
        }
    }
    Ok(crate::core::power::pow_node(base.clone(), exp.clone()))
}

/// Whether `e` is an order term with the variable `x` at zero.
pub fn is_order_at_zero(e: &Basic) -> bool {
    is_order(e) && parts(e).1.iter().all(|(_, p)| is_zero_number(p))
}

#[cfg(test)]
mod tests {
    use super::{contains, order};
    use crate::core::assumptions::Predicate;
    use crate::core::basic::Basic;
    use crate::core::parsing::parse;
    use crate::core::subs::subs;
    use crate::core::symbol::Symbol;

    fn at_infinity(text: &str) -> Basic {
        let x: Basic = Symbol::new("x", &[]).0;
        order(&parse(text, true).unwrap(), &[(x, Basic::oo())]).unwrap()
    }

    /// The comparison of `x**a` with `x**(-3)` at `oo` is undecided
    /// (sympy/sympy#32055 LO1).
    #[test]
    fn symbolic_powers_are_not_comparable() {
        let o: Basic = at_infinity("x**(-3)");
        for (text, inside) in [("x**a", None), ("x**(-4)", Some(true)), ("x**(-2)", Some(false))] {
            assert_eq!(contains(&o, &parse(text, true).unwrap()).unwrap(), inside, "{}", text);
        }
    }

    /// A monomial quotient in several variables is decided by the signs of
    /// its exponents, a sum is not by its terms alone.
    #[test]
    fn several_variables_go_to_the_point_together() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let zero: Basic = Basic::zero();
        let of = |text: &str| -> Basic {
            let limits: [(Basic, Basic); 2] = [(x.clone(), zero.clone()), (y.clone(), zero.clone())];
            order(&parse(text, true).unwrap(), &limits).unwrap()
        };
        let found = |o: &str, e: &str| contains(&of(o), &parse(e, true).unwrap()).unwrap();
        assert_eq!(found("x**2*y", "x**3*y**2"), Some(true));
        assert_eq!(found("x**3*y**2", "x**2*y"), Some(false));
        assert_eq!(found("x*y**2", "x**2*y"), None);
        assert_eq!(found("x**2 + y**2", "x*y"), None);
    }

    /// The variable of the replacement and its point (sympy/sympy#32055 LO4,
    /// LO15).
    #[test]
    fn the_point_after_a_substitution() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let p: Basic = Symbol::new("p", &[(Predicate::positive, true)]).0;
        let o: Basic = at_infinity("1/x");
        let scaled: Basic = crate::core::mul::mul(&[p, y.clone()]).unwrap();
        assert_eq!(subs(&o, &x, &scaled).unwrap().to_string(), "O(1/y, (y, oo))");
        let undecided: Basic = crate::core::mul::mul(&[x.clone(), y]).unwrap();
        assert!(subs(&o, &x, &undecided).is_err());
    }
}
