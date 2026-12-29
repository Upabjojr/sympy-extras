//! Port of `sympy_extras/integrals/integral.py`: the unevaluated integral
//! of the core, `Integral(f, x)` and `Integral(f, (x, a, b))` (the head
//! `Head::Integral`, arguments `(f, x)` or `(f, x, a, b)`): its free
//! symbols, substitution, derivative (Leibniz's rule), facts, series and
//! printing. Its `doit` is that of the integrators of
//! `indefinite`/`definite`.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::{facts_of, FactList, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::series::is_order;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;

/// `Integral(function, variable)` or, with the bounds, the definite one
/// (the constructor checks the arguments; the node never evaluates).
pub fn integral(function: &Basic, variable: &Basic, bounds: Option<(&Basic, &Basic)>) -> R {
    let mut args: Vec<Basic> = vec![function.clone(), variable.clone()];
    if let Some((a, b)) = bounds {
        args.push(a.clone());
        args.push(b.clone());
    }
    checked(&args)?;
    Ok(Basic::new(Head::Integral, args))
}

fn checked(args: &[Basic]) -> PolyResult<()> {
    let is_expr = |e: &Basic| !crate::core::logic::is_boolean(e) && !matches!(e.head(), Head::Tuple);
    let ok: bool = (args.len() == 2 || args.len() == 4) && args[1].is_symbol() && args.iter().all(is_expr);
    if ok {
        Ok(())
    } else {
        Err(PolyError::Type(format!(
            "invalid arguments of an Integral: ({})",
            args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")
        )))
    }
}

/// `NonElementaryIntegral(function, variable)` (`integrals/risch/risch.py`).
pub fn non_elementary(function: &Basic, variable: &Basic) -> R {
    let args: Vec<Basic> = vec![function.clone(), variable.clone()];
    checked(&args)?;
    Ok(Basic::new(Head::NonElementaryIntegral, args))
}

/// The node rebuilt from new arguments (`_evaluated`: no evaluation).
pub fn evaluated(args: &[Basic]) -> R {
    checked(args)?;
    Ok(Basic::new(Head::Integral, args.to_vec()))
}

/// `(function, variable, bounds)`.
pub fn parts(e: &Basic) -> (&Basic, &Basic, Option<(&Basic, &Basic)>) {
    let a = e.args();
    (&a[0], &a[1], if a.len() == 4 { Some((&a[2], &a[3])) } else { None })
}

/// The free symbols: an indefinite integral depends on its variable.
pub fn free_symbols(e: &Basic) -> BTreeSet<Basic> {
    let (f, v, bounds) = parts(e);
    let mut out: BTreeSet<Basic> = f.free_symbols();
    match bounds {
        None => {
            out.insert(v.clone());
        }
        Some((a, b)) => {
            out.remove(v);
            out.extend(a.free_symbols());
            out.extend(b.free_symbols());
        }
    }
    out
}

/// The variable of a definite integral is bound.
pub fn bound_symbols(e: &Basic) -> Vec<Basic> {
    let (_, v, bounds) = parts(e);
    if bounds.is_some() {
        vec![v.clone()]
    } else {
        Vec::new()
    }
}

/// `Integral.is_number`: a definite integral without free symbols.
pub fn is_number(e: &Basic) -> bool {
    parts(e).2.is_some() && free_symbols(e).is_empty()
}

/// The facts (`_eval_facts`): the commutativity of the integrand.
pub fn facts(e: &Basic) -> FactList {
    let mut found: FactList = FactList::new();
    if let Some(c) = facts_of(&e.args()[0]).get(&Predicate::commutative) {
        found.set(Predicate::commutative, *c);
    }
    found
}

/// The indefinite integral of `f` in `v` at `v = g(u)`, `g` a function of one
/// symbol `u`: `Integral(f(g(u))*g'(u), u)`, an antiderivative of `f` at
/// `g(u)` up to a constant (the series driver renames the variable to a
/// positive dummy and moves the point to 0, by which `Integral(exp(x),
/// x).series(x)` stayed unevaluated, sympy/sympy#11394, and the series at 1,
/// from the left and at `oo` were wrong); `None` for a number or an
/// expression in several symbols, or a `u` on which the integrand depends
/// otherwise (`_change_of_variable`).
fn change_of_variable(f: &Basic, v: &Basic, new: &Basic) -> PolyResult<Option<Basic>> {
    let symbols: BTreeSet<Basic> = new.free_symbols();
    let Some(u) = symbols.first().filter(|_| symbols.len() == 1) else {
        return Ok(None);
    };
    if u != v && f.free_symbols().contains(u) {
        return Ok(None);
    }
    let moved: Basic = crate::core::subs::subs(f, v, new)?;
    if !crate::core::expr::is_expr(&moved) {
        return Ok(None);
    }
    let g: Basic = if new == u {
        moved
    } else {
        crate::core::mul::mul(&[moved, crate::core::function::derivative(new, u)?])?
    };
    integral(&g, u, None).map(Some)
}

/// The substitution (`_subs`): the variable of an indefinite integral
/// changes with the integrand ([`change_of_variable`]), that of a definite
/// one is never replaced inside the integrand.
pub fn subs_partial(e: &Basic, old: &Basic, new: &Basic) -> PolyResult<Option<Basic>> {
    let (f, v, bounds) = parts(e);
    if bounds.is_none() && old == v && crate::core::expr::is_expr(new) {
        if let Some(changed) = change_of_variable(f, v, new)? {
            return Ok(Some(changed));
        }
    }
    let subs = |x: &Basic| crate::core::subs::subs(x, old, new);
    let nf: Basic = if old == v { f.clone() } else { subs(f)? };
    match bounds {
        None => {
            if old == v || nf == *f {
                return Ok(Some(e.clone()));
            }
            if matches!(e.head(), Head::NonElementaryIntegral) {
                return Ok(Some(non_elementary(&nf, v)?));
            }
            if new.free_symbols().contains(v) && !old.free_symbols().contains(v) && crate::core::expr::is_expr(new) {
                // what the integration holds constant becomes a function of its variable: the substitution
                // comes after the integration (Integral(cos(x + y), x) at y = x was Integral(cos(2*x), x))
                use crate::core::function::subs_node;
                if old.is_symbol() {
                    return Ok(Some(subs_node(e, vec![old.clone()], vec![new.clone()])));
                }
                let constant: Basic = crate::core::symbol::Dummy::new("c", &[]).0;
                let g: Basic = crate::core::subs::subs(f, old, &constant)?;
                return Ok(Some(subs_node(
                    &integral(&g, v, None)?,
                    vec![constant],
                    vec![new.clone()],
                )));
            }
            Ok(Some(integral(&nf, v, None)?))
        }
        Some((a, b)) => {
            let (na, nb) = (subs(a)?, subs(b)?);
            if nf == *f && na == *a && nb == *b {
                return Ok(Some(e.clone()));
            }
            Ok(Some(integral(&nf, v, Some((&na, &nb)))?))
        }
    }
}

/// The derivative (`_eval_derivative_node`): the integrand for the
/// variable of an indefinite integral, under the integral sign otherwise,
/// Leibniz's rule for a definite one.
pub fn derivative(e: &Basic, s: &Basic) -> R {
    use crate::core::function::derivative as d;
    let (f, v, bounds) = parts(e);
    match bounds {
        None => {
            if s == v {
                return Ok(f.clone());
            }
            if !f.free_symbols().contains(s) {
                return Ok(Basic::zero());
            }
            integral(&d(f, s)?, v, None)
        }
        Some((lower, upper)) => {
            if !free_symbols(e).contains(s) {
                return Ok(Basic::zero());
            }
            let mut result: Basic = Basic::zero();
            if f.free_symbols().contains(s) && s != v {
                result = integral(&d(f, s)?, v, Some((lower, upper)))?;
            }
            if upper.free_symbols().contains(s) {
                let term: Basic = crate::core::mul::mul(&[crate::core::subs::subs(f, v, upper)?, d(upper, s)?])?;
                result = crate::core::add::add(&[result, term])?;
            }
            if lower.free_symbols().contains(s) {
                let term: Basic = crate::core::mul::mul(&[crate::core::subs::subs(f, v, lower)?, d(lower, s)?])?;
                result = crate::core::add::sub(&result, &term)?;
            }
            Ok(result)
        }
    }
}

/// `Integral(f, x)` or `Integral(f, (x, a, b))` printed.
pub fn print(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let (f, v, bounds) = parts(e);
    match bounds {
        None => format!("Integral({}, {})", doprint(f), doprint(v)),
        Some((a, b)) => format!(
            "Integral({}, ({}, {}, {}))",
            doprint(f),
            doprint(v),
            doprint(a),
            doprint(b)
        ),
    }
}

/// The integral by `indefinite_integral` or `definite_integral` (itself
/// again when it is not found), the integrals of its integrand evaluated
/// first (`doit`).
pub fn doit(e: &Basic) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let (function, x, bounds) = parts(e);
    // the integrals of the integrand first, as SymPy's deep doit:
    // Integral(Integral(x*y, x), y).doit() stayed, the integrators do not
    // look into a node
    let inner: Basic = if function.preorder().iter().any(|n| matches!(n.head(), Head::Integral)) {
        crate::core::function::doit(function)?
    } else {
        function.clone()
    };
    let f: &Basic = &inner;
    match bounds {
        None => crate::integrals::indefinite::indefinite_integral(f, x, &[], true),
        Some((a, b)) => crate::integrals::definite::definite_integral(
            f,
            x,
            a,
            b,
            &[],
            &crate::integrals::definite::Options::default(),
        ),
    }
}

// ---------------------------------------------------------------------
// the series

fn plus(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn minus(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn times(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn has_order(e: &Basic) -> bool {
    e.preorder().iter().any(is_order)
}
/// `e.has(nan, oo, -oo, zoo)`.
fn undefined(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::NaN | Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    })
}
/// The value of an integral, its products expanded.
fn expanded_value(function: &Basic, variable: &Basic, bounds: Option<(&Basic, &Basic)>) -> R {
    let value: Basic = crate::core::function::doit(&integral(function, variable, bounds)?)?;
    crate::core::function::expand_mul(&value, true)
}

/// The series of the integral `e` (`_eval_nseries`).
pub fn nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    let (f, v, bounds) = parts(e);
    integral_nseries(f, v, bounds, x, n, logx)
}

/// The leading term of the integral `e` (`_eval_as_leading_term`; SymPy
/// leaves the integral as it is: `Integral(sin(t), (t, 0, x))` was its own
/// leading term).
pub fn as_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    for n in [1, 2, 4, 8] {
        let series: Basic = nseries(e, x, n, logx)?;
        if crate::integrals::definite::is_unevaluated(&series) {
            return Ok(e.clone());
        }
        let ordered: bool = has_order(&series);
        let known: Basic = if ordered {
            crate::core::order::remove_o(&series)?
        } else {
            series
        };
        if known != Basic::zero() {
            return crate::core::series::as_leading_term(&known, std::slice::from_ref(x), logx, cdir);
        }
        if !ordered {
            return Ok(known);
        }
    }
    Ok(e.clone())
}

/// The series of an integral: the series of the integrand (in the variable
/// of integration when `x` is a bound) integrated term by term, its order
/// term multiplied by `x` (`integral_nseries`).
///
/// That series in the variable of integration holds near 0 alone: with `x`
/// for a bound and `c` for the other one, `Integral(f, (t, 0, c))` is a
/// constant of its own, the terms of `f` which are singular at 0 integrated
/// to `c` apart (SymPy integrates the truncated series up to `c`:
/// `Integral(exp(t), (t, x, 1))` has the constant term `5/3` for `E - 1`;
/// sympy/sympy#31287).
pub fn integral_nseries(
    function: &Basic,
    variable: &Basic,
    bounds: Option<(&Basic, &Basic)>,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
) -> R {
    let mut symb: &Basic = x;
    if let Some((a, b)) = bounds {
        let is_bound: bool = a == x || b == x;
        let plain = |e: &Basic| e == x || *e == Basic::zero();
        if (a.free_symbols().contains(x) || b.free_symbols().contains(x)) && !(is_bound && plain(a) && plain(b)) {
            return series_in_a_bound(function, variable, (a, b), x, n, logx);
        }
        if is_bound {
            symb = variable;
        }
    }
    let (terms, orders) = integrated_series(function, symb, x, n, logx)?;
    plus(&expanded_value(&terms, variable, bounds)?, &times(&orders, x)?)
}

/// The terms of the series of `function` in `symb` at 0 and its order
/// terms, written in `x` (`_integrated_series`).
fn integrated_series(
    function: &Basic,
    symb: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
) -> PolyResult<(Basic, Basic)> {
    let series: Basic = crate::core::series::nseries(function, symb, n, logx, &Basic::zero())?;
    let (mut terms, mut orders): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
    for t in crate::core::expr::terms_of(&series) {
        if has_order(&t) {
            orders.push(subs(&t, symb, x)?);
        } else {
            terms.push(t);
        }
    }
    Ok((crate::core::add::add(&terms)?, crate::core::add::add(&orders)?))
}

/// The series of `Integral(function, (variable, a, b))` with `x` in a bound
/// and not both of them 0 or `x`. One bound which is `x`: the integral from
/// `x` to `c` is that of the singular terms `s` of the series from `x` to
/// `c`, and that of `function - s` from 0 to `c` less the one from 0 to `x`.
/// Other bounds: the value at `x = 0` and the integral of the series of the
/// derivative by Leibniz's rule, when both are regular there. The integral
/// itself when it depends on `x` otherwise too, or a constant is not found
/// (`_series_in_a_bound`).
fn series_in_a_bound(
    function: &Basic,
    variable: &Basic,
    bounds: (&Basic, &Basic),
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
) -> R {
    use crate::core::function::doit;
    let zero: Basic = Basic::zero();
    let unexpanded: Basic = integral(function, variable, Some(bounds))?;
    if function.free_symbols().contains(x) {
        return Ok(unexpanded);
    }
    let (lower, upper) = bounds;
    if (lower == x || upper == x) && !(lower.free_symbols().contains(x) && upper.free_symbols().contains(x)) {
        let (sign, other): (i64, &Basic) = if lower == x { (-1, upper) } else { (1, lower) };
        let (terms, orders) = integrated_series(function, variable, x, n, logx)?;
        let mut singular_terms: Vec<Basic> = Vec::new();
        for t in crate::core::expr::terms_of(&terms) {
            if t.free_symbols().contains(variable) && undefined(&subs(&t, variable, &zero)?) {
                singular_terms.push(t);
            }
        }
        let singular: Basic = crate::core::add::add(&singular_terms)?;
        let constant: Basic = doit(&integral(&minus(function, &singular)?, variable, Some((&zero, other)))?)?;
        let near: Basic = expanded_value(&minus(&terms, &singular)?, variable, Some((&zero, x)))?;
        // (the expansion is that for x > 0)
        let apart: Basic = if singular == zero {
            zero
        } else {
            let positive: Basic = Dummy::new("x", &[(Predicate::positive, true)]).0;
            let value: Basic = doit(&integral(&singular, variable, Some((&positive, other)))?)?;
            subs(&value, &positive, x)?
        };
        let unevaluated = crate::integrals::definite::is_unevaluated;
        if undefined(&constant) || unevaluated(&near) || unevaluated(&apart) {
            return Ok(unexpanded);
        }
        // the integral from c to x: that of s, less the constant, plus the one from 0 to x
        let regular: Basic = minus(&minus(&near, &constant)?, &apart)?;
        return plus(&times(&Basic::int(sign), &regular)?, &times(&orders, x)?);
    }
    let slope: Basic = crate::core::function::derivative(&unexpanded, x)?;
    let (terms, orders) = integrated_series(&slope, x, x, n, logx)?;
    let start: (Basic, Basic) = (subs(lower, x, &zero)?, subs(upper, x, &zero)?);
    if undefined(&start.0) || undefined(&start.1) || undefined(&subs(&terms, x, &zero)?) {
        return Ok(unexpanded);
    }
    let constant: Basic = doit(&integral(function, variable, Some((&start.0, &start.1)))?)?;
    if undefined(&constant) {
        return Ok(unexpanded);
    }
    let grown: Basic = expanded_value(&subs(&terms, x, variable)?, variable, Some((&zero, x)))?;
    plus(&plus(&constant, &grown)?, &times(&orders, x)?)
}
