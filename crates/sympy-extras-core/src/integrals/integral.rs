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

/// Differentiation under the integral sign (Leibniz's rule), with the jumps
/// of a `Piecewise` of the integrand at points which move with `s`
/// ([`jump_part`], `DiracDelta` terms); the unevaluated derivative when such
/// a jump is not handled (`_eval_derivative_node`).
pub fn derivative(e: &Basic, s: &Basic) -> R {
    use crate::core::function::{derivative as d, derivative_node};
    let (f, v, bounds) = parts(e);
    let unevaluated = || derivative_node(e, &[(s.clone(), 1)]);
    let zero: Basic = Basic::zero();
    let mut jump: Basic = zero.clone();
    let depends: bool = f.free_symbols().contains(s);
    if s != v && depends {
        match jump_part(f, v, s)? {
            Some(found) => jump = found,
            None => return Ok(unevaluated()),
        }
    }
    let Some((lower, upper)) = bounds else {
        if s == v {
            return Ok(f.clone());
        }
        if !depends {
            return Ok(zero);
        }
        // under the integral sign, as SymPy's Integral._eval_derivative
        let under: Basic = integral(&d(f, s)?, v, None)?;
        if jump == zero {
            return Ok(under);
        }
        return plus(&under, &integral(&jump, v, None)?);
    };
    if !free_symbols(e).contains(s) {
        return Ok(zero);
    }
    // Leibniz's rule
    let mut result: Basic = zero.clone();
    if depends && s != v {
        for part in [&d(f, s)?, &jump] {
            if *part != zero {
                result = plus(&result, &integral(part, v, Some((lower, upper)))?)?;
            }
        }
    }
    for (end, sign) in [(upper, 1), (lower, -1)] {
        if !end.free_symbols().contains(s) {
            continue;
        }
        // with a jump, the mean of the values on both sides of the end, where the jump may sit: its
        // DiracDelta counts for half there (Heaviside(0) = 1/2), and the derivative of the integral of
        // Piecewise((1, x < y), (0, True)) over (0, y) came out 1/2 with the value at the end
        let value: Basic = if jump == zero {
            subs(f, v, end)?
        } else {
            match mean_at(f, v, end)? {
                Some(value) => value,
                None => return Ok(unevaluated()),
            }
        };
        let term: Basic = crate::core::mul::mul(&[Basic::int(sign), value, d(end, s)?])?;
        result = plus(&result, &term)?;
    }
    Ok(result)
}

/// The part of the derivative of `f` in `s`, in the sense of distributions
/// in `x`, which the derivative of the branches of its `Piecewise` leaves
/// out: `DiracDelta` terms at the points where a condition between `x` and
/// `s` changes, so that the integral in `x` of `f.diff(s)` plus this part is
/// the derivative in `s` of the integral (sympy/sympy#32181 PI4). `0` when no
/// condition has both `x` and `s`; `None` when one is not a Boolean
/// combination of relations whose sides differ by a polynomial in `x`.
///
/// The `Piecewise` is brought to the top (`piecewise_fold`) and each branch
/// `F_i` is weighted by the indicator of where it applies, its condition and
/// none before it: `Heaviside(q - p)` for `p < q` (and `p <= q`, the two
/// differing on a point), `0` for an equation in `x` (a point), `1` for an
/// inequation, products and complements for `And`, `Or` and `Not`; a
/// condition without `x` stays a `Piecewise`, constant in `s` as
/// `Piecewise.diff` holds it. The part is the sum of `F_i` times the
/// derivative in `s` of its indicator. `Piecewise.diff` holds the conditions
/// constant, as SymPy's does (the derivative almost everywhere), and SymPy's
/// `Integral._eval_derivative` left the jumps out: the derivative of
/// `Integral(Piecewise((x*y, x < y), (0, True)), (x, 0, 2))` was `y**2/2`
/// instead of `3*y**2/2` for `0 < y < 2` (`jump_part`).
pub fn jump_part(f: &Basic, x: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::function::derivative as d;
    let mixed = |node: &Basic| {
        matches!(node.head(), Head::Piecewise)
            && node.args().iter().any(|pair| {
                let free: BTreeSet<Basic> = pair.args()[1].free_symbols();
                free.contains(x) && free.contains(s)
            })
    };
    let has_mixed = |e: &Basic| e.preorder().iter().any(mixed);
    if !has_mixed(f) {
        return Ok(Some(Basic::zero()));
    }
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(f, Some(true))?;
    if !matches!(folded.head(), Head::Piecewise) {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let mut total: Basic = Basic::zero();
    let mut before: Basic = one.clone();
    for pair in folded.args() {
        let (value, condition) = (&pair.args()[0], &pair.args()[1]);
        if has_mixed(value) {
            return Ok(None);
        }
        let Some(found) = indicator(condition, x)? else {
            return Ok(None);
        };
        total = plus(&total, &times(value, &d(&times(&before, &found)?, s)?)?)?;
        before = times(&before, &minus(&one, &found)?)?;
    }
    Ok(Some(total))
}

/// The mean of the limits of `f` at `x = point` from the right and from the
/// left, each `Piecewise` by the branch which holds there
/// (`piecewise_germs`); `None` when a branch is not decided or a limit is not
/// a value (`_mean_at`).
fn mean_at(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<Option<Basic>> {
    let t: Basic = Dummy::new("t", &[(Predicate::positive, true)]).0;
    let mut total: Basic = Basic::zero();
    for side in [t.clone(), crate::core::mul::neg(&t)?] {
        let germ: Basic = piecewise_germs(&subs(f, x, &plus(point, &side)?)?, &t)?;
        let undecided =
            |node: &Basic| matches!(node.head(), Head::ExprCondPair) && node.args()[1].free_symbols().contains(&t);
        if germ.preorder().iter().any(undecided) {
            // (a condition which is not decided next to the end)
            return Ok(None);
        }
        let value: Basic = subs(&germ, &t, &Basic::zero())?;
        if value
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity))
        {
            return Ok(None);
        }
        total = plus(&total, &value)?;
    }
    crate::core::mul::div(&total, &Basic::int(2)).map(Some)
}

// WAVE29: owned by base: crate::functions::elementary::piecewise_germs::piecewise_germs(e: &Basic, x: &Basic) -> PolyResult<Basic>
fn piecewise_germs(e: &Basic, _x: &Basic) -> R {
    Ok(e.clone())
}

/// The indicator of the condition `c` almost everywhere in `x`, as
/// [`jump_part`] writes it (`None` for a condition it does not handle)
/// (`_indicator`, whose argument `s` is not used).
fn indicator(c: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::basic::RelOp;
    let (zero, one): (Basic, Basic) = (Basic::zero(), Basic::one());
    match c.head() {
        Head::BooleanTrue => return Ok(Some(one)),
        Head::BooleanFalse => return Ok(Some(zero)),
        _ => {}
    }
    if !crate::core::logic::is_boolean(c) {
        return Ok(None);
    }
    if !c.free_symbols().contains(x) {
        // (a condition on the parameters: constant, as Piecewise.diff holds it)
        return crate::functions::elementary::piecewise::piecewise(&[
            (one, c.clone()),
            (zero, crate::core::logic::true_()),
        ])
        .map(Some);
    }
    match c.head() {
        Head::And | Head::Or => {
            let conjunction: bool = matches!(c.head(), Head::And);
            let mut found: Vec<Option<Basic>> = Vec::new();
            for a in c.args() {
                found.push(indicator(a, x)?);
            }
            let mut product: Basic = one.clone();
            for part in found {
                let Some(part) = part else {
                    return Ok(None);
                };
                product = times(&product, &if conjunction { part } else { minus(&one, &part)? })?;
            }
            Ok(Some(if conjunction { product } else { minus(&one, &product)? }))
        }
        Head::Not => match indicator(&c.args()[0], x)? {
            Some(inner) => minus(&one, &inner).map(Some),
            None => Ok(None),
        },
        Head::Relational(op) => {
            let difference: Basic = minus(&c.args()[1], &c.args()[0])?;
            let polynomial = crate::core::expr::polynomial_like(
                &difference,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Polynomial,
            );
            if polynomial != Some(true) {
                return Ok(None);
            }
            let argument: Basic = match op {
                RelOp::Eq => return Ok(Some(zero)),
                RelOp::Ne => return Ok(Some(one)),
                RelOp::Lt | RelOp::Le => difference,
                RelOp::Gt | RelOp::Ge => crate::core::mul::neg(&difference)?,
            };
            crate::functions::special::delta_functions::heaviside(&argument, None).map(Some)
        }
        _ => Ok(None),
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
