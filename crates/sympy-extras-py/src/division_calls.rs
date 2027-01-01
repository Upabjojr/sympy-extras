//! The calls of the bridge on the division of polynomials
//! (`logic_call('division', ...)`): the functions `div`, `pdiv`, `reduced`,
//! `groebner` and their relatives of `polys/polytools.py`, and their cases of the
//! parameters (`polys/divisioncases.py`).

use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::core::logic::{false_, true_};
use sympy_extras_core::error::{value_error, PolyError, PolyResult};
use sympy_extras_core::polys::polytools::{self as pt, GroebnerBasis, Poly, PolyOrExpr};
use sympy_extras_core::polys::rings::MonomialOrder;

type R = PolyResult<Basic>;

fn tuple(v: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, v)
}

fn symbol(name: &str) -> Basic {
    sympy_extras_core::core::symbol::Symbol::new(name, &[]).0
}

/// The text of a symbol, `None` for `NONE`.
fn text(e: &Basic) -> Option<String> {
    let found: String = match e.head() {
        Head::Symbol(d) => d.name.clone(),
        _ => e.to_string(),
    };
    Some(found).filter(|t| t != "NONE")
}

fn boolean(b: bool) -> Basic {
    if b {
        true_()
    } else {
        false_()
    }
}

/// `true`, `false` or `NONE`.
fn flag(e: &Basic) -> Option<bool> {
    sympy_extras_core::core::logic::truth(e)
}

/// A polynomial given as `Tuple(expression, Tuple(gens), domain | NONE)`, the
/// domain `true` for the option `extension=True`.
fn poly(e: &Basic) -> PolyResult<Poly> {
    match e.args() {
        [f, gens, domain] if flag(domain) == Some(true) => {
            Poly::with_extension(f, gens.args(), &pt::Extension::Automatic)
        }
        [f, gens, domain] => match text(domain) {
            Some(name) => Poly::with_domain(f, gens.args(), &name),
            None => Poly::new(f, gens.args()),
        },
        _ => Err(value_error(format!("{} is no polynomial", e))),
    }
}

/// An expression, or a polynomial ([`poly`]).
fn argument(e: &Basic) -> PolyResult<PolyOrExpr> {
    Ok(if matches!(e.head(), Head::Tuple) {
        PolyOrExpr::Poly(poly(e)?)
    } else {
        PolyOrExpr::Expr(e.clone())
    })
}

fn arguments(e: &Basic) -> PolyResult<Vec<PolyOrExpr>> {
    e.args().iter().map(argument).collect()
}

fn order(e: &Basic) -> PolyResult<MonomialOrder> {
    MonomialOrder::named(&text(e).unwrap_or_default())
}

fn pair((q, r): (Basic, Basic)) -> Basic {
    tuple(vec![q, r])
}

fn reduction((quotients, r): (Vec<Basic>, Basic)) -> Basic {
    tuple(vec![tuple(quotients), r])
}

/// `Tuple(str(basis), domain, Tuple(expressions), Tuple(str of the polynomials),
/// is_zero_dimensional)`.
fn basis(g: &GroebnerBasis) -> R {
    let polys: Vec<Basic> = g
        .polys
        .iter()
        .map(|p| Ok(symbol(&p.to_str()?)))
        .collect::<PolyResult<_>>()?;
    Ok(tuple(vec![
        symbol(&g.to_str()?),
        symbol(&g.domain.name()),
        tuple(g.exprs()?),
        tuple(polys),
        boolean(g.is_zero_dimensional()?),
    ]))
}

fn cases<T>(found: Vec<(Basic, T)>, shown: impl Fn(T) -> R) -> R {
    let pairs: Vec<Basic> = found
        .into_iter()
        .map(|(c, answer)| Ok(tuple(vec![c, shown(answer)?])))
        .collect::<PolyResult<_>>()?;
    Ok(tuple(pairs))
}

/// - `(div | quo | rem | div_cases, f, g, Tuple(gens), domain | NONE, auto |
///   NONE)`;
/// - `(exquo | pdiv | prem | pquo | pexquo, f, g, Tuple(gens), domain | NONE)`;
/// - `(reduced | reduced_cases, f, Tuple(divisors), Tuple(gens), order, domain |
///   NONE, auto | NONE)`;
/// - `(groebner | groebner_cases, Tuple(polys), Tuple(gens), order, domain |
///   NONE, method | NONE)`, and with one argument more `(groebner_reduce, ...,
///   f)`, `(groebner_contains, ..., f)`, `(groebner_fglm, ..., order)`,
///   `(groebner_equals, ..., Tuple(list))`;
/// - `(poly_div | poly_quo | poly_rem, f, g, auto)`, `(poly_pdiv | poly_prem |
///   poly_pquo | poly_pexquo, f, g)`: the methods of `Poly`, the strings of the
///   answers as symbols.
///
/// A polynomial among the arguments is `Tuple(expression, Tuple(gens), domain |
/// NONE)` ([`poly`]).
pub fn call(a: &[Basic]) -> R {
    let op: String = text(&a[0]).unwrap_or_default();
    let domain = |k: usize| a.get(k).and_then(text);
    match op.as_str() {
        "div" | "quo" | "rem" | "div_cases" | "exquo" | "pdiv" | "prem" | "pquo" | "pexquo" => {
            let (f, g, gens) = (argument(&a[1])?, argument(&a[2])?, a[3].args());
            let domain: Option<String> = domain(4);
            let domain: Option<&str> = domain.as_deref();
            let auto: Option<bool> = a.get(5).and_then(flag);
            match op.as_str() {
                "div" => Ok(pair(pt::div(&f, &g, gens, domain, auto)?)),
                "quo" => pt::quo(&f, &g, gens, domain, auto),
                "rem" => pt::rem(&f, &g, gens, domain, auto),
                "div_cases" => cases(pt::div_by_cases(&f, &g, gens, domain, auto)?, |p| Ok(pair(p))),
                "exquo" => pt::exquo(&f, &g, gens, domain),
                "pdiv" => Ok(pair(pt::pdiv(&f, &g, gens, domain)?)),
                "prem" => pt::prem(&f, &g, gens, domain),
                "pquo" => pt::pquo(&f, &g, gens, domain),
                _ => pt::pexquo(&f, &g, gens, domain),
            }
        }
        "reduced" | "reduced_cases" => {
            let (f, divisors, gens, order) = (argument(&a[1])?, arguments(&a[2])?, a[3].args(), order(&a[4])?);
            let domain: Option<String> = domain(5);
            let domain: Option<&str> = domain.as_deref();
            let auto: Option<bool> = a.get(6).and_then(flag);
            if op == "reduced" {
                return Ok(reduction(pt::reduced(&f, &divisors, gens, &order, domain, auto)?));
            }
            cases(
                pt::reduced_by_cases(&f, &divisors, gens, &order, domain, auto)?,
                |found| Ok(reduction(found)),
            )
        }
        "groebner" | "groebner_cases" | "groebner_reduce" | "groebner_contains" | "groebner_fglm"
        | "groebner_equals" => {
            let (given, gens, by) = (arguments(&a[1])?, a[2].args(), order(&a[3])?);
            let (domain, method): (Option<String>, Option<String>) = (domain(4), a.get(5).and_then(text));
            let (domain, method): (Option<&str>, Option<&str>) = (domain.as_deref(), method.as_deref());
            if op == "groebner_cases" {
                let found = pt::groebner_by_cases(&given, gens, &by, domain, method)?;
                return cases(found, |g| basis(&g));
            }
            let found: GroebnerBasis = pt::groebner(&given, gens, &by, domain, method)?;
            match op.as_str() {
                "groebner_reduce" => Ok(reduction(found.reduce(&argument(&a[6])?, true)?)),
                "groebner_contains" => Ok(boolean(found.contains(&argument(&a[6])?)?)),
                "groebner_fglm" => basis(&found.fglm(&order(&a[6])?)?),
                "groebner_equals" => Ok(boolean(found.equals_list(&arguments(&a[6])?)?)),
                _ => basis(&found),
            }
        }
        "poly_div" | "poly_quo" | "poly_rem" | "poly_pdiv" | "poly_prem" | "poly_pquo" | "poly_pexquo" => {
            let (f, g) = (poly(&a[1])?, poly(&a[2])?);
            let auto: bool = a.get(3).and_then(flag).unwrap_or(true);
            let shown = |p: Poly| -> R { Ok(symbol(&p.to_str()?)) };
            let both = |(q, r): (Poly, Poly)| -> R { Ok(tuple(vec![shown(q)?, shown(r)?])) };
            match op.as_str() {
                "poly_div" => both(f.div_auto(&g, auto)?),
                "poly_quo" => shown(f.quo_auto(&g, auto)?),
                "poly_rem" => shown(f.rem_auto(&g, auto)?),
                "poly_pdiv" => both(f.pdiv(&g)?),
                "poly_prem" => shown(f.prem(&g)?),
                "poly_pquo" => shown(f.pquo(&g)?),
                _ => shown(f.pexquo(&g)?),
            }
        }
        _ => Err(PolyError::Value(format!("unknown call {}", op))),
    }
}
