//! Port of `Lambda` of `sympy_extras/core/function.py`: the anonymous
//! function `Lambda(x, expr)`, [`Head::Lambda`] with the arguments
//! `(Tuple(variables), expr)`. Calling it substitutes ([`call`]).

use std::collections::{BTreeSet, HashMap};

use super::basic::{Basic, Head};
use super::symbol::Dummy;
use crate::error::{PolyError, PolyResult};

/// `Lambda(variables, expr)`.
pub fn lambda(variables: &[Basic], expr: &Basic) -> PolyResult<Basic> {
    if let Some(v) = variables.iter().find(|v| !v.is_symbol()) {
        return Err(PolyError::Type(format!("a symbol is expected, got {}", v)));
    }
    if !super::expr::is_expr(expr) {
        return Err(PolyError::Type(format!("an expression is expected, got {}", expr)));
    }
    Ok(Basic::new(
        Head::Lambda,
        vec![Basic::new(Head::Tuple, variables.to_vec()), expr.clone()],
    ))
}

/// The node of the arguments of a `Lambda` (`Lambda._rebuild`).
pub fn rebuild_lambda(args: &[Basic]) -> PolyResult<Basic> {
    if !matches!(args[0].head(), Head::Tuple) {
        return Err(PolyError::Type(format!(
            "a tuple of variables is expected, got {}",
            args[0]
        )));
    }
    lambda(args[0].args(), &args[1])
}

/// The variables of a `Lambda` (`variables`, `signature`).
pub fn variables(f: &Basic) -> &[Basic] {
    f.args()[0].args()
}

/// The expression of a `Lambda` (`expr`).
pub fn body(f: &Basic) -> &Basic {
    &f.args()[1]
}

/// Whether the function maps its single variable to itself (`is_identity`).
pub fn is_identity(f: &Basic) -> bool {
    variables(f).len() == 1 && *body(f) == variables(f)[0]
}

/// The free symbols of the expression which are not variables.
pub fn free_symbols(f: &Basic) -> BTreeSet<Basic> {
    let bound: &[Basic] = variables(f);
    body(f)
        .free_symbols()
        .into_iter()
        .filter(|s| !bound.contains(s))
        .collect()
}

/// `f(*values)` (`Lambda.__call__`).
pub fn call(f: &Basic, values: &[Basic]) -> PolyResult<Basic> {
    let names: &[Basic] = variables(f);
    if values.len() != names.len() {
        return Err(PolyError::Type(format!(
            "{} takes {} arguments, {} given",
            f,
            names.len(),
            values.len()
        )));
    }
    at_once(body(f), names, values)
}

/// `expr` with the values in place of the variables, all at once: one after
/// the other, `Lambda((x, y), x + 2*y)(y, x)` was `3*x` (`_at_once`).
fn at_once(expr: &Basic, variables: &[Basic], values: &[Basic]) -> PolyResult<Basic> {
    let mut apart: HashMap<Basic, Basic> = HashMap::new();
    for v in variables {
        let mixed: bool = variables
            .iter()
            .zip(values)
            .any(|(w, a)| v != w && a.free_symbols().contains(v));
        if mixed && !apart.contains_key(v) {
            let dummy: Basic = match v.head() {
                Head::Symbol(d) | Head::Dummy(d, _) => Dummy::new(&d.name, &d.given).0,
                Head::Wild(w) => Dummy::new(&w.symbol.name, &w.symbol.given).0,
                _ => Dummy::new(&v.to_string(), &[]).0,
            };
            apart.insert(v.clone(), dummy);
        }
    }
    let moved: Basic = if apart.is_empty() {
        expr.clone()
    } else {
        super::function::xreplace_evaluated(expr, &apart)?
    };
    let pairs: Vec<(Basic, Basic)> = variables
        .iter()
        .zip(values)
        .map(|(v, a)| (apart.get(v).unwrap_or(v).clone(), a.clone()))
        .collect();
    super::subs::subs_pairs(&moved, &pairs)
}

/// `Lambda._subs_partial`: a bound variable may be renamed; it is not
/// replaced by a value, nor by a symbol which is in the expression
/// (`Lambda(x, x*y).subs(x, y)` was `Lambda(y, y**2)`).
pub fn subs_partial(f: &Basic, old: &Basic, new: &Basic) -> Option<Basic> {
    let names: &[Basic] = variables(f);
    if names.contains(old) && (!new.is_symbol() || names.contains(new) || body(f).free_symbols().contains(new)) {
        return Some(f.clone());
    }
    None
}

/// The callables of the tree (`Lambda`) applied to `values`
/// (`Basic.rcall`).
pub fn rcall(e: &Basic, values: &[Basic]) -> PolyResult<Basic> {
    if matches!(e.head(), Head::Lambda) {
        return call(e, values);
    }
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in e.args() {
        args.push(rcall(a, values)?);
    }
    super::function::rebuild_evaluated(e, args)
}

/// `Lambda(x, e)`, `Lambda((x, y), e)` (`Lambda._sympystr`).
pub fn print(f: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let names: Vec<String> = variables(f).iter().map(doprint).collect();
    if names.len() == 1 {
        return format!("Lambda({}, {})", names[0], doprint(body(f)));
    }
    format!("Lambda(({}), {})", names.join(", "), doprint(body(f)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::add::add;
    use crate::core::mul::mul;
    use crate::core::subs::subs;
    use crate::core::Symbol;

    #[test]
    fn docstring_examples() {
        let x: Basic = Symbol::new("x", &[]).0;
        let y: Basic = Symbol::new("y", &[]).0;
        let square: Basic = lambda(
            std::slice::from_ref(&x),
            &crate::core::power::pow(&x, &Basic::int(2)).unwrap(),
        )
        .unwrap();
        assert_eq!(call(&square, &[Basic::int(3)]).unwrap(), Basic::int(9));
        assert_eq!(square.to_string(), "Lambda(x, x**2)");
        // the values at once
        let e: Basic = add(&[x.clone(), mul(&[Basic::int(2), y.clone()]).unwrap()]).unwrap();
        let f: Basic = lambda(&[x.clone(), y.clone()], &e).unwrap();
        assert_eq!(call(&f, &[y.clone(), x.clone()]).unwrap().to_string(), "2*x + y");
        assert!(call(&f, std::slice::from_ref(&x)).is_err());
        // the bound variables are not captured
        let g: Basic = lambda(std::slice::from_ref(&x), &mul(&[x.clone(), y.clone()]).unwrap()).unwrap();
        assert_eq!(g.free_symbols().into_iter().collect::<Vec<Basic>>(), vec![y.clone()]);
        assert_eq!(subs(&g, &x, &y).unwrap(), g);
        assert_eq!(subs(&g, &x, &Basic::int(2)).unwrap(), g);
        let h: Basic = subs(&g, &y, &x).unwrap();
        assert_eq!(call(&h, &[Basic::int(5)]).unwrap().to_string(), "5*x");
    }
}
