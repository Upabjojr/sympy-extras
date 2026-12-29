//! Port of `sympy_extras/concrete/expr_with_limits.py`: `Sum(f, (i, a, b),
//! ...)` and `Product(f, (i, a, b), ...)` (the heads `Head::Sum`,
//! `Head::Product`, the function then a `Tuple(i, a, b)` per limit),
//! unevaluated, with SymPy's constructors `sum_` and `product_` (nested
//! nodes of the same kind merged, the `Piecewise` depending on the
//! variables folded); the bound variables (`free_symbols`, substitution)
//! and the printing. `doit` is in [`super::summations`] and
//! [`super::products`].

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::{facts_of, FactList, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;

/// The limits `(variable, lower, upper)` of a node.
pub fn limits(e: &Basic) -> Vec<(Basic, Basic, Basic)> {
    e.args()[1..]
        .iter()
        .map(|l| (l.args()[0].clone(), l.args()[1].clone(), l.args()[2].clone()))
        .collect()
}

/// Whether a node is a `Sum` or a `Product`.
pub fn is_expr_with_limits(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum | Head::Product)
}

/// The least and the greatest integer of `interval`: a sum or a product over
/// an interval runs over the integers in it, an open end excluded (`(x,
/// Interval.open(2, 5))` is `(x, 3, 4)`, where SymPy took `(x, 2, 5)`,
/// sympy/sympy#14587), a non-integer end rounded inwards (`ceiling` of the
/// start, `floor` of the end) (`_integer_ends`).
fn integer_ends(interval: &Basic) -> PolyResult<(Basic, Basic)> {
    use crate::core::add::{add, sub};
    use crate::functions::elementary::integers::{ceiling, floor};
    let (a, b, left_open, right_open) = crate::sets::sets::interval_parts(interval);
    let one: Basic = Basic::one();
    let yes = |e: &Basic, p: Predicate| is(e, p) == Some(true);
    let lo: Basic = if yes(&a, Predicate::infinite) {
        a
    } else if yes(&a, Predicate::integer) {
        if left_open {
            add(&[a, one.clone()])?
        } else {
            a
        }
    } else if left_open {
        add(&[floor(&a)?, one.clone()])?
    } else {
        ceiling(&a)?
    };
    let hi: Basic = if yes(&b, Predicate::infinite) {
        b
    } else if yes(&b, Predicate::integer) {
        if right_open {
            sub(&b, &one)?
        } else {
            b
        }
    } else if right_open {
        sub(&ceiling(&b)?, &one)?
    } else {
        floor(&b)?
    };
    Ok((lo, hi))
}

/// The limit `(variable, lower, upper)` given by a `Tuple(variable, lower,
/// upper)`, or by a `Tuple(variable, interval)` for the integers in the
/// interval (`_limit`).
pub fn check_limit(l: &Basic) -> PolyResult<(Basic, Basic, Basic)> {
    if matches!(l.head(), Head::Tuple)
        && l.args().len() == 2
        && l.args()[0].is_symbol()
        && matches!(l.args()[1].head(), Head::Interval | Head::Reals)
    {
        let (lo, hi) = integer_ends(&l.args()[1])?;
        return Ok((l.args()[0].clone(), lo, hi));
    }
    if !matches!(l.head(), Head::Tuple) || l.args().len() != 3 {
        return Err(PolyError::Value(format!(
            "a limit is (variable, lower, upper), not {}",
            l
        )));
    }
    let (v, a, b) = (&l.args()[0], &l.args()[1], &l.args()[2]);
    if !v.is_symbol() {
        return Err(PolyError::Type(format!(
            "the variable of a limit is a symbol, not {}",
            v
        )));
    }
    if crate::core::logic::is_boolean(a)
        || crate::core::logic::is_boolean(b)
        || matches!(a.head(), Head::Tuple)
        || matches!(b.head(), Head::Tuple)
    {
        return Err(PolyError::Type("the bounds of a limit are expressions".to_string()));
    }
    Ok((v.clone(), a.clone(), b.clone()))
}

/// The node itself (`cls(function, *limits)`).
pub fn node(head: Head, function: &Basic, lims: &[(Basic, Basic, Basic)]) -> PolyResult<Basic> {
    if lims.is_empty() {
        let name: &str = if matches!(head, Head::Sum) { "Sum" } else { "Product" };
        return Err(PolyError::Value(format!("{} requires limits", name)));
    }
    let mut args: Vec<Basic> = vec![function.clone()];
    for (v, a, b) in lims {
        args.push(Basic::new(Head::Tuple, vec![v.clone(), a.clone(), b.clone()]));
    }
    Ok(Basic::new(head, args))
}

/// `ExprWithLimits._evaluated`: the node of the new arguments.
pub fn evaluated(head: Head, args: &[Basic]) -> R {
    let lims: Vec<(Basic, Basic, Basic)> = args[1..].iter().map(check_limit).collect::<PolyResult<_>>()?;
    node(head, &args[0], &lims)
}

/// SymPy's constructor (`_common_new`).
fn common_new(head: Head, function: &Basic, given: &[Basic]) -> R {
    let mut lims: Vec<(Basic, Basic, Basic)> = given.iter().map(check_limit).collect::<PolyResult<_>>()?;
    let mut f: Basic = function.clone();
    if matches!(f.head(), Head::NaN) {
        return Ok(f);
    }
    let is_sum: bool = matches!(head, Head::Sum);
    while (is_sum && matches!(f.head(), Head::Sum)) || (!is_sum && matches!(f.head(), Head::Product)) {
        let mut inner: Vec<(Basic, Basic, Basic)> = limits(&f);
        inner.extend(lims);
        lims = inner;
        f = f.args()[0].clone();
    }
    let variables: Vec<Basic> = lims.iter().map(|l| l.0.clone()).collect();
    let is_piecewise = |n: &Basic| matches!(n.head(), Head::Piecewise);
    if f.preorder().iter().any(is_piecewise) {
        let mut reps: Vec<(Basic, Basic)> = Vec::new();
        for p in f.preorder() {
            if is_piecewise(&p) && !variables.iter().any(|v| p.has(v)) && !reps.iter().any(|(k, _)| *k == p) {
                reps.push((p.clone(), crate::core::symbol::Dummy::new("Dummy", &[]).0));
            }
        }
        let forward: HashMap<Basic, Basic> = reps.iter().cloned().collect();
        let g: Basic = crate::functions::elementary::piecewise::piecewise_fold(&f.xreplace(&forward), None)?;
        let back: HashMap<Basic, Basic> = reps.into_iter().map(|(k, v)| (v, k)).collect();
        f = g.xreplace(&back);
    }
    node(head, &f, &lims)
}

/// `Sum(function, *limits)` as SymPy's constructor builds it (`sum_`).
pub fn sum_(function: &Basic, lims: &[Basic]) -> R {
    common_new(Head::Sum, function, lims)
}

/// `Product(function, *limits)` as SymPy's constructor builds it (`product_`).
pub fn product_(function: &Basic, lims: &[Basic]) -> R {
    common_new(Head::Product, function, lims)
}

/// The free symbols: those of the function but the variables, and those
/// of the bounds (`free_symbols`).
pub fn free_symbols(e: &Basic) -> BTreeSet<Basic> {
    let mut symbols: BTreeSet<Basic> = e.args()[0].free_symbols();
    for (v, a, b) in limits(e) {
        symbols.remove(&v);
        symbols.extend(a.free_symbols());
        symbols.extend(b.free_symbols());
    }
    symbols
}

/// The variables (`bound_symbols`).
pub fn bound_symbols(e: &Basic) -> Vec<Basic> {
    limits(e).into_iter().map(|l| l.0).collect()
}

/// The parts of the node with the variables bound in each of them
/// (`_scopes`).
pub fn scopes(e: &Basic) -> Vec<(Basic, BTreeSet<Basic>)> {
    let variables: Vec<Basic> = bound_symbols(e);
    let mut found: Vec<(Basic, BTreeSet<Basic>)> = vec![(e.args()[0].clone(), variables.iter().cloned().collect())];
    for (i, (v, a, b)) in limits(e).into_iter().enumerate() {
        found.push((v.clone(), BTreeSet::from([v])));
        let outer: BTreeSet<Basic> = variables[i + 1..].iter().cloned().collect();
        found.push((a, outer.clone()));
        found.push((b, outer));
    }
    found
}

/// The node with its variables, the keys of `rule`, renamed
/// (`_rename_bound`).
pub fn rename_bound(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    use crate::core::function::xreplace_evaluated;
    // (the bounds of a limit are in the scope of the variables of the
    // limits after it, outside of the one of its own: the canonical form of
    // Sum(x, (x, 0, x)) had the bound 0 to _0)
    let lims: Vec<(Basic, Basic, Basic)> = limits(e);
    let mut args: Vec<Basic> = vec![xreplace_evaluated(&e.args()[0], rule)?];
    for (i, (v, a, b)) in lims.iter().enumerate() {
        let outer: HashMap<Basic, Basic> = lims[i + 1..]
            .iter()
            .filter_map(|(w, _, _)| rule.get(w).map(|r| (w.clone(), r.clone())))
            .collect();
        args.push(Basic::new(
            Head::Tuple,
            vec![
                rule.get(v).unwrap_or(v).clone(),
                xreplace_evaluated(a, &outer)?,
                xreplace_evaluated(b, &outer)?,
            ],
        ));
    }
    evaluated(e.head().clone(), &args)
}

/// Whether every bound is finite, `None` when not known (`has_finite_limits`).
pub fn has_finite_limits(e: &Basic) -> Option<bool> {
    let mut none: bool = false;
    for (v, a, b) in limits(e) {
        if is(&a, Predicate::infinite) == Some(true) || is(&b, Predicate::infinite) == Some(true) {
            return Some(false);
        }
        if (is(&a, Predicate::infinite).is_none() || is(&b, Predicate::infinite).is_none())
            && is(&v, Predicate::infinite).is_none()
        {
            none = true;
        }
    }
    if none {
        None
    } else {
        Some(true)
    }
}

/// The facts (`_eval_facts`): the commutativity of the function, zero for
/// a sum of zero.
pub fn facts(e: &Basic) -> FactList {
    let mut found: FactList = FactList::new();
    if let Some(c) = facts_of(&e.args()[0]).get(&Predicate::commutative) {
        found.set(Predicate::commutative, *c);
    }
    if matches!(e.head(), Head::Sum) && is(&e.args()[0], Predicate::zero) == Some(true) {
        found.set(Predicate::zero, true);
    }
    found
}

/// `Sum(f, (i, a, b))` printed.
pub fn print(e: &Basic, doprint: &dyn Fn(&Basic) -> String) -> String {
    let name: &str = if matches!(e.head(), Head::Sum) {
        "Sum"
    } else {
        "Product"
    };
    let lims: Vec<String> = limits(e)
        .iter()
        .map(|(v, a, b)| format!("({}, {}, {})", doprint(v), doprint(a), doprint(b)))
        .collect();
    format!("{}({}, {})", name, doprint(&e.args()[0]), lims.join(", "))
}

/// The substitution with the variables bound (`_subs_partial`).
pub fn subs_partial(e: &Basic, old: &Basic, new: &Basic) -> PolyResult<Option<Basic>> {
    let mut func: Basic = e.args()[0].clone();
    let mut lims: Vec<(Basic, Basic, Basic)> = limits(e);
    lims.reverse();
    let old_symbols: BTreeSet<Basic> = old.free_symbols();
    let free: BTreeSet<Basic> = free_symbols(e);
    let subs = |x: &Basic| crate::core::subs::subs(x, old, new);
    if !old.is_symbol() || old_symbols.iter().any(|s| free.contains(s)) {
        let mut sub_into_func: bool = true;
        for lim in lims.iter_mut() {
            *lim = (lim.0.clone(), subs(&lim.1)?, subs(&lim.2)?);
            if lim.0.free_symbols().iter().any(|s| old_symbols.contains(s)) {
                sub_into_func = false;
                break;
            }
        }
        if sub_into_func {
            func = subs(&func)?;
        }
    } else {
        for lim in lims.iter_mut() {
            *lim = (lim.0.clone(), subs(&lim.1)?, subs(&lim.2)?);
            if *old == lim.0 {
                break;
            }
        }
    }
    lims.reverse();
    Ok(Some(node(e.head().clone(), &func, &lims)?))
}

thread_local! {
    /// Whether the closed form of a sum is being computed for `evalf`
    /// ([`evalf_form`]): no closed form is computed inside one (`_closing`).
    static CLOSING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`CLOSING`] set until dropped (an unwinding too).
struct Closing;

impl Closing {
    fn enter() -> Closing {
        CLOSING.with(|c| c.set(true));
        Closing
    }
}

impl Drop for Closing {
    fn drop(&mut self) {
        CLOSING.with(|c| c.set(false));
    }
}

/// The closed form of a sum without free symbols, which `evalf` evaluates
/// instead of summing (not SymPy's `evalf`, which sums): `None` for another
/// expression, when `sum_doit` leaves an unevaluated sum, product, integral or
/// limit, the closed form has no value at `prec` bits, or the work takes more
/// than a tenth of the time limit. Inside the closed form of a sum the sums are
/// summed (`sum_doit` evaluates sums numerically). The sum of `(k - 1)/2**k`
/// from 0 is `0`; summed it was `-6.70016296167952e-23`. A sum inside another
/// expression is summed (`Sum._evalf_form`).
pub fn evalf_form(e: &Basic, prec: usize) -> PolyResult<Option<Basic>> {
    if !matches!(e.head(), Head::Sum) || CLOSING.with(|c| c.get()) || !crate::core::assumptions::is_number(e) {
        return Ok(None);
    }
    let _closing: Closing = Closing::enter();
    let seconds: Option<f64> = crate::settings::settings().timeout.map(|t| t / 10.0);
    Ok(crate::timeout::attempt_within(seconds, || closed_form(e, prec))?.flatten())
}

/// The closed form of the sum `s` without free symbols when it has no
/// unevaluated sum, product, integral or limit and a value at `prec` bits
/// (`_closed_form`).
fn closed_form(s: &Basic, prec: usize) -> PolyResult<Option<Basic>> {
    let found: Basic = super::summations::sum_doit(s, true)?;
    let open: bool = found.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Sum | Head::Product | Head::Integral | Head::NonElementaryIntegral | Head::Limit
        )
    });
    if open || !crate::core::assumptions::is_number(&found) || crate::core::evalf::numeric_value(&found, prec).is_none()
    {
        return Ok(None);
    }
    Ok(Some(found))
}

#[cfg(test)]
mod tests {
    use super::check_limit;
    use crate::core::basic::{Basic, Head};
    use crate::core::parsing::parse;
    use crate::sets::sets::interval_node;

    #[test]
    fn limits_over_an_interval_run_over_its_integers() {
        // sympy/sympy#14587: (x, Interval.open(2, 5)) is (x, 3, 4)
        let number = |text: &str| parse(text, true).unwrap();
        for (a, b, left_open, right_open, lo, hi) in [
            ("2", "5", true, true, "3", "4"),
            ("2", "5", false, false, "2", "5"),
            ("3/2", "11/2", false, false, "2", "5"),
            ("3/2", "6", false, true, "2", "5"),
            ("0", "4", true, false, "1", "4"),
            ("1/2", "7/2", true, true, "1", "3"),
            ("0", "oo", true, true, "1", "oo"),
        ] {
            let over = interval_node(&number(a), &number(b), left_open, right_open);
            let limit = Basic::new(Head::Tuple, vec![number("x"), over]);
            assert_eq!(check_limit(&limit).unwrap(), (number("x"), number(lo), number(hi)));
        }
    }
}
