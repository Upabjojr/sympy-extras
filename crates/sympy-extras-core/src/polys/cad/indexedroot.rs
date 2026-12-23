//! Port of `sympy_extras/polys/cad/indexedroot.py`: the node
//! `IndexedRoot(f, t, k)` of the core ([`Head::IndexedRoot`]), the `k`-th
//! distinct real root from 0 of the polynomial `f` in the bound variable
//! `t`, whose coefficients may depend on other symbols. [`indexed_root`]
//! evaluates: the bound variable written as the dummy kept for its name
//! ([`bound_variable`]), a root with rational coefficients as a rational,
//! in radicals when `radical_form` allows, or as the canonical node of its
//! minimal polynomial ([`real_root`]). The numerical value of a root with
//! irrational numerical coefficients comes from mpmath's `polyroots`.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Head};
use crate::core::evalf::{complex_real, real_rat, Complex, Real as BinaryFloat};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyResult};
use crate::numbers::*;

use super::super::polytools::Poly;
use super::super::rootisolation::dup_count_real_roots;
use super::samplepoints::{rational, rational_real_roots, Real};

thread_local! {
    static BOUND: RefCell<HashMap<String, Basic>> = RefCell::new(HashMap::new());
    static ALGEBRAIC: RefCell<Vec<(Basic, Real)>> = const { RefCell::new(Vec::new()) };
}

/// How many real algebraic numbers of canonical roots are kept.
const KEPT: usize = 20000;

/// The bound variable of the roots in the variable called `name`: one
/// real dummy per name, so that equal roots are equal expressions.
pub fn bound_variable(name: &str) -> Basic {
    BOUND.with(|b| {
        b.borrow_mut()
            .entry(name.to_string())
            .or_insert_with(|| Dummy::new(name, &[(Predicate::real, true)]).0)
            .clone()
    })
}

/// The unevaluated node `IndexedRoot(f, t, k)`.
pub fn node(f: &Basic, t: &Basic, k: usize) -> PolyResult<Basic> {
    if !t.is_symbol() {
        return Err(value_error(
            "IndexedRoot(f, t, k) takes a symbol t and an index k, from 0".to_string(),
        ));
    }
    Ok(Basic::new(
        Head::IndexedRoot,
        vec![f.clone(), t.clone(), Basic::int(k as i64)],
    ))
}

/// The parts `(f, t, k)` of a node.
pub fn parts(e: &Basic) -> (&Basic, &Basic, usize) {
    let k: usize = e.args()[2]
        .as_rational()
        .and_then(|v| usize::try_from(&numer(v)).ok())
        .unwrap_or(0);
    (&e.args()[0], &e.args()[1], k)
}

pub(crate) fn variable_name(t: &Basic) -> String {
    match t.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        Head::Wild(w) => w.symbol.name.clone(),
        _ => t.to_string(),
    }
}

fn remember(node: &Basic, a: &Real) {
    ALGEBRAIC.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(position) = cache.iter().position(|(n, _)| n == node) {
            cache.remove(position);
        }
        cache.push((node.clone(), a.clone()));
        while cache.len() > KEPT {
            cache.remove(0);
        }
    })
}

fn remembered(node: &Basic) -> Option<Real> {
    ALGEBRAIC.with(|cache| cache.borrow().iter().find(|(n, _)| n == node).map(|(_, a)| a.clone()))
}

/// `f` as a polynomial in `t` with rational coefficients, of positive
/// degree (`_rational_poly`).
fn rational_poly(f: &Basic, t: &Basic) -> Option<Poly> {
    let poly: Poly = Poly::new(f, std::slice::from_ref(t)).ok()?;
    if !poly.domain.params.is_empty() || poly.degree(0).ok()? < 1 {
        return None;
    }
    Some(poly)
}

/// The real algebraic number of a rational or of an `IndexedRoot` with
/// rational coefficients (`algebraic_of`); `None` otherwise.
pub fn algebraic_of(e: &Basic) -> PolyResult<Option<Real>> {
    if let Some(v) = e.as_rational() {
        return Ok(Some(rational(v)));
    }
    if !matches!(e.head(), Head::IndexedRoot) || !e.free_symbols().is_empty() {
        return Ok(None);
    }
    if let Some(found) = remembered(e) {
        return Ok(Some(found));
    }
    let (f, t, k) = parts(e);
    let Some(poly) = rational_poly(f, t) else {
        return Ok(None);
    };
    let roots = rational_real_roots(&poly)?;
    if k >= roots.len() {
        return Ok(None);
    }
    let a: Real = roots[k].0.clone();
    remember(e, &a);
    Ok(Some(a))
}

/// The real algebraic number as an expression: a rational, or the
/// canonical `IndexedRoot` of its minimal polynomial in the variable
/// called `name` (`real_root`).
pub fn real_root(a: &Real, name: &str) -> PolyResult<Basic> {
    if a.is_rational() {
        return Ok(Basic::from_rational(a.rational_value()?));
    }
    let t: Basic = bound_variable(name);
    let minpoly: Vec<Int> = a.minpoly();
    let (lo, _) = a.real_interval()?;
    let rational_minpoly: Vec<Rat> = minpoly.iter().map(rat_from_int).collect();
    let index: i64 = dup_count_real_roots(&rational_minpoly, None, Some(&lo));
    let d: usize = minpoly.len() - 1;
    let terms: Vec<(Vec<u32>, Rat)> = minpoly
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, c)| (vec![(d - i) as u32], rat_from_int(c)))
        .collect();
    let poly: Poly = Poly::from_dict(&terms, std::slice::from_ref(&t))?;
    let result: Basic = node(&poly.as_expr()?, &t, index as usize)?;
    if remembered(&result).is_none() {
        remember(&result, a);
    }
    Ok(result)
}

/// [`real_root`] in radicals when `radical_form` allows (`real_number`).
pub fn real_number(a: &Real, name: &str) -> PolyResult<Basic> {
    let n: Basic = real_root(a, name)?;
    if !matches!(n.head(), Head::IndexedRoot) {
        return Ok(n);
    }
    Ok(super::super::roots::radical_form(&n)?.unwrap_or(n))
}

/// `IndexedRoot(f, t, k)` evaluated (`indexed_root`).
pub fn indexed_root(f: &Basic, t: &Basic, k: usize) -> PolyResult<Basic> {
    if !t.is_symbol() {
        return Err(value_error(
            "IndexedRoot(f, t, k) takes a symbol t and an index k, from 0".to_string(),
        ));
    }
    let bound: Basic = bound_variable(&variable_name(t));
    let mut expression: Basic = f.clone();
    if *t != bound {
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        rule.insert(t.clone(), bound.clone());
        expression = expression.xreplace(&rule);
    }
    let free = expression.free_symbols();
    if expression.has(&bound) && free.len() == 1 && free.contains(&bound) {
        if let Some(value) = numerical_root(&expression, &bound, k)? {
            return Ok(value);
        }
    }
    node(&expression, &bound, k)
}

/// `subs` (`IndexedRoot._subs`): the variable is bound, a substitution of
/// it leaves the root alone; it is renamed where `new` contains it.
pub fn subs(e: &Basic, old: &Basic, new: &Basic) -> PolyResult<Basic> {
    if e == old {
        return Ok(new.clone());
    }
    let (f, t, k) = parts(e);
    if old == t {
        return Ok(e.clone());
    }
    if let Some(d) = super::super::rootoftools::captured(e.args(), t, old, new) {
        let renamed: Basic = crate::core::function::xreplace_evaluated(f, &HashMap::from([(t.clone(), d.clone())]))?;
        return subs(&node(&renamed, &d, k)?, old, new);
    }
    let replaced: Basic = crate::core::subs::subs(f, old, new)?;
    if replaced.ptr_eq(f) {
        return Ok(e.clone());
    }
    indexed_root(&replaced, t, k)
}

fn numerical_root(expression: &Basic, t: &Basic, index: usize) -> PolyResult<Option<Basic>> {
    let Some(poly) = rational_poly(expression, t) else {
        return Ok(None);
    };
    let roots = rational_real_roots(&poly)?;
    if index >= roots.len() {
        return Ok(None);
    }
    Ok(Some(real_number(&roots[index].0, &variable_name(t))?))
}

/// The polynomial and the index of the root as SymPy's `CRootOf` has them
/// (the minimal polynomial in a plain symbol, the index among its real
/// roots), for a root with rational coefficients which is not rational
/// (`polynomial_root`).
pub fn polynomial_root(e: &Basic) -> PolyResult<Option<(Poly, usize)>> {
    if !e.free_symbols().is_empty() {
        return Ok(None);
    }
    let Some(a) = algebraic_of(e)? else { return Ok(None) };
    if a.is_rational() {
        return Ok(None);
    }
    let (_, t, _) = parts(e);
    let canonical: Basic = real_root(&a, &variable_name(t))?;
    if !matches!(canonical.head(), Head::IndexedRoot) {
        return Ok(None);
    }
    let (f, v, k) = parts(&canonical);
    let plain: Basic = Symbol::new(&variable_name(v), &[]).0;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(v.clone(), plain.clone());
    Ok(Some((Poly::new(&f.xreplace(&rule), std::slice::from_ref(&plain))?, k)))
}

/// The facts of a node (`_eval_facts`).
pub fn indexed_root_facts(e: &Basic) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    facts.set(Predicate::extended_real, true);
    if !e.free_symbols().is_empty() {
        return facts;
    }
    let Ok(Some(a)) = algebraic_of(e) else { return facts };
    let Ok(s) = a.sign() else { return facts };
    let rational_value: Option<Rat> = if a.is_rational() { a.rational_value().ok() } else { None };
    for (p, v) in [
        (Predicate::real, true),
        (Predicate::finite, true),
        (Predicate::zero, s == 0),
        (Predicate::positive, s > 0),
        (Predicate::negative, s < 0),
        // (whether it is an integer is asked of the solutions in the integers: the real root of x**3 - x - 1
        // stayed under Contains(root, Integers))
        (Predicate::algebraic, true),
        (Predicate::rational, rational_value.is_some()),
        (
            Predicate::integer,
            rational_value.is_some_and(|v| denom(&v) == Int::ONE),
        ),
    ] {
        facts.set(p, v);
    }
    facts
}

/// The value of a real algebraic number at `prec` bits: the middle of its
/// interval refined to a relative width below `2**-prec`
/// (`_algebraic_value`).
pub fn algebraic_value(a: &Arc<crate::polys::numberfields::qqbar::Algebraic>, prec: usize) -> Option<Complex> {
    let mut eps: Rat = rat_from_parts(Int::ONE, Int::ONE << (prec + 4));
    let floor: Rat = rat_from_parts(Int::ONE, Int::ONE << (4 * prec + 64));
    let middle: Rat = loop {
        let (lo, hi, _, _) = a.enclosure(&eps).ok()?;
        let middle: Rat = (&lo + &hi) / rat(2, 1);
        let magnitude: Rat = if rat_is_negative(&middle) {
            -middle.clone()
        } else {
            middle.clone()
        };
        let relative: Rat = &magnitude * rat_from_parts(Int::ONE, Int::ONE << (prec + 2));
        if middle.is_zero() || &hi - &lo <= relative || eps < floor {
            break middle;
        }
        eps = if magnitude < Rat::ONE {
            &eps * &magnitude
        } else {
            &eps / rat(2, 1)
        };
    };
    Some(complex_real(real_rat(&middle, prec), prec))
}

/// The coefficients of `f` as a polynomial in `t`, the leading one first;
/// `None` when `f` is not a polynomial in `t` (`_coefficients`).
fn coefficients_in(f: &Basic, t: &Basic) -> Option<Vec<Basic>> {
    let decomposed = super::super::polytools::decompose_with_gens(f, std::slice::from_ref(t)).ok()?;
    let mut by_degree: std::collections::BTreeMap<u32, Basic> = std::collections::BTreeMap::new();
    for (m, cs) in &decomposed {
        let c: Basic = crate::core::add::add(cs).ok()?;
        if !c.as_rational().is_some_and(|v| v.is_zero()) {
            by_degree.insert(m[0], c);
        }
    }
    let Some(n) = by_degree.keys().next_back().copied() else {
        return Some(Vec::new());
    };
    Some(
        (0..=n)
            .map(|i| by_degree.get(&(n - i)).cloned().unwrap_or_else(Basic::zero))
            .collect(),
    )
}

/// The `index`-th distinct real root of a polynomial with numerical
/// coefficients which are not all rational, from its numerical roots
/// (`_numerical_value`). A multiple root (which is what the polynomial has
/// over a section of its discriminant) is found with half of the working
/// digits, slowly: twice the digits asked for, and as many steps as it
/// takes.
fn irrational_value(f: &Basic, t: &Basic, index: usize, prec: usize) -> Option<Complex> {
    let coefficients: Vec<Basic> = coefficients_in(f, t)?;
    if coefficients.len() < 2 {
        return None;
    }
    let digits: usize = 15.max(crate::core::float::prec_to_dps(prec as u32).max(0) as usize);
    let working: usize = 2 * digits + 10;
    let bits: usize = crate::numeric::dps_to_prec(working + 10);
    let working_prec: usize = crate::numeric::dps_to_prec(working);
    let values: Vec<Complex> = coefficients
        .iter()
        .map(|c| crate::core::evalf::numeric_value(c, bits))
        .collect::<Option<_>>()?;
    let found: Vec<Complex> =
        super::super::regularchains::solutions::polyroots_complex(&values, 5000, bits, working_prec)?;
    let magnitude = |x: &BinaryFloat| -> BinaryFloat {
        if *x < BinaryFloat::ZERO {
            -x.clone()
        } else {
            x.clone()
        }
    };
    let one: BinaryFloat = crate::core::evalf::real_int(&Int::ONE, working_prec);
    let tolerance: BinaryFloat = real_rat(
        &rat_from_parts(Int::ONE, Int::from(10u32).pow(digits - 3)),
        working_prec,
    );
    let mut reals: Vec<BinaryFloat> = Vec::new();
    for root in &found {
        let (re, im) = crate::core::evalf::parts(root);
        if magnitude(&im) < &tolerance * (&one + magnitude(&re)) {
            reals.push(re);
        }
    }
    reals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut distinct: Vec<BinaryFloat> = Vec::new();
    for value in reals {
        let new: bool = distinct.last().map_or(true, |last| {
            magnitude(&(&value - last)) > &tolerance * (&one + magnitude(&value))
        });
        if new {
            distinct.push(value);
        }
    }
    let result: BinaryFloat = distinct.get(index)?.clone();
    Some(complex_real(result.with_precision(prec).value(), prec))
}

/// The numerical value of a node without free symbols (`_numeric_node`):
/// that of its real algebraic number, or the numerical root for irrational
/// coefficients.
pub fn indexed_root_value(e: &Basic, prec: usize) -> Option<Complex> {
    if !e.free_symbols().is_empty() {
        return None;
    }
    if let Some(a) = algebraic_of(e).ok()? {
        return algebraic_value(&a, prec);
    }
    let (f, t, k) = parts(e);
    irrational_value(f, t, k, prec)
}

/// `str` of a node: the bound variable shown as the plain symbol of its
/// name.
pub fn shown_parts(e: &Basic) -> (Basic, Basic, usize) {
    let (f, t, k) = parts(e);
    let plain: Basic = Symbol::new(&variable_name(t), &[]).0;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(t.clone(), plain.clone());
    // evaluated, as Python's _sympystr does: the terms in the printing
    // order of the plain symbol
    let shown: Basic = crate::core::function::xreplace_evaluated(f, &rule).unwrap_or_else(|_| f.xreplace(&rule));
    (shown, plain, k)
}
