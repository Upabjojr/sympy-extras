//! Port of `sympy_extras/simplify/simplify.py`: [`simplify`],
//! [`logcombine`], [`posify`], [`collect_abs`], [`inversecombine`] and
//! [`kroneckersimp`] (`nsimplify` is in `simplify::nsimplify`),
//! [`nc_simplify`], [`besselsimp`] and the simplification of sums and
//! products.

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_true};
use crate::core::sorting::ordered;
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::elementary::exponential::{log, log_node};

fn is_log(e: &Basic) -> bool {
    e.is_function(Function::Log)
}

fn arg(e: &Basic) -> Basic {
    e.args()[0].clone()
}

fn mul(v: &[Basic]) -> PolyResult<Basic> {
    crate::core::mul::mul(v)
}

fn pow(b: &Basic, e: &Basic) -> PolyResult<Basic> {
    crate::core::power::pow(b, e)
}

fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}

/// An insertion-ordered map, as Python's `dict`.
pub(crate) struct OrderedMap<K, V>(pub(crate) Vec<(K, V)>);

impl<K: PartialEq + Clone, V> OrderedMap<K, V> {
    pub(crate) fn new() -> Self {
        OrderedMap(Vec::new())
    }
    pub(crate) fn entry(&mut self, k: &K, default: impl FnOnce() -> V) -> &mut V {
        let i: usize = match self.0.iter().position(|(key, _)| key == k) {
            Some(i) => i,
            None => {
                self.0.push((k.clone(), default()));
                self.0.len() - 1
            }
        };
        &mut self.0[i].1
    }
    pub(crate) fn set(&mut self, k: K, v: V) {
        match self.0.iter().position(|(key, _)| *key == k) {
            Some(i) => self.0[i].1 = v,
            None => self.0.push((k, v)),
        }
    }
    pub(crate) fn contains(&self, k: &K) -> bool {
        self.0.iter().any(|(key, _)| key == k)
    }
    pub(crate) fn get(&self, k: &K) -> Option<&V> {
        self.0.iter().find(|(key, _)| key == k).map(|(_, v)| v)
    }
    pub(crate) fn pop(&mut self, k: &K) -> Option<V> {
        let i: usize = self.0.iter().position(|(key, _)| key == k)?;
        Some(self.0.remove(i).1)
    }
}

type LogTerm = (Vec<Basic>, Basic);

/// The logarithms of a sum or a product combined, bottom up
/// (`logcombine`).
pub fn logcombine(expr: &Basic, force: bool) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let f = |node: &Basic| -> PolyResult<Basic> { combine_node(node, force) };
    crate::core::traversal::bottom_up(expr, &f, false)
}

fn gooda(a: &Basic, force: bool) -> bool {
    let minus_one: bool = a.is_integer_value() && a.as_rational().is_some_and(|v| *v == crate::numbers::rat(-1, 1));
    !minus_one && (is_true(a, Predicate::extended_real) || (force && is(a, Predicate::extended_real) != Some(false)))
}

fn goodlog(l: &Basic, force: bool) -> bool {
    // (SymPy's test is `is_nonpositive is not False`, which takes the
    // arguments known to be negative: log(p) + log(q) became log(p*q) for
    // negative p and q)
    let a: Basic = arg(l);
    is_true(&a, Predicate::positive) || (force && is(&a, Predicate::nonpositive).is_none())
}

fn combine_node(node: &Basic, force: bool) -> PolyResult<Basic> {
    if !node.is_add() && !node.is_mul() {
        return Ok(node.clone());
    }
    let mut other: Vec<Basic> = Vec::new();
    let mut logs: Vec<(Vec<Basic>, Vec<Basic>, Vec<Basic>)> = Vec::new();
    let mut log1: OrderedMap<Vec<Basic>, Vec<LogTerm>> = OrderedMap::new();
    let terms: Vec<Basic> = if node.is_add() {
        node.args().to_vec()
    } else {
        vec![node.clone()]
    };
    for a in terms {
        if is_log(&a) && goodlog(&a, force) {
            log1.entry(&vec![], Vec::new).push((vec![], a));
        } else if !a.is_mul() {
            other.push(a);
        } else {
            let (mut ot, mut co, mut lo): (Vec<Basic>, Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new(), Vec::new());
            for ai in a.args() {
                if ai.as_rational().is_some_and(crate::numbers::rat_is_negative) {
                    ot.push(Basic::negative_one());
                    co.push(crate::core::mul::neg(ai)?);
                } else if is_log(ai) && goodlog(ai, force) {
                    lo.push(ai.clone());
                } else if gooda(ai, force) {
                    co.push(ai.clone());
                } else {
                    ot.push(ai.clone());
                }
            }
            if lo.len() > 1 {
                logs.push((ot, co, lo));
            } else if let Some(l) = lo.pop() {
                log1.entry(&ot, Vec::new).push((co, l));
            } else {
                other.push(a);
            }
        }
    }
    if other.len() == 1 && is_log(&other[0]) {
        let l: Basic = other.pop().expect("one term");
        log1.entry(&vec![], Vec::new).push((vec![], l));
    }
    if logs.is_empty() && log1.0.is_empty() {
        return Ok(node.clone());
    }
    for (o, e, l0) in logs {
        let mut l: std::collections::VecDeque<Basic> = ordered(l0).into();
        let first: Basic = l.pop_front().expect("two logarithms");
        let mut combined: Basic = log(&pow(&arg(&first), &mul(&e)?)?)?;
        while let Some(li) = l.pop_front() {
            combined = log(&pow(&arg(&li), &combined)?)?;
        }
        let c: Basic = mul(&o)?;
        if is_log(&combined) {
            log1.entry(&vec![c], Vec::new).push((vec![], combined));
        } else {
            other.push(mul(&[c, combined])?);
        }
    }
    let mut joined: OrderedMap<Basic, Basic> = OrderedMap::new();
    for (key, terms) in std::mem::take(&mut log1.0) {
        let powers: Vec<Basic> = terms
            .iter()
            .map(|(cs, lg)| pow(&arg(lg), &mul(cs)?))
            .collect::<PolyResult<_>>()?;
        let inner: Basic = logcombine(&mul(&powers)?, force)?;
        joined.set(mul(&key)?, log_node(inner));
    }
    let keys: Vec<Basic> = ordered(joined.0.iter().map(|(k, _)| k.clone()).collect());
    for k in keys {
        if !joined.contains(&k) {
            continue;
        }
        let minus_k: Basic = crate::core::mul::neg(&k)?;
        // (-zoo is zoo: the same key was popped twice, KeyError on zoo*log(p), sympy/sympy#32180 SI13)
        if minus_k != k && joined.contains(&minus_k) {
            let (mut num, mut den) = (k.clone(), minus_k);
            if ops(&num)? > ops(&den)? {
                std::mem::swap(&mut num, &mut den);
            }
            let numerator: Basic = joined.pop(&num).expect("present");
            let denominator: Basic = joined.pop(&den).expect("present");
            let ratio: Basic = mul(&[arg(&numerator), pow(&arg(&denominator), &Basic::negative_one())?])?;
            other.push(mul(&[num, log_node(ratio)])?);
        } else {
            let v: Basic = joined.pop(&k).expect("present");
            other.push(mul(&[k, v])?);
        }
    }
    crate::core::add::add(&other)
}

/// `eq` with the symbols of unknown sign replaced by positive dummies of
/// the same name, and the mapping back (`posify`).
pub fn posify(eq: &Basic) -> PolyResult<(Basic, HashMap<Basic, Basic>)> {
    let _evaluating = crate::core::parameters::evaluating();
    let mut reps: Vec<(Basic, Basic)> = Vec::new();
    for s in eq.free_symbols() {
        let data = match s.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => (**d).clone(),
            Head::Wild(w) => w.symbol.clone(),
            _ => continue,
        };
        if is(&s, Predicate::positive).is_some() {
            continue;
        }
        let mut assumptions: Vec<(Predicate, bool)> = data.assumptions.iter().map(|(p, v)| (*p, *v)).collect();
        assumptions.retain(|(p, _)| *p != Predicate::positive);
        assumptions.push((Predicate::positive, true));
        // (no positive dummy for an infinite symbol)
        if crate::core::assumptions::is_consistent(&assumptions) {
            reps.push((s.clone(), Dummy::new(&data.name, &assumptions).0));
        }
    }
    let replaced: Basic = crate::core::subs::subs_mapping(eq, &reps)?;
    Ok((replaced, reps.into_iter().map(|(s, r)| (r, s)).collect()))
}

// -- collect_abs, inversecombine, kroneckersimp

fn is_non_expr(e: &Basic) -> bool {
    matches!(e.head(), Head::Tuple) || crate::core::logic::is_boolean(e) || crate::series::nodes::is_basic_only(e)
}

/// `replace` with a predicate and a callable, bottom up; a replaced
/// subtree is not examined again.
fn replace(
    e: &Basic,
    query: &dyn Fn(&Basic) -> bool,
    value: &dyn Fn(&Basic) -> PolyResult<Basic>,
) -> PolyResult<Basic> {
    let mut n: Basic = e.clone();
    if !n.args().is_empty() {
        let args: Vec<Basic> = n
            .args()
            .iter()
            .map(|a| replace(a, query, value))
            .collect::<PolyResult<_>>()?;
        if args.as_slice() != n.args() {
            n = crate::core::function::rebuild_evaluated(&n, args)?;
        }
    }
    if query(&n) {
        return value(&n);
    }
    Ok(n)
}

fn abs_node(x: Basic) -> Basic {
    Basic::new(Head::Function(Function::Abs), vec![x])
}

fn collect_abs_node(e: &Basic) -> PolyResult<Basic> {
    let factors: Vec<Basic> = if e.is_mul() {
        crate::core::expr::factors_of(e)
    } else {
        vec![e.clone()]
    };
    let c: Vec<Basic> = factors
        .iter()
        .filter(|f| !crate::core::expr::is_false(f, Predicate::commutative))
        .cloned()
        .collect();
    let nc: Vec<Basic> = factors
        .iter()
        .filter(|f| crate::core::expr::is_false(f, Predicate::commutative))
        .cloned()
        .collect();
    let (mut a, mut o): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
    for i in c {
        if i.is_function(Function::Abs) {
            a.push(arg(&i));
        } else if i.is_pow() && i.args()[0].is_function(Function::Abs) && is_true(&i.args()[1], Predicate::real) {
            a.push(pow(&arg(&i.args()[0]), &i.args()[1])?);
        } else {
            o.push(i);
        }
    }
    if a.len() < 2
        && !a
            .iter()
            .any(|i| i.is_pow() && is_true(&i.args()[1], Predicate::negative))
    {
        return Ok(e.clone());
    }
    let absarg: Basic = mul(&a)?;
    let mut big_a: Basic = crate::functions::elementary::complexes::abs_(&absarg)?;
    let has_abs: bool = big_a.preorder().iter().any(|n| n.is_function(Function::Abs));
    if has_abs && !big_a.is_function(Function::Abs) {
        big_a = abs_node(absarg);
    }
    let mut parts: Vec<Basic> = vec![big_a];
    parts.extend(o);
    parts.extend(nc);
    mul(&parts)
}

/// The arguments of several `Abs` of a product joined under one
/// (`collect_abs`).
pub fn collect_abs(e: &Basic) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let e: Basic = replace(e, &|x: &Basic| x.is_mul(), &collect_abs_node)?;
    replace(&e, &|x: &Basic| x.is_pow(), &collect_abs_node)
}

fn inverse_of(f: Function) -> Option<Function> {
    use Function as F;
    Some(match f {
        F::Exp => F::Log,
        F::Log => F::Exp,
        F::Tan => F::Atan,
        F::Cot => F::Acot,
        F::Asin => F::Sin,
        F::Acos => F::Cos,
        F::Atan => F::Tan,
        F::Acot => F::Cot,
        F::Asec => F::Sec,
        F::Acsc => F::Csc,
        F::Sinh => F::Asinh,
        F::Tanh => F::Atanh,
        F::Coth => F::Acoth,
        F::Asinh => F::Sinh,
        F::Acosh => F::Cosh,
        F::Atanh => F::Tanh,
        F::Acoth => F::Coth,
        F::Asech => F::Sech,
        F::Acsch => F::Csch,
        F::Erf => F::Erfinv,
        F::Erfc => F::Erfcinv,
        F::Erfinv => F::Erf,
        F::Erfcinv => F::Erfc,
        _ => return None,
    })
}

fn function_of(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(f) => Some(*f),
        _ => None,
    }
}

/// Functions of their inverses cancelled (`inversecombine`).
pub fn inversecombine(e: &Basic) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let exponent = |b: &Basic| -> Option<Basic> {
        if b.is_function(Function::Exp) {
            return Some(arg(b));
        }
        if b.is_pow() && matches!(b.args()[0].head(), Head::Exp1) {
            return Some(b.args()[1].clone());
        }
        None
    };
    let f = |b: &Basic| -> PolyResult<Basic> {
        let mut rv: Basic = b.clone();
        if rv.is_function(Function::Log) {
            if let Some(ex) = exponent(&rv.args()[0]) {
                rv = ex;
            }
        } else if let Some(inv) = function_of(&rv).and_then(inverse_of) {
            if rv.args().len() == 1 && rv.args()[0].args().len() == 1 && rv.args()[0].is_function(inv) {
                rv = rv.args()[0].args()[0].clone();
            }
        }
        if rv.is_pow() && matches!(rv.args()[0].head(), Head::Exp1) && rv.args()[1].is_function(Function::Log) {
            rv = rv.args()[1].args()[0].clone();
        } else if rv.is_function(Function::Exp) && rv.args()[0].is_function(Function::Log) {
            rv = rv.args()[0].args()[0].clone();
        }
        Ok(rv)
    };
    crate::core::traversal::bottom_up(e, &f, false)
}

// PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_rewrite_as_KroneckerDelta
/// A condition as a product of Kronecker deltas: `Eq(a, b)` as
/// `KroneckerDelta(a, b)`, `Ne` as one minus it, `And` the product, `Or`
/// one minus the product of the complements, `Not` the product of the
/// complements; `None` for another condition (SymPy's
/// `UnrecognizedCondition`).
fn condition_as_delta(cond: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::basic::RelOp;
    use crate::functions::special::tensor_functions::kronecker_delta;
    let one: Basic = Basic::one();
    match cond.head() {
        Head::Relational(RelOp::Eq) => Ok(Some(kronecker_delta(&cond.args()[0], &cond.args()[1])?)),
        Head::Relational(RelOp::Ne) => Ok(Some(crate::core::add::sub(
            &one,
            &kronecker_delta(&cond.args()[0], &cond.args()[1])?,
        )?)),
        Head::And | Head::Or | Head::Not => {
            let mut parts: Vec<Basic> = Vec::new();
            for c in cond.args() {
                if !crate::core::logic::is_boolean(c) {
                    return Ok(None);
                }
                let Some(k) = condition_as_delta(c)? else {
                    return Ok(None);
                };
                parts.push(k);
            }
            if matches!(cond.head(), Head::And) {
                return Ok(Some(mul(&parts)?));
            }
            let complements: Vec<Basic> = parts
                .iter()
                .map(|k| crate::core::add::sub(&one, k))
                .collect::<PolyResult<_>>()?;
            let product: Basic = mul(&complements)?;
            Ok(Some(if matches!(cond.head(), Head::Or) {
                crate::core::add::sub(&one, &product)?
            } else {
                product
            }))
        }
        _ => Ok(None),
    }
}

/// `Piecewise._eval_rewrite_as_KroneckerDelta`: the pieces whose
/// conditions are equalities, inequalities and their `And`, `Or`, `Not` as
/// `k*value + (1 - k)*rest` from the last one, the first `True` piece the
/// rest; `None` when a condition is of another kind or no piece is `True`.
pub fn piecewise_as_kronecker_delta(e: &Basic) -> PolyResult<Option<Basic>> {
    let mut conditions: Vec<(Basic, Basic)> = Vec::new();
    let mut true_value: Option<Basic> = None;
    for pair in e.args() {
        if !matches!(pair.head(), Head::ExprCondPair) {
            return Ok(None);
        }
        let (value, cond) = (&pair.args()[0], &pair.args()[1]);
        match cond.head() {
            Head::And | Head::Or | Head::Not => conditions.push((value.clone(), cond.clone())),
            Head::Relational(crate::core::basic::RelOp::Eq | crate::core::basic::RelOp::Ne) => {
                conditions.push((value.clone(), cond.clone()))
            }
            Head::BooleanTrue => {
                if true_value.is_none() {
                    true_value = Some(value.clone());
                }
            }
            _ => return Ok(None),
        }
    }
    let Some(mut result) = true_value else {
        return Ok(None);
    };
    for (value, cond) in conditions.iter().rev() {
        let Some(k) = condition_as_delta(cond)? else {
            return Ok(None);
        };
        result = crate::core::add::add(&[
            mul(&[k.clone(), value.clone()])?,
            mul(&[crate::core::add::sub(&Basic::one(), &k)?, result])?,
        ])?;
    }
    Ok(Some(result))
}

/// Products of Kronecker deltas which cannot both be 1 set to 0
/// (`kroneckersimp`), a `Piecewise` rewritten as Kronecker deltas first.
pub fn kroneckersimp(e: &Basic) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    let is_delta = |n: &Basic| n.is_function(Function::KroneckerDelta);
    if !e.preorder().iter().any(is_delta) {
        return Ok(e.clone());
    }
    let mut e: Basic = e.clone();
    if e.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise)) {
        let rewrite = |n: &Basic| -> PolyResult<Basic> {
            if matches!(n.head(), Head::Piecewise) {
                if let Some(found) = piecewise_as_kronecker_delta(n)? {
                    return Ok(found);
                }
            }
            Ok(n.clone())
        };
        e = crate::core::traversal::bottom_up(&e, &rewrite, false)?;
    }
    let e: &Basic = &e;
    let truth = |a: &Basic, b: &Basic| -> PolyResult<Option<bool>> {
        Ok(match crate::core::relational::eq(a, b)?.head() {
            Head::BooleanTrue => Some(true),
            Head::BooleanFalse => Some(false),
            _ => None,
        })
    };
    let args_cancel = |a1: &[Basic], a2: &[Basic]| -> PolyResult<bool> {
        for i1 in 0..2 {
            for i2 in 0..2 {
                if truth(&a1[i1], &a2[i2])? == Some(true) && truth(&a1[(i1 + 1) % 2], &a2[(i2 + 1) % 2])? == Some(false)
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    };
    let cancel_mul = |b: &Basic| -> PolyResult<Basic> {
        let deltas: Vec<&Basic> = b.args().iter().filter(|a| is_delta(a)).collect();
        for i in 0..deltas.len() {
            for j in i + 1..deltas.len() {
                if args_cancel(deltas[i].args(), deltas[j].args())? {
                    return mul(&[Basic::zero(), b.clone()]);
                }
            }
        }
        Ok(b.clone())
    };
    let mut e: Basic = e.clone();
    let mut previous: Option<Basic> = None;
    while previous.as_ref() != Some(&e) {
        previous = Some(e.clone());
        e = replace(&e, &|x: &Basic| x.is_mul(), &cancel_mul)?;
    }
    Ok(e)
}

// -- simplify

/// The measure of `simplify` (`count_ops` by default).
pub type Measure = fn(&Basic) -> PolyResult<i64>;

/// The options of `simplify`.
#[derive(Clone, Copy)]
pub struct Options {
    pub ratio: f64,
    pub measure: Measure,
    /// The floats made rational before the rules, and turned back into
    /// floats at the end when `None`; kept with `Some(false)`.
    pub rational: Option<bool>,
    pub inverse: bool,
    pub doit: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            ratio: 1.7,
            measure: ops,
            rational: Some(false),
            inverse: false,
            doit: true,
        }
    }
}

fn first_min(choices: Vec<Basic>, measure: Measure) -> PolyResult<Basic> {
    let mut best: Option<(i64, Basic)> = None;
    for c in choices {
        let k: i64 = measure(&c)?;
        if best.as_ref().map_or(true, |(b, _)| k < *b) {
            best = Some((k, c));
        }
    }
    Ok(best.expect("choices").1)
}

fn shorter(choices: Vec<Basic>, measure: Measure) -> PolyResult<Basic> {
    if choices.iter().all(|c| *c == choices[0]) {
        return Ok(choices[0].clone());
    }
    first_min(choices, measure)
}

fn has_head(e: &Basic, test: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(test)
}

/// `e` with every `ceiling(u)` written `-floor(-u)`, and with every
/// `floor(u)` written `-ceiling(-u)`: identities for every complex `u` (both
/// round the real and the imaginary part), so that `floor(x) + ceiling(-x)` is
/// `0` (sympy/sympy#30300) (`_rounded_alike`).
fn rounded_alike(e: &Basic) -> PolyResult<(Basic, Basic)> {
    use crate::core::mul::neg;
    use crate::functions::elementary::integers::{ceiling, floor};
    Ok((
        replace(e, &|x: &Basic| x.is_function(Function::Ceiling), &|x: &Basic| {
            neg(&floor(&neg(&x.args()[0])?)?)
        })?,
        replace(e, &|x: &Basic| x.is_function(Function::Floor), &|x: &Basic| {
            neg(&ceiling(&neg(&x.args()[0])?)?)
        })?,
    ))
}

fn is_combinatorial(f: Function) -> bool {
    use Function as F;
    matches!(
        f,
        F::Factorial | F::Factorial2 | F::Subfactorial | F::RisingFactorial | F::FallingFactorial | F::Binomial
    )
}

fn expand_with(e: &Basic, power_exp: bool, log: bool) -> PolyResult<Basic> {
    let hints = crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp,
        log,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    crate::core::function::expand_with(e, true, hints)
}

fn eval_simplify(e: &Basic, o: &Options) -> PolyResult<Option<Basic>> {
    match e.head() {
        Head::Sum => return Ok(Some(sum_eval_simplify(e, o)?)),
        Head::Product => {
            // Product._eval_simplify
            let rv: Basic = product_simplify(e, o)?;
            return Ok(Some(if o.doit { crate::core::function::doit(&rv)? } else { rv }));
        }
        Head::Hyper => {
            // hyper._eval_simplify
            use super::hyperexpand::{hyperexpand, Rewrite};
            return Ok(Some(hyperexpand(e, false, Rewrite::Default, None)?));
        }
        Head::Piecewise => {
            let rv: Basic = crate::functions::elementary::piecewise::piecewise_simplify(e, o.doit)?;
            if !o.doit {
                return Ok(Some(rv));
            }
            // the pieces are simplified without doit (an integral or a sum grew at every call, sympy/sympy#17165);
            // their derivatives, evaluated by the rebuilds of the core before they stayed with doit=False
            // (sympy/sympy#32180 SI17), are still evaluated
            return Ok(Some(replace(&rv, &is_operation, &|n: &Basic| {
                crate::core::function::doit(n)
            })?));
        }
        Head::Function(f) if crate::functions::special::bessel::is_bessel(*f) => return Ok(Some(besselsimp(e)?)),
        Head::Function(Function::Log) => {
            let mut new: Basic = log(&simplify(&arg(e), o)?)?;
            if o.inverse {
                new = inversecombine(&new)?;
            }
            new = expand_with(&new, false, true)?;
            return Ok(Some(first_min(vec![new, e.clone()], o.measure)?));
        }
        Head::Function(Function::Sign) => {
            let inner: Basic = crate::core::exprtools::factor_terms(&arg(e), false, false, false, true)?;
            return Ok(Some(crate::functions::elementary::complexes::sign(&inner)?));
        }
        Head::Function(f) if is_combinatorial(*f) => {
            let new: Basic = super::gammasimp::combsimp(e)?;
            return Ok(Some(
                if ((o.measure)(&new)? as f64) <= o.ratio * ((o.measure)(e)? as f64) {
                    new
                } else {
                    e.clone()
                },
            ));
        }
        _ => {}
    }
    Ok(None)
}

/// `e.simplify()` of any node (`Basic.simplify`).
pub fn simplify_basic(e: &Basic) -> PolyResult<Basic> {
    simplified_arg(e, &Options::default())
}

fn simplified_arg(a: &Basic, o: &Options) -> PolyResult<Basic> {
    if matches!(a.head(), Head::Tuple) {
        let args: Vec<Basic> = a
            .args()
            .iter()
            .map(|x| simplified_arg(x, o))
            .collect::<PolyResult<_>>()?;
        return Ok(Basic::new(Head::Tuple, args));
    }
    if crate::assumptions::quantifiers::is_quantifier(a) {
        return crate::assumptions::quantifiers::quantifier_simplify(a);
    }
    if crate::core::logic::is_boolean(a) {
        // Basic.simplify of a Boolean: the native simplify_boolean, the
        // arguments simplified when it raises NotImplementedError
        if a.args().is_empty() {
            return Ok(a.clone());
        }
        match crate::logic::boolsimp::simplify_boolean_default(a, 1.7) {
            Ok(v) => return Ok(v),
            Err(crate::error::PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {}
            Err(e) => return Err(e),
        }
        let args: Vec<Basic> = a
            .args()
            .iter()
            .map(|x| simplified_arg(x, &Options::default()))
            .collect::<PolyResult<_>>()?;
        if args.iter().zip(a.args()).all(|(new, old)| new == old) {
            return Ok(a.clone());
        }
        return crate::core::function::rebuild_evaluated(a, args);
    }
    if crate::series::nodes::is_basic_only(a) {
        // Basic.simplify: the node rebuilt with its arguments simplified
        let args: Vec<Basic> = a
            .args()
            .iter()
            .map(|x| simplified_arg(x, &Options::default()))
            .collect::<PolyResult<_>>()?;
        return crate::core::function::rebuild_evaluated(a, args);
    }
    if matches!(a.head(), Head::ExprCondPair) {
        // the expression and the condition of a piece
        return Ok(crate::functions::elementary::piecewise::expr_cond_pair(
            &simplify(&a.args()[0], o)?,
            &crate::functions::elementary::piecewise::simplify_condition(&a.args()[1])?,
        ));
    }
    simplify(a, o)
}

/// Whether folding `rewritten` (`e` with `sign(u)` as a `Piecewise` with a
/// case `0` at `u = 0`) gives a value to `e` at a point where it has none
/// (sympy/sympy#31275, V66) (`_zero_case_at_a_pole`).
fn zero_case_at_a_pole(e: &Basic, rewritten: &Basic) -> PolyResult<bool> {
    let folded: Basic = crate::functions::elementary::piecewise::piecewise_fold(rewritten, None)?;
    for node in folded.preorder() {
        if !matches!(node.head(), Head::Piecewise) {
            continue;
        }
        for pair in node.args() {
            let cond: &Basic = &pair.args()[1];
            if !matches!(cond.head(), Head::Relational(crate::core::basic::RelOp::Eq)) {
                continue;
            }
            let (lhs, rhs) = (&cond.args()[0], &cond.args()[1]);
            if !(lhs.is_symbol() && crate::core::assumptions::is_number(rhs)) {
                continue;
            }
            let value: Basic = crate::core::subs::subs(e, lhs, rhs)?;
            let bad: bool = value.preorder().iter().any(|n| {
                matches!(
                    n.head(),
                    Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
                )
            });
            if bad {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// A derivative or a substitution (`Derivative`, `Subs`), whose evaluation is
/// its `doit`.
fn is_operation(e: &Basic) -> bool {
    matches!(e.head(), Head::Derivative | Head::Subs)
}

/// The outermost derivatives and substitutions of `e` (`Derivative`, `Subs`),
/// each mapped in `rule` to a dummy of its commutativity; not those with a
/// symbol bound by an enclosing sum, integral, ..., which a dummy would hide
/// from it (`_hide_operations`).
fn hide_operations(e: &Basic, bound: &[Basic], rule: &mut OrderedMap<Basic, Basic>) {
    if is_operation(e) {
        if !rule.contains(e) && !e.free_symbols().iter().any(|s| bound.contains(s)) {
            let commutative: bool = is_true(e, Predicate::commutative);
            rule.set(e.clone(), Dummy::new("d", &[(Predicate::commutative, commutative)]).0);
        }
        return;
    }
    for (part, inside) in crate::core::traversal::scopes(e) {
        let mut all: Vec<Basic> = bound.to_vec();
        all.extend(inside);
        hide_operations(&part, &all, rule);
    }
}

/// `node` rebuilt, unevaluated, with its expressions simplified (those of its
/// tuples too: the point of a `Subs`) (`_with_simplified_arguments`).
fn with_simplified_arguments(node: &Basic, o: &Options) -> PolyResult<Basic> {
    let args: Vec<Basic> = node
        .args()
        .iter()
        .map(|a| {
            if matches!(a.head(), Head::Tuple) {
                let parts: Vec<Basic> = a
                    .args()
                    .iter()
                    .map(|b| if is_non_expr(b) { Ok(b.clone()) } else { simplify(b, o) })
                    .collect::<PolyResult<_>>()?;
                Ok(Basic::new(Head::Tuple, parts))
            } else if is_non_expr(a) {
                Ok(a.clone())
            } else {
                simplify(a, o)
            }
        })
        .collect::<PolyResult<_>>()?;
    Ok(node.rebuild(args))
}

/// The expression simplified: the shortest of SymPy's heuristics by the
/// measure, the input when every result is more than `ratio` times longer.
/// With `doit` false the derivatives and the substitutions (`Subs`) stay,
/// simplified as symbols with their own arguments simplified apart (not those
/// containing the index of a sum or the variable of an integral around them;
/// `docs/conventions.md`) (`simplify`).
pub fn simplify(expr: &Basic, o: &Options) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    use crate::core::function::expand_mul;
    let measure: Measure = o.measure;
    let done = |e: &Basic| -> PolyResult<Basic> {
        let rv: Basic = if o.doit {
            crate::core::function::doit(e)?
        } else {
            e.clone()
        };
        let collected: Basic = collect_abs(&rv)?;
        shorter(vec![rv, collected], measure)
    };
    let e: Basic = expr.clone();
    if !o.doit {
        // the derivatives and substitutions stay: they are evaluated by every rebuild of the core (their evaluation
        // is their doit), so that they are simplified as symbols, their arguments on their own (sympy/sympy#32180
        // SI17)
        let mut rule: OrderedMap<Basic, Basic> = OrderedMap::new();
        hide_operations(&e, &[], &mut rule);
        if !rule.0.is_empty() {
            let forward: HashMap<Basic, Basic> = rule.0.iter().cloned().collect();
            let body: Basic = simplify(&crate::core::function::xreplace_evaluated(&e, &forward)?, o)?;
            let back: HashMap<Basic, Basic> = rule
                .0
                .iter()
                .map(|(node, d)| Ok((d.clone(), with_simplified_arguments(node, o)?)))
                .collect::<PolyResult<_>>()?;
            return crate::core::function::xreplace_evaluated(&body, &back);
        }
    }
    if is_true(&e, Predicate::zero) {
        return Ok(if e.is_number_class() { e } else { Basic::zero() });
    }
    if let Some(hook) = eval_simplify(&e, o)? {
        return Ok(hook);
    }
    let original: Basic = collect_abs(&super::signsimp::signsimp(&e, true)?)?;
    let mut e: Basic = original.clone();
    if e.args().is_empty() {
        return Ok(e);
    }
    if o.inverse && has_head(&e, &|n| matches!(n.head(), Head::Function(_) | Head::Undefined(..))) {
        e = inversecombine(&e)?;
        if e.args().is_empty() {
            return Ok(e);
        }
    }
    let handled = |x: &Basic| x.is_add() || x.is_mul() || x.is_pow() || x.is_function(Function::Exp);
    let query = |x: &Basic| !is_non_expr(x) && !x.args().is_empty() && !handled(x);
    let value = |x: &Basic| -> PolyResult<Basic> {
        let args: Vec<Basic> = x
            .args()
            .iter()
            .map(|a| simplified_arg(a, o))
            .collect::<PolyResult<_>>()?;
        if !o.doit && is_operation(x) {
            // the evaluation of these two nodes is their doit: with doit=False the derivative stays (SymPy rebuilds
            // every node unevaluated; A*Derivative(x**2, x) was 2*x*A, sympy/sympy#32180 SI17)
            return Ok(x.rebuild(args));
        }
        crate::core::function::rebuild_evaluated(x, args)
    };
    e = replace(&e, &query, &value)?;
    if !handled(&e) {
        return done(&e);
    }
    if crate::core::expr::is_false(&e, Predicate::commutative) {
        e = nc_simplify(&e, true)?;
    }
    let mut floats: bool = false;
    if o.rational != Some(false) && has_head(&e, &|n| n.is_float()) {
        floats = true;
        e = super::nsimplify::nsimplify(&e, &[], None, false, Some(true), "base10")?;
    }
    if super::trigsimp::has_imaginary_exponential(&e) {
        // before the exponentials are distributed over the sums which they multiply (sympy/sympy#30649); only when
        // every imaginary exponential is gone: a mix of exponentials and cosines, such as -exp(2*I*x) +
        // 2*exp(I*x)*cos(x) - 1, no longer cancels to 0
        let converted: Basic = super::trigsimp::exptrigsimp(&e)?;
        if !super::trigsimp::has_imaginary_exponential(&converted) {
            e = shorter(vec![e, converted], measure)?;
        }
    }
    e = crate::core::traversal::bottom_up(
        &e,
        &|w: &Basic| {
            if is_non_expr(w) {
                Ok(w.clone())
            } else {
                super::radsimp::normal(w)
            }
        },
        false,
    )?;
    let (c, p) = crate::core::exprtools::as_content_primitive(&super::powsimp::powsimp_default(&e)?, false, true)?;
    e = mul(&[c, p])?;
    let cancel = |x: &Basic| crate::polys::polytools::cancel(x, &[]);
    let together = |x: &Basic| crate::polys::rationaltools::together(x, true, true);
    let canceled: Basic = cancel(&e)?;
    let expr1: Basic = shorter(
        vec![canceled.clone(), cancel(&super::sqrtdenest::mexpand(&canceled)?)?],
        measure,
    )?;
    let expr2: Basic = shorter(vec![together(&e)?, together(&expr1)?], measure)?;
    e = if o.ratio == f64::INFINITY {
        expr2
    } else {
        shorter(vec![expr2, expr1, e], measure)?
    };
    e = crate::core::exprtools::factor_terms(&e, false, false, false, false)?;
    let has_f = |x: &Basic, f: Function| has_head(x, &|n| n.is_function(f));
    if has_f(&e, Function::Sign) {
        let rewritten: Basic =
            crate::core::rewriting::rewrite(&e, &[], "Abs", &crate::core::rewriting::RewriteHints::default())?;
        if !zero_case_at_a_pole(&e, &rewritten)? {
            e = rewritten;
        }
    }
    let has_pw = |x: &Basic| has_head(x, &|n| matches!(n.head(), Head::Piecewise));
    if has_pw(&e) {
        use crate::functions::elementary::piecewise::{piecewise_fold, piecewise_simplify};
        e = done(&piecewise_fold(&e, Some(true))?)?;
        if has_pw(&e) {
            e = piecewise_fold(&e, Some(true))?;
            if has_f(&e, Function::KroneckerDelta) {
                e = kroneckersimp(&e)?;
            }
            if has_pw(&e) {
                // SymPy's piecewise_simplify: the folded expression is a Piecewise
                if matches!(e.head(), Head::Piecewise) {
                    e = piecewise_simplify(&e, false)?;
                }
                if has_pw(&e) {
                    let factored: Basic = crate::core::exprtools::factor_terms(&e, false, false, false, true)?;
                    return shorter(vec![e, factored], measure);
                }
            }
        }
    }
    if has_head(&e, &|n| {
        matches!(
            n.head(),
            Head::Hyper | Head::MeijerG | Head::Function(Function::ExpPolar | Function::PolarLift)
        )
    }) {
        e = super::hyperexpand::hyperexpand(&e, false, super::hyperexpand::Rewrite::Default, None)?;
    }
    if has_f(&e, Function::KroneckerDelta) {
        e = kroneckersimp(&e)?;
    }
    if has_head(
        &e,
        &|n| matches!(n.head(), Head::Function(f) if crate::functions::special::bessel::is_bessel(*f)),
    ) {
        e = besselsimp(&e)?;
    }
    let mut trig_hyper: Vec<Function> = super::fu::TRIG.to_vec();
    trig_hyper.extend(super::fu::HYPER);
    if super::fu::has_function(&e, &trig_hyper) {
        e = super::trigsimp::trigsimp(&e, super::trigsimp::Method::Matching)?;
    }
    if has_f(&e, Function::Log) {
        e = shorter(vec![expand_with(&e, false, true)?, logcombine(&e, false)?], measure)?;
    }
    if has_f(&e, Function::Floor) || has_f(&e, Function::Ceiling) {
        let (floors, ceilings) = rounded_alike(&e)?;
        e = shorter(vec![e, floors, ceilings], measure)?;
    }
    if has_head(
        &e,
        &|n| matches!(n.head(), Head::Function(f) if is_combinatorial(*f) || *f == Function::Gamma),
    ) {
        e = super::gammasimp::combsimp(&e)?;
    }
    if has_head(&e, &|n| matches!(n.head(), Head::Sum)) {
        e = sum_simplify(&e, o)?;
    }
    if has_head(&e, &|n| matches!(n.head(), Head::Product)) {
        e = product_simplify(&e, o)?;
    }
    use super::powsimp::{powsimp, Combine};
    let count = |x: &Basic| crate::core::function::count_ops(x);
    let mut short: Basic = shorter(
        vec![
            powsimp(&e, true, Combine::Exp, false, &count)?,
            super::powsimp::powsimp_default(&e)?,
            e.clone(),
        ],
        measure,
    )?;
    short = shorter(vec![short.clone(), cancel(&short)?], measure)?;
    short = shorter(
        vec![
            short.clone(),
            crate::core::exprtools::factor_terms(&short, false, false, false, true)?,
            expand_with(&expand_mul(&short, true)?, true, false)?,
        ],
        measure,
    )?;
    let mut with_exp: Vec<Function> = trig_hyper.clone();
    with_exp.push(Function::Exp);
    if super::fu::has_function(&short, &with_exp) {
        short = super::trigsimp::exptrigsimp(&short)?;
    }
    let hollow = |x: &Basic| {
        x.is_mul()
            && x.args().len() == 2
            && x.args()[0].is_number_class()
            && x.args()[1].is_add()
            && !crate::core::expr::is_false(x, Predicate::commutative)
    };
    e = replace(&short, &hollow, &|x: &Basic| mul(x.args()))?;
    let (numer, denom) = crate::core::expr::as_numer_denom(&e)?;
    if denom.is_add() {
        let (n, d) = super::radsimp::fraction(&super::radsimp::radsimp(
            &pow(&denom, &Basic::negative_one())?,
            false,
            1,
        )?)?;
        if n != Basic::one() {
            e = mul(&[
                crate::core::function::expand_default(&mul(&[numer, n])?)?,
                pow(&d, &Basic::negative_one())?,
            ])?;
        }
    }
    if crate::core::printing::could_extract_minus_sign(&e) {
        let (n, d) = super::radsimp::fraction(&e)?;
        if d != Basic::zero() {
            let flipped: Basic = mul(&[
                crate::core::mul::neg(&n)?,
                pow(&crate::core::mul::neg(&d)?, &Basic::negative_one())?,
            ])?;
            e = super::signsimp::signsimp(&flipped, true)?;
        }
    }
    if (measure(&e)? as f64) > o.ratio * (measure(&original)? as f64) {
        e = original;
    }
    if floats && o.rational.is_none() {
        e = crate::core::function::nfloat(&e, 15, false)?;
    }
    done(&e)
}

// ---------------------------------------------------------------------
// the sums and products (sum_simplify, product_simplify)

// PORTED FROM SYMPY: sympy/simplify/simplify.py:sum_simplify, sum_combine, factor_sum, sum_add,
// product_simplify, product_mul; sympy/concrete/summations.py:Sum._eval_simplify (SymPy 1.14, BSD
// license, through sympy_extras/simplify/simplify.py)

fn make_args(e: &Basic, add: bool) -> Vec<Basic> {
    if (add && e.is_add()) || (!add && e.is_mul()) {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

fn is_sum(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum)
}

fn is_product(e: &Basic) -> bool {
    matches!(e.head(), Head::Product)
}

fn add_all(v: &[Basic]) -> PolyResult<Basic> {
    crate::core::add::add(v)
}

/// The sums of `s` simplified and combined (the same limits joined,
/// adjacent ranges of the same summand merged) (`sum_simplify`).
pub fn sum_simplify(s: &Basic, o: &Options) -> PolyResult<Basic> {
    let mut s: Basic = s.clone();
    if !s.is_add() {
        let mut reps: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
        for a in s.preorder() {
            if a.is_add() && has_head(&a, &is_sum) && !reps.contains_key(&a) {
                let simplified: Basic = sum_simplify(&a, o)?;
                reps.insert(a, simplified);
            }
        }
        s = crate::core::function::xreplace_evaluated(&s, &reps)?;
    }
    s = crate::core::function::expand_default(&s)?;
    if !s.is_add() {
        return Ok(s);
    }
    let mut s_t: Vec<Basic> = Vec::new();
    let mut o_t: Vec<Basic> = Vec::new();
    for term in make_args(&s, true) {
        let factors: Vec<Basic> = make_args(&term, false);
        if !factors.iter().any(is_sum) {
            o_t.push(term);
            continue;
        }
        // the sums are simplified in their places: SymPy wrote the other factors before the sums, so that
        // Sum(f(k)*B, (k, 1, m))*A + x, with A and B noncommutative, became Sum(f(k), (k, 1, m))*A*B + x
        // (sympy/sympy#32180 SW2)
        let parts: Vec<Basic> = factors
            .iter()
            .map(|f| {
                if is_sum(f) {
                    sum_eval_simplify(f, o)
                } else {
                    Ok(f.clone())
                }
            })
            .collect::<PolyResult<_>>()?;
        s_t.push(mul(&parts)?);
    }
    let mut all: Vec<Basic> = vec![sum_combine(s_t, o)?];
    all.extend(o_t);
    add_all(&all)
}

/// The terms with sums combined pairwise by [`sum_add`] (first the same
/// limits, then adjacent ranges) (`sum_combine`).
fn sum_combine(mut s_t: Vec<Basic>, o: &Options) -> PolyResult<Basic> {
    let mut used: Vec<bool> = vec![false; s_t.len()];
    for method in 0..2 {
        for i in 0..s_t.len() {
            if used[i] {
                continue;
            }
            let mut s_term1: Basic = s_t[i].clone();
            for j in 0..s_t.len() {
                if !used[j] && i != j {
                    let temp: Basic = sum_add(&s_term1, &s_t[j], method, o)?;
                    if is_sum(&temp) || temp.is_mul() {
                        s_t[i] = temp;
                        s_term1 = s_t[i].clone();
                        used[j] = true;
                    }
                }
            }
        }
    }
    let mut result: Basic = Basic::zero();
    for (i, s_term) in s_t.iter().enumerate() {
        if !used[i] {
            result = add_all(&[result, s_term.clone()])?;
        }
    }
    Ok(result)
}

/// The factors free of the variables taken out of the sum (`factor_sum`).
fn factor_sum(e: &Basic, limits: Option<&[Basic]>) -> PolyResult<Basic> {
    let whole: Basic = match limits {
        Some(l) if !l.is_empty() => crate::concrete::expr_with_limits::sum_(e, l)?,
        _ => e.clone(),
    };
    crate::core::exprtools::factor_terms(&whole, false, false, false, true)
}

/// A limit `(i, a, b)` as its three parts.
fn limit_parts(l: &Basic) -> (Basic, Basic, Basic) {
    (l.args()[0].clone(), l.args()[1].clone(), l.args()[2].clone())
}

fn limit(i: &Basic, a: &Basic, b: &Basic) -> Basic {
    crate::core::function::tuple(vec![i.clone(), a.clone(), b.clone()])
}

/// Two terms with sums added into one sum: the same limits (method 0) or
/// adjacent ranges of the same summand (method 1) (`sum_add`).
fn sum_add(this: &Basic, other: &Basic, method: usize, o: &Options) -> PolyResult<Basic> {
    let refactor = |val: &Basic| -> PolyResult<Basic> {
        let factors: Vec<Basic> = make_args(val, false);
        let position: usize = factors.iter().position(is_sum).expect("a sum");
        let sumv: &Basic = &factors[position];
        let (left, right) = (mul(&factors[..position])?, mul(&factors[position + 1..])?);
        let (free_left, free_right) = (left.free_symbols(), right.free_symbols());
        if sumv.args()[1..]
            .iter()
            .any(|l| free_left.contains(&l.args()[0]) || free_right.contains(&l.args()[0]))
        {
            // a factor with a free symbol named as the index would be
            // captured by the sum: x*Sum(x, (x, 1, m)) became Sum(x**2, (x, 1,
            // m)) (SymPy's bug)
            return Ok(val.clone());
        }
        // the factors on each side stay on their side: SymPy put them all on the left, so that Sum(B*k, (k, 1,
        // m))*A + Sum(B*k**2, (k, 1, m))*A, with A and B noncommutative, had A*B in its summand (sympy/sympy#32180
        // SW2)
        crate::concrete::expr_with_limits::sum_(&mul(&[left, sumv.args()[0].clone(), right])?, &sumv.args()[1..])
    };
    let rself: Basic = if this.is_mul() { refactor(this)? } else { this.clone() };
    let rother: Basic = if other.is_mul() {
        refactor(other)?
    } else {
        other.clone()
    };
    if is_sum(&rself) && is_sum(&rother) {
        let (f1, f2) = (&rself.args()[0], &rother.args()[0]);
        let (l1, l2) = (&rself.args()[1..], &rother.args()[1..]);
        if method == 0 {
            if l1 == l2 {
                let joined: Basic = add_all(&[f1.clone(), f2.clone()])?;
                return factor_sum(&crate::concrete::expr_with_limits::sum_(&joined, l1)?, None);
            }
        } else if simplify(&crate::core::add::sub(f1, f2)?, o)? == Basic::zero() && l1.len() == 1 && l2.len() == 1 {
            let (i, x1, y1) = limit_parts(&l1[0]);
            let (j, x2, y2) = limit_parts(&l2[0]);
            if i == j {
                let one: Basic = Basic::one();
                if x2 == add_all(&[y1.clone(), one.clone()])? {
                    let merged: Basic = crate::concrete::expr_with_limits::sum_(f1, &[limit(&i, &x1, &y2)])?;
                    return factor_sum(&merged, None);
                }
                if x1 == add_all(&[y2.clone(), one])? {
                    let merged: Basic = crate::concrete::expr_with_limits::sum_(f1, &[limit(&i, &x2, &y1)])?;
                    return factor_sum(&merged, None);
                }
            }
        }
    }
    add_all(&[this.clone(), other.clone()])
}

/// A sum simplified: its summand, the sums in it combined, the free
/// factors taken out (`Sum._eval_simplify`).
fn sum_eval_simplify(s: &Basic, o: &Options) -> PolyResult<Basic> {
    let function: Basic = simplify(&s.args()[0], o)?;
    let mut s_t: Vec<Basic> = Vec::new();
    let mut o_t: Vec<Basic> = Vec::new();
    for term in make_args(&crate::core::function::expand_default(&function)?, true) {
        if has_head(&term, &is_sum) {
            let mut out_terms: Vec<Basic> = Vec::new();
            for sub in make_args(&crate::core::function::expand_default(&term)?, false) {
                out_terms.push(if is_sum(&sub) { sum_eval_simplify(&sub, o)? } else { sub });
            }
            s_t.push(mul(&out_terms)?);
        } else {
            o_t.push(term);
        }
    }
    let mut all: Vec<Basic> = vec![sum_combine(s_t, o)?];
    all.extend(o_t);
    let result: Basic = add_all(&all)?;
    factor_sum(&result, Some(&s.args()[1..]))
}

/// The products of `s` with their factors simplified and combined (the
/// same limits joined, adjacent ranges merged) (`product_simplify`).
pub fn product_simplify(s: &Basic, o: &Options) -> PolyResult<Basic> {
    use crate::concrete::expr_with_limits::product_;
    if is(s, Predicate::commutative) == Some(false) {
        // (factors which do not commute keep their order: a product is joined only with the one right after it, of
        // the next range, or with the same limits when both commute. SymPy moved the other factors before the
        // products and joined any two: Product(A, (k, 1, n))*Product(B, (k, 1, n)) was (A*B)**n, and A*Product(B,
        // (k, 1, n))*A**2 was A**3*B**n, sympy/sympy#32058 SP4)
        let mut ordered: Vec<Basic> = Vec::new();
        for term in make_args(s, false) {
            let mut term: Basic = term;
            if is_product(&term) {
                term = product_(&simplify(&term.args()[0], o)?, &term.args()[1..])?;
                if let Some(last) = ordered.last_mut() {
                    if let Some(joined) = ordered_product_mul(last, &term, o)? {
                        *last = joined;
                        continue;
                    }
                }
            }
            ordered.push(term);
        }
        return mul(&ordered);
    }
    let mut p_t: Vec<Basic> = Vec::new();
    let mut o_t: Vec<Basic> = Vec::new();
    for term in make_args(s, false) {
        if is_product(&term) {
            p_t.push(product_(&simplify(&term.args()[0], o)?, &term.args()[1..])?);
        } else {
            o_t.push(term);
        }
    }
    let mut used: Vec<bool> = vec![false; p_t.len()];
    for method in 0..2 {
        for i in 0..p_t.len() {
            if used[i] {
                continue;
            }
            let mut p_term1: Basic = p_t[i].clone();
            for j in 0..p_t.len() {
                if !used[j] && i != j {
                    let tmp_prod: Basic = product_mul(&p_term1, &p_t[j], method, o)?;
                    if is_product(&tmp_prod) {
                        // (the bug, SymPy's: the third product was joined
                        // with the first one instead of the joined one, and
                        // the second factor was lost)
                        p_term1 = tmp_prod.clone();
                        p_t[i] = tmp_prod;
                        used[j] = true;
                    }
                }
            }
        }
    }
    let mut result: Basic = mul(&o_t)?;
    for (i, p_term) in p_t.iter().enumerate() {
        if !used[i] {
            result = mul(&[result, p_term.clone()])?;
        }
    }
    Ok(result)
}

/// `this*other`, two products of which the first stands on the left, as one
/// product when that keeps the order of factors which do not commute: the
/// same limits when both commute, or the range of `other` right after the one
/// of `this`; `None` otherwise (`_ordered_product_mul`).
fn ordered_product_mul(this: &Basic, other: &Basic, o: &Options) -> PolyResult<Option<Basic>> {
    use crate::concrete::expr_with_limits::product_;
    if !is_product(this) || !is_product(other) {
        return Ok(None);
    }
    let (f1, f2) = (&this.args()[0], &other.args()[0]);
    let (l1, l2) = (&this.args()[1..], &other.args()[1..]);
    let commutes = |f: &Basic| is(f, Predicate::commutative) == Some(true);
    if commutes(f1) && commutes(f2) && l1 == l2 {
        return product_(&mul(&[f1.clone(), f2.clone()])?, l1).map(Some);
    }
    if l1.len() == 1 && l2.len() == 1 && simplify(&crate::core::add::sub(f1, f2)?, o)? == Basic::zero() {
        let (i, x1, y1) = limit_parts(&l1[0]);
        let (j, x2, y2) = limit_parts(&l2[0]);
        if i == j && x2 == add_all(&[y1, Basic::one()])? {
            return product_(f1, &[limit(&i, &x1, &y2)]).map(Some);
        }
    }
    Ok(None)
}

/// Two products multiplied into one: the same limits (method 0) or
/// adjacent ranges of the same factor (method 1) (`product_mul`).
fn product_mul(this: &Basic, other: &Basic, method: usize, o: &Options) -> PolyResult<Basic> {
    use crate::concrete::expr_with_limits::product_;
    if is_product(this) && is_product(other) {
        let (f1, f2) = (&this.args()[0], &other.args()[0]);
        let (l1, l2) = (&this.args()[1..], &other.args()[1..]);
        if method == 0 {
            if l1 == l2 {
                return product_(&mul(&[f1.clone(), f2.clone()])?, l1);
            }
        } else if simplify(&crate::core::add::sub(f1, f2)?, o)? == Basic::zero() && l1.len() == 1 && l2.len() == 1 {
            let (i, x1, y1) = limit_parts(&l1[0]);
            let (j, x2, y2) = limit_parts(&l2[0]);
            if i == j {
                let one: Basic = Basic::one();
                if x2 == add_all(&[y1.clone(), one.clone()])? {
                    return product_(f1, &[limit(&i, &x1, &y2)]);
                }
                if x1 == add_all(&[y2.clone(), one])? {
                    return product_(f1, &[limit(&i, &x2, &y1)]);
                }
            }
        }
    }
    mul(&[this.clone(), other.clone()])
}

// ---------------------------------------------------------------------
// besselsimp

type BesselMaker<'a> = dyn Fn(&Basic, &Basic) -> PolyResult<Basic> + 'a;

fn bessel(f: Function) -> impl Fn(&Basic, &Basic) -> PolyResult<Basic> {
    move |nu: &Basic, z: &Basic| crate::functions::apply_function(f, &[nu.clone(), z.clone()])
}

/// `to(nu, z)` when a factor of `z` is one of `factors`, `fro(nu, z)`
/// otherwise (besselsimp's `replacer`).
fn replacer(fro: Function, to: &BesselMaker<'_>, factors: &[Basic], nu: &Basic, z: &Basic) -> PolyResult<Basic> {
    let zfactors: Vec<Basic> = if z.is_mul() { z.args().to_vec() } else { vec![z.clone()] };
    if zfactors.iter().any(|f| factors.contains(f)) {
        return to(nu, z);
    }
    bessel(fro)(nu, z)
}

fn replace_bessel(t: &Basic, f: Function, g: &BesselMaker<'_>) -> PolyResult<Basic> {
    crate::core::function::replace_where(t, &|n| n.is_function(f), &|n| g(&n.args()[0], &n.args()[1]))
}

/// Bessel functions simplified: the factors `I` and `-1` of the arguments
/// taken out, the half-integer orders written with trigonometric
/// functions, the integer orders expanded, and the recurrence used to
/// remove the lowest orders; the result factored when it changed
/// (`besselsimp`).
pub fn besselsimp(expr: &Basic) -> PolyResult<Basic> {
    let _evaluating = crate::core::parameters::evaluating();
    use crate::core::mul::{div, mul};
    use crate::functions::elementary::polar::{exp_polar, unpolarify};
    let m2 = |a: &Basic, b: &Basic| mul(&[a.clone(), b.clone()]);
    let a2 = |a: &Basic, b: &Basic| crate::core::add::add(&[a.clone(), b.clone()]);
    let i: Basic = Basic::atom(Head::ImaginaryUnit);
    let pi: Basic = Basic::pi();
    let ipi: Basic = m2(&i, &pi)?;
    let mipi: Basic = m2(&crate::core::mul::neg(&i)?, &pi)?;
    let hints = crate::core::function::Hints {
        log: false,
        func: true,
        ..crate::core::function::Hints::DEFAULT
    };
    let rewrite = |e: &Basic, target: &str| {
        crate::core::rewriting::rewrite(e, &[], target, &crate::core::rewriting::RewriteHints::default())
    };
    let orig: Basic = expr.clone();
    let mut e: Basic = expr.clone();
    let ifactors: Vec<Basic> = vec![
        i.clone(),
        exp_polar(&div(&ipi, &Basic::int(2))?)?,
        exp_polar(&div(&mipi, &Basic::int(2))?)?,
    ];
    let j_to_i = |nu: &Basic, z: &Basic| rewrite(&bessel(Function::BesselJ)(nu, z)?, "besseli");
    let i_to_j = |nu: &Basic, z: &Basic| rewrite(&bessel(Function::BesselI)(nu, z)?, "besselj");
    e = replace_bessel(&e, Function::BesselJ, &|nu: &Basic, z: &Basic| {
        replacer(Function::BesselJ, &j_to_i, &ifactors, nu, z)
    })?;
    e = replace_bessel(&e, Function::BesselI, &|nu: &Basic, z: &Basic| {
        replacer(Function::BesselI, &i_to_j, &ifactors, nu, z)
    })?;
    let minusfactors: Vec<Basic> = vec![Basic::int(-1), exp_polar(&ipi)?];
    let tominus = |f: Function| {
        let ipi = ipi.clone();
        let mipi = mipi.clone();
        move |nu: &Basic, z: &Basic| -> PolyResult<Basic> {
            if !is_true(nu, Predicate::integer) && is(z, Predicate::zero) != Some(false) {
                // (the branch factor z**nu*(-z)**(-nu) is 0/0 where z vanishes: the function stays, as besselj and
                // besseli leave it; found while fixing sympy/sympy#32168)
                return bessel(f)(nu, z);
            }
            let factor: Basic = crate::functions::elementary::exponential::exp(&m2(&ipi, nu)?)?;
            m2(&factor, &bessel(f)(nu, &m2(&exp_polar(&mipi)?, z)?)?)
        }
    };
    let j_minus = tominus(Function::BesselJ);
    let i_minus = tominus(Function::BesselI);
    e = replace_bessel(&e, Function::BesselJ, &|nu: &Basic, z: &Basic| {
        replacer(Function::BesselJ, &j_minus, &minusfactors, nu, z)
    })?;
    e = replace_bessel(&e, Function::BesselI, &|nu: &Basic, z: &Basic| {
        replacer(Function::BesselI, &i_minus, &minusfactors, nu, z)
    })?;
    let z0: Basic = Dummy::new("z", &[]).0;
    let expander = |f: Function| {
        let z0 = z0.clone();
        move |nu: &Basic, z: &Basic| -> PolyResult<Basic> {
            if crate::core::modulo::modulo(nu, &Basic::one())? == Basic::half() {
                let mut rewritten: Basic = rewrite(&bessel(f)(nu, &z0)?, "besselj")?;
                rewritten = rewrite(&rewritten, "jn")?;
                rewritten = crate::core::function::expand_with(&rewritten, true, hints)?;
                let simpler: Basic = simplify(
                    &super::trigsimp::trigsimp(&unpolarify(&rewritten, false)?, super::trigsimp::Method::Matching)?,
                    &Options::default(),
                )?;
                return crate::core::subs::subs(&simpler, &z0, z);
            }
            if nu
                .as_rational()
                .is_some_and(|q| q.is_int() && *q > crate::numbers::rat(1, 1))
            {
                return crate::core::function::expand_with(&bessel(f)(nu, z)?, true, hints);
            }
            bessel(f)(nu, z)
        }
    };
    for f in [
        Function::BesselJ,
        Function::BesselY,
        Function::BesselI,
        Function::BesselK,
    ] {
        e = replace_bessel(&e, f, &expander(f))?;
    }
    let recurred: std::cell::Cell<bool> = std::cell::Cell::new(false);
    let use_recursion = |f: Function, t: Basic| -> PolyResult<Basic> {
        // the lowest order of each chain of orders a, a + 1, a + 2 first: among the orders which differ by integers
        // (the orders a and b of sympy/sympy#29905, symbolic, were not compared and the recurrence not used)
        let mut t: Basic = t;
        loop {
            let mut found: Vec<Basic> = t.atoms(Some(&|n: &Basic| n.is_function(f)));
            found.sort_by_cached_key(crate::core::sorting::sort_key);
            // (the function, and those of the next two orders)
            let mut candidates: Vec<(Basic, Basic, Basic)> = Vec::new();
            for b in found {
                let next = |k: i64| bessel(f)(&a2(&b.args()[0], &Basic::int(k))?, &b.args()[1]);
                let first: Basic = next(1)?;
                if !t.has(&first) {
                    continue;
                }
                let second: Basic = next(2)?;
                if t.has(&second) {
                    candidates.push((b, first, second));
                }
            }
            let mut lowest: Option<&(Basic, Basic, Basic)> = None;
            for candidate in &candidates {
                let (order, argument) = (&candidate.0.args()[0], &candidate.0.args()[1]);
                let mut above: bool = false;
                for (d, _, _) in &candidates {
                    if d.args()[1] == *argument && is_positive_integer(&crate::core::add::sub(order, &d.args()[0])?) {
                        above = true;
                        break;
                    }
                }
                if !above {
                    lowest = Some(candidate);
                    break;
                }
            }
            let Some((ba, bap1, bap2)) = lowest else {
                return Ok(t);
            };
            let (a, x) = (&ba.args()[0], &ba.args()[1]);
            let two_a1: Basic = m2(&Basic::int(2), &a2(a, &Basic::one())?)?;
            let new: Basic = crate::core::add::sub(&m2(&div(&two_a1, x)?, bap1)?, bap2)?;
            t = crate::core::subs::subs(&t, ba, &new)?;
            recurred.set(true);
        }
    };
    let has = |e: &Basic, f: Function| e.preorder().iter().any(|n| n.is_function(f));
    if has(&e, Function::BesselJ) {
        e = use_recursion(Function::BesselJ, e)?;
    }
    if has(&e, Function::BesselY) {
        e = use_recursion(Function::BesselY, e)?;
    }
    let factor = |x: &Basic| crate::polys::polytools::factor(x, &[], false, true);
    if recurred.get() {
        // collected by the Bessel functions, each coefficient factored (SymPy factors the whole sum: (2*a*J(a + 1)
        // + x*J(a + 1) + ...)/x)
        let mut bessels: Vec<Basic> = e.atoms(Some(&|n: &Basic| {
            n.is_function(Function::BesselJ) || n.is_function(Function::BesselY)
        }));
        bessels.sort_by_cached_key(crate::core::sorting::sort_key);
        let expanded: Basic = crate::core::function::expand_default(&e)?;
        e = super::radsimp::collect(&expanded, &bessels, Some(&factor), Some(false))?;
    } else if e != orig {
        e = factor(&e)?;
    }
    Ok(e)
}

/// Whether `e` is a positive integer (`_is_positive_integer`).
fn is_positive_integer(e: &Basic) -> bool {
    !e.is_float()
        && e.as_rational()
            .is_some_and(|v| v.is_int() && *v > crate::numbers::Rat::ZERO)
}

/// Whether `e` is the integer 0 (`_is_zero_number`).
fn is_zero_number(e: &Basic) -> bool {
    *e == Basic::zero() && !e.is_float()
}

/// Whether `e` is an even integer (`_is_even_number`).
fn is_even_number(e: &Basic) -> bool {
    !e.is_float()
        && e.as_rational()
            .is_some_and(|v| v.is_int() && (v / crate::numbers::rat(2, 1)).is_int())
}

/// `m[i][j]`: the lengths of the overlaps of `args[:i+1]` with
/// `args[i+1+j:]` (the suffixes of the prefix which are prefixes of the
/// suffix), the longest first and 0 last (`_overlaps`).
fn overlaps(args: &[Basic]) -> PolyResult<Vec<Vec<Vec<usize>>>> {
    let mut m: Vec<Vec<Vec<usize>>> = vec![args[1..]
        .iter()
        .map(|a| if *a == args[0] { vec![1, 0] } else { vec![0] })
        .collect()];
    for i in 1..args.len() {
        crate::timeout::check()?;
        let mut row: Vec<Vec<usize>> = Vec::new();
        for j in 0..args.len() - i - 1 {
            let mut overlap: Vec<usize> = Vec::new();
            for v in &m[i - 1][j + 1] {
                if j + i + 1 + v < args.len() && args[i] == args[j + i + 1 + v] {
                    overlap.push(v + 1);
                }
            }
            overlap.push(0);
            row.push(overlap);
        }
        m.push(row);
    }
    Ok(m)
}

/// Consecutive negative powers made the inverse of a product of positive
/// powers (`a**-1*b**-1*c` is `(b*a)**-1*c`), with the number of inverses
/// (`_reduce_inverses`).
fn reduce_inverses(args: &[Basic]) -> PolyResult<(usize, Vec<Basic>)> {
    let minus_one: Basic = Basic::negative_one();
    let mut total: usize = 0;
    let mut inverses: Vec<Basic> = Vec::new();
    let mut out: Vec<Basic> = Vec::new();
    for arg in args {
        if arg.is_pow() && is_true(&arg.args()[1], Predicate::extended_negative) {
            inverses.insert(0, pow(arg, &minus_one)?);
            total += 1;
        } else {
            if inverses.len() == 1 {
                out.push(pow(&inverses[0], &minus_one)?);
            } else if inverses.len() > 1 {
                out.push(pow(&mul(&inverses)?, &minus_one)?);
                total -= inverses.len() - 1;
            }
            inverses.clear();
            out.push(arg.clone());
        }
    }
    if !inverses.is_empty() {
        out.push(pow(&mul(&inverses)?, &minus_one)?);
        total -= inverses.len() - 1;
    }
    Ok((total, out))
}

/// The number of arguments, nested ones included, the exponents not
/// (`get_score`).
fn nc_score(s: &Basic) -> usize {
    if s.is_pow() {
        return nc_score(&s.args()[0]);
    }
    if s.is_add() || s.is_mul() {
        return s.args().iter().map(nc_score).sum();
    }
    1
}

// PORTED FROM SYMPY: sympy/simplify/simplify.py:nc_simplify
/// A noncommutative product with its repeated subwords grouped into powers,
/// the grouping which leaves the fewest arguments first
/// (`a*b*a*b*c*a*b*c` is `a*b*(a*b*c)**2`); a sum term by term; the nested
/// subexpressions too with `deep` (`nc_simplify`).
pub fn nc_simplify(e: &Basic, deep: bool) -> PolyResult<Basic> {
    use crate::core::add::{add, sub};
    crate::timeout::check()?;
    let (zero, one, minus_one): (Basic, Basic, Basic) = (Basic::zero(), Basic::one(), Basic::negative_one());
    if !(e.is_add() || e.is_mul() || e.is_pow()) || !crate::core::expr::is_false(e, Predicate::commutative) {
        return Ok(e.clone());
    }
    if e.is_pow() {
        if deep {
            return pow(&nc_simplify(&e.args()[0], true)?, &e.args()[1]);
        }
        return Ok(e.clone());
    }
    if e.is_add() {
        let terms: Vec<Basic> = e
            .args()
            .iter()
            .map(|a| nc_simplify(a, deep))
            .collect::<PolyResult<_>>()?;
        return add(&terms);
    }
    // the commutative part (SymPy's args_cnc: the commutative prefix)
    let factors: &[Basic] = e.args();
    let split: usize = factors
        .iter()
        .position(|f| is(f, Predicate::commutative) != Some(true))
        .unwrap_or(factors.len());
    let com_coeff: Basic = mul(&factors[..split])?;
    if com_coeff != one {
        let rest: Basic = mul(&[e.clone(), pow(&com_coeff, &minus_one)?])?;
        return mul(&[com_coeff, nc_simplify(&rest, deep)?]);
    }
    let (inv_tot, mut args) = reduce_inverses(&factors[split..])?;
    // with mostly negative powers the inverse is simplified
    // (a**-1*b*a**-1*c**-1 is (c*a*b**-1*a)**-1)
    let mut invert: bool = false;
    if 2 * inv_tot > args.len() {
        invert = true;
        args = args
            .iter()
            .rev()
            .map(|a| pow(a, &minus_one))
            .collect::<PolyResult<_>>()?;
    }
    if deep {
        args = args.iter().map(|a| nc_simplify(a, true)).collect::<PolyResult<_>>()?;
    }
    let len: usize = args.len();
    let m: Vec<Vec<Vec<usize>>> = overlaps(&args)?;
    // {subterm: end}: the end of a sequence of repetitions of the subterm
    let mut simps: HashMap<Vec<Basic>, usize> = HashMap::new();
    let (mut post, mut pre): (Basic, Basic) = (one.clone(), one.clone());
    // the number of arguments a contraction removes (a*b*a*b to (a*b)**2
    // removes 3): the largest one is chosen
    let mut max_simp_coeff: i64 = 0;
    let mut simp_found: Option<(usize, Basic, Basic, usize)> = None;
    let plus_one = |p: &Basic| -> PolyResult<Basic> { add(&[p.clone(), Basic::one()]) };
    // the base and the exponent of a power, (e, 1) otherwise
    let base_and_exp = |x: &Basic| -> (Basic, Basic) {
        if x.is_pow() {
            (x.args()[0].clone(), x.args()[1].clone())
        } else {
            (x.clone(), Basic::one())
        }
    };
    for i in 1..len {
        crate::timeout::check()?;
        let l: usize;
        let mut p: Basic = zero.clone();
        let mut start: usize = i;
        let mut end: usize = i + 1;
        let mut subterm: Vec<Basic>;
        let longest: usize = if i == len - 1 { 0 } else { m[i][0][0] };
        if longest == 0 {
            // no repeated subterm in the arguments, maybe with the powers
            let arg_i: &Basic = &args[i];
            if !(arg_i.is_pow() && arg_i.args()[0].is_mul()) {
                continue;
            }
            subterm = arg_i.args()[0].args().to_vec();
            l = subterm.len();
            if i >= l && args[i - l..i] == subterm[..] {
                // a*b in a*b*(a*b)**2
                p = plus_one(&p)?;
                start -= l;
            }
            if i + 1 + l <= len && args[i + 1..i + 1 + l] == subterm[..] {
                // a*b in (a*b)**2*a*b
                p = plus_one(&p)?;
                end += l;
            }
            if is_zero_number(&p) {
                continue;
            }
            p = add(&[p, arg_i.args()[1].clone()])?;
        } else {
            l = longest; // the longest repeated subterm here
            start -= l - 1;
            subterm = args[start..end].to_vec();
            p = Basic::int(2);
            end += l;
        }
        if simps.get(&subterm).is_some_and(|known| *known >= start) {
            // part of a sequence already considered
            continue;
        }
        // the number of repetitions
        while end < len {
            if m[end - 1][0].contains(&l) {
                p = plus_one(&p)?;
                end += l;
            } else {
                let at: &Basic = &args[end];
                // (a power of a product only: the arguments of a + b are those of a*b, and
                // a*b*a*b*(a + b)**2 became (a*b)**4, as in SymPy)
                if at.is_pow() && at.args()[0].is_mul() && at.args()[0].args() == &subterm[..] {
                    // a*b*a*b*(a*b)**2*a*b
                    p = add(&[p, at.args()[1].clone()])?;
                    end += 1;
                } else {
                    break;
                }
            }
        }
        // another match: b*a**2 in b*a**2*b*a**3, a*b in a**2*b*a*b
        let (mut pre_exp, mut pre_arg, mut exp): (Basic, Basic, Basic) = (zero.clone(), one.clone(), one.clone());
        if start >= l && args[start - l + 1..start] == subterm[1..] {
            (pre_arg, exp) = base_and_exp(&subterm[0]);
            let before: &Basic = &args[start - l];
            if before.is_pow() && before.args()[0] == pre_arg {
                pre_exp = sub(&before.args()[1], &exp)?;
                start -= l;
                p = plus_one(&p)?;
            } else if *before == pre_arg {
                pre_exp = sub(&one, &exp)?;
                start -= l;
                p = plus_one(&p)?;
            }
        }
        let (mut post_exp, mut post_arg): (Basic, Basic) = (zero.clone(), one.clone());
        if end + l - 1 < len && args[end..end + l - 1] == subterm[..subterm.len() - 1] {
            (post_arg, exp) = base_and_exp(&subterm[subterm.len() - 1]);
            let after: &Basic = &args[end + l - 1];
            if after.is_pow() && after.args()[0] == post_arg {
                post_exp = sub(&after.args()[1], &exp)?;
                end += l;
                p = plus_one(&p)?;
            } else if *after == post_arg {
                post_exp = sub(&one, &exp)?;
                end += l;
                p = plus_one(&p)?;
            }
        }
        // in a*b*a**2*b*a**2*b*a both b*a**2 and a*b*a repeat: (a*b*a)**3
        // is simpler than a*(b*a**2)**3*a**-1
        if !is_zero_number(&post_exp) && is_even_number(&exp) && start > 0 {
            exp = mul(&[exp, Basic::half()])?;
            let (mut new_pre, mut new_post): (Basic, Basic) = (one.clone(), one.clone());
            let before: &Basic = &args[start - 1];
            if before.is_pow() && before.args()[0] == post_arg {
                new_post = add(&[post_exp.clone(), exp.clone()])?;
                new_pre = sub(&before.args()[1], &exp)?;
            } else if *before == post_arg {
                new_post = add(&[post_exp.clone(), exp.clone()])?;
                new_pre = sub(&one, &exp)?;
            }
            if is_zero_number(&new_pre) || is_zero_number(&new_post) {
                if is_zero_number(&pre_exp) {
                    start -= 1;
                }
                post_exp = new_post;
                pre_exp = new_pre;
                pre_arg = post_arg.clone();
                let half: Basic = pow(&post_arg, &exp)?;
                let mut new: Vec<Basic> = vec![half.clone()];
                new.extend(subterm[..subterm.len() - 1].iter().cloned());
                new.push(half);
                subterm = new;
            }
        }
        let mut simp_coeff: i64 = (end - start) as i64;
        if !is_zero_number(&post_exp) {
            simp_coeff -= 1;
        }
        if !is_zero_number(&pre_exp) {
            simp_coeff -= 1;
        }
        let product: Basic = mul(&subterm)?;
        simps.insert(subterm, end);
        if simp_coeff > max_simp_coeff {
            max_simp_coeff = simp_coeff;
            simp_found = Some((start, product, p, end));
            pre = pow(&pre_arg, &pre_exp)?;
            post = pow(&post_arg, &post_exp)?;
        }
    }
    let mut result: Basic;
    if let Some((start, term, power, end)) = simp_found {
        let powered: Basic = pow(&nc_simplify(&term, deep)?, &power)?;
        pre = nc_simplify(&mul(&[mul(&args[..start])?, pre])?, deep)?;
        post = mul(&[post, nc_simplify(&mul(&args[end..])?, deep)?])?;
        let more: bool = pre != one || post != one;
        result = mul(&[pre, powered, post])?;
        if more {
            // maybe new simplifications, without the arguments again
            result = nc_simplify(&result, false)?;
        }
    } else {
        result = mul(&args)?;
    }
    if invert {
        result = pow(&result, &minus_one)?;
    }
    // factor_nc may give a better simplification
    let f_expr: Basic = crate::core::exprtools::factor_nc(e)?;
    if f_expr != *e {
        let alt: Basic = nc_simplify(&f_expr, deep)?;
        if result != alt && nc_score(&alt) < nc_score(&result) {
            result = alt;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_which_do_not_commute_keep_their_order() {
        use crate::concrete::expr_with_limits::product_;
        use crate::core::symbol::Symbol;
        let symbol = |name: &str| Symbol::new(name, &[(Predicate::commutative, false)]).0;
        let integer = |name: &str| Symbol::new(name, &[(Predicate::integer, true)]).0;
        let (a, b, k, n) = (symbol("A"), symbol("B"), integer("k"), integer("n"));
        let power = |base: &Basic| crate::core::power::pow(base, &n).expect("a power");
        let of = |f: &Basic| Basic::new(Head::Product, vec![f.clone(), limit(&k, &Basic::one(), &n)]);
        let e: Basic = mul(&[of(&a), of(&b)]).expect("a product");
        assert!(product_(&a, &[limit(&k, &Basic::one(), &n)]).is_ok());
        assert_eq!(simplify(&e, &Options::default()), mul(&[power(&a), power(&b)]));
    }
}
