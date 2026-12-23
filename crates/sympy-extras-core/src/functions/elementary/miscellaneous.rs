//! Port of `Max` and `Min` of `sympy_extras/functions/elementary/
//! miscellaneous.py` (SymPy's `MinMaxBase`): the n-ary nodes
//! [`Function::Max`] and [`Function::Min`] and their evaluation (the
//! nested nodes flattened, the identity dropped, the zero absorbing, the
//! arguments collapsed against the numbers and the opposite nodes, common
//! arguments factored, the arguments of known order removed), facts,
//! values and derivatives (by `Heaviside`); the roots [`cbrt`], [`root`]
//! and [`real_root`], the remainder [`rem`].

use std::collections::HashMap;

use crate::core::add::{add, sub};
use crate::core::assumptions::{facts_of, is_number, FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex as complex_of, parts, Complex, Real};
use crate::core::expr::{is, is_comparable, is_false, is_true};
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::sorting::sort_key;
use crate::error::{value_error, zero_division, PolyResult};
use crate::numbers::{denom, numer, Int, Rat};

use Predicate::*;

fn is_max(f: Function) -> bool {
    f == Function::Max
}

fn opposite(f: Function) -> Function {
    if is_max(f) {
        Function::Min
    } else {
        Function::Max
    }
}

/// The absorbing argument (`oo` for `Max`).
fn absorbing(f: Function) -> Basic {
    if is_max(f) {
        Basic::oo()
    } else {
        Basic::negative_oo()
    }
}

/// The neutral argument (`-oo` for `Max`).
fn identity(f: Function) -> Basic {
    if is_max(f) {
        Basic::negative_oo()
    } else {
        Basic::oo()
    }
}

/// `x >= y` when decided (`_ge`).
fn ge(x: &Basic, y: &Basic) -> PolyResult<Option<bool>> {
    if x == y {
        return Ok(Some(true));
    }
    let difference: Basic = sub(x, y)?;
    if matches!(difference.head(), Head::NaN) {
        return Ok(None);
    }
    Ok(is(&difference, extended_nonnegative))
}

fn unique(args: Vec<Basic>) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    for a in args {
        if !out.contains(&a) {
            out.push(a);
        }
    }
    out
}

/// `cls(*args, evaluate=False)` without repetitions, sorted; the identity
/// for none, the argument for one (`_node`).
fn node(f: Function, args: Vec<Basic>) -> Basic {
    let mut items: Vec<Basic> = unique(args);
    items.sort_by_cached_key(sort_key);
    match items.len() {
        0 => identity(f),
        1 => items.remove(0),
        _ => Basic::new(Head::Function(f), items),
    }
}

fn function_of(e: &Basic) -> Option<Function> {
    match e.head() {
        Head::Function(g @ (Function::Max | Function::Min)) => Some(*g),
        _ => None,
    }
}

/// The arguments flattened, the identity dropped; `None` for the zero
/// (`_new_args_filter`, `ShortCircuit`).
fn filtered(f: Function, args: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let mut out: Vec<Basic> = Vec::new();
    for arg in args {
        if crate::core::expr::is_false(arg, extended_real) || (is_number(arg) && !is_comparable(arg)) {
            return Err(value_error(format!("The argument '{}' is not comparable.", arg)));
        }
        if *arg == absorbing(f) {
            return Ok(None);
        }
        if *arg == identity(f) {
            continue;
        }
        if function_of(arg) == Some(f) {
            out.extend(arg.args().iter().cloned());
        } else {
            out.push(arg.clone());
        }
    }
    Ok(Some(out))
}

fn collapse(f: Function, given: Vec<Basic>) -> PolyResult<Vec<Basic>> {
    if given.is_empty() {
        return Ok(Vec::new());
    }
    let mut args: Vec<Basic> = given;
    args.sort_by_cached_key(sort_key);
    let mut other: Function = opposite(f);
    if is_number(&args[0]) {
        // the least (greatest) number among the arguments of Min (Max). SymPy looks for it in the nested nodes
        // as well, which bound nothing: Max(1, Min(x, Max(5, y)), Min(3, z)) lost Min(3, z) for the 5
        let mut small: Basic = identity(Function::Min);
        let mut big: Basic = identity(Function::Max);
        for a in &args {
            if !is_number(a) {
                break;
            }
            if !is_max(f) && ge(a, &small)? == Some(false) {
                small = a.clone();
            } else if is_max(f) && ge(&big, a)? == Some(false) {
                big = a.clone();
            }
        }
        let mut threshold: Option<Basic> = None;
        if !is_max(f) {
            if small != identity(Function::Min) {
                other = Function::Max;
                threshold = Some(small);
            }
        } else if big != identity(Function::Max) {
            other = Function::Min;
            threshold = Some(big);
        }
        if let Some(t) = threshold {
            for slot in args.iter_mut() {
                if function_of(slot) == Some(other) && !is_number(slot) {
                    let first: Basic = slot.args()[0].clone();
                    let beyond: bool = if other == Function::Max {
                        ge(&t, &first)? == Some(false)
                    } else {
                        ge(&first, &t)? == Some(false)
                    };
                    if beyond {
                        *slot = identity(f);
                    }
                }
            }
        }
    }
    fn reduce(f: Function, ai: &Basic, a: &Basic) -> Basic {
        let Some(g) = function_of(ai) else { return ai.clone() };
        let sub_args: &[Basic] = ai.args();
        if !sub_args.contains(a) {
            return node(g, sub_args.iter().map(|b| reduce(f, b, a)).collect());
        }
        if g == f {
            return node(
                g,
                sub_args.iter().filter(|b| *b != a).map(|b| reduce(f, b, a)).collect(),
            );
        }
        a.clone()
    }
    for i in 0..args.len() {
        let a: Basic = args[i].clone();
        for slot in args.iter_mut().skip(i + 1) {
            *slot = reduce(f, slot, &a);
        }
    }
    if args.len() > 1 {
        args = factor_minmax(f, args, other);
    }
    Ok(args)
}

fn factor_minmax(f: Function, args: Vec<Basic>, other: Function) -> Vec<Basic> {
    let other_args: Vec<&Basic> = args.iter().filter(|a| function_of(a) == Some(other)).collect();
    if other_args.is_empty() {
        return args;
    }
    let remaining: Vec<Basic> = args.iter().filter(|a| function_of(a) != Some(other)).cloned().collect();
    let arg_sets: Vec<Vec<Basic>> = other_args.iter().map(|a| unique(a.args().to_vec())).collect();
    let common: Vec<Basic> = arg_sets[0]
        .iter()
        .filter(|x| arg_sets.iter().all(|s| s.contains(x)))
        .cloned()
        .collect();
    if common.is_empty() {
        return args;
    }
    let mut new_other_args: Vec<Basic> = common.clone();
    new_other_args.sort_by_cached_key(sort_key);
    let differences: Vec<Vec<Basic>> = arg_sets
        .iter()
        .map(|s| s.iter().filter(|x| !common.contains(x)).cloned().collect())
        .collect();
    if differences.iter().all(|d| !d.is_empty()) {
        new_other_args.push(node(f, differences.into_iter().map(|d| node(other, d)).collect()));
    }
    let mut result: Vec<Basic> = remaining;
    result.push(node(other, new_other_args));
    result
}

/// What `_is_connected` finds: `Equal` for equal arguments, `Greater`
/// when `x >= y` is decided true (`Max`), `Less` when false (`Min`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Connection {
    None,
    Equal,
    Of(Function),
}

fn is_connected(x: &Basic, y: &Basic) -> PolyResult<Connection> {
    let (mut x, mut y) = (x.clone(), y.clone());
    for _ in 0..2 {
        if x == y {
            return Ok(Connection::Equal);
        }
        let (mut t, mut f) = (Function::Max, Function::Min);
        for op in ['>', '<'] {
            for _ in 0..2 {
                if crate::core::expr::is_false(&x, extended_real) || crate::core::expr::is_false(&y, extended_real) {
                    return Ok(Connection::None);
                }
                let v: Option<bool> = if op == '>' { ge(&x, &y)? } else { ge(&y, &x)? };
                if let Some(v) = v {
                    return Ok(Connection::Of(if v { t } else { f }));
                }
                std::mem::swap(&mut t, &mut f);
                std::mem::swap(&mut x, &mut y);
            }
            std::mem::swap(&mut x, &mut y);
        }
        x = crate::core::exprtools::factor_terms(&sub(&x, &y)?, false, false, false, true)?;
        y = Basic::zero();
    }
    Ok(Connection::None)
}

fn find_localzeros(f: Function, values: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut zeros: Vec<Basic> = Vec::new();
    for v in values {
        let mut is_new: bool = true;
        for z in zeros.clone() {
            if v.ptr_eq(&z) {
                is_new = false;
                continue;
            }
            let connection: Connection = is_connected(v, &z)?;
            if connection != Connection::None {
                is_new = false;
                if connection == Connection::Equal || connection == Connection::Of(f) {
                    if let Some(position) = zeros.iter().position(|w| *w == z) {
                        zeros.remove(position);
                    }
                    if !zeros.contains(v) {
                        zeros.push(v.clone());
                    }
                }
            }
        }
        if is_new && !zeros.contains(v) {
            zeros.push(v.clone());
        }
    }
    Ok(zeros)
}

/// `MinMaxBase.eval`.
fn eval(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    let Some(given) = filtered(f, args)? else {
        return Ok(absorbing(f));
    };
    let collapsed: Vec<Basic> = collapse(f, unique(given))?;
    let zeros: Vec<Basic> = find_localzeros(f, &collapsed)?;
    Ok(node(f, zeros))
}

fn apply(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if evaluate() {
        if let Some(over) = super::bounds::over_bounds(f, args)? {
            return Ok(over);
        }
        return eval(f, args);
    }
    Ok(Basic::new(Head::Function(f), args.to_vec()))
}

/// The maximum of the arguments, evaluated (`max_`).
pub fn max_(args: &[Basic]) -> PolyResult<Basic> {
    apply(Function::Max, args)
}

/// The minimum of the arguments, evaluated (`min_`).
pub fn min_(args: &[Basic]) -> PolyResult<Basic> {
    apply(Function::Min, args)
}

/// The evaluating function of `Max` or `Min`.
pub fn minmax(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    apply(f, args)
}

/// The facts the arguments agree on (`_eval_facts`).
pub fn minmax_facts(f: Function, args: &[Basic]) -> FactList {
    const AGREEING: [Predicate; 26] = [
        algebraic,
        antihermitian,
        commutative,
        complex,
        composite,
        even,
        finite,
        hermitian,
        imaginary,
        infinite,
        integer,
        irrational,
        noninteger,
        nonpositive,
        nonzero,
        odd,
        polar,
        prime,
        rational,
        real,
        extended_real,
        transcendental,
        zero,
        negative,
        nonnegative,
        positive,
    ];
    let subs: Vec<&crate::core::assumptions::Facts> = args.iter().map(facts_of).collect();
    let mut facts: FactList = FactList::new();
    for p in AGREEING {
        let values: Vec<Option<bool>> = subs.iter().map(|s| s.get(&p).copied()).collect();
        if values.iter().all(|v| *v == Some(true)) {
            facts.set(p, true);
        } else if values.iter().all(|v| *v == Some(false)) {
            facts.set(p, false);
        }
    }
    if subs.iter().all(|s| s.get(&finite) == Some(&true)) {
        let (any_names, all_names): (&[Predicate], &[Predicate]) = if is_max(f) {
            (&[positive, nonnegative], &[negative])
        } else {
            (&[negative], &[positive, nonnegative])
        };
        for p in any_names {
            if subs.iter().any(|s| s.get(p) == Some(&true)) {
                facts.set(*p, true);
            }
        }
        for p in all_names {
            if subs.iter().any(|s| s.get(p) == Some(&false)) {
                facts.set(*p, false);
            }
        }
    }
    facts
}

/// The derivative (`_eval_derivative`): the sum over the arguments of
/// `fdiff` times their derivatives.
pub fn minmax_derivative(e: &Basic, s: &Basic) -> PolyResult<Basic> {
    let f: Function = function_of(e).expect("Max or Min");
    let mut terms: Vec<Basic> = Vec::new();
    for (i, a) in e.args().iter().enumerate() {
        let da: Basic = crate::core::function::derivative(a, s)?;
        if crate::core::expr::is_true(&da, Predicate::zero) {
            continue;
        }
        terms.push(crate::core::mul::mul(&[minmax_fdiff(f, e.args(), i)?, da])?);
    }
    add(&terms)
}

/// The derivative in the argument `i` (from 0): the step of its excess
/// over the others (`Max.fdiff`, `Min.fdiff`).
fn minmax_fdiff(f: Function, args: &[Basic], i: usize) -> PolyResult<Basic> {
    let this: &Basic = &args[i];
    let other: Basic = if args.len() == 2 {
        args[1 - i].clone()
    } else {
        let rest: Vec<Basic> = args
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != i)
            .map(|(_, a)| a.clone())
            .collect();
        minmax(f, &rest)?
    };
    let difference: Basic = if is_max(f) {
        sub(this, &other)?
    } else {
        sub(&other, this)?
    };
    crate::functions::special::delta_functions::heaviside(&difference, None)
}

/// The value: the largest (smallest) of the real values (`numeric`).
pub fn minmax_value(f: Function, values: &[crate::core::evalf::Complex]) -> Option<crate::core::evalf::Complex> {
    use crate::core::evalf::{parts, Real};
    let mut best: Option<(Real, usize)> = None;
    for (i, v) in values.iter().enumerate() {
        let (a, b) = parts(v);
        if !b.repr().significand().is_zero() {
            return None;
        }
        best = match best {
            None => Some((a, i)),
            Some((m, j)) => {
                let better: bool = if is_max(f) { a > m } else { a < m };
                if better {
                    Some((a, i))
                } else {
                    Some((m, j))
                }
            }
        };
    }
    best.map(|(_, i)| values[i].clone())
}

// ---------------------------------------------------------------------
// roots

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:cbrt
/// The principal cube root `arg**(1/3)`.
pub fn cbrt(arg: &Basic) -> PolyResult<Basic> {
    pow(arg, &Basic::rational(Int::ONE, Int::from(3))?)
}

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:root
/// The principal `n`-th root `arg**(1/n)`, times `(-1)**(2*k/n)` for the
/// `k`-th root.
pub fn root(arg: &Basic, n: &Basic, k: &Basic) -> PolyResult<Basic> {
    let principal: Basic = pow(arg, &div(&Basic::one(), n)?)?;
    if *k == Basic::zero() {
        return Ok(principal);
    }
    let turn: Basic = div(&mul(&[Basic::int(2), k.clone()])?, n)?;
    mul(&[principal, pow(&Basic::negative_one(), &turn)?])
}

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:real_root
/// The real `n`-th root of a real `arg` when `n` is odd (the principal
/// root otherwise), as a `Piecewise`; without `n`, every `b**(1/q)` with a
/// negative `b` and odd `q` of `arg` is replaced by `-(-b)**(1/q)`.
pub fn real_root(arg: &Basic, n: Option<&Basic>) -> PolyResult<Basic> {
    use super::complexes::{abs_, im, sign};
    use super::piecewise::piecewise;
    use crate::core::logic::{and_, or_, true_};
    use crate::core::relational::eq;
    let (zero_, one): (Basic, Basic) = (Basic::zero(), Basic::one());
    if let Some(m) = n {
        let principal: Basic = root(arg, m, &zero_)?;
        let real_one: Basic = mul(&[sign(arg)?, root(&abs_(arg)?, m, &zero_)?])?;
        return piecewise(&[
            (principal.clone(), or_(&[eq(m, &one)?, eq(m, &Basic::negative_one())?])),
            (
                real_one,
                and_(&[
                    eq(&im(arg)?, &zero_)?,
                    eq(&crate::core::modulo::modulo(m, &Basic::int(2))?, &one)?,
                ]),
            ),
            (principal, true_()),
        ]);
    }
    #[allow(clippy::mutable_key_type)]
    let mut replacements: HashMap<Basic, Basic> = HashMap::new();
    let mut stack: Vec<Basic> = vec![arg.clone()];
    while let Some(e) = stack.pop() {
        stack.extend(e.args().iter().cloned());
        if !e.is_pow() || !is_true(&e.args()[0], negative) {
            continue;
        }
        let exponent: &Basic = &e.args()[1];
        if exponent
            .as_rational()
            .is_some_and(|v| numer(v) == Int::ONE && denom(v) % Int::from(2) != Int::ZERO)
        {
            let base: Basic = mul(&[Basic::negative_one(), e.args()[0].clone()])?;
            let value: Basic = mul(&[Basic::negative_one(), pow(&base, exponent)?])?;
            replacements.insert(e.clone(), value);
        }
    }
    if replacements.is_empty() {
        return Ok(arg.clone());
    }
    replace_evaluated(arg, &replacements)
}

/// SymPy's `xreplace`: the nodes of `rule` replaced, the changed nodes
/// rebuilt evaluated (`_replace_evaluated`).
#[allow(clippy::mutable_key_type)]
fn replace_evaluated(e: &Basic, rule: &HashMap<Basic, Basic>) -> PolyResult<Basic> {
    if let Some(v) = rule.get(e) {
        return Ok(v.clone());
    }
    let args: Vec<Basic> = e
        .args()
        .iter()
        .map(|a| replace_evaluated(a, rule))
        .collect::<PolyResult<_>>()?;
    if args == e.args() {
        return Ok(e.clone());
    }
    crate::core::function::rebuild_evaluated(e, args)
}

// ---------------------------------------------------------------------
// the remainder

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:Rem
/// `Rem.eval`.
fn rem_eval(p: &Basic, q: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(q, zero) {
        return Err(zero_division("Division by zero"));
    }
    let not_finite = |e: &Basic| matches!(e.head(), Head::NaN) || is_false(e, finite);
    if not_finite(p) || not_finite(q) {
        return Ok(Some(Basic::nan()));
    }
    if *p == Basic::zero()
        || p == q
        || *p == mul(&[Basic::negative_one(), q.clone()])?
        || (is_true(p, integer) && *q == Basic::one())
    {
        return Ok(Some(Basic::zero()));
    }
    if let (Some(a), Some(b)) = (p.exact_value(), q.exact_value()) {
        // Integer(p/q) truncates toward zero, as the division of integers does
        let quotient: Rat = a / b;
        let truncated: Int = numer(&quotient) / denom(&quotient);
        return Ok(Some(sub(p, &mul(&[Basic::integer(truncated), q.clone()])?)?));
    }
    Ok(None)
}

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:IdentityFunction
/// SymPy's `Id`, the identity `Lambda(_x, _x)` (`identity_function`).
pub fn identity_function() -> PolyResult<Basic> {
    let x: Basic = crate::core::symbol::Dummy::new("x", &[]).0;
    crate::core::lambda::lambda(std::slice::from_ref(&x), &x)
}

/// The remainder `Rem(p, q) = p - q*trunc(p/q)`, with the sign of `p`
/// (`Mod` has the sign of `q`), evaluated.
pub fn rem(p: &Basic, q: &Basic) -> PolyResult<Basic> {
    let args: [Basic; 2] = [p.clone(), q.clone()];
    if evaluate() {
        if let Some(over) = super::bounds::over_bounds(Function::Rem, &args)? {
            return Ok(over);
        }
        if let Some(value) = rem_eval(p, q)? {
            return Ok(value);
        }
        if args.iter().any(crate::core::float::should_evalf) {
            return Err(crate::core::float::refuse_evalf(Function::Rem.name()));
        }
    }
    Ok(Basic::new(Head::Function(Function::Rem), args.to_vec()))
}

/// `Rem.numeric`.
pub fn rem_value(p: &Complex, q: &Complex) -> Option<Complex> {
    let ((p_re, p_im), (q_re, q_im)) = (parts(p), parts(q));
    if p_im != Real::ZERO || q_im != Real::ZERO || q_re == Real::ZERO {
        return None;
    }
    let quotient: Real = &p_re / &q_re;
    let truncated: Real = if quotient < Real::ZERO {
        quotient.ceil()
    } else {
        quotient.floor()
    };
    Some(complex_of(&p_re - &(truncated * &q_re), p_im))
}

/// `Rem._eval_facts`.
pub fn rem_facts() -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(commutative, true);
    facts
}

#[cfg(test)]
mod identity_tests {
    #[test]
    fn the_identity_is_a_lambda() {
        let id = super::identity_function().unwrap();
        assert_eq!(id.to_string(), "Lambda(_x, _x)");
    }
}
