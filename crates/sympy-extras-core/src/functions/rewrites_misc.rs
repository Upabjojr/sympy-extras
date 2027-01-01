//! The `rewrite` rules of the complex, integer, piecewise and
//! discontinuous functions and of the nodes which are not functions (the
//! logical connectives, `Eq`, the sums and products, the finite sets of
//! sets), ported from `sympy_extras.functions._rewrites_misc` (`atan2` as
//! `log` and `atan` and `Max`, `Min` as `Abs` are in the elementary tables),
//! and the trigonometric functions as Bessel functions.
//!
//! `Piecewise.rewrite(ITE)` needs values which are truth values (symbols,
//! which are both); `ITE.rewrite(Piecewise)` needs branches which are
//! expressions (symbols again). Two SymPy bugs are not ported: a condition
//! which is a symbol is not the universal set (SymPy rewrites
//! `Piecewise((a, p), (b, True))` as `a`), and a finite set of sets is a
//! power set only if it has `2**n` elements for the largest of them with `n`
//! elements.

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py, sympy/functions/elementary/trigonometric.py
// (atan2), sympy/functions/elementary/integers.py, sympy/functions/elementary/miscellaneous.py,
// sympy/core/mod.py, sympy/functions/elementary/piecewise.py, sympy/functions/special/delta_functions.py,
// sympy/functions/special/singularity_functions.py, sympy/functions/special/tensor_functions.py,
// sympy/logic/boolalg.py, sympy/core/relational.py, sympy/concrete/summations.py,
// sympy/concrete/products.py, sympy/sets/powerset.py, sympy/sets/sets.py
// (the _eval_rewrite_as_<name> methods) (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use std::collections::{HashMap, HashSet};

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{is, is_expr};
use crate::core::logic::{and_, is_boolean, ite, nand, nor, not_, or_, true_};
use crate::core::mul::{mul, neg};
use crate::core::power::pow;
use crate::core::relational::{eq, ge, gt, le, lt, ne};
use crate::core::rewriting::{RewriteHints, Rule};
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::complexes::{abs_, conjugate, im, re, sign};
use crate::functions::elementary::inverse_rewrites::{call, n, sqrt, X};
use crate::functions::elementary::piecewise::piecewise;
use crate::functions::special::delta_functions::{dirac_delta, heaviside};
use crate::functions::special::singularity_functions::singularity_function;
use crate::functions::special::tensor_functions::kronecker_delta;
use Function as F;

type Out = PolyResult<Option<Basic>>;

fn zero() -> Basic {
    Basic::zero()
}

fn one() -> Basic {
    Basic::one()
}

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

fn m2(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    mul(&[a.clone(), b.clone()])
}

fn a2(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    add(&[a.clone(), b.clone()])
}

fn inv(e: &Basic) -> PolyResult<Basic> {
    pow(e, &Basic::negative_one())
}

// -- complexes

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:re._eval_rewrite_as_im
fn re_im(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    let a: &Basic = &node.args()[0];
    sub(a, &m2(&Basic::imaginary_unit(), &im(a)?)?).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:im._eval_rewrite_as_re
fn im_re(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    let a: &Basic = &node.args()[0];
    m2(&neg(&Basic::imaginary_unit())?, &sub(a, &re(a)?)?).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:sign._eval_rewrite_as_Piecewise
fn sign_piecewise(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: &Basic = &args[0];
    if !yes(a, Predicate::extended_real) {
        return Ok(None);
    }
    piecewise(&[
        (one(), gt(a, &zero())?),
        (Basic::negative_one(), lt(a, &zero())?),
        (zero(), true_()),
    ])
    .map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:sign._eval_rewrite_as_Heaviside
fn sign_heaviside(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: &Basic = &args[0];
    if !yes(a, Predicate::extended_real) {
        return Ok(None);
    }
    a2(&m2(&heaviside(a, None)?, &Basic::int(2))?, &Basic::negative_one()).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_Heaviside
fn abs_heaviside(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: &Basic = &args[0];
    if !yes(a, Predicate::extended_real) {
        return Ok(None);
    }
    m2(a, &sub(&heaviside(a, None)?, &heaviside(&neg(a)?, None)?)?).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_Piecewise
fn abs_piecewise(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: &Basic = &args[0];
    let by_sign = |a: &Basic| -> Out { piecewise(&[(a.clone(), ge(a, &zero())?), (neg(a)?, true_())]).map(Some) };
    if yes(a, Predicate::extended_real) {
        return by_sign(a);
    }
    if yes(a, Predicate::imaginary) {
        return by_sign(&m2(&Basic::imaginary_unit(), a)?);
    }
    Ok(None)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_sign
fn abs_sign(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    m2(&args[0], &inv(&sign(&args[0])?)?).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:Abs._eval_rewrite_as_conjugate
fn abs_conjugate(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    pow(&m2(&args[0], &conjugate(&args[0])?)?, &Basic::half()).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/complexes.py:arg._eval_rewrite_as_atan2
fn arg_atan2(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    let (x, y) = crate::functions::elementary::complexes::real_imag_parts(&node.args()[0])?;
    crate::functions::elementary::argument::atan2(&y, &x).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py:atan2._eval_rewrite_as_arg
fn atan2_arg(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let (y, x) = (&args[0], &args[1]);
    let arg = |z: &Basic| crate::functions::elementary::argument::arg(z);
    if yes(x, Predicate::extended_real) && yes(y, Predicate::extended_real) {
        return arg(&a2(x, &m2(y, &Basic::imaginary_unit())?)?).map(Some);
    }
    let n: Basic = a2(x, &m2(&Basic::imaginary_unit(), y)?)?;
    let d: Basic = a2(&m2(x, x)?, &m2(y, y)?)?;
    let phase: Basic = arg(&m2(&n, &inv(&pow(&d, &Basic::half())?)?)?)?;
    let modulus: Basic = m2(&abs_(&n)?, &inv(&pow(&abs_(&d)?, &Basic::half())?)?)?;
    let log: Basic = crate::functions::elementary::exponential::log(&modulus)?;
    sub(&phase, &m2(&Basic::imaginary_unit(), &log)?).map(Some)
}

// -- integers

// PORTED FROM SYMPY: sympy/functions/elementary/integers.py:floor._eval_rewrite_as_ceiling
fn floor_ceiling(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (-call(F::Ceiling, -X::of(&args[0]))).done()
}

// PORTED FROM SYMPY: sympy/functions/elementary/integers.py:floor._eval_rewrite_as_frac
fn floor_frac(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (X::of(&args[0]) - call(F::Frac, X::of(&args[0]))).done()
}

// PORTED FROM SYMPY: sympy/functions/elementary/integers.py:ceiling._eval_rewrite_as_floor
fn ceiling_floor(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (-call(F::Floor, -X::of(&args[0]))).done()
}

// PORTED FROM SYMPY: sympy/functions/elementary/integers.py:ceiling._eval_rewrite_as_frac
fn ceiling_frac(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (X::of(&args[0]) + call(F::Frac, -X::of(&args[0]))).done()
}

// PORTED FROM SYMPY: sympy/functions/elementary/integers.py:frac._eval_rewrite_as_floor
fn frac_floor(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (X::of(&args[0]) - call(F::Floor, X::of(&args[0]))).done()
}

// PORTED FROM SYMPY: sympy/functions/elementary/integers.py:frac._eval_rewrite_as_ceiling
fn frac_ceiling(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    (X::of(&args[0]) + call(F::Ceiling, -X::of(&args[0]))).done()
}

// PORTED FROM SYMPY: sympy/core/mod.py:Mod._eval_rewrite_as_floor
fn mod_floor(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let (a, b) = (X::of(&args[0]), X::of(&args[1]));
    (a.clone() - b.clone() * call(F::Floor, a / b)).done()
}

// -- Max and Min

fn minmax_head(node: &Basic) -> Function {
    if node.is_function(F::Max) {
        F::Max
    } else {
        F::Min
    }
}

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:Max._eval_rewrite_as_Heaviside,
// Min._eval_rewrite_as_Heaviside
fn minmax_heaviside(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let is_max: bool = minmax_head(node) == F::Max;
    // (not SymPy's, whose arguments are a set: a node with a repeated
    // argument, Max(3, 3), was 6, each copy counted; and with Heaviside(0) =
    // 1/2, three or more arguments equal to the extreme one were off,
    // 3*x/4 for Max(x, y, z) at x = y = z: from three arguments on, the
    // first extreme argument is chosen, Heaviside(0, 1) against the later
    // ones and Heaviside(0, 0) against the earlier ones)
    let mut distinct: Vec<Basic> = Vec::new();
    for a in args {
        if !distinct.contains(a) {
            distinct.push(a.clone());
        }
    }
    let three: bool = distinct.len() >= 3;
    let mut terms: Vec<Basic> = Vec::new();
    for (a, j) in distinct.iter().enumerate() {
        let mut steps: Vec<Basic> = Vec::new();
        for (b, k) in distinct.iter().enumerate() {
            if a == b {
                continue;
            }
            let difference: Basic = if is_max { sub(j, k)? } else { sub(k, j)? };
            let h0: Option<Basic> = three.then(|| if b < a { zero() } else { one() });
            steps.push(heaviside(&difference, h0.as_ref())?);
        }
        terms.push(m2(j, &mul(&steps)?)?);
    }
    add(&terms).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/miscellaneous.py:_minmax_as_Piecewise (Max and Min
// ._eval_rewrite_as_Piecewise)
fn minmax_piecewise(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let is_max: bool = minmax_head(node) == F::Max;
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (k, a) in args.iter().enumerate() {
        let mut conditions: Vec<Basic> = Vec::new();
        for b in &args[k + 1..] {
            conditions.push(if is_max { ge(a, b)? } else { le(a, b)? });
        }
        pairs.push((a.clone(), and_(&conditions)));
    }
    piecewise(&pairs).map(Some)
}

// -- delta functions

// PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:DiracDelta._eval_rewrite_as_Piecewise
fn dirac_piecewise(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    if args.len() != 1 {
        return Ok(None);
    }
    let at_zero: Basic = Basic::new(Head::Function(F::DiracDelta), vec![zero()]);
    piecewise(&[(at_zero, eq(&args[0], &zero())?), (zero(), true_())]).map(Some)
}

/// `(c, r)` for `e = c*(x - r)` with a real `c` of known sign, `None` for
/// the others (`_linear_step`).
fn linear_step(e: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let c: Basic = crate::core::function::diff(e, &[(x.clone(), 1)])?;
    if c.has(x) || !(yes(&c, Predicate::positive) || yes(&c, Predicate::negative)) {
        return Ok(None);
    }
    let r: Basic = mul(&[Basic::negative_one(), crate::core::subs::subs(e, x, &zero())?, inv(&c)?])?;
    Ok(Some((c, r)))
}

#[allow(clippy::mutable_key_type)]
fn only_symbol(node: &Basic) -> PolyResult<Basic> {
    let free = node.free_symbols();
    match free.iter().next() {
        Some(x) if free.len() == 1 => Ok(x.clone()),
        _ => Err(PolyError::Type(
            "rewrite(SingularityFunction) does not support arguments with more that one variable.".to_string(),
        )),
    }
}

// PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:DiracDelta._eval_rewrite_as_SingularityFunction
/// `DiracDelta(x - r, k) = <x - r>**(-k - 1)` for the simple roots `r` of the
/// argument with their factors: `DiracDelta(2*x - 2)` is `<x - 1>**(-1)/2`
/// (SymPy takes one root and no factor), or the singularity function of the
/// whole argument.
fn dirac_singularity(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let order: Basic = args.get(1).cloned().unwrap_or_else(zero);
    let exponent: Basic = a2(&neg(&order)?, &Basic::negative_one())?;
    if yes(&a2(&exponent, &Basic::int(4))?, Predicate::negative) {
        return Ok(None);
    }
    if yes(&args[0], Predicate::zero) {
        return singularity_function(&zero(), &zero(), &exponent).map(Some);
    }
    let x: Basic = only_symbol(node)?;
    if let Some((c, r)) = linear_step(&args[0], &x)? {
        let factor: Basic = m2(&abs_(&c)?, &pow(&c, &order)?)?;
        return m2(&singularity_function(&x, &r, &exponent)?, &inv(&factor)?).map(Some);
    }
    if order == zero() {
        if let Some(poly) = crate::integrals::deltafunctions::as_poly(&args[0], &x)? {
            let roots: Vec<Basic> = crate::integrals::deltafunctions::simple_real_roots(&poly, &x)?.unwrap_or_default();
            if !roots.is_empty() {
                let slope: Basic = abs_(&crate::core::function::diff(&args[0], &[(x.clone(), 1)])?)?;
                let mut terms: Vec<Basic> = Vec::new();
                for r in &roots {
                    let at: Basic = crate::core::subs::subs(&slope, &x, r)?;
                    terms.push(m2(&singularity_function(&x, r, &Basic::negative_one())?, &inv(&at)?)?);
                }
                return add(&terms).map(Some);
            }
        }
    }
    singularity_function(&args[0], &zero(), &exponent).map(Some)
}

fn h0_of(args: &[Basic]) -> Basic {
    args.get(1).cloned().unwrap_or_else(Basic::half)
}

// PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:Heaviside._eval_rewrite_as_Piecewise
fn heaviside_piecewise(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let (a, h0) = (&args[0], h0_of(args));
    if h0 == zero() {
        return piecewise(&[(zero(), le(a, &zero())?), (one(), true_())]).map(Some);
    }
    if h0 == one() {
        return piecewise(&[(zero(), lt(a, &zero())?), (one(), true_())]).map(Some);
    }
    piecewise(&[(zero(), lt(a, &zero())?), (h0, eq(a, &zero())?), (one(), true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:Heaviside._eval_rewrite_as_sign
fn heaviside_sign(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let (a, h0) = (&args[0], h0_of(args));
    if !yes(a, Predicate::extended_real) {
        return Ok(None);
    }
    let half_sign: Basic = m2(&a2(&sign(a)?, &one())?, &Basic::half())?;
    let at_zero: Basic = heaviside(&zero(), Some(&h0))?;
    let pw1: Basic = piecewise(&[(half_sign.clone(), ne(a, &zero())?), (at_zero.clone(), true_())])?;
    piecewise(&[(half_sign, eq(&at_zero, &Basic::half())?), (pw1, true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/special/delta_functions.py:Heaviside._eval_rewrite_as_SingularityFunction
fn heaviside_singularity(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    // SymPy's first case, self == Heaviside(0), never holds: Heaviside(0) is
    // evaluated (to H0)
    let x: Basic = only_symbol(node)?;
    let Some((c, r)) = linear_step(&args[0], &x)? else {
        // (not SymPy's, <x - r>**0 for the first root r: Heaviside(x**2 - 1) at 0 was 1)
        return singularity_function(&args[0], &zero(), &zero()).map(Some);
    };
    if yes(&c, Predicate::positive) {
        return singularity_function(&x, &r, &zero()).map(Some);
    }
    singularity_function(&neg(&x)?, &neg(&r)?, &zero()).map(Some)
}

/// The order `k` of `<x - a>**(-k)` for `k = 1, ..., 4`.
fn negative_order(n: &Basic) -> Option<i64> {
    (1..=4).find(|k| *n == Basic::int(-k))
}

// PORTED FROM SYMPY: sympy/functions/special/singularity_functions.py:SingularityFunction._eval_rewrite_as_Piecewise
fn singularity_piecewise(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    let [x, a, n] = node.args() else {
        return Ok(None);
    };
    let shifted: Basic = sub(x, a)?;
    if negative_order(n).is_some() {
        return piecewise(&[(Basic::oo(), eq(&shifted, &zero())?), (zero(), true_())]).map(Some);
    }
    if yes(n, Predicate::nonnegative) {
        return piecewise(&[(pow(&shifted, n)?, ge(&shifted, &zero())?), (zero(), true_())]).map(Some);
    }
    Ok(None)
}

// PORTED FROM SYMPY: sympy/functions/special/singularity_functions.py:SingularityFunction._eval_rewrite_as_Heaviside
// (also _eval_rewrite_as_DiracDelta and _eval_rewrite_as_HeavisideDiracDelta)
fn singularity_heaviside(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    let [x, a, n] = node.args() else {
        return Ok(None);
    };
    let shifted: Basic = sub(x, a)?;
    if let Some(order) = negative_order(n) {
        // (SymPy differentiates Heaviside(x - a) in a symbol of x, with the factor of the chain rule:
        // <2*x>**(-1) was 2*DiracDelta(2*x), and a KeyError without a symbol)
        return dirac_delta(&shifted, Some(&Basic::int(order - 1))).map(Some);
    }
    if yes(n, Predicate::nonnegative) {
        return m2(&pow(&shifted, n)?, &heaviside(&shifted, Some(&one()))?).map(Some);
    }
    Ok(None)
}

// PORTED FROM SYMPY: sympy/functions/special/tensor_functions.py:KroneckerDelta._eval_rewrite_as_Piecewise
fn kronecker_piecewise(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    piecewise(&[(zero(), ne(&args[0], &args[1])?), (one(), true_())]).map(Some)
}

// -- the trigonometric functions as Bessel functions

fn besselj(order: i64, z: X) -> X {
    let nu: X = X::of(&Basic::half()) * order;
    nu.binary(z, |nu, z| {
        crate::functions::apply_function(F::BesselJ, &[nu.clone(), z.clone()])
    })
}

/// `value` where `a` is not 0, 1 there.
fn one_at_zero(value: X, a: &Basic) -> Out {
    piecewise(&[(value.0?, ne(a, &zero())?), (one(), true_())]).map(Some)
}

// PORTED FROM SYMPY: sympy/functions/elementary/trigonometric.py (the _eval_rewrite_as_besselj methods)
fn sin_besselj(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: X = X::of(&args[0]);
    (sqrt(X::of(&Basic::pi()) * a.clone() / 2) * besselj(1, a)).done()
}

fn cos_besselj(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: X = X::of(&args[0]);
    one_at_zero(sqrt(X::of(&Basic::pi()) * a.clone() / 2) * besselj(-1, a), &args[0])
}

fn tan_besselj(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: X = X::of(&args[0]);
    (besselj(1, a.clone()) / besselj(-1, a)).done()
}

fn cot_besselj(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: X = X::of(&args[0]);
    (besselj(-1, a.clone()) / besselj(1, a)).done()
}

fn sec_besselj(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: X = X::of(&args[0]);
    let below: X = sqrt(X::of(&Basic::pi()) * a.clone()) / sqrt(n(2)) * besselj(-1, a);
    one_at_zero(n(1) / below, &args[0])
}

fn csc_besselj(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let a: X = X::of(&args[0]);
    (sqrt(n(2) / X::of(&Basic::pi())) * (n(1) / (sqrt(a.clone()) * besselj(1, a)))).done()
}

// -- the nodes which are not expressions, or whose result is not one

/// A condition of equations and inequations between indices as a product of
/// deltas; `None` for another (SymPy's `UnrecognizedCondition`).
fn as_delta(cond: &Basic) -> PolyResult<Option<Basic>> {
    match cond.head() {
        Head::Relational(RelOp::Eq) => return kronecker_delta(&cond.args()[0], &cond.args()[1]).map(Some),
        Head::Relational(RelOp::Ne) => {
            return sub(&one(), &kronecker_delta(&cond.args()[0], &cond.args()[1])?).map(Some)
        }
        Head::And | Head::Or | Head::Not => {}
        _ => return Ok(None),
    }
    let mut parts: Vec<Basic> = Vec::new();
    for c in cond.args() {
        let Some(k) = as_delta(c)? else {
            return Ok(None);
        };
        parts.push(k);
    }
    if matches!(cond.head(), Head::And) {
        return mul(&parts).map(Some);
    }
    let complements: Vec<Basic> = parts.iter().map(|k| sub(&one(), k)).collect::<PolyResult<_>>()?;
    let product: Basic = mul(&complements)?;
    if matches!(cond.head(), Head::Or) {
        return sub(&one(), &product).map(Some);
    }
    Ok(Some(product))
}

/// Whether `e` is finite at every finite value of its symbols, shown by its
/// form: symbols and finite numbers under sums, products, powers with a
/// nonnegative rational exponent or a positive base, and functions which have
/// no poles (`exp`, `sin`, `cos`, `sinh`, `cosh`, `Abs`, `re`, `im`,
/// `conjugate`, `sign`, `Heaviside`, `KroneckerDelta`, `Max`, `Min`, `floor`,
/// `ceiling`, `frac`). `false` for anything else, which may be finite as well
/// (`_finite_everywhere`).
fn finite_everywhere(e: &Basic) -> bool {
    if e.is_symbol() {
        return true;
    }
    if e.free_symbols().is_empty() {
        return yes(e, Predicate::finite);
    }
    match e.head() {
        Head::Add | Head::Mul => e.args().iter().all(finite_everywhere),
        Head::Pow => {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            if exponent.as_rational().is_some() && yes(exponent, Predicate::nonnegative) {
                return finite_everywhere(base);
            }
            base.free_symbols().is_empty() && yes(base, Predicate::positive) && finite_everywhere(exponent)
        }
        Head::Function(
            F::Exp
            | F::Sin
            | F::Cos
            | F::Sinh
            | F::Cosh
            | F::Abs
            | F::Re
            | F::Im
            | F::Conjugate
            | F::Sign
            | F::Heaviside
            | F::KroneckerDelta
            | F::Max
            | F::Min
            | F::Floor
            | F::Ceiling
            | F::Frac,
        ) => e.args().iter().all(|a| is_expr(a) && finite_everywhere(a)),
        _ => false,
    }
}

// PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_rewrite_as_KroneckerDelta
fn piecewise_kronecker(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let mut conditions: Vec<(Basic, Basic)> = Vec::new();
    let mut true_value: Option<Basic> = None;
    for pair in args {
        if !matches!(pair.head(), Head::ExprCondPair) {
            return Ok(None);
        }
        let (value, cond) = (&pair.args()[0], &pair.args()[1]);
        match cond.head() {
            Head::And | Head::Or | Head::Not | Head::Relational(RelOp::Eq | RelOp::Ne) => {
                conditions.push((value.clone(), cond.clone()));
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
    // (not SymPy's: k*value + (1 - k)*rest takes every value at every point, 0*zoo is nan where a value is singular
    // but not chosen, so the rewrite is refused unless every value is finite everywhere: Piecewise((1/x, Ne(x, 0)),
    // (0, True)) became (1 - KroneckerDelta(0, x))/x, nan at x = 0 for 0, sympy/sympy#32181 PC7)
    if !conditions.iter().all(|(value, _)| finite_everywhere(value)) || !finite_everywhere(&result) {
        return Ok(None);
    }
    for (value, cond) in conditions.iter().rev() {
        let Some(k) = as_delta(cond)? else {
            return Ok(None);
        };
        result = a2(&m2(&k, value)?, &m2(&sub(&one(), &k)?, &result)?)?;
    }
    Ok(Some(result))
}

fn negations(node: &Basic) -> Vec<Basic> {
    node.args().iter().map(not_).collect()
}

// PORTED FROM SYMPY: sympy/logic/boolalg.py:And._eval_rewrite_as_Nor
fn and_nor(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    Ok(Some(nor(&negations(node))))
}

// PORTED FROM SYMPY: sympy/logic/boolalg.py:Or._eval_rewrite_as_Nand
fn or_nand(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    Ok(Some(nand(&negations(node))))
}

// PORTED FROM SYMPY: sympy/logic/boolalg.py:Xor._eval_rewrite_as_Or, Xor._eval_rewrite_as_And
// (with _convert_to_varsSOP, _convert_to_varsPOS, _get_odd_parity_terms, _get_even_parity_terms)
/// The binary words of the length of the arguments (most significant digit
/// first) with an odd number of ones as a disjunction, those with an even
/// number as a conjunction (`_xor_normal_form`, `_parity_terms`).
fn xor_normal_form(node: &Basic, disjunctive: bool) -> Out {
    let variables: &[Basic] = node.args();
    let count: usize = variables.len();
    if count >= 30 {
        // (the words of Python's list would not fit in the memory)
        return Err(crate::error::not_ported(
            "the normal form of a Xor of 30 or more arguments",
        ));
    }
    let mut parts: Vec<Basic> = Vec::new();
    for word in 0..(1u64 << count) {
        crate::timeout::check()?;
        if (word.count_ones() % 2 == 1) != disjunctive {
            continue;
        }
        let literals: Vec<Basic> = variables
            .iter()
            .enumerate()
            .map(|(k, v)| {
                let bit: bool = (word >> (count - 1 - k)) & 1 == 1;
                if bit == disjunctive {
                    v.clone()
                } else {
                    not_(v)
                }
            })
            .collect();
        parts.push(if disjunctive { and_(&literals) } else { or_(&literals) });
    }
    Ok(Some(if disjunctive { or_(&parts) } else { and_(&parts) }))
}

fn xor_or(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    xor_normal_form(node, true)
}

fn xor_and(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    xor_normal_form(node, false)
}

// PORTED FROM SYMPY: sympy/core/relational.py:Equality._eval_rewrite_as_Add (evaluate=True; deprecated in SymPy 1.13)
fn eq_add(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let [lhs, rhs] = args else {
        return Ok(None);
    };
    if !is_expr(lhs) || !is_expr(rhs) {
        return Ok(None);
    }
    if *lhs == zero() {
        return Ok(Some(rhs.clone()));
    }
    if *rhs == zero() {
        return Ok(Some(lhs.clone()));
    }
    sub(lhs, rhs).map(Some)
}

// PORTED FROM SYMPY: sympy/concrete/summations.py:Sum._eval_rewrite_as_Product
fn sum_product(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    use crate::functions::elementary::exponential::{exp, log};
    let f: &Basic = &node.args()[0];
    if !yes(f, Predicate::extended_real) {
        return Ok(None);
    }
    log(&crate::concrete::expr_with_limits::product_(
        &exp(f)?,
        &node.args()[1..],
    )?)
    .map(Some)
}

// PORTED FROM SYMPY: sympy/concrete/products.py:Product._eval_rewrite_as_Sum
fn product_sum(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    use crate::functions::elementary::exponential::{exp, log};
    let f: &Basic = &node.args()[0];
    exp(&crate::concrete::expr_with_limits::sum_(&log(f)?, &node.args()[1..])?).map(Some)
}

// -- Piecewise and ITE

/// Why the set of a condition is not known: Python's `NotImplementedError`.
fn unknown_set(c: &Basic) -> PolyError {
    PolyError::NotImplemented(format!("the set of {}", c))
}

// PORTED FROM SYMPY: sympy/logic/boolalg.py:Boolean.as_set, And._eval_as_set, Or._eval_as_set,
// Not._eval_as_set, ITE._eval_as_set, BooleanTrue.as_set, BooleanFalse.as_set
/// The real values of `x` where the condition of one variable holds (SymPy's
/// `as_set`); `NotImplementedError` when it is not known (a condition which
/// is a symbol: SymPy's universal set, a bug) (`_condition_set`).
fn condition_set(c: &Basic, x: &Basic) -> PolyResult<Basic> {
    use crate::sets::sets::{complement, empty_set, intersection, reals, union, universal_set};
    let parts = |c: &Basic| -> PolyResult<Vec<Basic>> { c.args().iter().map(|a| condition_set(a, x)).collect() };
    match c.head() {
        Head::BooleanTrue => Ok(universal_set()),
        Head::BooleanFalse => Ok(empty_set()),
        Head::And => intersection(&parts(c)?),
        Head::Or => union(&parts(c)?),
        Head::Not => complement(&reals(), &condition_set(&c.args()[0], x)?),
        Head::Ite => condition_set(&crate::logic::boolalg::to_nnf(c, true)?, x),
        Head::Relational(_) => {
            let found: Basic = crate::solvers::solveset::solveset(c, x, &reals())?;
            if matches!(found.head(), Head::ConditionSet) {
                return Err(unknown_set(c));
            }
            Ok(found)
        }
        _ => Err(unknown_set(c)),
    }
}

/// The symbols of `c` in SymPy's order.
fn free_symbols_ordered(c: &Basic) -> Vec<Basic> {
    let free: Vec<Basic> = c.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    crate::core::sorting::ordered(free)
}

/// SymPy's `Boolean.as_set`: conditions of one variable only (`_as_set`).
fn as_set(c: &Basic) -> PolyResult<Basic> {
    let free: Vec<Basic> = free_symbols_ordered(c);
    if free.len() != 1 {
        return Err(PolyError::NotImplemented(
            "Sorry, as_set has not yet been implemented for multivariate expressions".to_string(),
        ));
    }
    condition_set(c, &free[0])
}

/// SymPy's `_canonical`: the relations in canonical form.
#[allow(clippy::mutable_key_type)]
fn canonical(b: &Basic) -> PolyResult<Basic> {
    let mut reps: HashMap<Basic, Basic> = HashMap::new();
    for r in b.atoms(Some(&|a: &Basic| matches!(a.head(), Head::Relational(_)))) {
        let c: Basic = crate::core::relational::canonical(&r)?;
        reps.insert(r, c);
    }
    crate::core::function::xreplace_evaluated(b, &reps)
}

/// Whether `e` is a truth value: a formula or a symbol (Python's `Boolean`).
fn is_truth_value(e: &Basic) -> bool {
    is_boolean(e) || e.is_symbol()
}

// PORTED FROM SYMPY: sympy/functions/elementary/piecewise.py:Piecewise._eval_rewrite_as_ITE
#[allow(clippy::mutable_key_type)]
fn piecewise_ite(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    use crate::sets::sets::{empty_set, union};
    if args.iter().any(|p| !matches!(p.head(), Head::ExprCondPair)) {
        return Ok(None);
    }
    let items: Vec<(&Basic, &Basic)> = args.iter().map(|p| (&p.args()[0], &p.args()[1])).collect();
    if items.iter().any(|(e, _)| !is_truth_value(e)) {
        return Ok(None); // SymPy's TypeError: the values must be truth values
    }
    let default: bool = items.iter().any(|(_, c)| **c == true_());
    let mut byfree: HashMap<Basic, Basic> = HashMap::new();
    // variables not known to be real that appear in an Eq or Ne: their sets are taken over the reals, so covering the
    // reals does not make the condition true (Ne(z, I) holds for every real z, not at z = I; SymPy collapses
    // Piecewise((a, Ne(z, I)), (b, True)) to a)
    let mut complex_equality: HashSet<Basic> = HashSet::new();
    let mut end: Option<usize> = None;
    'pairs: for (k, (_, cond)) in items.iter().enumerate() {
        if **cond == true_() {
            end = Some(k);
            break;
        }
        let disjuncts: &[Basic] = if matches!(cond.head(), Head::Or) {
            cond.args()
        } else {
            std::slice::from_ref(*cond)
        };
        for c in disjuncts {
            if !is_truth_value(c) {
                return Ok(None);
            }
            let Some(x) = free_symbols_ordered(c).into_iter().next() else {
                // (SymPy pops from an empty set, sympy/sympy#32181 PC11: a condition without symbols, Eq(f(0), 1),
                // covers nothing by itself, as a multivariate one)
                if !default {
                    return Ok(None);
                }
                continue;
            };
            if !yes(&x, Predicate::real)
                && c.preorder()
                    .iter()
                    .any(|r| matches!(r.head(), Head::Relational(RelOp::Eq | RelOp::Ne)))
            {
                complex_equality.insert(x.clone());
            }
            let before: Basic = byfree.get(&x).cloned().unwrap_or_else(empty_set);
            let found: Basic = match as_set(c).and_then(|s| union(&[before.clone(), s])) {
                Ok(s) => s,
                Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
                    if !default {
                        return Ok(None); // SymPy's NotImplementedError: multivariate conditions without a default
                    }
                    before
                }
                Err(e) => return Err(e),
            };
            let covers: bool = (matches!(found.head(), Head::UniversalSet) || found == crate::sets::sets::reals())
                && !complex_equality.contains(&x);
            byfree.insert(x, found);
            if covers {
                // the condition collapses to True
                end = Some(k);
                break 'pairs;
            }
        }
    }
    let Some(end) = end else {
        return Ok(None); // SymPy's ValueError: the conditions do not cover the reals
    };
    let mut last: Basic = items[end].0.clone();
    for (a, c) in items[..end].iter().rev() {
        last = ite(c, a, &last);
    }
    canonical(&last).map(Some)
}

// PORTED FROM SYMPY: sympy/logic/boolalg.py:ITE._eval_rewrite_as_Piecewise
fn ite_piecewise(node: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    let [c, a, b] = args else {
        return Ok(None);
    };
    let expression = |e: &Basic| is_expr(e) && !is_boolean(e);
    if is_truth_value(c) && expression(a) && expression(b) {
        return piecewise(&[(a.clone(), c.clone()), (b.clone(), true_())]).map(Some);
    }
    if args.iter().any(|t| !is_truth_value(t)) {
        // a branch rewritten into a Piecewise beside a branch which is not
        // an expression: the node as it is (SymPy's Piecewise holds both)
        return Ok(Some(node.clone()));
    }
    Ok(None) // the Piecewise holds expressions only
}

// -- PowerSet and the finite sets of sets

// PORTED FROM SYMPY: sympy/sets/powerset.py:PowerSet._eval_rewrite_as_FiniteSet
fn powerset_finiteset(node: &Basic, _: &[Basic], _: &RewriteHints) -> Out {
    // SymPy's rule looks at the argument of the node, not at the argument
    // rewritten: PowerSet(PowerSet(EmptySet)) is PowerSet({EmptySet})
    let arg: &Basic = &node.args()[0];
    if crate::sets::sets::finite_elements(arg).is_none() {
        return Ok(None);
    }
    crate::sets::sets::powerset(arg).map(Some)
}

// PORTED FROM SYMPY: sympy/sets/sets.py:FiniteSet._eval_rewrite_as_PowerSet
fn finiteset_powerset(_: &Basic, args: &[Basic], _: &RewriteHints) -> Out {
    use crate::sets::sets::{finite_elements, finite_of, power_set, subsets_of_size};
    let count: usize = args.len();
    if !count.is_power_of_two() {
        return Ok(None);
    }
    let mut biggest: Option<(&Basic, Vec<Basic>)> = None;
    for a in args {
        let Some(elements) = finite_elements(a) else {
            return Ok(None);
        };
        if biggest.as_ref().map_or(true, |(_, b)| elements.len() > b.len()) {
            biggest = Some((a, elements));
        }
    }
    let Some((biggest, elements)) = biggest else {
        return Ok(None);
    };
    if u32::try_from(elements.len()).ok() != Some(count.trailing_zeros()) {
        return Ok(None); // SymPy's bug: {EmptySet, {1}, {2}, {3}} is not PowerSet({1})
    }
    for k in 0..=elements.len() {
        for subset in subsets_of_size(&elements, k) {
            if !args.contains(&finite_of(&subset)?) {
                return Ok(None);
            }
        }
    }
    power_set(biggest).map(Some)
}

/// The rule of the node `e` for `target` (`rules`, `node_rules`).
pub fn rule_for(e: &Basic, target: &str) -> Option<Rule> {
    let rule: Rule = match (e.head(), target) {
        (Head::Function(f), _) => return function_rule(*f, target),
        (Head::Piecewise, "KroneckerDelta") => piecewise_kronecker,
        (Head::Piecewise, "ITE") => piecewise_ite,
        (Head::Ite, "Piecewise") => ite_piecewise,
        (Head::And, "Nor") => and_nor,
        (Head::Or, "Nand") => or_nand,
        (Head::Xor, "Or") => xor_or,
        (Head::Xor, "And") => xor_and,
        (Head::Relational(RelOp::Eq), "Add") => eq_add,
        (Head::Sum, "Product") => sum_product,
        (Head::Product, "Sum") => product_sum,
        (Head::PowerSet, "FiniteSet") => powerset_finiteset,
        // the elements of a FiniteSet and of a PointSet are expressions or
        // tuples, never finite sets: SymPy's rule gives nothing
        (Head::SetOfSets | Head::FiniteSet | Head::PointSet, "PowerSet") => finiteset_powerset,
        _ => return None,
    };
    Some(rule)
}

fn function_rule(f: Function, target: &str) -> Option<Rule> {
    let rule: Rule = match (f, target) {
        (F::Re, "im") => re_im,
        (F::Im, "re") => im_re,
        (F::Sign, "Piecewise") => sign_piecewise,
        (F::Sign, "Heaviside") => sign_heaviside,
        (F::Abs, "Heaviside") => abs_heaviside,
        (F::Abs, "Piecewise") => abs_piecewise,
        (F::Abs, "sign") => abs_sign,
        (F::Abs, "conjugate") => abs_conjugate,
        (F::Arg, "atan2") => arg_atan2,
        (F::Atan2, "arg") => atan2_arg,
        (F::Floor, "ceiling") => floor_ceiling,
        (F::Floor, "frac") => floor_frac,
        (F::Ceiling, "floor") => ceiling_floor,
        (F::Ceiling, "frac") => ceiling_frac,
        (F::Frac, "floor") => frac_floor,
        (F::Frac, "ceiling") => frac_ceiling,
        (F::Mod, "floor") => mod_floor,
        (F::Max | F::Min, "Heaviside") => minmax_heaviside,
        (F::Max | F::Min, "Piecewise") => minmax_piecewise,
        (F::DiracDelta, "Piecewise") => dirac_piecewise,
        (F::DiracDelta, "SingularityFunction") => dirac_singularity,
        (F::Heaviside, "Piecewise") => heaviside_piecewise,
        (F::Heaviside, "sign") => heaviside_sign,
        (F::Heaviside, "SingularityFunction") => heaviside_singularity,
        (F::SingularityFunction, "Piecewise") => singularity_piecewise,
        (F::SingularityFunction, "Heaviside" | "DiracDelta" | "HeavisideDiracDelta") => singularity_heaviside,
        (F::KroneckerDelta, "Piecewise") => kronecker_piecewise,
        (F::Sin, "besselj") => sin_besselj,
        (F::Cos, "besselj") => cos_besselj,
        (F::Tan, "besselj") => tan_besselj,
        (F::Cot, "besselj") => cot_besselj,
        (F::Sec, "besselj") => sec_besselj,
        (F::Csc, "besselj") => csc_besselj,
        _ => return None,
    };
    Some(rule)
}
