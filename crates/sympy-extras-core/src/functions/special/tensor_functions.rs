//! Port of `sympy_extras/functions/special/tensor_functions.py`: the
//! Kronecker delta [`Function::KroneckerDelta`] and the Levi-Civita symbol
//! [`Function::LeviCivita`]: evaluation (the delta decided by the
//! difference of its indices, ordered by the canonical key; the symbol of
//! integers by the sign of the permutation which sorts them, zero for a
//! repeated index), the facts of an integer, the powers of a delta.

use crate::core::add::sub;
use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_true};
use crate::core::parameters::evaluate;
use crate::core::sorting::sort_key;
use crate::error::PolyResult;
use crate::numbers::{denom, numer, Int};

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

/// `KroneckerDelta.eval`.
fn kronecker_eval(i: &Basic, j: &Basic) -> PolyResult<Basic> {
    match is(&sub(i, j)?, Predicate::zero) {
        Some(true) => return Ok(Basic::one()),
        Some(false) => return Ok(Basic::zero()),
        None => {}
    }
    if sort_key(j) < sort_key(i) {
        return kronecker_delta(j, i);
    }
    Ok(node(Function::KroneckerDelta, vec![i.clone(), j.clone()]))
}

/// The Levi-Civita symbol of integers: the sign of the permutation which
/// sorts them, 0 when two are equal (`eval_levicivita`). (SymPy has the
/// product of the differences over the product of the factorials, equal to the
/// sign for consecutive integers only: `LeviCivita(1, 2, 4)` was 3.)
pub fn eval_levicivita(args: &[Int]) -> Basic {
    let mut value: i64 = 1;
    for (i, a) in args.iter().enumerate() {
        for b in &args[i + 1..] {
            if a == b {
                return Basic::zero();
            }
            if b < a {
                value = -value;
            }
        }
    }
    Basic::int(value)
}

fn levicivita_eval(args: &[Basic]) -> PolyResult<Basic> {
    let integers: Vec<Int> = args
        .iter()
        .filter_map(|a| a.as_rational().filter(|v| denom(v) == Int::ONE).map(numer))
        .collect();
    if integers.len() == args.len() {
        return Ok(eval_levicivita(&integers));
    }
    let mut distinct: Vec<&Basic> = Vec::new();
    for a in args {
        if !distinct.contains(&a) {
            distinct.push(a);
        }
    }
    if distinct.len() != args.len() {
        return Ok(Basic::zero());
    }
    Ok(node(Function::LeviCivita, args.to_vec()))
}

/// The evaluating function of the two heads.
pub fn tensor_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    crate::core::float::evaluated_floats(match f {
        Function::KroneckerDelta => kronecker_eval(&args[0], &args[1])?,
        _ => levicivita_eval(args)?,
    })
}

pub fn kronecker_delta(i: &Basic, j: &Basic) -> PolyResult<Basic> {
    tensor_function(Function::KroneckerDelta, &[i.clone(), j.clone()])
}

pub fn levi_civita(args: &[Basic]) -> PolyResult<Basic> {
    tensor_function(Function::LeviCivita, args)
}

/// The facts of an integer (`_INTEGER_FACTS`).
pub fn tensor_facts() -> FactList {
    use Predicate as P;
    let mut facts: FactList = FactList::new();
    for (p, v) in [
        (P::commutative, true),
        (P::integer, true),
        (P::rational, true),
        (P::real, true),
        (P::extended_real, true),
        (P::finite, true),
        (P::complex, true),
        (P::hermitian, true),
        (P::algebraic, true),
        (P::imaginary, false),
        (P::infinite, false),
        (P::noninteger, false),
        (P::irrational, false),
        (P::transcendental, false),
    ] {
        facts.set(p, v);
    }
    facts
}

/// A power of a delta (`_eval_power`): the delta for a positive exponent,
/// `1/delta` for a negative one other than `-1`.
pub fn kronecker_power(base: &Basic, exponent: &Basic) -> PolyResult<Option<Basic>> {
    if is_true(exponent, Predicate::positive) {
        return Ok(Some(base.clone()));
    }
    if is_true(exponent, Predicate::negative) && *exponent != Basic::negative_one() {
        return Ok(Some(crate::core::mul::div(&Basic::one(), base)?));
    }
    Ok(None)
}
