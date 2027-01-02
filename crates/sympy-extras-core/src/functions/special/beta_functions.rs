//! Port of `sympy_extras/functions/special/beta_functions.py`: the Euler
//! beta [`Function::Beta`] and the incomplete betas
//! [`Function::BetaInc`], [`Function::BetaIncRegularized`]: evaluation
//! (SymPy's rules for numbers: the poles, `beta(x, 1)`, `beta(x, x + 1)`
//! by `catalan`, a negative integer sum of non-integers), derivatives,
//! conjugates, facts and the values (mpmath's `gammaprod`, and
//! [`super::orthogonal_numeric::betainc_value`] for the incomplete betas).

use crate::core::add::{add, sub};
use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::Complex;
use crate::core::expr::{is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::error::PolyResult;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

/// `beta.doit` for two numbers (`_beta_numbers`).
fn beta_numbers(x: &Basic, y: &Basic) -> PolyResult<Option<Basic>> {
    let one: Basic = Basic::one();
    if is_true(y, Predicate::zero) || is_true(x, Predicate::zero) {
        return Ok(Some(Basic::zoo()));
    }
    if *y == one {
        return Ok(Some(div(&one, x)?));
    }
    if *x == one {
        return Ok(Some(div(&one, y)?));
    }
    if *y == add(&[x.clone(), one.clone()])? {
        let c: Basic = crate::functions::combinatorial::numbers::catalan(x)?;
        return Ok(Some(div(&one, &mul(&[x.clone(), y.clone(), c])?)?));
    }
    let s: Basic = add(&[x.clone(), y.clone()])?;
    if is_true(&s, Predicate::integer)
        && is_true(&s, Predicate::negative)
        && crate::core::expr::is_false(x, Predicate::integer)
        && crate::core::expr::is_false(y, Predicate::integer)
    {
        return Ok(Some(Basic::zero()));
    }
    if at_pole(x, y)? == Some(true) {
        return Ok(Some(Basic::zoo()));
    }
    Ok(None)
}

/// The evaluating function of the three heads.
pub fn beta_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(beta_function_rules(f, args)?)
}

/// The rules of [`beta_function`] (`eval`).
fn beta_function_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::Beta => {
            if args.len() == 1 {
                return beta(&args[0], Some(&args[0]));
            }
            let (x, y) = (&args[0], &args[1]);
            if x.is_number_node() && y.is_number_node() {
                if let Some(v) = beta_numbers(x, y)? {
                    return Ok(v);
                }
            }
            Ok(node(f, args.to_vec()))
        }
        _ => Ok(node(f, args.to_vec())),
    }
}

pub fn is_beta_function(f: Function) -> bool {
    matches!(f, Function::Beta | Function::BetaInc | Function::BetaIncRegularized)
}

/// `beta(x, y)` (`beta(x, x)` for `None`), evaluated.
pub fn beta(x: &Basic, y: Option<&Basic>) -> PolyResult<Basic> {
    match y {
        None => beta_function(Function::Beta, std::slice::from_ref(x)),
        Some(y) => beta_function(Function::Beta, &[x.clone(), y.clone()]),
    }
}

pub fn betainc(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    beta_function(f, args)
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn beta_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::functions::special::gamma_functions::digamma;
    let args: &[Basic] = e.args();
    let one: Basic = Basic::one();
    match f {
        Function::Beta => {
            let (x, y) = (&args[0], &args[args.len() - 1]);
            let own: &Basic = if argindex == 1 { x } else { y };
            let difference: Basic = sub(&digamma(own)?, &digamma(&add(&[x.clone(), y.clone()])?)?)?;
            mul(&[beta(x, Some(y))?, difference])
        }
        _ => {
            let (a, b) = (&args[0], &args[1]);
            if argindex != 3 && argindex != 4 {
                let v: &Basic = &args[argindex - 1];
                let elsewhere: bool = args
                    .iter()
                    .enumerate()
                    .any(|(i, w)| i != argindex - 1 && w.free_symbols().contains(v));
                if v.is_symbol() && !elsewhere {
                    return Ok(crate::core::function::derivative_node(e, &[(v.clone(), 1)]));
                }
                return Ok(crate::core::function::subs_fdiff(e, argindex));
            }
            let x: &Basic = &args[argindex - 1];
            let mut value: Basic = mul(&[pow(&sub(&one, x)?, &sub(b, &one)?)?, pow(x, &sub(a, &one)?)?])?;
            if argindex == 3 {
                value = mul(&[Basic::negative_one(), value])?;
            }
            if f == Function::BetaIncRegularized {
                return div(&value, &beta(a, Some(b))?);
            }
            Ok(value)
        }
    }
}

/// The conjugate (`_eval_conjugate`); `None` for no rule.
pub fn beta_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    if f != Function::Beta {
        for x in &e.args()[2..] {
            // (not SymPy's on the cuts of t**(a - 1)*(1 - t)**(b - 1): betainc(1, 1/3, 0, 3/2) is not real)
            let inside: bool = is(x, Predicate::extended_nonnegative) == Some(true)
                && is(
                    &crate::core::add::sub(&Basic::one(), x)?,
                    Predicate::extended_nonnegative,
                ) == Some(true);
            if is(x, Predicate::extended_real) != Some(false) && !inside {
                return Ok(None);
            }
        }
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in e.args() {
        args.push(crate::functions::elementary::complexes::conjugate(a)?);
    }
    Ok(Some(beta_function(f, &args)?))
}

/// The facts (`_eval_facts`).
fn nonpositive_integer(a: &Basic) -> Option<bool> {
    if is(a, Predicate::integer) == Some(true) && is(a, Predicate::nonpositive) == Some(true) {
        return Some(true);
    }
    if is(a, Predicate::integer) == Some(false) || is(a, Predicate::positive) == Some(true) {
        return Some(false);
    }
    None
}

/// Whether `gamma(x)*gamma(y)/gamma(x + y)` is at a pole: an argument is
/// a nonpositive integer and the sum is not (`_at_pole`).
fn at_pole(x: &Basic, y: &Basic) -> PolyResult<Option<bool>> {
    let poles: [Option<bool>; 2] = [nonpositive_integer(x), nonpositive_integer(y)];
    if poles[0] == Some(false) && poles[1] == Some(false) {
        return Ok(Some(false));
    }
    let cancelled: Option<bool> = nonpositive_integer(&add(&[x.clone(), y.clone()])?);
    if poles.contains(&Some(true)) && cancelled == Some(false) {
        return Ok(Some(true));
    }
    Ok(None)
}

pub fn beta_facts(f: Function, args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    let real: Vec<Option<bool>> = args.iter().map(|a| is(a, Predicate::real)).collect();
    if f == Function::Beta {
        let pole: Option<bool> = at_pole(&args[0], &args[args.len() - 1]).unwrap_or(None);
        if pole == Some(true) {
            facts.set(Predicate::real, false);
            facts.set(Predicate::finite, false);
        } else if real.iter().all(|v| *v == Some(true)) {
            // a real number only away from the poles
            if pole == Some(false) {
                facts.set(Predicate::real, true);
            }
        }
        // (not SymPy's real False for an argument which is not real: beta(-1/2 + I, 2) = 1/((-1/2 + I)*(1/2 + I)) is
        // -4/5; noon round, task AX1)
    } else if incomplete_beta_is_real(f, args) {
        facts.set(Predicate::real, true);
    }
    facts
}

/// Whether the incomplete beta function is known to be a real number: the
/// integral of `t**(a - 1)*(1 - t)**(b - 1)` is real on `[0, 1]` only, and
/// finite at 0 for `a > 0` and at 1 for `b > 0` (SymPy's real for any real
/// arguments: `betainc(12, -11, 0, 7)` is `-4.16 + 3.14*I`, `betainc(48/5, -4,
/// 1, -7)` infinite).
fn incomplete_beta_is_real(f: Function, args: &[Basic]) -> bool {
    let yes = |e: &Basic, p: Predicate| -> bool { is(e, p) == Some(true) };
    let (a, b) = (&args[0], &args[1]);
    if !yes(a, Predicate::real) || !yes(b, Predicate::real) {
        return false;
    }
    if f == Function::BetaIncRegularized && !(yes(a, Predicate::positive) && yes(b, Predicate::positive)) {
        // (1/beta(a, b) has poles where a + b is a nonpositive integer)
        return false;
    }
    args[2..].iter().all(|x| {
        let Ok(rest) = crate::core::add::sub(&Basic::one(), x) else {
            return false;
        };
        yes(x, Predicate::extended_nonnegative)
            && yes(&rest, Predicate::extended_nonnegative)
            && (yes(x, Predicate::positive) || yes(a, Predicate::positive))
            && (yes(&rest, Predicate::positive) || yes(b, Predicate::positive))
    })
}

/// The value (`numeric`): `beta` by the gamma function; none for the
/// incomplete betas.
pub fn beta_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    if f != Function::Beta {
        return super::orthogonal_numeric::betainc_value(values, f == Function::BetaIncRegularized, prec);
    }
    let (x, y) = (&values[0], &values[values.len() - 1]);
    crate::functions::combinatorial::factorials::gamma_product(&[x.clone(), y.clone()], &[x + y], prec)
}
