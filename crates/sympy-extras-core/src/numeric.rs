//! Numerical values which do not depend on a rounding error, ported from
//! `sympy_extras._numeric`: [`reliable_form`] writes `0` for the constant
//! sums which are proved hidden zeros and refuses (`None`) the constants
//! whose value hangs on a rounding (a sum without a significant digit
//! which is not proved zero, an argument on a cut on the side the rounding
//! chooses); [`reliable_value`] evaluates the others at doubling
//! precisions until two evaluations agree. An algebraic number whose
//! imaginary part alone is a rounding error is real when its minimal
//! polynomial has one root only in a small square about its value,
//! symmetric about the real axis (the roots of a real cubic with three real
//! roots by Cardano's formula: a root which is not real would have its
//! conjugate in the square too); it is then written as its real part.
//!
//! The values are those of [`numeric_value`] (dashu floats; mpmath in the
//! Python), the sizes and thresholds Python floats as `f64`; the value is
//! a [`Complex`] at the precision of the digits asked (the Python's
//! `Float` expression; the Rust core has no `Float`). There are no foreign
//! nodes, hence no foreign minimal polynomials, and no time limit on the
//! proofs ([`crate::timeout::attempt`]).

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{
    floats_as_rationals, floats_at, has_float_value, numeric_value, parts, real_to_fraction, Complex, Real,
};
use crate::core::expr::{is, is_true};
use crate::error::{PolyError, PolyResult, PolysErrorKind};
use crate::numbers::{Int, Rat};

/// The additional digits of the evaluations of a part which looks like a
/// rounding error.
const MORE_DIGITS: [usize; 3] = [15, 30, 60];
/// The guard bits of every evaluation.
const GUARD_BITS: usize = 20;
/// The doublings of the precision allowed for the final value.
const DOUBLINGS: usize = 2;
/// The doublings of the precision of the floats of the values
/// ([`value_at_floats`]): their arithmetic in the substitution may cancel, 216
/// bits for `expand((x - 1)**20)` at `x = 1.001`.
const FLOAT_DOUBLINGS: usize = 3;
/// The seconds of a proof.
const PROOF_SECONDS: f64 = 2.0;
/// The seconds of the check at a high precision of a value which is 0 at the
/// doublings.
const ZERO_CHECK_SECONDS: f64 = 4.0;
/// The largest starting precision (bits) set by the size of the rationals of
/// an expression.
const RATIONAL_BITS_CAP: usize = 4096;
/// The precision (bits) at which a value which is 0 at the doublings is
/// evaluated again.
const ZERO_CHECK_BITS: usize = 1024;

/// mpmath's bits for `dps` decimal digits (`dps_to_prec`).
pub fn dps_to_prec(dps: usize) -> usize {
    1usize.max((((dps + 1) as f64) * 3.3219280948873626).round() as usize)
}

/// A sum without a significant digit which is not proved zero.
struct Undecided;

type Parts = (Real, Real);

fn is_finite(z: &Complex) -> bool {
    let (a, b) = parts(z);
    a.repr().is_finite() && b.repr().is_finite()
}

fn number(e: &Basic, prec: usize) -> Option<Complex> {
    numeric_value(e, prec).filter(is_finite)
}

fn value_parts(e: &Basic, digits: usize) -> Option<Parts> {
    number(e, dps_to_prec(digits) + GUARD_BITS).map(|z| parts(&z))
}

fn is_zero_real(x: &Real) -> bool {
    *x == Real::ZERO
}

fn size(x: &Real) -> f64 {
    x.to_f64().value().abs()
}

/// A function application (SymPy's `Function`, `Piecewise` among them).
fn is_function(node: &Basic) -> bool {
    matches!(
        node.head(),
        Head::Function(_) | Head::Undefined(_) | Head::Piecewise | Head::Hyper | Head::MeijerG
    )
}

/// Whether the parts of the value are rounding errors (`_noise`); `None`
/// when a value at a higher precision cannot be computed.
fn noise(e: &Basic, digits: usize, scale: f64, values: &Parts, structural: (bool, bool)) -> Option<(bool, bool)> {
    let threshold: f64 = 10f64.powi(-((digits * 3 / 5) as i32)) * scale;
    let suspect = |part: &Real, has_part: bool| -> bool {
        (!is_zero_real(part) && size(part) < threshold) || (is_zero_real(part) && has_part)
    };
    let suspects: [bool; 2] = [suspect(&values.0, structural.0), suspect(&values.1, structural.1)];
    if !suspects[0] && !suspects[1] {
        return Some((false, false));
    }
    let mut genuine: [bool; 2] = [false, false];
    let mut previous: Parts = values.clone();
    for more in MORE_DIGITS {
        let again: Parts = value_parts(e, digits + more)?;
        for k in 0..2 {
            if suspects[k] && !genuine[k] {
                let (first, second) = if k == 0 {
                    (&previous.0, &again.0)
                } else {
                    (&previous.1, &again.1)
                };
                if !is_zero_real(first) && !is_zero_real(second) && size(&(first - second)) <= 1e-5 * size(second) {
                    genuine[k] = true;
                }
            }
        }
        if (0..2).all(|k| genuine[k] || !suspects[k]) {
            break;
        }
        previous = again;
    }
    Some((suspects[0] && !genuine[0], suspects[1] && !genuine[1]))
}

/// Whether the node is an `Expr` of the Python (not a Boolean, a set, a
/// tuple or a pair of a piecewise).
fn is_expr(e: &Basic) -> bool {
    !(crate::core::logic::is_boolean(e)
        || crate::sets::sets::is_set(e)
        || matches!(e.head(), Head::Tuple | Head::ExprCondPair))
}

fn is_constant(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e)
}

fn has_function(e: &Basic) -> bool {
    e.preorder().iter().any(is_function)
}

/// Whether `part` is proved zero: the core's `is_zero`, or the minimal
/// polynomial `x` of an algebraic number without functions
/// (`_proved_zero`).
pub fn proved_zero(part: &Basic) -> bool {
    match is(part, Predicate::zero) {
        Some(true) => return true,
        Some(false) => return false,
        None => {}
    }
    if !part.free_symbols().is_empty() {
        return false;
    }
    if logarithms_of_rationals_cancel(part) {
        return true;
    }
    if has_function(part) {
        return false;
    }
    match crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(part) {
        Ok(c) => c == vec![Int::ONE, Int::ZERO],
        Err(_) => false,
    }
}

/// Whether `part` is a sum of rational multiples of logarithms of positive
/// rational numbers whose exponents of each prime cancel (with no other term):
/// zero, since the logarithms of the primes are linearly independent over the
/// rationals (`log(3/7)/3 - log(2)/3 - log(3/14)/3`, which evaluates to
/// exactly 0 at some precisions and to a rounding error at others)
/// (`_logarithms_of_rationals_cancel`).
fn logarithms_of_rationals_cancel(part: &Basic) -> bool {
    use crate::ntheory::factor_::factorint;
    let single: [Basic; 1] = [part.clone()];
    let terms: &[Basic] = if part.is_add() { part.args() } else { &single };
    let mut logarithms: Vec<(Rat, Rat)> = Vec::new();
    for term in terms {
        let (coefficient, rest) = crate::core::expr::as_coeff_mul(term);
        if !matches!(rest.head(), Head::Function(Function::Log)) {
            return false;
        }
        let (Some(weight), Some(argument)) = (coefficient.as_rational(), rest.args()[0].as_rational()) else {
            return false;
        };
        if *argument <= Rat::ZERO {
            return false;
        }
        logarithms.push((weight.clone(), argument.clone()));
    }
    let mut exponents: std::collections::BTreeMap<Int, Rat> = std::collections::BTreeMap::new();
    for (weight, argument) in &logarithms {
        let denominator: Int = Int::from(argument.denominator().clone());
        for (integer, sign) in [(argument.numerator().clone(), 1), (denominator, -1)] {
            for (prime, k) in factorint(&integer, None) {
                let exponent: &mut Rat = exponents.entry(prime).or_insert(Rat::ZERO);
                *exponent = exponent.clone() + weight.clone() * Rat::from(Int::from(k) * Int::from(sign));
            }
        }
    }
    !logarithms.is_empty() && exponents.values().all(|e| *e == Rat::ZERO)
}

/// The algebraic number `node`, whose value has the real part `real_part` and
/// an imaginary part which is a rounding error, as a real number when it is
/// one: the rational number of a minimal polynomial of degree one, otherwise
/// its real part `Re(node)` when its minimal polynomial (irreducible, so
/// square-free, with rational coefficients, so its roots closed under
/// conjugation) has exactly one root in the open square of half side
/// `10**(-digits/2)` times the size of the value about `real_part`, counted
/// exactly; `node`, a root within the error of its value, is that root, which
/// is its own conjugate. `None` when it cannot be told (functions in it, no
/// minimal polynomial, a root on the boundary) (`_proved_real`).
fn proved_real(node: &Basic, real_part: &Real, digits: usize) -> PolyResult<Option<Basic>> {
    use crate::polys::complexroots::{dup_count_complex_roots, Rectangle};
    if !node.free_symbols().is_empty() || has_function(node) {
        return Ok(None);
    }
    let coefficients: Vec<Int> = match crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(node) {
        Ok(c) => c,
        Err(PolyError::NotImplemented(_) | PolyError::Polys(PolysErrorKind::NotAlgebraic, _)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if coefficients.len() == 2 {
        let root: Rat = Rat::from(-coefficients[1].clone()) / Rat::from(coefficients[0].clone());
        return Ok(Some(Basic::from_rational(root)));
    }
    let centre: Rat = real_to_fraction(real_part)?;
    let size: Rat = if crate::numbers::rat_is_negative(&centre) {
        -centre.clone()
    } else {
        centre.clone()
    };
    let one: Rat = Rat::from(Int::ONE);
    let half: Rat = (if size > one { size } else { one }) / Rat::from(Int::from(10u8).pow((digits / 2).max(5)));
    let square: Rectangle = Rectangle::new(
        centre.clone() - half.clone(),
        centre + half.clone(),
        -half.clone(),
        half,
    )?;
    let polynomial: Vec<Rat> = coefficients.into_iter().map(Rat::from).collect();
    match dup_count_complex_roots(&polynomial, &square) {
        Ok(1) => Ok(Some(Basic::new(Head::Function(Function::Re), vec![node.clone()]))),
        Ok(_) | Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether some term has a real part and an imaginary part which are not
/// exactly zero, and the size of the largest term (`_structural`).
fn structural(terms: &[Basic], digits: usize) -> Option<((bool, bool), f64)> {
    let (mut has_real, mut has_imaginary, mut scale) = (false, false, 0f64);
    for term in terms {
        let (a, b) = value_parts(term, digits)?;
        has_real = has_real || !is_zero_real(&a);
        has_imaginary = has_imaginary || !is_zero_real(&b);
        scale = scale.max(a.to_f64().value().hypot(b.to_f64().value()));
    }
    Some(((has_real, has_imaginary), scale))
}

fn resolved_sum(node: &Basic, digits: usize) -> Result<Basic, Undecided> {
    let Some(values) = value_parts(node, digits) else {
        return Ok(node.clone());
    };
    let (has_parts, scale) = structural(node.args(), digits).ok_or(Undecided)?;
    let noisy: (bool, bool) = noise(node, digits, scale, &values, has_parts).ok_or(Undecided)?;
    if !noisy.0 && !noisy.1 {
        return Ok(node.clone());
    }
    let exact: (Basic, Basic) = if is_zero_real(&values.1) && is_true(node, Predicate::extended_real) {
        (node.clone(), Basic::zero())
    } else {
        if noisy == (false, true) {
            // (a real algebraic number written with complex radicals, Cardano's root of a cubic with three real roots:
            // its real part, whose value has no imaginary noise, or its rational value)
            if let Ok(Some(Some(real))) =
                crate::timeout::attempt_within(Some(PROOF_SECONDS), || proved_real(node, &values.0, digits))
            {
                return Ok(real);
            }
        }
        match crate::timeout::attempt_within(Some(PROOF_SECONDS), || {
            crate::functions::elementary::complexes::as_real_imag(node, true, None)
        }) {
            Ok(Some(Some(split))) => split,
            _ => return Err(Undecided),
        }
    };
    let mut kept: Vec<Basic> = Vec::new();
    for (is_noise, part) in [(noisy.0, exact.0), (noisy.1, exact.1)] {
        if is_noise {
            if !proved_zero(&part) {
                return Err(Undecided);
            }
            kept.push(Basic::zero());
        } else {
            kept.push(part);
        }
    }
    let imaginary: Basic = crate::core::mul::mul(&[Basic::imaginary_unit(), kept[1].clone()]).map_err(|_| Undecided)?;
    crate::core::add::add(&[kept[0].clone(), imaginary]).map_err(|_| Undecided)
}

fn is_angular(node: &Basic) -> bool {
    matches!(node.head(), Head::Function(Function::Log | Function::Arg))
}

fn is_inverse(node: &Basic) -> bool {
    matches!(
        node.head(),
        Head::Function(
            Function::Asin
                | Function::Acos
                | Function::Atan
                | Function::Acot
                | Function::Asinh
                | Function::Acosh
                | Function::Atanh
                | Function::Acoth
        )
    )
}

/// Whether a constant argument of a logarithm, a fractional power or an
/// inverse function has a part which is a rounding error deciding the
/// branch (`_on_a_cut`).
fn on_a_cut(e: &Basic, digits: usize) -> bool {
    let mut stack: Vec<Basic> = vec![e.clone()];
    // (each different subexpression once: the value of an elliptic integral with a parameter has six occurrences of
    // each)
    let mut seen: HashSet<Basic> = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node.clone()) {
            continue;
        }
        stack.extend(node.args().iter().cloned());
        let (argument, angular): (Basic, bool) = if node.is_pow() {
            if is_true(&node.args()[1], Predicate::integer) {
                continue;
            }
            (node.args()[0].clone(), true)
        } else if is_angular(&node) && !node.args().is_empty() && is_expr(&node.args()[0]) {
            (node.args()[0].clone(), true)
        } else if is_inverse(&node) && !node.args().is_empty() && is_expr(&node.args()[0]) {
            (node.args()[0].clone(), false)
        } else {
            continue;
        };
        if !is_constant(&argument) || argument.as_rational().is_some() {
            continue;
        }
        let Some(values) = value_parts(&argument, digits) else {
            return true;
        };
        let mut has_parts: (bool, bool) = (false, false);
        if argument.is_add() {
            match structural(argument.args(), digits) {
                Some((found, _)) => has_parts = found,
                None => return true,
            }
        }
        let Some(noisy) = noise(&argument, digits, size(&values.0) + size(&values.1), &values, has_parts) else {
            return true;
        };
        if !noisy.0 && !noisy.1 {
            continue;
        }
        if !angular || (noisy.0 && noisy.1) {
            return true;
        }
        if noisy.1 && values.0 <= Real::ZERO {
            return true;
        }
        if noisy.0 && is_zero_real(&values.1) {
            return true;
        }
    }
    false
}

/// The subexpressions [`walk`] has looked at, by the node and whether it is
/// exposed; `None` for one which is left as it is.
type Walked = HashMap<(Basic, bool), Option<Basic>>;

/// `node` with the constant sums under a function or a fractional power
/// resolved ([`resolved_sum`]), rebuilt with the evaluating functions where
/// an argument changed; each different subexpression once (`done`: the sums
/// of a value of four thousand nodes, six hundred of them different, were
/// resolved at every occurrence, each with the numbers of all its terms). A
/// subexpression which is left as it is is recorded as `None`, and the node
/// asked about is returned: an equal node which is another object would read
/// as a change to the nodes above it (`_walk`).
fn walk(node: &Basic, exposed: bool, digits: usize, done: &mut Walked) -> Result<Basic, WalkError> {
    if node.args().is_empty() {
        return Ok(node.clone());
    }
    let key: (Basic, bool) = (node.clone(), exposed);
    if let Some(known) = done.get(&key) {
        return Ok(known.clone().unwrap_or_else(|| node.clone()));
    }
    let inside: bool = exposed || is_function(node) || (node.is_pow() && !is_true(&node.args()[1], Predicate::integer));
    let mut changed: bool = false;
    let mut args: Vec<Basic> = Vec::new();
    for argument in node.args() {
        let new: Basic = if !is_expr(argument) {
            argument.clone()
        } else {
            walk(argument, inside, digits, done)?
        };
        changed = changed || !new.ptr_eq(argument);
        args.push(new);
    }
    let mut rebuilt: Basic = if changed {
        crate::core::function::rebuild_evaluated(node, args).map_err(WalkError::Error)?
    } else {
        node.clone()
    };
    if exposed && rebuilt.is_add() && is_constant(&rebuilt) {
        rebuilt = resolved_sum(&rebuilt, digits).map_err(|_| WalkError::Undecided)?;
    }
    done.insert(
        key,
        if rebuilt.ptr_eq(node) {
            None
        } else {
            Some(rebuilt.clone())
        },
    );
    Ok(rebuilt)
}

enum WalkError {
    Undecided,
    Error(PolyError),
}

/// The expression with its constant sums which are hidden zeros written
/// `0`, or `None` when the value of a constant in it depends on a rounding
/// error (`reliable_form`, 20 digits by default in the Python).
pub fn reliable_form(e: &Basic, digits: usize) -> Option<Basic> {
    let resolved: Basic = match walk(e, false, digits, &mut Walked::new()) {
        Ok(r) => r,
        Err(WalkError::Undecided) => return None,
        Err(WalkError::Error(PolyError::Index(_))) => return None,
        Err(WalkError::Error(_)) => return None,
    };
    if on_a_cut(&resolved, digits) {
        return None;
    }
    Some(resolved)
}

fn abs_complex(z: &Complex) -> Real {
    let (a, b) = parts(z);
    (&a * &a + &b * &b).sqrt()
}

/// Whether two evaluations agree to `target` bits but four.
fn close(again: &Complex, value: &Complex, target: usize) -> bool {
    let difference: Real = abs_complex(&(again - value));
    let bound: Real = {
        let magnitude: Real = abs_complex(again);
        let shift: isize = 4 - target as isize;
        if shift >= 0 {
            magnitude * Real::from(1u64 << shift)
        } else {
            magnitude / Real::from(Int::ONE << (-shift) as usize)
        }
    };
    difference <= bound
}

/// The value to `digits` digits at doubling precisions until two evaluations
/// agree (the last one when they never do); `None` when it is not a finite
/// number. Two zeros alone do not agree: a zero which is not proved is a value
/// whose digits all cancelled at both precisions, and the true value may be
/// below them (`log(1 + 10**-100)`, whose argument rounds to 1, was 0). It is
/// evaluated again at [`ZERO_CHECK_BITS`] bits at least
/// ([`zero_at_a_high_precision`]) (`_accurate`).
fn accurate(e: &Basic, digits: usize) -> Option<Complex> {
    let target: usize = dps_to_prec(digits);
    // (at least the size of the exact rationals: 1 + 10**-100 rounds to 1 below 333 bits, and the two first
    // evaluations of log(1 + 10**-100) - 10**-100 agreed on -10**-100, not on -5.0e-201)
    let mut prec: usize = target.max(rational_bits(e)) + GUARD_BITS;
    let mut value: Complex = number(e, prec)?;
    for _ in 0..DOUBLINGS {
        prec *= 2;
        let again: Complex = number(e, prec)?;
        if is_zero_complex(&again) && is_zero_complex(&value) {
            // (the proof within a time limit: the minimal polynomial of the residual of an antiderivative with
            // parameters at sample values did not end)
            if let Ok(Some(true)) = crate::timeout::attempt_within(Some(PROOF_SECONDS), || Ok(proved_zero(e))) {
                return Some(again);
            }
            // (within a time limit too, then 0 as before the check: a Meijer G-function at 1024 bits and more took
            // minutes)
            let mut expired: bool = false;
            let checked: Option<Option<Complex>> = crate::timeout::attempt_or_expire(
                Some(ZERO_CHECK_SECONDS),
                || Ok(zero_at_a_high_precision(e, prec, target)),
                || expired = true,
            )
            .unwrap_or(None);
            return if expired { Some(again) } else { checked.flatten() };
        }
        if close(&again, &value, target) {
            return Some(again);
        }
        value = again;
    }
    Some(value)
}

fn is_zero_complex(z: &Complex) -> bool {
    let (a, b) = parts(z);
    is_zero_real(&a) && is_zero_real(&b)
}

/// The bit size of the largest numerator or denominator of the exact rationals
/// of `e`, at most [`RATIONAL_BITS_CAP`]: the precision below which they are
/// rounded (`_rational_bits`).
fn rational_bits(e: &Basic) -> usize {
    use dashu_base::{BitTest, UnsignedAbs};
    let mut largest: usize = 0;
    let mut seen: HashSet<Basic> = HashSet::new();
    let mut stack: Vec<Basic> = vec![e.clone()];
    while let Some(node) = stack.pop() {
        if !seen.insert(node.clone()) {
            continue;
        }
        if let Some(r) = node.as_rational() {
            largest = largest
                .max(r.numerator().clone().unsigned_abs().bit_len())
                .max(r.denominator().bit_len());
        }
        stack.extend(node.args().iter().cloned());
    }
    largest.min(RATIONAL_BITS_CAP)
}

/// The value of `e`, 0 at the precision `prec` and at half of it, at
/// [`ZERO_CHECK_BITS`] bits at least: 0 when it is 0 there too or below
/// `2**(-bits/2)` there and at twice the precision (the rounding errors of a
/// sum which is 0: the derivative of an antiderivative less the integrand),
/// the value when it is confirmed at twice the precision, `None` otherwise
/// (`_zero_at_a_high_precision`).
fn zero_at_a_high_precision(e: &Basic, prec: usize, target: usize) -> Option<Complex> {
    let deep: usize = (4 * prec).max(ZERO_CHECK_BITS);
    let value: Complex = number(e, deep)?;
    if is_zero_complex(&value) {
        return Some(value);
    }
    let again: Complex = number(e, 2 * deep)?;
    if close(&again, &value, target) {
        return Some(again);
    }
    let noise: Real = Real::ONE / Real::from(Int::ONE << (deep / 2));
    if abs_complex(&value) < noise && abs_complex(&again) < noise {
        return Some(crate::core::evalf::complex(Real::ZERO, Real::ZERO));
    }
    None
}

fn rounded(z: &Complex, prec: usize) -> Complex {
    let (a, b) = parts(z);
    crate::core::evalf::complex(a.with_precision(prec).value(), b.with_precision(prec).value())
}

/// `xreplace_evaluated(e, rule)`, each different subexpression substituted
/// once (`done`): the value of an elliptic integral with a parameter is a
/// tree of four thousand nodes, six hundred of them different, and its
/// check against a quadrature substitutes each sample of the parameter in
/// it. The classes with a substitution of their own (the roots,
/// `ConditionSet`) keep it, but for the sums over the roots, which stay
/// nodes (taken at their numerical roots); a `Piecewise` has the cases which its conditions
/// leave, the conditions first, by the shared subexpressions too (the bug: a
/// value which holds off an isolated point of its cell, the one case of a
/// `Piecewise`, was substituted occurrence by occurrence, half a second a
/// sample) (`_substituted`).
#[allow(clippy::mutable_key_type)]
pub fn substituted(e: &Basic, rule: &HashMap<Basic, Basic>, done: &mut HashMap<Basic, Basic>) -> PolyResult<Basic> {
    if let Some(v) = rule.get(e) {
        return Ok(v.clone());
    }
    if e.args().is_empty() {
        return Ok(e.clone());
    }
    if matches!(e.head(), Head::Piecewise) {
        let reached: Option<Basic> = {
            let shared: RefCell<&mut HashMap<Basic, Basic>> = RefCell::new(&mut *done);
            crate::functions::elementary::piecewise::reachable(
                e,
                &|part: &Basic| substituted(part, rule, &mut shared.borrow_mut()),
                true,
            )?
        };
        return match reached {
            Some(value) => Ok(value),
            None => crate::core::function::xreplace_evaluated(e, rule),
        };
    }
    if matches!(e.head(), Head::RootSum) {
        // the sum is taken at its numerical roots: the substitution of the
        // class writes it in the coefficients, which took a minute a sample
        // on a sum of degree eight over nested radicals (the derivative of
        // Trager's antiderivative of sqrt(1 - sqrt(x))/(x**2 - 1))
        return crate::polys::rootoftools::substituted_node(e, &mut |part| substituted(part, rule, done));
    }
    if matches!(e.head(), Head::ComplexRootOf(_) | Head::ConditionSet) {
        return crate::core::function::xreplace_evaluated(e, rule);
    }
    if let Some(found) = done.get(e) {
        return Ok(found.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for arg in e.args() {
        args.push(substituted(arg, rule, done)?);
    }
    let found: Basic = if args.iter().zip(e.args()).all(|(u, v)| u.ptr_eq(v)) {
        e.clone()
    } else {
        crate::core::function::rebuild_evaluated(e, args)?
    };
    done.insert(e.clone(), found.clone());
    Ok(found)
}

/// The value with `digits` digits of `e` at the `values` of its symbols,
/// or `None` when it depends on a rounding error or is not a finite number
/// (`reliable_value`; a complex number at the precision of the digits).
pub fn reliable_value(e: &Basic, digits: usize, values: &[(Basic, Basic)]) -> Option<Complex> {
    let mut form: Option<Basic> = reliable_form(e, digits);
    if form.is_some() && has_float_value(values) {
        // a float denotes an exact binary number, but the substitution evaluates, at the precision of the floats: the
        // cancellation of their arithmetic was invisible to the doublings of the precision (expand((x - 1)**20) at
        // Float('1.001', 30) was -7.75e-26 for 1.0e-60)
        let z: Complex = value_at_floats(&form?, values, digits)?;
        return Some(rounded(&z, dps_to_prec(digits)));
    }
    if let (Some(f), false) = (&form, values.is_empty()) {
        let rule: HashMap<Basic, Basic> = values.iter().cloned().collect();
        let moved: Basic = substituted(f, &rule, &mut HashMap::new()).ok()?;
        if !is_expr(&moved) {
            return None;
        }
        form = reliable_form(&moved, digits);
    }
    let form: Basic = form?;
    if !form.free_symbols().is_empty() {
        return None;
    }
    let z: Complex = accurate(&form, digits)?;
    Some(rounded(&z, dps_to_prec(digits)))
}

/// The value to `digits` digits of `symbolic` at the `values`, which contain
/// floats: substituted with their floats at the working precision, doubled
/// until two values agree (as [`accurate`], with [`FLOAT_DOUBLINGS`]
/// doublings). A float denotes an exact binary number, but the substitution
/// evaluates, and its arithmetic at a precision too low (`x**20` at `x =
/// 1.001`, whose sum cancels) gives values of no significant digit, zero or on
/// a pole: a pass without a value is passed over, two zeros do not agree.
/// `None` when the last substitution has a constant on a cut
/// ([`reliable_form`]) or no value (`_value_at_floats`).
#[allow(clippy::mutable_key_type)]
fn value_at_floats(symbolic: &Basic, values: &[(Basic, Basic)], digits: usize) -> Option<Complex> {
    let target: usize = dps_to_prec(digits);
    let mut prec: usize = target + GUARD_BITS;
    let mut value: Option<Complex> = None;
    let mut last: Option<Basic> = None;
    for _ in 0..=FLOAT_DOUBLINGS {
        let rule: HashMap<Basic, Basic> = values.iter().map(|(s, v)| (s.clone(), floats_at(v, prec))).collect();
        let moved: Basic = match substituted(symbolic, &rule, &mut HashMap::new()) {
            Ok(moved) => moved,
            // the functions which take no float here (log(1.001)): the exact number which it denotes
            Err(_) => {
                let exact: HashMap<Basic, Basic> = values
                    .iter()
                    .map(|(s, v)| (s.clone(), floats_as_rationals(v)))
                    .collect();
                substituted(symbolic, &exact, &mut HashMap::new()).ok()?
            }
        };
        if !is_expr(&moved) || !moved.free_symbols().is_empty() {
            return None;
        }
        let again: Option<Complex> = number(&moved, prec);
        last = Some(moved);
        prec *= 2;
        let Some(again) = again else {
            value = None;
            continue;
        };
        let settled: bool = value
            .as_ref()
            .is_some_and(|v| !v.is_zero() && !again.is_zero() && close(&again, v, target));
        value = Some(again);
        if settled {
            break;
        }
    }
    reliable_form(&last?, digits)?;
    value
}

/// [`reliable_value`] as a pair of floats, `None` when it is not reliable
/// or does not fit (`reliable_complex`).
pub fn reliable_complex(e: &Basic, digits: usize, values: &[(Basic, Basic)]) -> Option<(f64, f64)> {
    let z: Complex = reliable_value(e, digits, values)?;
    let (a, b) = parts(&z);
    let (x, y) = (a.to_f64().value(), b.to_f64().value());
    if x.is_finite() && y.is_finite() {
        Some((x, y))
    } else {
        None
    }
}

/// Whether the number is proved zero (`proved_zero`).
pub fn proved_zero_number(e: &Basic) -> PolyResult<bool> {
    Ok(proved_zero(e))
}

/// Whether `e` is zero for every value of its symbols, the question a solver
/// asks of a coefficient before it divides by it: `Some(true)` when it is
/// proved (the core's `is_zero`, or its `equals(0)`: the simplified form, the
/// minimal polynomial of an algebraic number), `Some(false)` when it is shown not
/// to be (`is_zero`, or a value at a point of the symbols well above the noise at
/// two precisions, so not identically zero), `None` when neither is shown within
/// the time limit (a number with functions, `cos(2*pi/9)`, goes to its minimal
/// polynomial first). A coefficient which is zero without being written `0`
/// (sympy/sympy#32176 SL3, SL5, SL6) made the solvers divide by zero: `-1/((1 +
/// I)**2 - 2*I)` was a root of `((1 + I)**2 - 2*I)*x = 1` (`vanishes`).
pub fn vanishes(e: &Basic) -> PolyResult<Option<bool>> {
    if *e == Basic::zero() {
        return Ok(Some(true));
    }
    if let Some(zero) = is(e, Predicate::zero) {
        return Ok(Some(zero));
    }
    let seconds: Option<f64> = crate::settings::settings().timeout;
    let has_piecewise: bool = crate::functions::elementary::piecewise::has_piecewise(e);
    if crate::core::assumptions::is_number(e) && has_function(e) && !has_piecewise {
        // (a polynomial in cos(2*pi/9), zero at a root of a cubic: its minimal polynomial decides it in
        // milliseconds, the simplification of equals, before its own minimal polynomial, in seconds; for
        // radicals alone, those of Cardano's formula, equals is the faster)
        if let Some(Some(algebraic)) = crate::timeout::attempt_within(seconds, || algebraic_zero(e))? {
            return Ok(Some(algebraic));
        }
    }
    Ok(crate::timeout::attempt_within(seconds, || crate::core::expr::equals_opt(e, &Basic::zero()))?.flatten())
}

/// Whether the number `e` is zero: `Some(false)` for a value at two precisions
/// well above the noise, otherwise by its minimal polynomial (`x` for zero),
/// `None` for a number which is not algebraic (`_algebraic_zero`).
fn algebraic_zero(e: &Basic) -> PolyResult<Option<bool>> {
    if crate::core::expr::nonzero_at_a_point(e)? {
        return Ok(Some(false));
    }
    match crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(e) {
        Ok(c) => Ok(Some(c == vec![Int::ONE, Int::ZERO])),
        Err(PolyError::NotImplemented(_) | PolyError::Polys(PolysErrorKind::NotAlgebraic, _)) => Ok(None),
        Err(other) => Err(other),
    }
}
