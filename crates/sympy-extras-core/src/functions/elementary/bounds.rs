//! Port of `sympy_extras/functions/elementary/_bounds.py`: elementary
//! functions of accumulation bounds.
//!
//! [`function_of_bounds`] is the exact range of a function over
//! `AccumBounds(a, b)`: `Abs(AccumBounds(-1, 1))` is `AccumBounds(0, 1)`,
//! `atan(AccumBounds(-1, 1))` is `AccumBounds(-pi/4, pi/4)`. The functions
//! of this module are continuous on the part of the real line where they
//! are real: a monotone one takes its extreme values at the ends of the
//! bounds, an even one (`cosh`, `Abs`) at the ends or at 0. `exp`, `log`
//! and the trigonometric functions have rules of their own (ported from
//! SymPy), the powers are those of [`crate::core::accumbounds`].
//!
//! `sign` is evaluated when 0 is outside the bounds or strictly inside
//! them. With 0 at an end the node stays: a quantity which accumulates on
//! `[0, 1]` may take the value 0 or values of the other sign (`sin(x)**2 -
//! 1/x`) on its way. `floor`, `ceiling` and `frac` stay when an end of the
//! bounds is an integer for the same reason (but for `frac` with an integer
//! strictly inside, whose range is `[0, 1]`).

use crate::core::accumbounds::{ab_abs, accum_bounds, bounds_node, is_bounds};
use crate::core::add::sub;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{is_false, is_true};
use crate::error::PolyResult;

/// The range of the monotone function `f` over the bounds `b`
/// (`_monotone`).
fn monotone(f: Function, b: &Basic, increasing: bool) -> PolyResult<Option<Basic>> {
    let (min, max) = (&b.args()[0], &b.args()[1]);
    let (first, last) = if increasing { (min, max) } else { (max, min) };
    let low: Basic = crate::functions::apply_function(f, std::slice::from_ref(first))?;
    let high: Basic = crate::functions::apply_function(f, std::slice::from_ref(last))?;
    if !is_true(&low, Predicate::extended_real) || !is_true(&high, Predicate::extended_real) {
        return Ok(None);
    }
    Ok(Some(accum_bounds(&low, &high)?))
}

/// Whether the bounds lie between two numbers (`_within`).
fn within(b: &Basic, low: Option<i64>, high: Option<i64>) -> PolyResult<bool> {
    if let Some(low) = low {
        if !is_true(&sub(&b.args()[0], &Basic::int(low))?, Predicate::extended_nonnegative) {
            return Ok(false);
        }
    }
    if let Some(high) = high {
        if !is_true(&sub(&Basic::int(high), &b.args()[1])?, Predicate::extended_nonnegative) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `Max` (or `Min`) of bounds, other bounds and real numbers
/// (`_extremum`).
fn extremum(b: &Basic, others: &[Basic], largest: bool) -> PolyResult<Option<Basic>> {
    use super::miscellaneous::{max_, min_};
    let (mut low, mut high) = (b.args()[0].clone(), b.args()[1].clone());
    let chosen = |x: &Basic, y: &Basic| -> PolyResult<Basic> {
        let pair: [Basic; 2] = [x.clone(), y.clone()];
        if largest {
            max_(&pair)
        } else {
            min_(&pair)
        }
    };
    for other in others {
        if is_bounds(other) {
            low = chosen(&low, &other.args()[0])?;
            high = chosen(&high, &other.args()[1])?;
        } else if is_true(other, Predicate::extended_real) {
            low = chosen(&low, other)?;
            high = chosen(&high, other)?;
        } else {
            return Ok(None);
        }
    }
    Ok(Some(accum_bounds(&low, &high)?))
}

/// `floor`, `ceiling` or `frac` of bounds whose ends are numbers and no
/// integers (`_rounded`).
fn rounded(f: Function, b: &Basic) -> PolyResult<Option<Basic>> {
    use super::integers::floor;
    let (min, max) = (&b.args()[0], &b.args()[1]);
    if f == Function::Frac {
        let beyond: Basic = sub(&sub(max, &floor(min)?)?, &Basic::one())?;
        if is_true(&beyond, Predicate::extended_positive) {
            // an integer strictly inside: the values next to it on its two sides
            return Ok(Some(bounds_node(&Basic::zero(), &Basic::one())));
        }
    }
    for end in [min, max] {
        if !crate::core::assumptions::is_number(end)
            || !is_false(end, Predicate::integer)
            || !is_true(end, Predicate::finite)
        {
            return Ok(None);
        }
    }
    if f != Function::Frac {
        return monotone(f, b, true);
    }
    let whole: Basic = floor(min)?;
    if floor(max)? != whole {
        return Ok(None);
    }
    Ok(Some(accum_bounds(&sub(min, &whole)?, &sub(max, &whole)?)?))
}

/// The range of the function `f` over the bounds among `args`, `None` when
/// it is not known (the function is not real there, or has a jump)
/// (`function_of_bounds`).
pub fn function_of_bounds(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    if matches!(f, Function::Max | Function::Min) {
        for (i, a) in args.iter().enumerate() {
            if is_bounds(a) {
                let others: Vec<Basic> = args[..i].iter().chain(&args[i + 1..]).cloned().collect();
                return extremum(a, &others, f == Function::Max);
            }
        }
        return Ok(None);
    }
    if args.len() != 1 || !is_bounds(&args[0]) {
        return Ok(None);
    }
    let b: &Basic = &args[0];
    let (min, max) = (&b.args()[0], &b.args()[1]);
    match f {
        Function::Abs => Ok(Some(ab_abs(b)?)),
        Function::Sign => {
            if is_true(min, Predicate::extended_positive) {
                return Ok(Some(Basic::one()));
            }
            if is_true(max, Predicate::extended_negative) {
                return Ok(Some(Basic::negative_one()));
            }
            if is_true(min, Predicate::extended_negative) && is_true(max, Predicate::extended_positive) {
                return Ok(Some(bounds_node(&Basic::negative_one(), &Basic::one())));
            }
            Ok(None)
        }
        Function::Floor | Function::Ceiling | Function::Frac => rounded(f, b),
        Function::Acot | Function::Coth => {
            // decreasing on each side of 0, with a jump or a pole there
            if is_true(min, Predicate::extended_positive) || is_true(max, Predicate::extended_negative) {
                monotone(f, b, false)
            } else {
                Ok(None)
            }
        }
        Function::Atan | Function::Sinh | Function::Tanh | Function::Asinh | Function::Erf => monotone(f, b, true),
        Function::Erfc => monotone(f, b, false),
        Function::Cosh => {
            let size: Basic = ab_abs(b)?;
            if is_bounds(&size) {
                monotone(f, &size, true)
            } else {
                Ok(None)
            }
        }
        Function::Asin | Function::Atanh if within(b, Some(-1), Some(1))? => monotone(f, b, true),
        Function::Acos if within(b, Some(-1), Some(1))? => monotone(f, b, false),
        Function::Acosh if within(b, Some(1), None)? => monotone(f, b, true),
        _ => Ok(None),
    }
}

/// [`function_of_bounds`] when an argument is accumulation bounds, `None`
/// otherwise: the first step of the evaluation of a function
/// (`DefinedFunction.apply`; not SymPy's, which keeps
/// `Abs(AccumBounds(-1, 1))`, the limit of `Abs(sin(x))` at `oo`).
pub fn over_bounds(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    if args.iter().any(is_bounds) {
        return function_of_bounds(f, args);
    }
    Ok(None)
}
