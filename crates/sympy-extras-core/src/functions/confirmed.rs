//! Port of `sympy_extras/functions/_confirmed.py`: values of numerical rules
//! confirmed at a higher precision.
//!
//! A rule called at the working precision returns a value which it believes
//! right to that precision; some are not, for some arguments (mpmath's
//! `zeta(20, 20j)` is wrong from the 7th digit, its `ellipe(1 + 1e-25j)` has no
//! right digit, its `fresnels(10**20)` does not raise its precision for the
//! reduction of `pi*x**2/2`, sympy/sympy#32168 EC8, EC13, EC14). [`confirmed`]
//! evaluates the rule at the working precision, then at twice the precision,
//! and so on until two values agree: the value of the numbers given, which a
//! higher precision does not change (the precision of the arguments is the
//! business of [`crate::core::evalf::evalf`]).
//!
//! [`record_lost_bits`] tells [`crate::core::evalf::evalf`] that a value has
//! lost bits with respect to its arguments (a function with a large condition
//! number there: `fresnels` at a large argument), as a cancelling sum does, so
//! that the arguments are evaluated again at a higher precision.

use crate::core::evalf::{complex, parts, Complex, Real};

/// The bits, under the precision of the evaluation, below which a part of a
/// value, relative to its modulus, is the rounding error of a part which is
/// zero (`_NOISE_BITS`).
const NOISE_BITS: i64 = 16;

/// The most evaluations of [`confirmed`] after the first (`_DOUBLINGS`).
const DOUBLINGS: usize = 5;

fn is_null(x: &Real) -> bool {
    x.repr().is_finite() && x.repr().significand().is_zero()
}

fn magnitude(x: &Real) -> Real {
    if *x < Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

/// `x*2**n` of a finite number.
fn shifted(x: &Real, n: i64) -> Real {
    if is_null(x) || !x.repr().is_finite() {
        return x.clone();
    }
    Real::from_parts(x.repr().significand().clone(), x.repr().exponent() + n as isize)
}

/// `z`, computed at `prec` bits, with a part below its rounding error
/// (relative to the modulus) put to zero (`_cleaned`).
fn cleaned(z: Complex, prec: usize) -> Complex {
    let (re, im) = parts(&z);
    if !(re.repr().is_finite() && im.repr().is_finite()) || (is_null(&re) && is_null(&im)) {
        return z;
    }
    let size: Real = (&re * &re + &im * &im).sqrt();
    let floor: Real = shifted(&size, NOISE_BITS - prec as i64);
    let kept = |x: Real| -> Real {
        if magnitude(&x) > floor {
            x
        } else {
            Real::ZERO.with_precision(prec).value()
        }
    };
    complex(kept(re), kept(im))
}

/// Whether each part of `a` and `b` agrees to `bits` bits relative to the part
/// (a part zero in both agrees) (`_agree`).
fn agree(a: &Complex, b: &Complex, bits: usize) -> bool {
    let (x, y) = (parts(a), parts(b));
    for (u, v) in [(x.0, y.0), (x.1, y.1)] {
        if u == v {
            continue;
        }
        if !(u.repr().is_finite() && v.repr().is_finite()) {
            return false;
        }
        let difference: Real = magnitude(&(&u - &v));
        if is_null(&v) || difference > shifted(&magnitude(&v), -(bits as i64)) {
            return false;
        }
    }
    true
}

/// The value of `compute(p)` (a rule of numbers given, at `p` bits) right to
/// `prec` bits: evaluated at `prec + extra` bits, then at twice the precision
/// until two values agree, each part to `prec` bits relative to itself (a part
/// below the rounding error of the modulus at the higher precision is taken for
/// zero). `None` when no two values agree, or when the rule has no value
/// (`confirmed`).
pub fn confirmed(prec: usize, extra: usize, compute: impl Fn(usize) -> Option<Complex>) -> Option<Complex> {
    let mut working: usize = prec + extra;
    let mut previous: Complex = cleaned(compute(working)?, working);
    for _ in 0..DOUBLINGS {
        working *= 2;
        let value: Complex = cleaned(compute(working)?, working);
        if agree(&previous, &value, prec) {
            return Some(value);
        }
        previous = value;
    }
    None
}

/// Record for [`crate::core::evalf::evalf`] that the value being computed has
/// lost `bits` bits with respect to the precision of its arguments, as a sum of
/// two terms `2**bits` times larger than it would: the arguments are evaluated
/// again at a precision raised by as many bits (`record_lost_bits`).
pub fn record_lost_bits(bits: i64) {
    if bits > 0 {
        crate::core::evalf::record_lost_bits(bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::evalf::complex_real;

    fn real(n: i64, prec: usize) -> Real {
        Real::from(n).with_precision(prec).value()
    }

    /// A rule which is right only from 200 bits on is asked until then.
    #[test]
    fn a_rule_wrong_at_a_low_precision_is_confirmed() {
        let rule = |p: usize| Some(complex_real(real(if p < 200 { p as i64 } else { 7 }, p), p));
        let (re, im) = parts(&confirmed(53, 0, rule).expect("two values agree"));
        assert!(re == real(7, 53) && is_null(&im));
        let never = |p: usize| Some(complex_real(real(p as i64, p), p));
        assert!(confirmed(53, 0, never).is_none());
    }
}
