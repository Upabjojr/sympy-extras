//! The exponential, the sine and the cosine of a real number in fixed-point
//! arithmetic, as mpmath computes them (`libmp/libelefun.py`): the argument
//! is reduced by a multiple of `log(2)` or `pi/2`, halved a few times, and
//! the Taylor series is summed on integers. At the precisions of the
//! numerical checks (90 to 400 bits) this takes some microseconds, where
//! dashu's functions, rounded correctly by intervals, take hundreds: the
//! check of `Integral(sin(x)/x, (x, 0, oo))` took five times as long as
//! Python's and exhausted the time limit of the cases of the parameters.
//!
//! The values have a relative error below `2**-prec`. `None` leaves the
//! argument to dashu: an extreme magnitude.

use std::cell::RefCell;

use super::evalf::{real_int, Real};
use crate::numbers::{bits, is_negative, Int};

/// The bits beyond the precision asked for: the rounding of the terms and
/// the doubling of the error with each halving of the argument.
const GUARD: usize = 40;

/// The halvings of the argument before the series.
const HALVINGS: usize = 7;

/// The magnitude (binary logarithm) beyond which an argument is left to
/// dashu.
const REACH: i64 = 200;

thread_local! {
    /// `pi/2` and `log(2)` in fixed point, each with its number of bits.
    static CONSTANTS: RefCell<[(Int, usize); 2]> = const { RefCell::new([(Int::ZERO, 0), (Int::ZERO, 0)]) };
}

/// The constant of the index `which` (`pi/2`, `log(2)`) with `q` bits after
/// the point.
fn constant(which: usize, q: usize) -> Int {
    let known: Option<Int> = CONSTANTS.with(|c| {
        let c = c.borrow();
        (c[which].1 >= q).then(|| &c[which].0 >> (c[which].1 - q))
    });
    if let Some(value) = known {
        return value;
    }
    let digits: usize = q + 200;
    let value: Real = if which == 0 {
        Real::pi(digits + GUARD) / real_int(&Int::from(2), digits + GUARD)
    } else {
        real_int(&Int::from(2), digits + GUARD).ln()
    };
    let fixed: Int = to_fixed(&value, digits);
    let result: Int = &fixed >> (digits - q);
    CONSTANTS.with(|c| c.borrow_mut()[which] = (fixed, digits));
    result
}

/// `floor(x*2**q)`.
fn to_fixed(x: &Real, q: usize) -> Int {
    let shift: isize = x.repr().exponent() + q as isize;
    if shift >= 0 {
        x.repr().significand() << shift as usize
    } else {
        x.repr().significand() >> shift.unsigned_abs()
    }
}

fn from_fixed(n: Int, exponent: isize, prec: usize) -> Real {
    Real::from_parts(n, exponent).with_precision(prec).value()
}

/// `floor(log2(|x|)) + 1`; `None` for zero, an infinity and beyond
/// [`REACH`].
fn magnitude(x: &Real) -> Option<i64> {
    if !x.repr().is_finite() || x.repr().significand() == &Int::ZERO {
        return None;
    }
    let found: i64 = bits(x.repr().significand()) as i64 + x.repr().exponent() as i64;
    (found.abs() <= REACH).then_some(found)
}

/// `exp(x)` at `prec` bits.
pub fn exp(x: &Real, prec: usize) -> Option<Real> {
    let above: usize = magnitude(x)?.max(0) as usize;
    if above > 45 {
        return None;
    }
    let q: usize = prec + GUARD;
    let wide: usize = q + above + 4;
    let (argument, log2): (Int, Int) = (to_fixed(x, wide), constant(1, wide));
    let mut n: Int = &argument / &log2;
    if is_negative(&argument) {
        n -= Int::ONE;
    }
    let r: Int = (argument - &n * log2) >> (wide - q + HALVINGS);
    let one: Int = Int::ONE << q;
    let mut term: Int = r.clone();
    let mut sum: Int = one + &r;
    let mut k: u32 = 2;
    while term != Int::ZERO && term != -Int::ONE {
        term = ((term * &r) >> q) / Int::from(k);
        sum += &term;
        k += 1;
    }
    for _ in 0..HALVINGS {
        sum = (&sum * &sum) >> q;
    }
    Some(from_fixed(sum, isize::try_from(n).ok()? - q as isize, prec))
}

/// `(sin(x), cos(x))` at `prec` bits, both with small relative errors.
pub fn sin_cos(x: &Real, prec: usize) -> Option<(Real, Real)> {
    let size: i64 = magnitude(x)?;
    let above: usize = size.max(0) as usize;
    let mut q: usize = prec + GUARD + (-size).max(0) as usize;
    loop {
        let wide: usize = q + above + 4;
        let (argument, quarter): (Int, Int) = (to_fixed(x, wide), constant(0, wide));
        // the nearest multiple of pi/2
        let shifted: Int = &argument + (&quarter >> 1usize);
        let mut n: Int = &shifted / &quarter;
        if is_negative(&shifted) {
            n -= Int::ONE;
        }
        let r: Int = (argument - &n * quarter) >> (wide - q + HALVINGS);
        let square: Int = (&r * &r) >> q;
        let one: Int = Int::ONE << q;
        let (mut s, mut c): (Int, Int) = (r.clone(), one.clone());
        let (mut odd, mut even): (Int, Int) = (r, one.clone());
        let mut k: u32 = 1;
        while even != Int::ZERO && even != -Int::ONE {
            even = -((even * &square) >> q) / Int::from(k * (k + 1));
            odd = -((odd * &square) >> q) / Int::from((k + 1) * (k + 2));
            c += &even;
            s += &odd;
            k += 2;
        }
        for _ in 0..HALVINGS {
            let doubled: Int = (&s * &c) >> (q - 1);
            c = &one - ((&s * &s) >> (q - 1));
            s = doubled;
        }
        // next to a multiple of pi/2 one of the two has lost its leading bits
        let lost: usize = (q + 1).saturating_sub(bits(&s).min(bits(&c)) as usize);
        let kept: usize = q.saturating_sub(lost);
        if kept < prec + GUARD - 20 {
            if lost > q.saturating_sub(4) && q > 40 * (prec + GUARD) {
                return None;
            }
            q += prec + GUARD - kept;
            continue;
        }
        let quadrant: Int = ((n % Int::from(4)) + Int::from(4)) % Int::from(4);
        let (sine, cosine): (Int, Int) = if quadrant == Int::ZERO {
            (s, c)
        } else if quadrant == Int::ONE {
            (c, -s)
        } else if quadrant == Int::from(2) {
            (-s, -c)
        } else {
            (-c, s)
        };
        return Some((
            from_fixed(sine, -(q as isize), prec),
            from_fixed(cosine, -(q as isize), prec),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `|a - b| <= 2**-prec*|b|`.
    fn close(a: &Real, b: &Real, prec: usize) -> bool {
        let difference: Real = a - b;
        let abs = |r: &Real| -> Real {
            if *r < Real::ZERO {
                -r.clone()
            } else {
                r.clone()
            }
        };
        abs(&difference) * real_int(&(Int::ONE << prec), prec) <= abs(b)
    }

    #[test]
    fn against_dashu() {
        for prec in [53usize, 90, 340, 700] {
            let high: usize = prec + 60;
            let mut points: Vec<Real> = Vec::new();
            for (p, q) in [
                (1i64, 3i64),
                (-1, 3),
                (22, 7),
                (-355, 113),
                (1, 1),
                (-7, 2),
                (1_000_003, 7),
                (-12_345, 11),
                (1, 1 << 40),
                (-3, 1 << 50),
            ] {
                points.push(real_int(&Int::from(p), high) / real_int(&Int::from(q), high));
            }
            // next to the zeros of the sine and of the cosine
            for k in [1i64, 2, -3, 1000] {
                points.push(
                    (Real::pi(high) * real_int(&Int::from(k), high) / real_int(&Int::from(2), high))
                        .with_precision(prec)
                        .value(),
                );
            }
            for x in points {
                let exact: Real = x.clone().with_precision(high).value();
                let (s, c) = sin_cos(&x, prec).unwrap();
                assert!(close(&s, &exact.sin(), prec - 1), "sin {x} at {prec}");
                assert!(close(&c, &exact.cos(), prec - 1), "cos {x} at {prec}");
                assert!(
                    close(&exp(&x, prec).unwrap(), &exact.exp(), prec - 1),
                    "exp {x} at {prec}"
                );
            }
        }
    }

    #[test]
    fn extreme_arguments_are_left_to_dashu() {
        assert!(sin_cos(&Real::ZERO, 90).is_none() && exp(&Real::ZERO, 90).is_none());
        let huge: Real = real_int(&(Int::ONE << 300usize), 90);
        assert!(sin_cos(&huge, 90).is_none() && exp(&huge, 90).is_none());
    }
}
