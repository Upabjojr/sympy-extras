//! Port of the numerical evaluation of `sympy_extras/core/evalf.py` used by
//! the assumptions: `numeric_value`, the value of a numerical expression as
//! a complex number at a working precision (bits), Python's `mpmath.mpc`
//! under `workprec`, and [`evalf`], [`value_to`]: the values right to the
//! digits asked, confirmed at higher precisions.
//!
//! The numbers are `dashu-cmplx` complex numbers of `dashu-float` binary
//! floats. As in `mpmath`, the results are computed at the working
//! precision with a few guard bits and are not correctly rounded; the
//! callers compare them with thresholds. `z**w` is `exp(w ln z)` (integer
//! exponents by repeated squaring): `dashu-cmplx` 0.6.2's own `powf` does not
//! return when the exact result has a zero part (`(-1)**(1/2)`).
//!
//! The constants which `dashu-float` does not have are computed here: Euler's
//! `EulerGamma` by Brent and McMillan's algorithm, `Catalan` by Ramanujan's
//! series, `GoldenRatio` and `TribonacciConstant` by their radicals.
//!
//! References
//! ==========
//!
//! 1. R. P. Brent, E. M. McMillan, *Some new algorithms for high-precision
//!    computation of Euler's constant*, Mathematics of Computation 34 (1980),
//!    305-312 (algorithm B1).
//! 2. B. C. Berndt, *Ramanujan's Notebooks*, Part I, Springer, 1985, p. 289
//!    (the series of Catalan's constant).

use dashu_cmplx::CBig;
use dashu_float::round::mode::HalfEven;
use dashu_float::FBig;

use std::cell::Cell;
use std::collections::HashMap;

use crate::error::{PolyError, PolyResult};
use crate::numbers::*;

use super::basic::{Basic, Function, Head};
use super::power::floor_rat;

/// A binary float.
pub type Real = FBig<HalfEven, 2>;

/// A complex number of two binary floats.
pub type Complex = CBig<HalfEven, 2>;

/// Guard bits of the intermediate computations.
const GUARD: usize = 20;

/// An integer as a float of the given precision.
pub fn real_int(n: &Int, prec: usize) -> Real {
    Real::from(n.clone()).with_precision(prec).value()
}

/// A rational as a float of the given precision.
pub fn real_rat(r: &Rat, prec: usize) -> Real {
    real_int(r.numerator(), prec + GUARD) / real_int(&denom(r), prec + GUARD)
}

pub fn complex(re: Real, im: Real) -> Complex {
    Complex::from_parts(re, im)
}

fn real_zero(prec: usize) -> Real {
    Real::ZERO.with_precision(prec).value()
}

pub fn complex_real(re: Real, prec: usize) -> Complex {
    complex(re, real_zero(prec))
}

/// Euler's constant by Brent and McMillan's algorithm B1: with `n` about
/// `prec ln 2 / 4`, `gamma = U/V - O(e^(-4n))` for the sums of `A_k` and `B_k`.
pub fn euler_gamma(prec: usize) -> Real {
    let wp: usize = prec + GUARD + 10;
    let n: u64 = (prec as u64 * 7) / 40 + 2; // prec ln 2 / 4, with margin
    let nn: Real = real_int(&Int::from(n * n), wp);
    let ln_n: Real = real_int(&Int::from(n), wp).ln();
    let mut a: Real = -ln_n;
    let mut b: Real = real_int(&Int::ONE, wp);
    let mut u: Real = a.clone();
    let mut v: Real = b.clone();
    let steps: u64 = 4 * n + 10; // the terms decay past k = alpha n with alpha = 3.59...
    for k in 1..=steps {
        let kk: Real = real_int(&Int::from(k), wp);
        b = &b * &nn / (&kk * &kk);
        a = (&a * &nn / &kk + &b) / &kk;
        u = &u + &a;
        v = &v + &b;
    }
    (u / v).with_precision(prec).value()
}

/// Catalan's constant by Ramanujan's series `G = pi/8 ln(2 + sqrt(3)) + 3/8
/// sum_{k >= 0} 1/((2k + 1)**2 binomial(2k, k))`.
pub fn catalan(prec: usize) -> Real {
    let wp: usize = prec + GUARD + 10;
    let one: Real = real_int(&Int::ONE, wp);
    let mut total: Real = real_zero(wp);
    let mut binomial: Int = Int::ONE; // binomial(2k, k)
    let mut k: u64 = 0;
    loop {
        let odd: Int = Int::from(2 * k + 1);
        let denominator: Int = &odd * &odd * &binomial;
        // the terms below 2**(-wp) are negligible
        if bits(&denominator) > wp as u64 + 2 {
            break;
        }
        let term: Real = &one / real_int(&denominator, wp);
        total = &total + &term;
        k += 1;
        // binomial(2k, k) = binomial(2k - 2, k - 1) (2k)(2k - 1)/k**2
        binomial = binomial * Int::from((2 * k) * (2 * k - 1)) / Int::from(k * k);
    }
    let three: Real = real_int(&Int::from(3u8), wp);
    let eight: Real = real_int(&Int::from(8u8), wp);
    let log_term: Real = (real_int(&Int::from(2u8), wp) + three.clone().sqrt()).ln();
    (Real::pi(wp) / &eight * log_term + &three / &eight * total)
        .with_precision(prec)
        .value()
}

/// `(1 + sqrt(5))/2`.
pub fn golden_ratio(prec: usize) -> Real {
    let wp: usize = prec + GUARD;
    ((real_int(&Int::ONE, wp) + real_int(&Int::from(5u8), wp).sqrt()) / real_int(&Int::from(2u8), wp))
        .with_precision(prec)
        .value()
}

/// `(1 + cbrt(19 + 3 sqrt(33)) + cbrt(19 - 3 sqrt(33)))/3`.
pub fn tribonacci_constant(prec: usize) -> Real {
    let wp: usize = prec + GUARD;
    let s: Real = real_int(&Int::from(33u8), wp).sqrt();
    let three: Real = real_int(&Int::from(3u8), wp);
    let nineteen: Real = real_int(&Int::from(19u8), wp);
    let a: Real = (&nineteen + &three * &s).nth_root(3);
    let b: Real = (&nineteen - &three * &s).nth_root(3);
    ((real_int(&Int::ONE, wp) + a + b) / three).with_precision(prec).value()
}

fn is_zero(z: &Complex) -> bool {
    z.is_zero()
}

/// The real and the imaginary part.
pub fn parts(z: &Complex) -> (Real, Real) {
    z.clone().into_parts()
}

/// The principal square root from the parts (mpmath's `mpc_sqrt`: exact
/// on the real axis).
pub fn complex_sqrt(z: &Complex, prec: usize) -> Complex {
    let (a, b) = parts(z);
    let zero: Real = real_zero(prec);
    if b.repr().significand().is_zero() {
        if a >= Real::ZERO {
            return complex(a.sqrt(), zero);
        }
        return complex(zero, (-a).sqrt());
    }
    let two: Real = real_int(&Int::from(2u8), prec);
    let modulus: Real = (&a * &a + &b * &b).sqrt();
    // the larger half from the modulus, the other as b/(2 x): no
    // cancellation of |z| - |a| for a small imaginary part (mpmath's way)
    if a >= Real::ZERO {
        let x: Real = ((&modulus + &a) / &two).sqrt();
        let y: Real = &b / &(&two * &x);
        return complex(x, y);
    }
    let t: Real = ((&modulus - &a) / &two).sqrt();
    let x: Real = abs_of(&b) / (&two * &t);
    complex(x, if b < Real::ZERO { -t } else { t })
}

fn abs_of(r: &Real) -> Real {
    if *r < Real::ZERO {
        -r.clone()
    } else {
        r.clone()
    }
}

/// `z**w` on the principal branch: repeated squaring for an integer `w`,
/// the square root to an integer power for a half-integer (mpmath's
/// `mpc_pow_mpf`), `exp(w ln z)` otherwise (`z` nonzero).
pub(crate) fn power(z: &Complex, w: &Basic, wz: &Complex, prec: usize) -> Option<Complex> {
    if let Some(r) = w.as_rational() {
        if denom(r) == Int::from(2u8) && bits(&numer(r)) <= 62 {
            let n: Int = numer(r);
            let root: Complex = complex_sqrt(z, prec);
            if is_negative(&n) {
                let one: Complex = complex_real(real_int(&Int::ONE, prec), prec);
                return Some(&one / &root.powi(-n));
            }
            return Some(root.powi(n));
        }
        if r.is_int() {
            let n: Int = numer(r);
            if bits(&n) > 62 {
                // beyond the exponents of dashu's floats unless |z| is next to 1
                let (re, im) = parts(z);
                let unit: bool = im.repr().significand().is_zero()
                    && (re == real_int(&Int::ONE, prec) || re == real_int(&-Int::ONE, prec));
                let odd: bool = bit(&n, 0);
                if !unit {
                    return power_next_to_one(z, &n, odd, prec);
                }
                let sign: Int = if odd && re < Real::ZERO { -Int::ONE } else { Int::ONE };
                return Some(complex_real(real_int(&sign, prec + GUARD), prec + GUARD));
            }
            if n.is_zero() {
                // dashu's powi(0) is a one of unlimited precision, on which
                // later operations panic
                return Some(complex_real(real_int(&Int::ONE, prec + GUARD), prec + GUARD));
            }
            if is_negative(&n) {
                let one: Complex = complex_real(real_int(&Int::ONE, prec + GUARD), prec + GUARD);
                return Some(&one / &z.powi(-n));
            }
            return Some(z.powi(n));
        }
    }
    Some((wz * &normalised(z.clone(), prec + GUARD).ln()).exp())
}

/// `z**n = exp(n*log(z))` of an integer `n` of more bits than dashu's exponents
/// have, for a `z` so near the unit circle that the value has a representation
/// (`(1 + 10**-20)**(10**20)` is `2.718...`); `None` elsewhere. The logarithm
/// has the bits of `n` more: the product loses them.
fn power_next_to_one(z: &Complex, n: &Int, odd: bool, prec: usize) -> Option<Complex> {
    /// The largest exponent of 2 of the real part of `n*log(z)`.
    const LARGEST: i64 = 60;
    let wp: usize = prec + GUARD + bits(n) as usize;
    let (re, im) = parts(z);
    let negative: bool = is_null(&im) && re < Real::ZERO;
    let base: Complex = complex(
        (if negative { -re } else { re }).with_precision(wp).value(),
        im.with_precision(wp).value(),
    );
    let exponent: Complex = &complex_real(real_int(n, wp), wp) * &normalised(base, wp).ln();
    let size: Real = parts(&exponent).0;
    if !size.repr().is_finite() || (!is_null(&size) && exponent_of(&size) > LARGEST) {
        return None;
    }
    let value: Complex = exponent.exp();
    Some(if negative && odd { -value } else { value })
}

/// `tan(x + I*y) = (sin(2*x) + I*sinh(2*y))/(cos(2*x) + cosh(2*y))` and
/// `cot(x + I*y) = (sin(2*x) - I*sinh(2*y))/(cosh(2*y) - cos(2*x))`: the
/// small part of the value far from the real axis has its bits too, which
/// the quotient of the exponentials rounds away. `None` for a real or an
/// imaginary argument.
fn tangent_by_parts(z: &Complex, inverse: bool, wp: usize) -> Option<Complex> {
    let (x, y) = parts(z);
    if is_null(&x) || is_null(&y) {
        return None;
    }
    let zero: Real = real_zero(wp);
    let two: Real = real_int(&Int::from(2u8), wp);
    let wave: Complex = complex(zero.clone(), &two * &x).exp();
    let (cos, sin) = parts(&wave);
    let up: Real = parts(&complex(&two * &y, zero.clone()).exp()).0;
    let down: Real = parts(&complex(-(&two * &y), zero.clone()).exp()).0;
    let (cosh, sinh): (Real, Real) = ((&up + &down) / &two, (&up - &down) / &two);
    let denominator: Real = if inverse { &cosh - &cos } else { &cosh + &cos };
    if is_null(&denominator) {
        return None;
    }
    let sinh: Real = if inverse { -sinh } else { sinh };
    Some(complex(sin / &denominator, sinh / &denominator))
}

/// `exp(z)` at `wp` bits: in fixed point, by dashu for the arguments of an
/// extreme magnitude.
fn exponential(z: &Complex, wp: usize) -> Complex {
    let (re, im) = parts(z);
    let size: Option<Real> = if is_null(&re) {
        Some(real_int(&Int::ONE, wp))
    } else {
        super::fixed_point::exp(&re, wp)
    };
    let turn: Option<(Real, Real)> = if is_null(&im) {
        Some((real_zero(wp), real_int(&Int::ONE, wp)))
    } else {
        super::fixed_point::sin_cos(&im, wp)
    };
    match (size, turn) {
        (Some(size), Some((s, c))) => complex(&size * c, &size * s),
        _ => z.exp(),
    }
}

/// `z` as mpmath's numbers are: without negative zeros and of a limited
/// precision, `prec` at least where dashu gives an unlimited one.
///
/// The quotient of a real number by a negative one has the imaginary part
/// `-0`, for which dashu's logarithm takes the side below its cut (the bug:
/// `(1/(cos(1) - 1))**(1/3)` was the conjugate of its value), and `exp(0)` is a
/// one of unlimited precision, on which the logarithm panics (the bug:
/// `(cos(0)**a)**(1/a)` at a number `a`).
fn normalised(z: Complex, prec: usize) -> Complex {
    let (a, b) = parts(&z);
    let unlimited: bool = a.precision() == 0 && b.precision() == 0;
    if !unlimited && !a.repr().is_neg_zero() && !b.repr().is_neg_zero() {
        return z;
    }
    let part = |x: Real| -> Real {
        let limited: Real = if unlimited && x.repr().is_finite() {
            x.with_precision(prec).value()
        } else {
            x
        };
        if limited.repr().is_neg_zero() {
            real_zero(limited.precision().max(1))
        } else {
            limited
        }
    };
    complex(part(a), part(b))
}

/// The value of a numerical expression at the working precision `prec`
/// (bits), `None` when `e` contains a symbol or something not evaluable (an
/// infinity, `nan`; the function classes until they are ported).
pub fn numeric_value(e: &Basic, prec: usize) -> Option<Complex> {
    let value: Option<Complex> = if !STATE.get().refine {
        node_value(e, prec)
    } else {
        match e.head() {
            // (the sums and products of refined values)
            Head::Add | Head::Mul => node_value(e, prec),
            Head::Pow if moderate_exponent(&e.args()[1]) || !refinable(e.args()) => node_value(e, prec),
            Head::Pow => refined(e, prec),
            // the rules on the node itself (periodic_argument of a polar
            // number, the integer part)
            Head::Function(f) if has_a_rule_of_its_own(*f) => without_refinement(|| node_value(e, prec)),
            Head::Function(_) if refinable(e.args()) => refined(e, prec),
            Head::Function(_) => node_value(e, prec),
            _ => without_refinement(|| node_value(e, prec)),
        }
    };
    value.map(|z| normalised(z, prec + GUARD))
}

/// Whether the numerical value of `f` is a rule on the node, not a function of
/// the values of its arguments (`_numeric_node`).
fn has_a_rule_of_its_own(f: Function) -> bool {
    matches!(
        f,
        Function::ExpPolar
            | Function::PolarLift
            | Function::PeriodicArgument
            | Function::PrincipalBranch
            | Function::Floor
            | Function::Ceiling
            | Function::AiryAis
            | Function::AiryBis
            | Function::QPochhammer
    )
}

/// The flag [`EvaluationState::refine`] put back when an evaluation is left,
/// by the unwinding of a time limit too.
struct OuterRefine(bool);

impl OuterRefine {
    /// Turn the refinement off until the guard is dropped.
    fn off() -> OuterRefine {
        let mut state: EvaluationState = STATE.get();
        let outer: bool = state.refine;
        state.refine = false;
        STATE.set(state);
        OuterRefine(outer)
    }
}

impl Drop for OuterRefine {
    fn drop(&mut self) {
        let mut state: EvaluationState = STATE.get();
        state.refine = self.0;
        STATE.set(state);
    }
}

/// `compute()` with [`EvaluationState::refine`] off: the rules of the
/// functions which evaluate parts of their arguments (a sum's terms,
/// `erfc(x) - erfc(y)`) are not refined part by part (`_without_refinement`).
fn without_refinement<T>(compute: impl FnOnce() -> T) -> T {
    let _off = OuterRefine::off();
    compute()
}

/// `compute()` and the largest number of bits which the sums inside it have
/// lost ([`record_cancellation`], added to the count of the evaluation around)
/// (`_with_losses`).
fn with_losses<T>(compute: impl FnOnce() -> T) -> (T, i64) {
    let _outer = OuterCounts(STATE.get());
    reset_counts();
    let value: T = compute();
    (value, STATE.get().bits)
}

/// Whether the arguments of a node are made of numbers, constants, sums,
/// products, powers and elementary functions, whose values at a higher
/// precision cost little ([`bits_lost_by`]) (`_refinable`).
fn refinable(operands: &[Basic]) -> bool {
    operands
        .iter()
        .all(|a| super::expr::is_expr(a) && bits_lost_by(a).is_some())
}

/// Whether `value` is the exact value of the argument `a`: `0` (an exact
/// zero, or a sum which is 0 by [`EvaluationState::flush`]), `I`, or a number
/// which the working precision holds exactly (`_exact_operand`).
fn exact_operand(a: &Basic, value: &Complex) -> bool {
    if is_zero(value) || matches!(a.head(), Head::ImaginaryUnit) {
        return true;
    }
    let (re, im) = parts(value);
    if !is_null(&im) || !re.repr().is_finite() {
        return false;
    }
    a.exact_value()
        .is_some_and(|exact| crate::assumptions::ivarith::real_to_rat(&re) == *exact)
}

/// The value of a function or a power `e` at `prec` bits, confirmed by its
/// values computed at a higher precision from its arguments evaluated at that
/// precision: a function evaluated at the working precision, its arguments
/// rounded to it, can be wrong by more than their rounding error.
/// `gamma(-10 + 10**-12)` had 9 right digits of 15, `besselj(0, 10**10 + 1/3)`
/// 11, `zeta(1 + 10**-20)` and `airyai(-10**22 - 1/7)` none (sympy/sympy#32168
/// EA2).
///
/// The arguments and the function are evaluated again with the bits before the
/// point of the arguments, those after the point which tell a number given from
/// the integer next to it (`1 - 10**-200` is 1 to 664 bits) and `max(prec, 64)`
/// more bits, then with twice as many more, until two values agree to `prec -
/// 10` bits. Two zeros agree at arguments which have changed
/// (`RisingFactorial(-26, -19/3)`, whose `gamma(-26)` in the denominator makes
/// it 0 at every value of the second argument), or at the same arguments at
/// precisions far apart (no number given whose rounding is that argument), not
/// at the same arguments otherwise (`acos(1 - 10**-40)` rounds its argument to
/// 1). A value which never agrees is no value. Arguments which, or a rule of
/// the function which, lost more than a few bits to a cancellation keep the
/// first value: the evaluation around raises the precision. Arguments held
/// exactly need no second value (`_refined`; the arguments are evaluated inside
/// the rule of the function here, at the precision it asks for).
fn refined(e: &Basic, prec: usize) -> Option<Complex> {
    let operands: &[Basic] = e.args();
    let _off = OuterRefine::off();
    let values_at = |p: usize| -> Option<Vec<Complex>> { operands.iter().map(|a| numeric_value(a, p)).collect() };
    let ((coarse, first), lost) = with_losses(|| (values_at(prec), node_value(e, prec)));
    let coarse: Vec<Complex> = coarse?;
    if !e.is_pow() && coarse.iter().any(beyond_reach) {
        return None;
    }
    if lost > (GUARD / 2) as i64 || operands.iter().zip(&coarse).all(|(a, v)| exact_operand(a, v)) {
        return first;
    }
    let resolution: i64 = operands.iter().map(resolution_of).max().unwrap_or(0);
    if resolution > RESOLUTION_BITS {
        return None;
    }
    let mut reduction: i64 = 0;
    for v in &coarse {
        let (re, im) = parts(v);
        for part in [re, im] {
            if part.repr().is_finite() && !is_null(&part) {
                reduction = reduction.max(exponent_of(&part).min(ARGUMENT_EXPONENT_BITS));
            }
        }
    }
    let (mut best, mut previous) = (first, coarse);
    let smallest: usize = prec.max(64);
    let mut extra: usize = smallest;
    // (the sums lost in these evaluations are not those of the evaluation around)
    let outer: EvaluationState = STATE.get();
    let _counts = ExactCounts(outer);
    for _ in 0..=DOUBLINGS {
        let finer: usize = prec + extra + (reduction + resolution) as usize;
        let known: Vec<Complex> = values_at(finer)?;
        if known.iter().any(beyond_reach) {
            return None;
        }
        let again: Option<Complex> = node_value(e, finer);
        if let (Some(a), Some(b)) = (&again, &best) {
            if is_zero(a) && is_zero(b) {
                let changed: bool = operands
                    .iter()
                    .zip(known.iter().zip(&previous))
                    .all(|(x, (v, w))| exact_operand(x, v) || v != w);
                if changed || (known == previous && extra >= 4 * smallest) {
                    return again;
                }
            } else if agree(b, a, prec.saturating_sub(GUARD / 2)) {
                return again;
            }
        }
        best = again;
        previous = known;
        extra *= 2;
    }
    None
}

/// The counts of the evaluation around put back as they were.
struct ExactCounts(EvaluationState);

impl Drop for ExactCounts {
    fn drop(&mut self) {
        let mut state: EvaluationState = STATE.get();
        (state.bits, state.top) = (self.0.bits, self.0.top);
        STATE.set(state);
    }
}

/// The most bits which [`refined`] adds to tell a number given from the
/// integer next to it ([`resolution_of`]): `gamma(-10 + 10**-300)` takes 1 s at
/// 1100 bits in mpmath, `gamma(-10 + 10**-1000)` 12 s; beyond it the function
/// has no value (`_RESOLUTION_BITS`).
const RESOLUTION_BITS: i64 = 1 << 10;

/// The bits after the point which tell the number `a` from the integer next to
/// it, where a function can have a pole, a zero or a branch point (`1 -
/// 10**-200`, 1 to 664 bits, needs 665; `1/3` 2), 0 for another argument and a
/// number next to 0 (held with all its bits by a float) (`_resolution`).
fn resolution_of(a: &Basic) -> i64 {
    let Some(exact) = a.exact_value() else {
        return 0;
    };
    let nearest: Int = round_half_even(exact);
    let distance: Rat = magnitude_of(&(exact - rat_from_int(&nearest)));
    if nearest.is_zero() || distance.is_zero() {
        return 0;
    }
    (bits(&denom(&distance)) as i64 - bits(&numer(&distance)) as i64).max(0)
}

/// The bits within the working precision which a sum must keep not to be taken
/// for 0 by [`EvaluationState::flush`] (`_FLUSH_BITS`).
const FLUSH_BITS: i64 = (GUARD / 2) as i64;

/// `total`, the sum of `terms` at `prec` bits, with a part (real or imaginary)
/// which has kept fewer than [`FLUSH_BITS`] of the bits of its terms put to 0:
/// a rounding error, the value of a sum which is 0 (sympy/sympy#32168 EA5)
/// (`_flushed`).
fn flushed(terms: &[Complex], total: &Complex, prec: usize) -> Complex {
    let split: Vec<(Real, Real)> = terms.iter().map(parts).collect();
    let whole: (Real, Real) = parts(total);
    let kept = |real: bool, value: Real| -> Real {
        let exponents: Vec<i64> = split
            .iter()
            .map(|(a, b)| if real { a } else { b })
            .filter(|t| !is_null(t) && t.repr().is_finite())
            .map(exponent_of)
            .collect();
        match exponents.iter().max() {
            Some(top)
                if exponents.len() >= 2
                    && !is_null(&value)
                    && value.repr().is_finite()
                    && top - exponent_of(&value) >= prec as i64 - FLUSH_BITS =>
            {
                real_zero(prec + GUARD)
            }
            _ => value,
        }
    };
    complex(kept(true, whole.0), kept(false, whole.1))
}

/// The value of [`numeric_value`], as the rule of the class gives it.
fn node_value(e: &Basic, prec: usize) -> Option<Complex> {
    let wp: usize = prec + GUARD;
    let real = |x: Real| -> Option<Complex> { Some(complex_real(x, wp)) };
    // a polar argument, beyond the principal sheet of the logarithm
    if let Some(value) = crate::functions::special::sheets::sheet_value(e, prec) {
        return Some(value);
    }
    // erfinv and erfcinv next to an end of their interval
    if let Some(value) = crate::functions::special::error_functions::inverse_next_to_an_end(e, prec) {
        return Some(value);
    }
    // the polygamma functions on the left half-plane (PolyGamma._numeric_node)
    if let Head::Function(
        g @ (super::basic::Function::PolyGamma | super::basic::Function::DiGamma | super::basic::Function::TriGamma),
    ) = e.head()
    {
        if let Some(value) = crate::functions::special::gamma_functions::numeric_node(*g, e, prec) {
            return Some(value);
        }
    }
    match e.head() {
        // a variable bound by an enclosing quadrature (integrals/evalf.rs)
        Head::Symbol(_) | Head::Dummy(..) => crate::integrals::evalf::bound_value(e),
        Head::Piecewise if crate::integrals::evalf::binding_active(e) => {
            crate::integrals::evalf::piecewise_value(e, prec)
        }
        // a node which was not evaluated (Piecewise._numeric_node)
        Head::Piecewise => crate::functions::elementary::piecewise::numeric_node(e, prec),
        Head::Integral => crate::integrals::evalf::integral_value(e, prec),
        Head::Sum => crate::concrete::evalf::sum_value(e, prec),
        Head::Function(super::basic::Function::QPochhammer) => crate::concrete::qhyper::numeric_node(e, prec),
        Head::Product => crate::concrete::evalf::product_value(e, prec),
        Head::Rational { value, .. } | Head::Float { value, .. } => real(real_rat(value, wp)),
        Head::IndexedRoot => crate::polys::cad::indexedroot::indexed_root_value(e, wp),
        Head::TranscendentalRoot => crate::solvers::isolation::numeric_value(e, wp),
        Head::RootSum => crate::polys::rootoftools::numeric_value(e, wp),
        Head::AlgebraicNumber => numeric_value(&crate::core::algebraic_number::as_expr(e, None).ok()?, prec),
        Head::ComplexRootOf(_) => crate::polys::complexrootof::root_value(e, prec),
        Head::Pi => real(Real::pi(wp)),
        Head::Exp1 => real(Real::e(wp)),
        Head::EulerGamma => real(euler_gamma(wp)),
        Head::Catalan => real(catalan(wp)),
        Head::GoldenRatio => real(golden_ratio(wp)),
        Head::TribonacciConstant => real(tribonacci_constant(wp)),
        Head::ImaginaryUnit => Some(complex(real_zero(wp), real_int(&Int::ONE, wp))),
        Head::Add | Head::Mul => {
            let mut result: Complex = complex_real(real_int(&Int::from(u8::from(e.is_mul())), wp), wp);
            let mut known: Vec<Complex> = Vec::new();
            for a in e.args() {
                let value: Complex = numeric_value(a, prec)?;
                result = if e.is_add() { &result + &value } else { &result * &value };
                if e.is_add() {
                    known.push(value);
                }
            }
            if e.is_add() {
                record_cancellation(&known, &result, prec);
                if STATE.get().flush {
                    result = flushed(&known, &result, prec);
                }
            }
            Some(result)
        }
        Head::Pow => {
            let (base, exponent) = (&e.args()[0], &e.args()[1]);
            let mut b: Complex = numeric_value(base, prec)?;
            let x: Complex = numeric_value(exponent, prec)?;
            if is_zero(&b) {
                if is_zero(&x) {
                    return real(real_int(&Int::ONE, wp));
                }
                if parts(&x).0 > real_zero(wp) {
                    return real(real_zero(wp));
                }
                return None;
            }
            if parts(&b).0 < real_zero(wp) {
                b = off_the_noise(base, b, prec);
            }
            let value: Complex = power(&b, exponent, &x, wp)?;
            // mpmath's exponents are unbounded, dashu's are machine words: a
            // value beyond them has no representation here (no panic)
            let (re, im) = parts(&value);
            if re.repr().is_infinite() || im.repr().is_infinite() {
                return None;
            }
            Some(value)
        }
        Head::Function(super::basic::Function::LambertW) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec)?);
            }
            crate::functions::elementary::exponential::lambertw_value(&values, wp)
        }
        Head::Function(g @ (super::basic::Function::Arg | super::basic::Function::Atan2)) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec)?);
            }
            crate::functions::elementary::argument::argument_value(*g, &values, wp)
        }
        Head::Function(
            g @ (super::basic::Function::LowerGamma
            | super::basic::Function::UpperGamma
            | super::basic::Function::MultiGamma),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            if vanishes_at_a_node(*g, e, &values) {
                return Some(complex_real(real_zero(prec), prec));
            }
            crate::functions::special::gamma_functions::incomplete_value(*g, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::EllipticK
            | super::basic::Function::EllipticF
            | super::basic::Function::EllipticE
            | super::basic::Function::EllipticPi),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::elliptic_integrals::elliptic_value(*g, &values, prec)
        }
        Head::Function(g @ (super::basic::Function::Ynm | super::basic::Function::Znm)) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::spherical_harmonics::spherical_value(*g, &values, prec)
        }
        Head::Function(super::basic::Function::SingularityFunction) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::singularity_functions::singularity_value(&values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Gamma
            | super::basic::Function::LogGamma
            | super::basic::Function::PolyGamma
            | super::basic::Function::DiGamma
            | super::basic::Function::TriGamma),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::gamma_functions::gamma_value(*g, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Expint
            | super::basic::Function::Ei
            | super::basic::Function::Si
            | super::basic::Function::Ci
            | super::basic::Function::Shi
            | super::basic::Function::Chi
            | super::basic::Function::LogIntegral
            | super::basic::Function::OffsetLogIntegral
            | super::basic::Function::FresnelS
            | super::basic::Function::FresnelC),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            if vanishes_at_a_node(*g, e, &values) {
                return Some(complex_real(real_zero(prec), prec));
            }
            crate::functions::special::error_functions::integral_value(*g, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Erf
            | super::basic::Function::Erfc
            | super::basic::Function::Erfi
            | super::basic::Function::Erfinv
            | super::basic::Function::Erfcinv
            | super::basic::Function::Erf2
            | super::basic::Function::Erf2inv),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            if vanishes_at_a_node(*g, e, &values) {
                return Some(complex_real(real_zero(prec), prec));
            }
            crate::functions::special::error_functions::error_value(*g, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Beta
            | super::basic::Function::BetaInc
            | super::basic::Function::BetaIncRegularized),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::beta_functions::beta_value(*g, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Catalan
            | super::basic::Function::Fibonacci
            | super::basic::Function::Lucas
            | super::basic::Function::Harmonic
            | super::basic::Function::Bernoulli
            | super::basic::Function::Euler
            | super::basic::Function::Bell
            | super::basic::Function::Genocchi
            | super::basic::Function::Partition),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::combinatorial::numbers::number_value(*g, &values, prec)
        }
        Head::Hyper => crate::functions::special::hyper::hyper_node_value(e, prec),
        Head::Function(
            g @ (super::basic::Function::AiryAi
            | super::basic::Function::AiryBi
            | super::basic::Function::AiryAiPrime
            | super::basic::Function::AiryBiPrime),
        ) => {
            let v: Complex = argument_value(&e.args()[0], prec + 40)?;
            if vanishes_at_a_node(*g, e, std::slice::from_ref(&v)) {
                return Some(complex_real(real_zero(prec), prec));
            }
            crate::functions::special::bessel::airy_value(*g, &[v], prec)
        }
        Head::Function(g) if crate::functions::special::tractable::is_tractable_helper(*g) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::tractable::helper_value(e, &values, prec)
        }
        Head::Function(g @ (super::basic::Function::AiryAis | super::basic::Function::AiryBis)) => {
            // airyai(z)*exp(zeta), airybi(z)*exp(-zeta) (_AiryScaled.numeric)
            let product: Basic = crate::functions::special::bessel::airy_scaled_intractable(*g, &e.args()[0]).ok()?;
            numeric_value(&product, prec)
        }
        Head::Function(
            g @ (super::basic::Function::BesselJ
            | super::basic::Function::BesselY
            | super::basic::Function::BesselI
            | super::basic::Function::BesselK
            | super::basic::Function::Hankel1
            | super::basic::Function::Hankel2
            | super::basic::Function::BesselIs
            | super::basic::Function::BesselKs
            | super::basic::Function::SphericalJ
            | super::basic::Function::SphericalY
            | super::basic::Function::SphericalHankel1
            | super::basic::Function::SphericalHankel2),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::bessel::bessel_value(*g, &values, prec)
        }
        Head::Function(super::basic::Function::AppellF1) if e.args().len() == 6 => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::hyper::appellf1_value(&values, prec)
        }
        Head::MeijerG => crate::functions::special::hyper::meijerg_node_value(e, prec),
        Head::FoxH => crate::functions::special::foxh::foxh_node_value(e, prec),
        Head::Function(g) if crate::functions::special::mb_common::is_mb_function(*g) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::mb_common::mb_value(*g, e, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Legendre
            | super::basic::Function::ChebyshevT
            | super::basic::Function::ChebyshevU
            | super::basic::Function::Laguerre
            | super::basic::Function::AssocLaguerre
            | super::basic::Function::Jacobi
            | super::basic::Function::Gegenbauer
            | super::basic::Function::AssocLegendre
            | super::basic::Function::Hermite
            | super::basic::Function::HermiteProb),
        ) => {
            if matches!(g, super::basic::Function::Gegenbauer)
                && crate::functions::special::polynomials::gegenbauer_at_pole(&e.args()[0], &e.args()[1])
            {
                return None;
            }
            // mpmath's hypergeometric definitions (a non-integer order)
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::orthogonal_numeric::orthogonal_value(*g, &values, prec)
        }
        Head::Function(
            g @ (super::basic::Function::Zeta
            | super::basic::Function::DirichletEta
            | super::basic::Function::PolyLog
            | super::basic::Function::LerchPhi
            | super::basic::Function::RiemannXi
            | super::basic::Function::Stieltjes),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            crate::functions::special::zeta_functions::zeta_value(*g, &values, prec)
        }
        Head::Function(super::basic::Function::Rem) => {
            let p: Complex = argument_value(&e.args()[0], prec + 40)?;
            let q: Complex = argument_value(&e.args()[1], prec + 40)?;
            crate::functions::elementary::miscellaneous::rem_value(&p, &q)
        }
        Head::Function(
            g @ (super::basic::Function::Factorial
            | super::basic::Function::Binomial
            | super::basic::Function::RisingFactorial
            | super::basic::Function::FallingFactorial
            | super::basic::Function::Subfactorial
            | super::basic::Function::Factorial2),
        ) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec + 40)?);
            }
            let bits: f64 = values
                .iter()
                .map(crate::functions::special::hyper::log2_size)
                .fold(0.0, f64::max);
            if bits > 16.0 && bits < 4096.0 {
                // (the fractions of large arguments to the precision asked for)
                values.clear();
                for a in e.args() {
                    values.push(argument_value(a, prec + 40 + 2 * bits as usize)?);
                }
            }
            crate::functions::combinatorial::factorials::combinatorial_value(*g, &values, prec)
        }
        Head::Function(g @ (super::basic::Function::DiracDelta | super::basic::Function::Heaviside)) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec)?);
            }
            crate::functions::special::delta_functions::delta_value(*g, &values)
        }
        Head::Function(g @ (super::basic::Function::Max | super::basic::Function::Min)) => {
            let mut values: Vec<Complex> = Vec::new();
            for a in e.args() {
                values.push(argument_value(a, prec)?);
            }
            crate::functions::elementary::miscellaneous::minmax_value(*g, &values)
        }
        Head::Function(
            super::basic::Function::ExpPolar
            | super::basic::Function::PolarLift
            | super::basic::Function::PeriodicArgument
            | super::basic::Function::PrincipalBranch,
        ) => crate::functions::elementary::polar::polar_value(e, prec),
        Head::Function(g @ (super::basic::Function::Floor | super::basic::Function::Ceiling)) => {
            let direction: i32 = if matches!(g, super::basic::Function::Floor) {
                -1
            } else {
                1
            };
            crate::functions::elementary::integers::numeric_integer_part(&e.args()[0], wp, direction)
        }
        Head::Function(f) => {
            let v: Complex = numeric_value(&e.args()[0], prec)?;
            if !matches!(f, super::basic::Function::Exp) && beyond_reach(&v) {
                return None;
            }
            let v: Complex = off_the_noise(&e.args()[0], v, prec);
            let value: Complex = match f {
                super::basic::Function::Exp => {
                    // beyond the exponents of dashu's floats (mpmath's are unbounded)
                    if parts(&v).0.repr().exponent() > 40 {
                        // an underflow at a node of a quadrature counts as
                        // zero (mpmath's exponents are unbounded)
                        if parts(&v).0 < Real::ZERO && crate::integrals::evalf::binding_active(&e.args()[0]) {
                            return Some(complex_real(real_zero(wp), wp));
                        }
                        return None;
                    }
                    // (after the underflow above: the nodes of a quadrature)
                    if beyond_reach(&v) {
                        return None;
                    }
                    exponential(&v, wp)
                }
                super::basic::Function::Log => {
                    if is_zero(&v) {
                        return None;
                    }
                    v.ln()
                }
                super::basic::Function::Sin
                | super::basic::Function::Cos
                | super::basic::Function::Tan
                | super::basic::Function::Cot
                | super::basic::Function::Sec
                | super::basic::Function::Csc
                | super::basic::Function::Sinc => {
                    use super::basic::Function as F;
                    if parts(&v).1.repr().exponent() > 40 {
                        return None;
                    }
                    if matches!(f, F::Tan | F::Cot) {
                        if let Some(value) = tangent_by_parts(&v, matches!(f, F::Cot), wp) {
                            return Some(value);
                        }
                    }
                    // sin z = (e^(iz) - e^(-iz))/(2i), cos z = (e^(iz) + e^(-iz))/2
                    // (a real argument by the series of the sine: mpmath's speed)
                    let (re, im) = parts(&v);
                    let real_values: Option<(Real, Real)> = if is_null(&im) {
                        super::fixed_point::sin_cos(&re, wp)
                    } else {
                        None
                    };
                    let (s, c): (Complex, Complex) = match real_values {
                        Some((s, c)) => (complex_real(s, wp), complex_real(c, wp)),
                        None => {
                            let i: Complex = complex(real_zero(wp), real_int(&Int::ONE, wp));
                            let iz: Complex = &i * &v;
                            let (a, b) = (exponential(&iz, wp), exponential(&-&iz, wp));
                            let two: Complex = complex_real(real_int(&Int::from(2u8), wp), wp);
                            (&(&a - &b) / &(&two * &i), &(&a + &b) / &two)
                        }
                    };
                    match f {
                        F::Sin => s,
                        // sinc: 1 at 0, sin(x)/x elsewhere
                        F::Sinc => {
                            if is_zero(&v) {
                                complex_real(real_int(&Int::ONE, wp), wp)
                            } else {
                                &s / &v
                            }
                        }
                        F::Cos => c,
                        F::Tan | F::Sec => {
                            if is_zero(&c) {
                                return None;
                            }
                            if matches!(f, F::Tan) {
                                &s / &c
                            } else {
                                &complex_real(real_int(&Int::ONE, wp), wp) / &c
                            }
                        }
                        _ => {
                            if is_zero(&s) {
                                return None;
                            }
                            if matches!(f, F::Cot) {
                                &c / &s
                            } else {
                                &complex_real(real_int(&Int::ONE, wp), wp) / &s
                            }
                        }
                    }
                }
                super::basic::Function::Sinh
                | super::basic::Function::Cosh
                | super::basic::Function::Tanh
                | super::basic::Function::Coth
                | super::basic::Function::Sech
                | super::basic::Function::Csch => {
                    use super::basic::Function as F;
                    if parts(&v).0.repr().exponent() > 40 {
                        return None;
                    }
                    if matches!(f, F::Tanh | F::Coth) {
                        // tanh(z) = -I*tan(I*z), coth(z) = I*cot(I*z)
                        let (x, y) = parts(&v);
                        let turned: Complex = complex(-y, x);
                        if let Some(value) = tangent_by_parts(&turned, matches!(f, F::Coth), wp) {
                            let (re, im) = parts(&value);
                            return Some(if matches!(f, F::Coth) {
                                complex(-im, re)
                            } else {
                                complex(im, -re)
                            });
                        }
                    }
                    let (a, b) = (v.exp(), (-&v).exp());
                    let two: Complex = complex_real(real_int(&Int::from(2u8), wp), wp);
                    let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
                    let s: Complex = &(&a - &b) / &two;
                    let c: Complex = &(&a + &b) / &two;
                    match f {
                        F::Sinh => s,
                        F::Cosh => c,
                        F::Tanh | F::Sech => {
                            if is_zero(&c) {
                                return None;
                            }
                            if matches!(f, F::Tanh) {
                                &s / &c
                            } else {
                                &one / &c
                            }
                        }
                        _ => {
                            if is_zero(&s) {
                                return None;
                            }
                            if matches!(f, F::Coth) {
                                &c / &s
                            } else {
                                &one / &s
                            }
                        }
                    }
                }
                g @ (super::basic::Function::Asin
                | super::basic::Function::Acos
                | super::basic::Function::Atan
                | super::basic::Function::Acot
                | super::basic::Function::Asec
                | super::basic::Function::Acsc
                | super::basic::Function::Asinh
                | super::basic::Function::Acosh
                | super::basic::Function::Atanh
                | super::basic::Function::Acoth
                | super::basic::Function::Asech
                | super::basic::Function::Acsch) => crate::functions::elementary::inverse::inverse_value(*g, &v, wp)?,
                super::basic::Function::Arg
                | super::basic::Function::ExpPolar
                | super::basic::Function::PolarLift
                | super::basic::Function::PeriodicArgument
                | super::basic::Function::PrincipalBranch
                | super::basic::Function::Atan2
                | super::basic::Function::LambertW
                | super::basic::Function::Max
                | super::basic::Function::Min
                | super::basic::Function::DiracDelta
                | super::basic::Function::Heaviside
                | super::basic::Function::Factorial
                | super::basic::Function::Binomial
                | super::basic::Function::RisingFactorial
                | super::basic::Function::FallingFactorial
                | super::basic::Function::Subfactorial
                | super::basic::Function::Factorial2
                | super::basic::Function::Gamma
                | super::basic::Function::LogGamma
                | super::basic::Function::PolyGamma
                | super::basic::Function::SingularityFunction
                | super::basic::Function::Ynm
                | super::basic::Function::EllipticK
                | super::basic::Function::EllipticF
                | super::basic::Function::EllipticE
                | super::basic::Function::EllipticPi
                | super::basic::Function::Znm
                | super::basic::Function::LowerGamma
                | super::basic::Function::UpperGamma
                | super::basic::Function::MultiGamma
                | super::basic::Function::DiGamma
                | super::basic::Function::TriGamma
                | super::basic::Function::Zeta
                | super::basic::Function::DirichletEta
                | super::basic::Function::PolyLog
                | super::basic::Function::LerchPhi
                | super::basic::Function::RiemannXi
                | super::basic::Function::Stieltjes => {
                    unreachable!("evaluated above with all their arguments")
                }
                super::basic::Function::Legendre
                | super::basic::Function::ChebyshevT
                | super::basic::Function::ChebyshevU
                | super::basic::Function::Laguerre
                | super::basic::Function::AssocLaguerre
                | super::basic::Function::Jacobi
                | super::basic::Function::Gegenbauer
                | super::basic::Function::Hermite
                | super::basic::Function::AssocLegendre
                | super::basic::Function::HermiteProb => {
                    unreachable!("evaluated above with all their arguments")
                }
                // evaluated above
                super::basic::Function::StruveH
                | super::basic::Function::StruveL
                | super::basic::Function::AngerJ
                | super::basic::Function::WeberE
                | super::basic::Function::LommelS1
                | super::basic::Function::LommelS2
                | super::basic::Function::KelvinBer
                | super::basic::Function::KelvinBei
                | super::basic::Function::KelvinKer
                | super::basic::Function::KelvinKei
                | super::basic::Function::WhittakerM
                | super::basic::Function::WhittakerW
                | super::basic::Function::ParabolicCylinderD
                | super::basic::Function::ParabolicCylinderV
                | super::basic::Function::WrightPhi
                | super::basic::Function::MittagLeffler => return None,
                // evaluated above with its six arguments
                super::basic::Function::AppellF1 => return None,
                // evaluated above; no numeric value in Python either (a DefinedFunction without mpmath)
                super::basic::Function::QPochhammer | super::basic::Function::Coeff => return None,
                // evaluated above
                super::basic::Function::BesselJ
                | super::basic::Function::BesselY
                | super::basic::Function::BesselI
                | super::basic::Function::BesselK
                | super::basic::Function::Hankel1
                | super::basic::Function::Hankel2
                | super::basic::Function::BesselIs
                | super::basic::Function::BesselKs
                | super::basic::Function::SphericalJ
                | super::basic::Function::SphericalY
                | super::basic::Function::SphericalHankel1
                | super::basic::Function::SphericalHankel2
                | super::basic::Function::AiryAi
                | super::basic::Function::AiryBi
                | super::basic::Function::AiryAiPrime
                | super::basic::Function::AiryBiPrime
                | super::basic::Function::MarcumQ
                | super::basic::Function::HyperRepPower1
                | super::basic::Function::HyperRepPower2
                | super::basic::Function::HyperRepLog1
                | super::basic::Function::HyperRepAtanh
                | super::basic::Function::HyperRepAsin1
                | super::basic::Function::HyperRepAsin2
                | super::basic::Function::HyperRepSqrts1
                | super::basic::Function::HyperRepSqrts2
                | super::basic::Function::HyperRepLog2
                | super::basic::Function::HyperRepCosasin
                | super::basic::Function::HyperRepSinasin => return None,
                // no numerical value (neither SymPy nor mpmath has one)
                super::basic::Function::MathieuS
                | super::basic::Function::MathieuC
                | super::basic::Function::MathieuSPrime
                | super::basic::Function::MathieuCPrime => return None,
                // SymPy's helpers of the Gruntz algorithm: no numerical value
                super::basic::Function::Erfs | super::basic::Function::Eis => return None,
                // evaluated above
                super::basic::Function::AiryAis | super::basic::Function::AiryBis => return None,
                // evaluated above
                super::basic::Function::LerchTail
                | super::basic::Function::UpperGammaTail
                | super::basic::Function::IncompleteGammaShifted
                | super::basic::Function::IncompleteGammaTail
                | super::basic::Function::StruveTail
                | super::basic::Function::ConfluentTail => return None,
                // no value of its own (Python asks SymPy)
                super::basic::Function::Mod
                | super::basic::Function::Rem
                | super::basic::Function::Transpose
                | super::basic::Function::Adjoint
                | super::basic::Function::KroneckerDelta
                | super::basic::Function::LeviCivita
                | super::basic::Function::Catalan
                | super::basic::Function::Fibonacci
                | super::basic::Function::Lucas
                | super::basic::Function::Harmonic
                | super::basic::Function::Bernoulli
                | super::basic::Function::Euler
                | super::basic::Function::Bell
                | super::basic::Function::Genocchi
                | super::basic::Function::Partition
                | super::basic::Function::Totient
                | super::basic::Function::ReducedTotient
                | super::basic::Function::DivisorSigma
                | super::basic::Function::UDivisorSigma
                | super::basic::Function::PrimeNu
                | super::basic::Function::PrimeOmega
                | super::basic::Function::Mobius
                | super::basic::Function::PrimePi
                | super::basic::Function::LegendreSymbol
                | super::basic::Function::JacobiSymbol
                | super::basic::Function::KroneckerSymbol
                | super::basic::Function::Tribonacci
                | super::basic::Function::Motzkin
                | super::basic::Function::Andre
                | super::basic::Function::Beta
                | super::basic::Function::BetaInc
                | super::basic::Function::BetaIncRegularized
                | super::basic::Function::Erf
                | super::basic::Function::Erfc
                | super::basic::Function::Erfi
                | super::basic::Function::Erfinv
                | super::basic::Function::Erfcinv
                | super::basic::Function::Erf2
                | super::basic::Function::Erf2inv
                | super::basic::Function::Expint
                | super::basic::Function::Ei
                | super::basic::Function::Si
                | super::basic::Function::Ci
                | super::basic::Function::Shi
                | super::basic::Function::Chi
                | super::basic::Function::LogIntegral
                | super::basic::Function::OffsetLogIntegral
                | super::basic::Function::FresnelS
                | super::basic::Function::FresnelC => {
                    return None;
                }
                g
                @ (super::basic::Function::Floor | super::basic::Function::Ceiling | super::basic::Function::Frac) => {
                    crate::functions::elementary::integers::rounding_value(*g, &v)
                }
                super::basic::Function::Re => complex_real(parts(&v).0, wp),
                super::basic::Function::Im => complex_real(parts(&v).1, wp),
                super::basic::Function::Conjugate => {
                    let (re, im) = parts(&v);
                    complex(re, -im)
                }
                super::basic::Function::Abs | super::basic::Function::Sign => {
                    let (re, im) = parts(&v);
                    let modulus: Real = (&re * &re + &im * &im).sqrt();
                    if matches!(f, super::basic::Function::Abs) {
                        complex_real(modulus, wp)
                    } else if is_zero(&v) {
                        complex_real(real_zero(wp), wp)
                    } else {
                        complex(re / &modulus, im / &modulus)
                    }
                }
            };
            let (re, im) = parts(&value);
            if re.repr().is_infinite() || im.repr().is_infinite() {
                return None;
            }
            Some(value)
        }
        _ => None,
    }
}

/// The most bits which the size of the terms of a cancelling sum adds to the
/// largest working precision of [`value_to`].
const TOP_BITS: i64 = 8192;

/// The state of the evaluation in progress in a thread (`_EvaluationState`).
#[derive(Clone, Copy)]
struct EvaluationState {
    /// The largest number of leading bits which a sum has lost by
    /// cancellation since [`value_to`] reset it (the working precision itself
    /// for a sum which is exactly zero).
    bits: i64,
    /// The binary exponent of the largest term of that sum: a sum of terms
    /// near `2**top` which cancels to a number near 1 needs `top` bits more
    /// than one of terms near 1.
    top: i64,
    /// Whether the functions and the powers of an expression which
    /// [`value_to`] does not evaluate again as a whole (it has a special
    /// function) confirm their value with more exact arguments ([`refined`]).
    refine: bool,
    /// Whether a sum which has lost all its bits is 0 (the last pass of
    /// [`value_of_sums`] when the bits asked are not reached).
    flush: bool,
}

thread_local! {
    static STATE: Cell<EvaluationState> = const {
        Cell::new(EvaluationState { bits: 0, top: 0, refine: false, flush: false })
    };
}

/// Start the count of the bits lost again.
fn reset_counts() {
    let mut state: EvaluationState = STATE.get();
    (state.bits, state.top) = (0, 0);
    STATE.set(state);
}

/// Record that the value being computed has lost `lost` bits with respect to
/// the precision of its arguments, as a sum of two terms `2**lost` times larger
/// than it would (a function with a large condition number there: `fresnels` at
/// a large argument): [`evalf`] evaluates the arguments again at a precision
/// raised by as many bits (`functions/_confirmed.py:record_lost_bits`).
pub(crate) fn record_lost_bits(lost: i64) {
    let mut state: EvaluationState = STATE.get();
    if lost > state.bits {
        (state.bits, state.top) = (lost, lost + 1);
        STATE.set(state);
    }
}

/// The binary exponent of a nonzero number: `2**(m - 1) <= |x| < 2**m`
/// (mpmath's `mag`, `frexp`).
pub(crate) fn exponent_of(x: &Real) -> i64 {
    x.repr().exponent() as i64 + bits(x.repr().significand()) as i64
}

fn is_null(x: &Real) -> bool {
    x.repr().is_finite() && x.repr().significand().is_zero()
}

/// Record the bits which the sum `total` of `terms` has lost, in its real and
/// in its imaginary part (also for a sum inside the numerical rule of a
/// function: `erf2` is `erfc(x) - erfc(y)`), for [`evalf`] to raise the
/// working precision (`record_cancellation`).
pub(crate) fn record_cancellation(terms: &[Complex], total: &Complex, prec: usize) {
    let split: Vec<(Real, Real)> = terms.iter().map(parts).collect();
    let whole: (Real, Real) = parts(total);
    for real in [true, false] {
        let exponents: Vec<i64> = split
            .iter()
            .map(|(a, b)| if real { a } else { b })
            .filter(|t| !is_null(t) && t.repr().is_finite())
            .map(exponent_of)
            .collect();
        let value: &Real = if real { &whole.0 } else { &whole.1 };
        if exponents.len() < 2 || !value.repr().is_finite() {
            continue;
        }
        let top: i64 = exponents.into_iter().max().expect("two terms at least");
        let lost: i64 = if is_null(value) {
            prec as i64
        } else {
            top - exponent_of(value)
        };
        let mut state: EvaluationState = STATE.get();
        if lost > state.bits {
            (state.bits, state.top) = (lost, top);
            STATE.set(state);
        }
    }
}

/// The most bits of the exponent of an argument of a function which
/// [`numeric_value`] evaluates: the reduction of `sin(x)` modulo `pi` (of
/// `exp(x)` modulo `log(2)`) needs as many bits of `pi` as `x` has before its
/// point (`_ARGUMENT_EXPONENT_BITS`).
const ARGUMENT_EXPONENT_BITS: i64 = 1 << 18;

/// Whether a part of `z` is larger than `2**2**18`, an argument whose
/// function [`numeric_value`] gives no value: `csc(sinh(10**17*pi))` hung in
/// its reduction modulo `pi` (`_beyond_reach`).
fn beyond_reach(z: &Complex) -> bool {
    let (a, b) = parts(z);
    [a, b]
        .iter()
        .any(|part| part.repr().is_finite() && !is_null(part) && exponent_of(part) > ARGUMENT_EXPONENT_BITS)
}

/// Whether `e`, a function `g` of `values` which decreases as an
/// exponential, is below the exponents of dashu's floats at a node of a
/// quadrature: it counts as zero there, as `exp` does (mpmath's exponents
/// are unbounded).
fn vanishes_at_a_node(g: super::basic::Function, e: &Basic, values: &[Complex]) -> bool {
    use super::basic::Function as F;
    let bound: f64 = match g {
        F::Erfc => 3e7,
        F::Expint | F::UpperGamma => 1e15,
        F::AiryAi | F::AiryAiPrime => 1e12,
        _ => return false,
    };
    let (re, im) = parts(values.last().expect("an argument"));
    im == Real::ZERO && re.to_f64().value() > bound && crate::integrals::evalf::binding_active(e)
}

/// The value of an argument of a function, `None` when it is beyond reach;
/// a part which is only a rounding error is zero ([`off_the_noise`]).
fn argument_value(a: &Basic, prec: usize) -> Option<Complex> {
    let value: Complex = numeric_value(a, prec).filter(|v| !beyond_reach(v))?;
    Some(off_the_noise(a, value, prec))
}

/// The bits above the working precision's last one within which a part of a
/// number is taken for a rounding error of the other part (`_NOISE_BITS`).
const NOISE_BITS: i64 = 24;

fn is_finite(z: &Complex) -> bool {
    let (re, im) = parts(z);
    re.repr().is_finite() && im.repr().is_finite()
}

/// Whether `part`, a part of `z` computed at `prec` bits, is not zero and no
/// larger than the rounding error of `z` (`_is_noise_level`).
fn is_noise_level(z: &Complex, part: &Real, prec: usize) -> bool {
    if !is_finite(z) || is_null(part) {
        return false;
    }
    abs_of(part) <= ldexp(&modulus_or_zero(z), NOISE_BITS - prec as i64)
}

/// `value`, computed for `e` at `prec` bits, with a part which is only a
/// rounding error put to zero (`_off_the_noise`).
///
/// The cuts of the powers, of the logarithm and of the inverse functions lie
/// on the axes, and the sign of the noise chose the side: the square root of
/// `-I*I**(-1 + I)`, which is `-exp(-pi/2)`, was `-0.4559*I`
/// (sympy/sympy#31279, P4, P5). A small part which is there (`-1 -
/// I*10**-40`) is the same at twice the precision; a rounding error shrinks
/// with it.
fn off_the_noise(e: &Basic, value: Complex, prec: usize) -> Complex {
    let (re, im) = parts(&value);
    if !(is_noise_level(&value, &re, prec) || is_noise_level(&value, &im, prec)) {
        return value;
    }
    let finer: usize = 2 * prec + 64;
    let Some(again) = numeric_value(e, finer).filter(is_finite) else {
        return value;
    };
    let (new_re, new_im) = parts(&again);
    let wp: usize = prec + GUARD;
    let kept = |old: &Real, new: Real| -> Real {
        let noise: bool = is_noise_level(&value, old, prec)
            && is_noise_level(&again, &new, finer)
            && abs_of(&(&new - old)) > ldexp(&abs_of(&new), -2);
        if noise {
            real_zero(wp)
        } else {
            new.with_precision(wp).value()
        }
    };
    complex(kept(&re, new_re), kept(&im, new_im))
}

/// The value as an expression of floats of `prec` bits, `OverflowError` when
/// it is too large or too small to be written exactly (`_from_mpc`).
fn from_complex(z: &Complex, prec: usize) -> PolyResult<Basic> {
    let (re, im) = parts(z);
    let real: Basic = Basic::float(&real_to_fraction(&re)?, prec as u32);
    let imag: Rat = real_to_fraction(&im)?;
    if imag.is_zero() {
        return Ok(real);
    }
    let imaginary: Basic = super::mul::mul(&[Basic::float(&imag, prec as u32), Basic::imaginary_unit()])?;
    if real.exact_value().is_some_and(|v| v.is_zero()) {
        return Ok(imaginary);
    }
    super::add::add(&[real, imaginary])
}

/// The exact value of a binary float; `OverflowError` for an infinity (it
/// was 0: `N(elliptic_f(2, 1))`, which is infinite, printed `0.0`) and when
/// it is too large or too small to be written exactly (`mpf_to_fraction`).
pub fn real_to_fraction(x: &Real) -> PolyResult<Rat> {
    if !x.repr().is_finite() {
        let shown: &str = if *x < Real::ZERO { "-inf" } else { "+inf" };
        return Err(crate::error::overflow(format!("{} has no exact value", shown)));
    }
    if is_null(x) {
        return Ok(Rat::ZERO);
    }
    let exponent: isize = x.repr().exponent();
    crate::error::check_exact_size(
        &Int::from(exponent.unsigned_abs()),
        &format!("a floating point number with the binary exponent {}", exponent),
    )?;
    Ok(crate::assumptions::ivarith::real_to_rat(x))
}

/// The most times [`value_to`] doubles the precision of a function or a power
/// to confirm the bits asked (`_DOUBLINGS`).
const DOUBLINGS: usize = 3;

/// The value of a numerical expression right to `prec` bits, `None` as
/// [`numeric_value`] (`_value_to`).
///
/// The value of a sum is right by [`value_of_sums`]. A function or a power can
/// lose more bits than the guard bits without any sum: of a large argument
/// (`sin(E*10**30)` had no right digit), of an argument near a point where the
/// function is flat or steep (`acos(1 - 10**-40)`, `log(1 + 10**-50)` were
/// `0.0`: the argument rounds to 1). Such an expression is evaluated again at
/// the largest precision of the sums plus the bits before the point of the
/// arguments of its functions, then with twice as many bits more above those
/// of the arguments, until two evaluations agree on the bits asked, in the
/// real and in the imaginary part, at most [`DOUBLINGS`] times. When they
/// never agree the value is `None` ([`evalf`] leaves the expression), except a
/// value which shrinks with the precision (a hidden zero), which is 0. Two
/// zeros do not agree (`log(1 + 10**-130)` was `0.0`: its argument rounds to 1
/// at the first two precisions, sympy/sympy#32168 EA4), zeros at every precision
/// are 0. An evaluation with no value (the argument rounded onto a pole:
/// `atanh(1 - 10**-53)`) is passed over.
///
/// An expression with a special function (or another node whose value at a
/// higher precision costs a computation of its own) is evaluated once, its
/// functions and powers confirming their values with more exact arguments
/// ([`refined`]).
pub fn value_to(e: &Basic, prec: usize) -> Option<Complex> {
    let found: Option<bool> = bits_lost_by(e);
    let mut value: Option<Complex> = value_of_sums(e, prec, found.is_none());
    if found != Some(true) || (value.is_none() && !super::assumptions::is_number(e)) {
        return value;
    }
    // the bits before the point of the arguments of the functions: an
    // argument near 2**k is needed to k bits more for its reduction
    // (sin(exp(10**5)), 144270 bits)
    let mut extra: usize = (4 * prec).max(256);
    let reduction: i64 = argument_bits(e);
    if reduction >= ARGUMENT_EXPONENT_BITS {
        // (a function of an argument beyond reach, no value at any precision)
        return value;
    }
    let mut previous: Option<Complex> = None;
    for _ in 0..DOUBLINGS {
        if let Some(again) = value_of_sums(e, prec + extra + reduction as usize, false) {
            if let Some(v) = value
                .as_ref()
                .filter(|v| !(is_zero(v) && is_zero(&again)) && agree(v, &again, prec))
            {
                return Some(without_noise(v, &again, prec + extra + reduction as usize));
            }
            previous = value;
            value = Some(again);
        }
        extra *= 2;
    }
    match (&previous, &value) {
        // a number which shrinks as the precision grows, a function of a sum
        // which is exactly zero: 0, below any digit asked (its last value was
        // printed with the digits asked, all of them wrong: the sine of a
        // hidden zero was 1.2e-330, sympy/sympy#32168 EA5)
        (Some(p), Some(v)) if vanishing(p, v, prec) => Some(complex_real(real_zero(prec + GUARD), prec + GUARD)),
        // values of a size which never agree: the digits are not found, no
        // value rather than a wrong one
        _ => None,
    }
}

/// `b`, computed at `prec` bits, with a part put to zero which is below its
/// rounding error and which was another number in `a`, the value at a lower
/// precision: the imaginary part of a real number written with complex powers
/// (`(-0.2078... - 2.4e-289*I)`; `_without_noise`).
fn without_noise(a: &Complex, b: &Complex, prec: usize) -> Complex {
    let kept = |old: &Real, new: Real| -> Real {
        let noise: bool = is_noise_level(b, &new, prec) && abs_of(&(&new - old)) > ldexp(&abs_of(&new), -2);
        if noise {
            real_zero(prec)
        } else {
            new
        }
    };
    let ((old_re, old_im), (new_re, new_im)) = (parts(a), parts(b));
    complex(kept(&old_re, new_re), kept(&old_im, new_im))
}

/// Whether `f` is an elementary function, whose numerical value at a few
/// hundred bits more costs little: [`evalf`] evaluates an expression of them
/// again at a higher precision to confirm its digits (a special function is
/// evaluated once) (`DefinedFunction.elementary_numeric`).
pub fn elementary_numeric(f: Function) -> bool {
    matches!(
        f,
        Function::Re
            | Function::Im
            | Function::Sign
            | Function::Abs
            | Function::Arg
            | Function::Conjugate
            | Function::Atan2
            | Function::Exp
            | Function::Log
            | Function::LambertW
            | Function::Sinh
            | Function::Cosh
            | Function::Tanh
            | Function::Coth
            | Function::Sech
            | Function::Csch
            | Function::Asinh
            | Function::Acosh
            | Function::Atanh
            | Function::Acoth
            | Function::Asech
            | Function::Acsch
            | Function::Floor
            | Function::Ceiling
            | Function::Frac
            | Function::Sin
            | Function::Cos
            | Function::Tan
            | Function::Cot
            | Function::Sec
            | Function::Csc
            | Function::Asin
            | Function::Acos
            | Function::Atan
            | Function::Acot
            | Function::Asec
            | Function::Acsc
            | Function::Sinc
    )
}

/// Whether `e` is made of numbers, constants, sums, products, powers and
/// elementary functions ([`elementary_numeric`]), with one power or function
/// at least, whose value can lose more bits than its argument. A node of
/// another kind (a special function, a sum or an integral evaluated
/// numerically) is not evaluated again: its value at a higher precision costs
/// a computation of its own (`_may_lose_bits`).
pub fn may_lose_bits(e: &Basic) -> bool {
    bits_lost_by(e) == Some(true)
}

/// `true` when `e` has a power or a function, `false` when it has neither,
/// `None` when it has a node of another kind (`_bits_lost_by`).
fn bits_lost_by(e: &Basic) -> Option<bool> {
    if e.args().is_empty() || e.is_number_class() {
        return Some(false);
    }
    // (a power with a rational exponent of moderate size multiplies the
    // relative error of its base by the exponent: the radicals of the roots of
    // a quartic need no second evaluation)
    let mut lost: bool = match e.head() {
        Head::Add | Head::Mul => false,
        // (its numerical value is that of its own polynomial)
        Head::AlgebraicNumber => return Some(false),
        Head::Pow => !moderate_exponent(&e.args()[1]),
        Head::Function(f) if elementary_numeric(*f) => true,
        _ => return None,
    };
    for a in e.args() {
        lost = bits_lost_by(a)? || lost;
    }
    Some(lost)
}

/// The largest binary exponent, at most [`ARGUMENT_EXPONENT_BITS`], of the
/// real and imaginary parts of the arguments of the functions in `e`, 0 when
/// they are below 1 (evaluated at 53 bits) (`_argument_bits`).
fn argument_bits(e: &Basic) -> i64 {
    let mut found: i64 = 0;
    for a in e.args() {
        if matches!(e.head(), Head::Function(_)) {
            if let Some(v) = numeric_value(a, 53) {
                let (re, im) = parts(&v);
                for part in [re, im] {
                    if part.repr().is_finite() && !is_null(&part) {
                        found = found.max(exponent_of(&part).min(ARGUMENT_EXPONENT_BITS));
                    }
                }
            }
        }
        found = found.max(argument_bits(a));
    }
    found
}

/// `x*2**n` (`mpmath.ldexp`).
fn ldexp(x: &Real, n: i64) -> Real {
    if is_null(x) || !x.repr().is_finite() {
        return x.clone();
    }
    Real::from_parts(x.repr().significand().clone(), x.repr().exponent() + n as isize)
}

fn modulus(z: &Complex) -> Real {
    let (a, b) = parts(z);
    (&a * &a + &b * &b).sqrt()
}

/// Whether `b` is below `2**-prec` times `a`: the rounding error of a hidden
/// zero, which shrinks as the precision grows (`_vanishing`).
fn vanishing(a: &Complex, b: &Complex, prec: usize) -> bool {
    modulus_or_zero(b) <= ldexp(&modulus_or_zero(a), -(prec as i64))
}

fn modulus_or_zero(z: &Complex) -> Real {
    if is_zero(z) {
        return Real::ZERO;
    }
    modulus(z)
}

/// Whether `x` is a rational number of absolute value at most 64
/// (`_moderate_exponent`).
fn moderate_exponent(x: &Basic) -> bool {
    x.as_rational()
        .is_some_and(|r| abs(&numer(r)) <= Int::from(64u8) * denom(r))
}

/// Whether the real parts and the imaginary parts of `a` and `b` agree to
/// `prec` bits relative to the part of `b`; a part below `2**-prec` times the
/// modulus of `b` needs to agree only to `2**(-2*prec)` times the modulus (the
/// rounding error of a part which is exactly zero changes with the precision
/// and never agrees) (`_agree`).
fn agree(a: &Complex, b: &Complex, prec: usize) -> bool {
    let shift: i64 = -(prec as i64);
    let size: Real = ldexp(&modulus_or_zero(b), shift);
    let (x, y) = (parts(a), parts(b));
    for (u, v) in [(x.0, y.0), (x.1, y.1)] {
        if u == v {
            continue;
        }
        if !(u.repr().is_finite() && v.repr().is_finite()) {
            return false;
        }
        let largest: Real = abs_of(&v).max(size.clone());
        if abs_of(&(&u - &v)) > ldexp(&largest, shift) {
            return false;
        }
    }
    true
}

/// The flags and the counts of the sums which an evaluation in progress keeps, put back
/// when it is left, by the unwinding of a time limit too: the bits of the last
/// evaluation, whole or not, when they are more (they only make the outer
/// evaluation more careful).
struct OuterCounts(EvaluationState);

impl Drop for OuterCounts {
    fn drop(&mut self) {
        let mut state: EvaluationState = STATE.get();
        (state.refine, state.flush) = (self.0.refine, self.0.flush);
        if state.bits < self.0.bits {
            (state.bits, state.top) = (self.0.bits, self.0.top);
        }
        STATE.set(state);
    }
}

/// The value of a numerical expression whose sums are right to `prec` bits,
/// `None` as [`numeric_value`] (`_value_of_sums`).
///
/// A sum which cancels has lost its leading bits: the working precision is
/// raised by the bits lost until the bits asked are there, as SymPy's
/// `evalf_add` does (`lowergamma(77/2, 6)`, a difference of two numbers of 41
/// digits, had no right digit). A sum which is zero at every precision (a
/// hidden zero) stops at `max(4*prec, 256)` bits more: its value is the
/// rounding error at that precision, below any digit asked. A sum still short
/// of bits at the limit is tried once more at twice that precision. When the
/// bits asked are still not there, the expression is evaluated once more at the
/// last precision with the sums which kept fewer than [`FLUSH_BITS`] bits put to
/// 0 ([`EvaluationState::flush`]): their value is a rounding error, and so was
/// that of the functions of them (`sqrt((pi + 1)**2 - pi**2 - 2*pi - 1)` was
/// `1.8e-100` with 15 digits, all wrong: sympy/sympy#32168 EA5). With `refine`,
/// the functions and powers confirm their values with more exact arguments
/// ([`refined`]).
fn value_of_sums(e: &Basic, prec: usize, refine: bool) -> Option<Complex> {
    let _outer = OuterCounts(STATE.get());
    let with_flush = |flush: bool| {
        STATE.set(EvaluationState {
            bits: 0,
            top: 0,
            refine,
            flush,
        })
    };
    let mut working: usize = prec + GUARD;
    let base: usize = working + (4 * prec).max(256);
    let mut limit: usize = base;
    let mut value: Option<Complex> = None;
    let mut value_working: usize = working;
    let mut extended: bool = false;
    let mut reached: bool = false;
    for _ in 0..5 {
        with_flush(false);
        let attempt: Option<Complex> = numeric_value(e, working);
        let (lost, top) = (STATE.get().bits, STATE.get().top);
        if attempt.is_none() && extended {
            // the extra pass found no value (the Euler-Maclaurin value of
            // Sum(harmonic(i)/i**3, (i, 1, oo)) at twice the precision): the
            // value of the pass before it stands
            break;
        }
        value = attempt;
        value_working = working;
        if value.is_none() || lost <= (working - prec) as i64 - (GUARD / 2) as i64 {
            reached = true;
            break;
        }
        if working >= limit {
            let doubled: usize = (2 * limit).min(base + TOP_BITS as usize);
            if extended || doubled <= limit {
                break;
            }
            // still short of bits at the limit: once more at twice the
            // precision (1 - erf(15), 7.2e-100 under terms of size 1, was
            // 9.1e-100 at the 329 bits of the limit, and the exact value of
            // the integral of sympy/sympy#14637, 4.545e-102, was 4.535e-102:
            // the difference rounded to 0 there)
            extended = true;
            limit = doubled;
            working = doubled;
            continue;
        }
        // terms of a size 2**top which cancel: the result may be of a size 1
        // under them, the bits above 1 come on top of the usual limit
        // (erf(x).rewrite(fresnels) at 24 + 9*I/5, terms of 10**248 and the
        // value 1, was 0.0, airyai(x).rewrite(hyper) at 40 was 7.3e-40 for
        // 6.4e-75)
        limit = limit.max(base + top.clamp(0, TOP_BITS) as usize);
        working = if lost >= working as i64 {
            limit
        } else {
            limit.min(working + lost as usize)
        };
    }
    if !reached && value.is_some() {
        // still short of the bits asked: the sums which kept no bit are 0
        with_flush(true);
        value = numeric_value(e, value_working);
    }
    value
}

/// `e` with each float of fewer than `prec` bits given `prec` bits: the same
/// exact binary number, whose arithmetic (in a substitution, which evaluates)
/// is then rounded to `prec` bits and not to the precision the float was
/// written with (`floats_at`).
#[allow(clippy::mutable_key_type)]
pub fn floats_at(e: &Basic, prec: usize) -> Basic {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for f in e.preorder() {
        if let Head::Float { value, prec: own } = f.head() {
            if (*own as usize) < prec {
                rule.insert(f.clone(), Basic::float(value, prec as u32));
            }
        }
    }
    if rule.is_empty() {
        e.clone()
    } else {
        e.xreplace(&rule)
    }
}

/// `e` with each float replaced by the exact binary number it denotes.
#[allow(clippy::mutable_key_type)]
pub fn floats_as_rationals(e: &Basic) -> Basic {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for f in e.preorder() {
        if let Head::Float { value, .. } = f.head() {
            rule.insert(f.clone(), Basic::from_rational(value.clone()));
        }
    }
    e.xreplace(&rule)
}

/// Whether a value of a substitution contains a float (`has_float_value`).
pub fn has_float_value(values: &[(Basic, Basic)]) -> bool {
    values.iter().any(|(_, v)| v.preorder().iter().any(|n| n.is_float()))
}

/// The doublings of the precision of the floats substituted by [`evalf`]
/// until two values agree (`_FLOAT_DOUBLINGS`).
const FLOAT_DOUBLINGS: usize = 3;

/// The value to `prec` bits of `e` at the values `rules` which contain
/// floats, `None` when a symbol is left or the value is beyond the floats of
/// the core (`_value_at_floats`).
///
/// A float denotes an exact binary number, as in SymPy's `evalf` with `subs`;
/// but the substitution evaluates, and the arithmetic of the floats (`x**20`
/// at `x = 1.001`) was done at their own precision before any value was
/// computed, where no cancellation is counted: `expand((x - 1)**20)` at
/// `Float('1.001', 30)` was `-7.75e-26` for `1.0e-60`. The floats are
/// substituted at doubling precisions until two values agree (the last value
/// when they never do; a substitution without a value, the rounding of the
/// floats onto a pole, is passed over; two zeros, which the arithmetic of
/// floats gives when it cancels, do not agree).
#[allow(clippy::mutable_key_type)]
fn value_at_floats(e: &Basic, rules: &[(Basic, Basic)], prec: usize) -> PolyResult<Option<Basic>> {
    let mut work: usize = prec + GUARD;
    let mut previous: Option<Complex> = None;
    let mut last: Option<Basic> = None;
    for _ in 0..=FLOAT_DOUBLINGS {
        let raised: HashMap<Basic, Basic> = rules.iter().map(|(k, v)| (k.clone(), floats_at(v, work))).collect();
        let substituted: Basic = match super::function::doit(&e.xreplace(&raised)) {
            Ok(substituted) => substituted,
            // the functions which take no float here (log(1.001)): the exact number which it denotes
            Err(_) => {
                let exact: HashMap<Basic, Basic> =
                    rules.iter().map(|(k, v)| (k.clone(), floats_as_rationals(v))).collect();
                super::function::doit(&e.xreplace(&exact))?
            }
        };
        work *= 2;
        if !substituted.free_symbols().is_empty() {
            return Ok(None);
        }
        let value: Option<Complex> = value_to(&substituted, prec);
        last = Some(substituted);
        let Some(value) = value else {
            previous = None;
            continue;
        };
        let settled: bool = previous
            .as_ref()
            .is_some_and(|p| !is_zero(p) && !is_zero(&value) && agree(p, &value, prec));
        previous = Some(value);
        if settled {
            break;
        }
    }
    if let Some(l) = last {
        if l.exact_value().is_some_and(|v| v.is_zero()) {
            return Ok(Some(l)); // zero at every precision: SymPy keeps an exact zero
        }
    }
    let Some(value) = previous else {
        return Ok(None);
    };
    match from_complex(&value, prec) {
        Ok(found) => Ok(Some(found)),
        Err(raised) if crate::error::is_overflow(&raised) => Ok(None),
        Err(raised) => Err(raised),
    }
}

/// The most bits below the point at which [`off_the_breaks`] looks for the
/// side of a break on which a number lies (`_BREAK_BITS`).
const BREAK_BITS: i64 = 4096;

/// The nearest integer, a half to the even one (Python's `round`).
fn round_half_even(x: &Rat) -> Int {
    let floor: Int = floor_rat(x);
    let rest: Rat = x - rat_from_int(&floor);
    let half: Rat = rat(1, 2);
    if rest > half || (rest == half && bit(&floor, 0)) {
        floor + Int::ONE
    } else {
        floor
    }
}

fn magnitude_of(x: &Rat) -> Rat {
    if rat_is_negative(x) {
        -x.clone()
    } else {
        x.clone()
    }
}

/// `scale` times the real (or the imaginary) part of `e`, exact enough to
/// tell its side of the numbers `k + offset` with an integer `k`: the
/// precision is raised until the value differs from the nearest of them by
/// more than its error, and a value which never does (a number equal to it)
/// is that number. `None` for a value which is not found or not finite
/// (`_off_the_breaks`).
fn off_the_breaks(e: &Basic, imaginary: bool, scale: &Rat, offset: &Rat) -> Option<Rat> {
    if let Some(exact) = e.exact_value() {
        return Some(if imaginary { Rat::ZERO } else { exact * scale });
    }
    let mut prec: i64 = 64;
    loop {
        let value: Complex = value_to(e, prec as usize)?;
        let (re, im) = parts(&value);
        let found: Rat = real_to_fraction(if imaginary { &im } else { &re }).ok()? * scale;
        real_to_fraction(if imaginary { &re } else { &im }).ok()?;
        let exponent: i64 = if is_zero(&value) {
            0
        } else {
            exponent_of(&(&re * &re + &im * &im).sqrt())
        };
        let size: i64 = exponent.max(0) + bits(&numer(scale)) as i64 + 2;
        let error: Rat = if prec > size {
            rat_from_parts(Int::ONE, Int::ONE << (prec - size) as usize)
        } else {
            Rat::ONE
        };
        let nearest: Rat = offset + rat_from_int(&round_half_even(&(&found - offset)));
        if magnitude_of(&(&found - &nearest)) > error {
            return Some(found);
        }
        if prec > size + BREAK_BITS {
            return Some(nearest);
        }
        prec = 2 * prec + size;
    }
}

/// `float(e)` for a real numerical expression (`to_float`).
pub fn to_float(e: &Basic) -> PolyResult<f64> {
    let refused = || PolyError::Type(format!("cannot convert {} to a float", e));
    let (re, im) = parts(&value_to(e, 53).ok_or_else(refused)?);
    if !is_null(&im) {
        return Err(PolyError::Type(format!(
            "cannot convert the complex number {} to a float",
            e
        )));
    }
    Ok(re.to_f64().value())
}

/// The largest integer not above a real numerical expression (`to_floor`).
pub fn to_floor(e: &Basic) -> PolyResult<Int> {
    let refused = || PolyError::Type(format!("cannot convert {} to an integer", e));
    if let Some(exact) = e.exact_value() {
        return Ok(floor_rat(exact));
    }
    let value: Complex = value_to(e, 53).ok_or_else(refused)?;
    if !is_null(&parts(&value).1) {
        return Err(PolyError::Type(format!(
            "cannot convert the complex number {} to an integer",
            e
        )));
    }
    let found: Rat = off_the_breaks(e, false, &Rat::ONE, &Rat::ZERO).ok_or_else(refused)?;
    Ok(floor_rat(&found))
}

/// The integer part of a real numerical expression, towards zero (`to_int`).
pub fn to_int(e: &Basic) -> PolyResult<Int> {
    let below: Int = to_floor(e)?;
    if !is_negative(&below) {
        return Ok(below);
    }
    Ok(-to_floor(&super::mul::mul(&[Basic::negative_one(), e.clone()])?)?)
}

/// The value rounded to `n` decimal places (an integer when `n` is `None`),
/// the parts of a complex number separately (`Expr.round`).
pub fn round_places(e: &Basic, n: Option<i64>) -> PolyResult<Basic> {
    let undirected = |a: &Basic| matches!(a.head(), Head::ComplexInfinity | Head::NaN);
    let infinite = |a: &Basic| undirected(a) || matches!(a.head(), Head::Infinity | Head::NegativeInfinity);
    if infinite(e) {
        return Ok(e.clone());
    }
    if super::assumptions::is_number(e) && e.preorder().iter().any(infinite) {
        // the finite parts rounded, the infinite ones kept (each part was
        // rounded as a number, oo*I raised: sympy/sympy#32168 EF8)
        let Some((real, imaginary)) = crate::functions::elementary::complexes::as_real_imag(e, true, None)? else {
            return Ok(e.clone());
        };
        if undirected(&real) || undirected(&imaginary) {
            return Ok(e.clone()); // (an infinite direction: oo*(1 + I))
        }
        let part = |c: Basic| -> PolyResult<Basic> {
            if infinite(&c) {
                Ok(c)
            } else {
                round_places(&c, n)
            }
        };
        let (real, imaginary) = (part(real)?, part(imaginary)?);
        if imaginary == Basic::zero() {
            return Ok(real);
        }
        let turned: Basic = super::mul::mul(&[imaginary, Basic::imaginary_unit()])?;
        if real == Basic::zero() {
            return Ok(turned);
        }
        return super::add::add(&[real, turned]);
    }
    let places: i64 = n.unwrap_or(0);
    let power: Rat = rat_from_int(&Int::from(10u8).pow(places.unsigned_abs() as usize));
    let scale: Rat = if places < 0 { Rat::ONE / power } else { power };
    // (the parts on the right side of the ties: 5/2 + pi/10**20 was
    // rounded to 2, the tie at the working precision)
    let part = |imaginary: bool| {
        off_the_breaks(e, imaginary, &scale, &rat(1, 2))
            .ok_or_else(|| PolyError::Type(format!("cannot round the symbolic expression {}", e)))
    };
    let (real, imaginary): (Rat, Rat) = (part(false)?, part(true)?);
    let rounded = |x: &Rat| -> Basic {
        let value: Rat = rat_from_int(&round_half_even(x)) / &scale;
        if places <= 0 {
            return Basic::from_rational(value);
        }
        let whole: Int = floor_rat(&magnitude_of(&(x / &scale)));
        let digits: i64 = whole.to_string().len() as i64 + places;
        Basic::float(&value, super::float::dps_to_prec(digits))
    };
    let real: Basic = rounded(&real);
    if imaginary.is_zero() {
        return Ok(real);
    }
    let imaginary: Basic = super::mul::mul(&[rounded(&imaginary), Basic::imaginary_unit()])?;
    if real == Basic::zero() {
        return Ok(imaginary);
    }
    super::add::add(&[real, imaginary])
}

/// Whether the numbers `z1` and `z2` agree: within `tolerance*|z1|` when it
/// is given, else to the precision of the less precise float among them (15
/// digits for exact numbers) (`comp`).
pub fn comp(z1: &Basic, z2: &Basic, tolerance: Option<&Basic>) -> PolyResult<bool> {
    let missing = || crate::error::value_error("expecting 2 numbers".to_string());
    let a: Complex = numeric_value(z1, 64).ok_or_else(missing)?;
    let b: Complex = numeric_value(z2, 64).ok_or_else(missing)?;
    let modulus = |z: &Complex| -> Real {
        let (re, im) = parts(z);
        (&re * &re + &im * &im).sqrt().with_precision(64).value()
    };
    let difference: Real = modulus(&(&a - &b));
    if let Some(t) = tolerance {
        let t: Complex = value_to(t, 53).ok_or_else(missing)?;
        return Ok(difference <= parts(&t).0 * modulus(&a));
    }
    if is_null(&difference) {
        return Ok(true);
    }
    let digits: i64 = z1
        .preorder()
        .into_iter()
        .chain(z2.preorder())
        .filter_map(|f| f.float_precision())
        .map(super::float::prec_to_dps)
        .min()
        .unwrap_or(15)
        .min(15);
    let power: Rat = rat_from_int(&Int::from(10u8).pow((digits - 1).unsigned_abs() as usize));
    let bound: Rat = if digits >= 1 { Rat::ONE / power } else { power };
    Ok(difference < real_rat(&bound, 64))
}

/// `e` evaluated numerically to `n` digits, at the values `subs` of its
/// symbols (`evalf`).
#[allow(clippy::mutable_key_type)]
pub fn evalf(e: &Basic, n: usize, subs: &[(Basic, Basic)]) -> PolyResult<Basic> {
    let prec: usize = super::float::dps_to_prec(n as i64) as usize;
    let mut e: Basic = e.clone();
    if !subs.is_empty() {
        if has_float_value(subs) {
            if let Some(found) = value_at_floats(&e, subs, prec)? {
                return Ok(found);
            }
        }
        let rule: HashMap<Basic, Basic> = subs.iter().cloned().collect();
        e = super::function::doit(&e.xreplace(&rule))?;
    }
    if e.exact_value().is_some_and(|v| v.is_zero()) {
        return Ok(e); // SymPy keeps an exact zero
    }
    // (a sum with a closed form is the closed form evaluated: see evalf_form)
    if let Some(form) = crate::concrete::expr_with_limits::evalf_form(&e, prec)? {
        e = form;
    }
    if let Some(value) = value_to(&e, prec) {
        return match from_complex(&value, prec) {
            // a value which is no float of the core, an exact number: its
            // exponent is beyond the size allowed (exp(10**10)). The
            // expression is left as it is, numeric_value has its value
            Err(raised) if crate::error::is_overflow(&raised) => Ok(e),
            other => other,
        };
    }
    evalf_inside(&e, n)
}

/// The numerical evaluation of what a symbolic node contains, with SymPy's
/// conventions: the numerical factors of a product are evaluated as one number
/// (a coefficient `-1` is kept), the terms of a sum one by one (`I` is kept),
/// an integer exponent is kept, a function of a symbolic argument is left as
/// it is (`log(3*z/8 - 3*pi/8)`) (`_evalf_inside`).
fn evalf_inside(e: &Basic, n: usize) -> PolyResult<Basic> {
    use super::assumptions::is_number;
    use super::function::rebuild_evaluated;
    use super::mul::mul;
    if matches!(e.head(), Head::ImaginaryUnit) || e.args().is_empty() {
        return match e.as_rational() {
            Some(r) if !r.is_zero() => evalf(e, n, &[]),
            _ => Ok(e.clone()),
        };
    }
    match e.head() {
        Head::Add => {
            let mut terms: Vec<Basic> = Vec::new();
            for t in e.args() {
                terms.push(evalf_term(t, n)?);
            }
            super::add::add(&terms)
        }
        Head::Mul => {
            let mut numeric: Vec<Basic> = Vec::new();
            let mut symbolic: Vec<Basic> = Vec::new();
            for f in e.args() {
                if is_number(f) {
                    numeric.push(f.clone());
                } else {
                    symbolic.push(evalf_inside(f, n)?);
                }
            }
            let with_symbolic = |mut factors: Vec<Basic>| -> PolyResult<Basic> {
                factors.extend(symbolic.iter().cloned());
                mul(&factors)
            };
            if numeric.is_empty() {
                return mul(&symbolic);
            }
            if numeric.iter().all(is_unit) {
                return with_symbolic(numeric); // -I*x stays
            }
            let minus_one = |f: &Basic| -> bool { *f == Basic::negative_one() };
            if numeric.len() == 2 && minus_one(&numeric[0]) && numeric[1].is_add() {
                // SymPy: -(3.33 + I)/(p - 4.0), the sum factor term by term
                let _guard = super::parameters::distribute_guard(false);
                return with_symbolic(vec![Basic::negative_one(), evalf_inside(&numeric[1], n)?]);
            }
            let coefficient: Basic = mul(&numeric)?;
            if coefficient.is_add() {
                return with_symbolic(vec![evalf_inside(&coefficient, n)?]);
            }
            if coefficient == *e {
                // a product of numbers with no value (-atan(AccumBounds(0,
                // oo))): its factors one by one, the coefficient -1 kept; a
                // product which is nan that way, 0.0*zoo, stays as it is
                // (z/(-z) at a hidden zero z, in besselj(1, z):
                // sympy/sympy#32168 EA5)
                let mut factors: Vec<Basic> = Vec::new();
                for f in e.args() {
                    factors.push(if minus_one(f) { f.clone() } else { evalf_term(f, n)? });
                }
                let product: Basic = mul(&factors)?;
                return Ok(if matches!(product.head(), Head::NaN) {
                    e.clone()
                } else {
                    product
                });
            }
            with_symbolic(vec![evalf(&coefficient, n, &[])?])
        }
        Head::Pow => {
            let exponent: &Basic = &e.args()[1];
            let exponent: Basic = if exponent.is_integer_value() {
                exponent.clone()
            } else {
                evalf_term(exponent, n)?
            };
            rebuild_evaluated(e, vec![evalf_term(&e.args()[0], n)?, exponent])
        }
        // (an Application)
        Head::Function(_) | Head::Undefined(_) | Head::Piecewise | Head::Hyper | Head::MeijerG => Ok(e.clone()),
        _ => {
            let mut args: Vec<Basic> = Vec::new();
            for a in e.args() {
                args.push(if super::expr::is_expr(a) {
                    evalf_term(a, n)?
                } else {
                    a.clone()
                });
            }
            rebuild_evaluated(e, args)
        }
    }
}

/// A term or a base: as a number when it is one, else from inside; `I`, `-I`
/// and `I**e` keep the imaginary unit, as in SymPy (`_evalf_term`).
fn evalf_term(e: &Basic, n: usize) -> PolyResult<Basic> {
    let imaginary = |f: &Basic| -> bool { matches!(f.head(), Head::ImaginaryUnit) };
    if imaginary(e) || (e.is_mul() && e.args().iter().all(is_unit)) {
        return Ok(e.clone());
    }
    if e.is_pow() && imaginary(&e.args()[0]) {
        return super::function::rebuild_evaluated(e, vec![e.args()[0].clone(), evalf_term(&e.args()[1], n)?]);
    }
    if super::assumptions::is_number(e) {
        return evalf(e, n, &[]);
    }
    evalf_inside(e, n)
}

/// Whether `f` is `1`, `-1` or `I` (`_is_unit`).
fn is_unit(f: &Basic) -> bool {
    matches!(f.head(), Head::ImaginaryUnit) || *f == Basic::one() || *f == Basic::negative_one()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value as a decimal string with `digits` digits after the point.
    fn decimal(x: &Real, digits: usize) -> String {
        let scaled: Real = x * real_int(&Int::from(10u8).pow(digits), 400);
        let n: Int = scaled.round().to_int().value();
        let text: String = abs(&n).to_string();
        let (whole, fraction) = text.split_at(text.len() - digits);
        format!(
            "{}{}.{}",
            if is_negative(&n) { "-" } else { "" },
            if whole.is_empty() { "0" } else { whole },
            fraction
        )
    }

    #[test]
    fn powers_of_negative_reciprocals() {
        // the imaginary part -0 of a quotient put the logarithm below its cut; exp(0) had an unlimited precision
        let parse = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let value = |text: &str| -> (f64, f64) {
            let (re, im) = parts(&numeric_value(&parse(text), 60).unwrap());
            (re.to_f64().value(), im.to_f64().value())
        };
        for (text, re, im) in [
            ("(1/(cos(1) - 1))**(1/3)", 0.647857109815455, 1.1221214302450975),
            ("(1/(cos(1) - 1))**pi", -10.373154898988382, -4.944780723602915),
            ("(1/(1 - sqrt(2)))**sqrt(2)", -0.9260296569786705, -3.352429757886326),
        ] {
            let (x, y) = value(text);
            assert!(
                (x - re).abs() < 1e-12 && (y - im).abs() < 1e-12,
                "{}: {} {}",
                text,
                x,
                y
            );
        }
        let one: Complex = normalised(complex(Real::ONE, Real::ZERO), 80);
        assert!(one.ln().is_zero());
    }

    #[test]
    fn constants_against_mpmath() {
        // mpmath at 160 bits (48 digits)
        assert_eq!(
            decimal(&euler_gamma(200), 40),
            "0.5772156649015328606065120900824024310422"
        );
        assert_eq!(decimal(&catalan(200), 40), "0.9159655941772190150546035149323841107741");
        assert_eq!(
            decimal(&golden_ratio(200), 40),
            "1.6180339887498948482045868343656381177203"
        );
        assert_eq!(
            decimal(&tribonacci_constant(200), 40),
            "1.8392867552141611325518525646532866004242"
        );
        assert_eq!(
            decimal(&Real::pi(200), 40),
            "3.1415926535897932384626433832795028841972"
        );
    }

    #[test]
    fn values_of_expressions() {
        // (-1)**(1/2) = I, 2**(1/2) - 1, (1 + I)**2 = 2 I
        let minus_one_half = Basic::new(Head::Pow, vec![Basic::negative_one(), Basic::half()]);
        let (re, im) = parts(&numeric_value(&minus_one_half, 53).unwrap());
        assert!(re.to_f64().value().abs() < 1e-15 && (im.to_f64().value() - 1.0).abs() < 1e-15);
        let s = Basic::new(
            Head::Add,
            vec![
                Basic::negative_one(),
                Basic::new(Head::Pow, vec![Basic::int(2), Basic::half()]),
            ],
        );
        assert!((parts(&numeric_value(&s, 53).unwrap()).0.to_f64().value() - (2f64.sqrt() - 1.0)).abs() < 1e-15);
        let one_i = Basic::new(Head::Add, vec![Basic::one(), Basic::imaginary_unit()]);
        let (re, im) = parts(&numeric_value(&Basic::new(Head::Pow, vec![one_i, Basic::int(2)]), 53).unwrap());
        assert!(re.to_f64().value().abs() < 1e-15 && (im.to_f64().value() - 2.0).abs() < 1e-15);
        assert!(numeric_value(&Basic::oo(), 53).is_none());
        assert!(numeric_value(&crate::core::Symbol::new("x", &[]).0, 53).is_none());
    }

    /// The exponent has more bits than dashu's exponents: no value came back,
    /// and `evalf` kept the one of the base rounded to 1.
    #[test]
    fn a_huge_power_of_a_number_next_to_one() {
        let n: Int = Int::from(10u8).pow(20);
        let one: Real = real_int(&Int::ONE, 300);
        let base: Real = &one + &(&one / &real_int(&n, 300));
        let value = |b: &Real, n: &Int| -> Option<f64> {
            power(
                &complex_real(b.clone(), 300),
                &Basic::integer(n.clone()),
                &complex_real(real_int(n, 300), 300),
                200,
            )
            .map(|v| parts(&v).0.to_f64().value())
        };
        let e: f64 = std::f64::consts::E;
        assert!((value(&base, &n).expect("a value") - e).abs() < 1e-12);
        assert!((value(&-base.clone(), &(&n + Int::ONE)).expect("a value") + e).abs() < 1e-12);
        assert!((value(&base, &-n.clone()).expect("a value") - 1.0 / e).abs() < 1e-12);
        assert!(value(&real_int(&Int::from(2u8), 300), &n).is_none());
    }
}
