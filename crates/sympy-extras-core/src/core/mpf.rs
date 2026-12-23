//! The binary floats of mpmath (`mpmath/libmp`) as far as the floats of the
//! core need them: an exact number `man*2**exp`, rounded where mpmath rounds
//! and in the direction in which it rounds, so that a power of floats
//! ([`power`]) and the digits of a float ([`super::float`]) have the bits of
//! the Python. The logarithm, the exponential, the sine and the cosine are
//! those of `dashu-float` with 40 bits more than asked, rounded.
//!
//! # Not ported
//!
//! The infinities and `nan` (the floats of the core are finite).

// PORTED FROM MPMATH: mpmath/libmp/libmpf.py (normalize, mpf_pow_int, mpf_div, mpf_sqrt), mpmath/libmp/libelefun.py
// (mpf_pow), mpmath/libmp/libmpc.py (mpc_pow_mpf, mpc_pow_int, mpc_sqrt, mpc_exp, mpc_log), the real base only
// Copyright (c) 2005-2021 Fredrik Johansson and mpmath contributors. BSD 3-clause license.
// Changes: strict typing, exact integers with an exponent of 64 bits.

use crate::error::{check_exact_size, overflow, PolyResult};
use crate::numbers::*;

use super::evalf::{parts, Complex, Real};

/// The direction of a rounding: to the nearest (half to even), or toward
/// zero (`round_nearest`, `round_down`, mpmath's `round_fast`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rounding {
    Nearest,
    Down,
}

use Rounding::{Down, Nearest};

/// `man*2**exp` with an odd `man` (or zero).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mpf {
    pub man: Int,
    pub exp: i64,
}

/// `m >> shift` of a nonnegative `m`, rounded.
fn shift_rounded(m: Int, shift: usize, rounding: Rounding) -> Int {
    let up: bool = rounding == Nearest
        && bit(&m, shift - 1)
        && (bit(&m, shift) || m.trailing_zeros().is_some_and(|zeros| zeros < shift - 1));
    let quotient: Int = m >> shift;
    if up {
        quotient + int(1)
    } else {
        quotient
    }
}

impl Mpf {
    /// `man*2**exp` rounded to `prec` bits (`from_man_exp`).
    pub fn new(man: Int, exp: i64, prec: usize, rounding: Rounding) -> Mpf {
        let length: usize = bits(&man) as usize;
        if length <= prec {
            return Mpf::exact(man, exp);
        }
        let shift: usize = length - prec;
        let negative: bool = is_negative(&man);
        let magnitude: Int = shift_rounded(abs(&man), shift, rounding);
        Mpf::exact(if negative { -magnitude } else { magnitude }, exp + shift as i64)
    }

    /// `man*2**exp`, exactly.
    pub fn exact(man: Int, exp: i64) -> Mpf {
        if man.is_zero() {
            return Mpf { man, exp: 0 };
        }
        let zeros: usize = man.trailing_zeros().unwrap_or(0);
        Mpf {
            man: man >> zeros,
            exp: exp + zeros as i64,
        }
    }

    /// `p/q` rounded to `prec` bits (`mpf(p)/q`: the numerator first).
    pub fn quotient(value: &Rat, prec: usize) -> Mpf {
        let p: Mpf = Mpf::new(numer(value), 0, prec, Nearest);
        p.div(&Mpf::exact(denom(value), 0), prec, Nearest)
    }

    pub fn is_zero(&self) -> bool {
        self.man.is_zero()
    }

    pub fn is_negative(&self) -> bool {
        is_negative(&self.man)
    }

    pub fn neg(&self) -> Mpf {
        Mpf {
            man: -self.man.clone(),
            exp: self.exp,
        }
    }

    /// `e` with `2**(e - 1) <= |x| < 2**e`.
    pub fn magnitude(&self) -> i64 {
        self.exp + bits(&self.man) as i64
    }

    /// The exact product.
    pub fn mul(&self, other: &Mpf) -> Mpf {
        Mpf::exact(&self.man * &other.man, self.exp + other.exp)
    }

    pub fn round(self, prec: usize, rounding: Rounding) -> Mpf {
        Mpf::new(self.man, self.exp, prec, rounding)
    }

    /// The quotient by a nonzero number (`mpf_div`).
    pub fn div(&self, other: &Mpf, prec: usize, rounding: Rounding) -> Mpf {
        if self.is_zero() {
            return self.clone();
        }
        let negative: bool = self.is_negative() != other.is_negative();
        let (s, t) = (abs(&self.man), abs(&other.man));
        // (5 bits more than asked, and a last bit for the remainder)
        let extra: usize = (prec as i64 - bits(&s) as i64 + bits(&t) as i64 + 5).max(5) as usize;
        let (mut quotient, remainder) = div_rem_trunc(&(s << extra), &t);
        let mut exp: i64 = self.exp - other.exp - extra as i64;
        if !remainder.is_zero() {
            quotient = (quotient << 1usize) + int(1);
            exp -= 1;
        }
        Mpf::new(if negative { -quotient } else { quotient }, exp, prec, rounding)
    }

    /// The square root of a nonnegative number (`mpf_sqrt`).
    pub fn sqrt(&self, prec: usize, rounding: Rounding) -> Mpf {
        if self.is_zero() {
            return self.clone();
        }
        let (mut man, mut exp) = (self.man.clone(), self.exp);
        if exp.rem_euclid(2) == 1 {
            exp -= 1;
            man <<= 1usize;
        }
        let mut shift: i64 = (2 * prec as i64 - bits(&man) as i64 + 8).max(8);
        shift += shift & 1;
        man <<= shift as usize;
        let mut root: Int = isqrt(&man);
        let mut e: i64 = (exp - shift) / 2;
        if &root * &root != man {
            root = (root << 1usize) + int(1);
            e -= 1;
        }
        Mpf::new(root, e, prec, rounding)
    }

    /// `self**n` (`mpf_pow_int`), with mpmath's directions of rounding;
    /// `OverflowError` for a result whose exponent is out of reach.
    pub fn pow_int(&self, n: &Int, prec: usize, rounding: Rounding) -> PolyResult<Mpf> {
        if n.is_zero() {
            return Ok(Mpf::exact(int(1), 0));
        }
        if *n == int(1) {
            return Ok(self.clone().round(prec, rounding));
        }
        if self.is_zero() {
            return if is_negative(n) {
                Err(crate::error::zero_division("division by zero"))
            } else {
                Ok(self.clone())
            };
        }
        let one: Mpf = Mpf::exact(int(1), 0);
        if *n == int(-1) {
            return Ok(one.div(self, prec, rounding));
        }
        if is_negative(n) {
            // (the reciprocal rounding of `down` is `up`, of a number which
            // is then divided: 5 bits below the last one)
            return Ok(one.div(&self.pow_int(&-n.clone(), prec + 5, rounding)?, prec, rounding));
        }
        let negative: bool = self.is_negative() && bit(n, 0);
        let signed = |m: Int| -> Int {
            if negative {
                -m
            } else {
                m
            }
        };
        let man: Int = abs(&self.man);
        let out_of_reach = || overflow(format!("the binary exponent of the power by {} is out of reach", n));
        if man == int(1) {
            let e: Int = Int::from(self.exp) * n;
            return Ok(Mpf::exact(
                signed(int(1)),
                i64::try_from(&e).map_err(|_| out_of_reach())?,
            ));
        }
        let bc: u64 = bits(&man);
        if Int::from(bc) * n < int(1000) {
            let k: usize = usize::try_from(n).map_err(|_| out_of_reach())?;
            return Ok(Mpf::new(signed(man.pow(k)), self.exp * k as i64, prec, rounding));
        }
        // binary exponentiation, each product cut to the working precision
        let work: usize = prec + 4 * bits(n) as usize + 4;
        let cut = |m: Int, e: i64| -> (Int, i64) {
            let length: usize = bits(&m) as usize;
            if length > work {
                (m >> (length - work), e + (length - work) as i64)
            } else {
                (m, e)
            }
        };
        let (mut pm, mut pe): (Int, i64) = (int(1), 0);
        let (mut m, mut e): (Int, i64) = (man, self.exp);
        let length: usize = bits(n) as usize;
        for k in 0..length {
            if bit(n, k) {
                (pm, pe) = cut(pm * &m, pe.checked_add(e).ok_or_else(out_of_reach)?);
            }
            if k + 1 < length {
                (m, e) = cut(&m * &m, e.checked_mul(2).ok_or_else(out_of_reach)?);
            }
        }
        Ok(Mpf::new(signed(pm), pe, prec, rounding))
    }

    /// The float of `dashu-float` with the same value, at a precision of
    /// `prec` bits at least.
    pub fn to_real(&self, prec: usize) -> Real {
        let wp: usize = prec.max(bits(&self.man) as usize);
        Real::from_parts(self.man.clone(), self.exp as isize)
            .with_precision(wp)
            .value()
    }

    /// The exact value of a finite float.
    pub fn from_real(x: &Real) -> Mpf {
        Mpf::exact(x.repr().significand().clone(), x.repr().exponent() as i64)
    }

    /// The logarithm of a positive number (`mpf_log`).
    pub fn ln(&self, prec: usize, rounding: Rounding) -> Mpf {
        if self.man == int(1) && self.exp == 0 {
            return Mpf::exact(Int::ZERO, 0);
        }
        // the bits which cancel next to 1
        let difference: Rat = self.minus_one_near_one();
        let mut wp: usize = prec + 40;
        if !difference.is_zero() {
            wp += (bits(&denom(&difference)) as i64 - bits(&numer(&difference)) as i64).max(0) as usize;
        }
        Mpf::from_real(&self.to_real(wp).ln()).round(prec, rounding)
    }

    /// `x - 1` when `1/2 <= x < 2`, otherwise zero.
    fn minus_one_near_one(&self) -> Rat {
        if !(0..=1).contains(&self.magnitude()) || self.exp > 0 {
            return Rat::ZERO;
        }
        rat_from_parts(self.man.clone(), int(1) << (-self.exp) as usize) - Rat::ONE
    }

    /// The exponential (`mpf_exp`), of a number below `2**40`.
    pub fn exp(&self, prec: usize, rounding: Rounding) -> Mpf {
        if self.is_zero() {
            return Mpf::exact(int(1), 0);
        }
        let magnitude: i64 = self.magnitude();
        if magnitude < -(prec as i64) - 14 {
            // 1 + eps
            return match (rounding, self.is_negative()) {
                (Down, true) => Mpf::exact((int(1) << prec) - int(1), -(prec as i64)),
                _ => Mpf::exact(int(1), 0),
            };
        }
        let wp: usize = prec + 40 + magnitude.max(0) as usize;
        Mpf::from_real(&self.to_real(wp).exp()).round(prec, rounding)
    }

    /// The cosine and the sine (`mpf_cos_sin`).
    pub fn cos_sin(&self, prec: usize, rounding: Rounding) -> (Mpf, Mpf) {
        let magnitude: i64 = self.magnitude();
        let mut wp: usize = prec + 40 + magnitude.unsigned_abs() as usize;
        loop {
            let angle: Real = self.to_real(wp).with_precision(wp).value();
            let zero: Real = Real::ZERO.with_precision(wp).value();
            let (re, im) = parts(&Complex::from_parts(zero, angle).exp());
            let (c, s) = (Mpf::from_real(&re), Mpf::from_real(&im));
            // near a zero of one of them its bits are lost
            let least: i64 = c.magnitude().min(s.magnitude());
            let enough: bool = !c.is_zero() && !s.is_zero() && wp as i64 + least >= prec as i64 + 30;
            if enough || self.is_zero() || wp > 8 * (prec + magnitude.unsigned_abs() as usize) + 4096 {
                return (c.round(prec, rounding), s.round(prec, rounding));
            }
            wp *= 2;
        }
    }

    /// The exact value, `OverflowError` when it is too long to be written
    /// (`mpf_to_fraction`).
    pub fn to_rat(&self) -> PolyResult<Rat> {
        check_exact_size(
            &Int::from(self.exp.unsigned_abs()),
            &format!("a floating point number with the binary exponent {}", self.exp),
        )?;
        Ok(if self.exp >= 0 {
            rat_from_int(&(self.man.clone() << self.exp as usize))
        } else {
            rat_from_parts(self.man.clone(), int(1) << (-self.exp) as usize)
        })
    }
}

/// `base**exponent` on the principal branch, the real and the imaginary part
/// (`mpmath.power` of two real numbers at `prec` bits: `mpf_pow`, for a
/// negative base with a fractional exponent `mpc_pow_mpf`).
pub fn power(base: &Mpf, exponent: &Mpf, prec: usize) -> PolyResult<(Mpf, Mpf)> {
    let zero: Mpf = Mpf::exact(Int::ZERO, 0);
    if exponent.exp >= 0 {
        let n: Int = exponent.man.clone() << exponent.exp as usize;
        return Ok((base.pow_int(&n, prec, Nearest)?, zero));
    }
    let n: &Int = &exponent.man;
    if base.is_negative() {
        // mpc_pow_mpf
        if exponent.exp == -1 {
            // the square root is an imaginary number
            let root: Mpf = base.neg().sqrt(prec + 10, Down);
            let value: Mpf = root.pow_int(n, prec, Nearest)?;
            return Ok(match u8::try_from(mod_floor(n, &int(4))).unwrap_or(0) {
                0 => (value, zero),
                1 => (zero, value),
                2 => (value.neg(), zero),
                _ => (zero, value.neg()),
            });
        }
        let pi: Mpf = Mpf::from_real(&Real::pi(prec + 50)).round(prec + 10, Down);
        let real: Mpf = base.neg().ln(prec + 10, Down).mul(exponent).round(prec + 10, Down);
        let imaginary: Mpf = pi.mul(exponent).round(prec + 10, Down);
        let magnitude: Mpf = real.exp(prec + 4, Nearest);
        let (c, s) = imaginary.cos_sin(prec + 4, Nearest);
        return Ok((
            magnitude.mul(&c).round(prec, Nearest),
            magnitude.mul(&s).round(prec, Nearest),
        ));
    }
    // s**(n/2) = sqrt(s)**n
    if exponent.exp == -1 {
        if *n == int(1) {
            return Ok((base.sqrt(prec, Nearest), zero));
        }
        let root: Mpf = base.sqrt(prec + 10, Nearest);
        return Ok((root.pow_int(n, prec, Nearest)?, zero));
    }
    // s**t = exp(t*log(s))
    let c: Mpf = base.ln(prec + 10, Nearest);
    Ok((exponent.mul(&c).exp(prec, Nearest), zero))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn float(p: i64, q: i64) -> Mpf {
        Mpf::quotient(&rat(p, q), 53)
    }

    /// The values of `mpmath.power` at 63 bits (mpmath 1.3.0).
    #[test]
    fn powers() {
        // 2.5**0.5 = 1.5811388300841896660...
        let (re, im) = power(&float(5, 2), &float(1, 2), 63).unwrap();
        assert!(im.is_zero());
        let square: Rat = re.to_rat().unwrap() * re.to_rat().unwrap();
        assert!((square - rat(5, 2)).to_f64().value().abs() < 1e-17);
        // (-8.0)**(1/3) = 1 + sqrt(3)*I
        let (re, im) = power(&float(-8, 1), &float(1, 3), 63).unwrap();
        assert!((re.to_rat().unwrap().to_f64().value() - 1.0).abs() < 1e-15);
        assert!((im.to_rat().unwrap().to_f64().value() - 3f64.sqrt()).abs() < 1e-15);
        // the parity of an exponent decides the sign
        assert_eq!(
            float(-1, 1).pow_int(&int(1_000_001), 53, Nearest).unwrap(),
            float(-1, 1)
        );
    }

    #[test]
    fn roundings() {
        assert_eq!(Mpf::new(int(5), 0, 2, Nearest), Mpf::exact(int(4), 0));
        assert_eq!(Mpf::new(int(7), 0, 2, Nearest), Mpf::exact(int(8), 0));
        assert_eq!(Mpf::new(int(7), 0, 2, Down), Mpf::exact(int(6), 0));
        assert_eq!(Mpf::new(int(-7), 0, 2, Down), Mpf::exact(int(-6), 0));
        assert_eq!(Mpf::exact(int(9), -2).sqrt(20, Nearest), Mpf::exact(int(3), -1));
    }
}
