//! Port of `sympy_extras/core/power.py`: [`integer_root_parts`] (the
//! decomposition of `p**e` for a positive integer `p` and `0 < e < 1`) and
//! the evaluation of powers, [`pow`] and [`number_pow`].
//!
//! The branches of the Python `pow` which build functions not in the Rust
//! core yet (`exp`, `Abs`, `re`, `floor`, `sign`, the relationals) are the
//! error `NotImplemented`, as are `Float`, `Order` and the accumulation
//! bounds.

use crate::error::{not_ported, zero_division, PolyResult};
use crate::ntheory::factorint;
use crate::numbers::*;

use super::add::add;
use super::assumptions::Predicate;
use super::basic::{Basic, Head};
use super::expr::{
    as_base_exp, as_coeff_mul, coeff, factors_of, is, is_false, is_rational_value, is_true, is_zero_number,
};
use super::mpf::Mpf;
use super::mul::mul;
use super::numbers::number_mul;
use super::parameters::{divide_error, evaluate};
use crate::functions::elementary::complexes::{abs_, im, re, real_imag_parts};

/// The integers up to this size are factored completely to find their
/// perfect powers; larger ones only by trial division up to [`TRIAL`].
pub const FULL_FACTORING_BITS: u64 = 64;

/// The trial division bound for the large integers.
pub const TRIAL: u64 = 1 << 16;

/// `p**e` for a positive integer `p` and `0 < e = m/n < 1` as `(r, t, g)`
/// with `p**e == r * t**(g/n)`, `g/n < 1` and `t**g` free of `n`-th powers
/// in the factorisation used (complete below 64 bits, by trial division
/// above).
pub fn integer_root_parts(p: &Int, e: &Rat) -> (Int, Int, Int) {
    // the factorisations are kept: a power is evaluated, then its facts ask
    // again, once per rebuilt node (the Abel solver's checks rebuilt the
    // same powers of large integers thousands of times, 299 s against
    // Python's 12 s)
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(Int, Rat), (Int, Int, Int)>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let key: (Int, Rat) = (p.clone(), e.clone());
    if let Some(found) = cache.lock().expect("the root cache").get(&key) {
        return found.clone();
    }
    let found: (Int, Int, Int) = integer_root_parts_uncached(p, e);
    let mut table = cache.lock().expect("the root cache");
    if table.len() > 4096 {
        table.clear();
    }
    table.insert(key, found.clone());
    found
}

fn integer_root_parts_uncached(p: &Int, e: &Rat) -> (Int, Int, Int) {
    let (m, n) = (numer(e), denom(e));
    let factors = if bits(p) <= FULL_FACTORING_BITS {
        factorint(p, None)
    } else {
        factorint(p, Some(&Int::from(TRIAL)))
    };
    let mut r: Int = Int::ONE;
    let mut remainders: Vec<(Int, Int)> = Vec::new();
    for (prime, multiplicity) in factors {
        let (q, rem) = div_mod_floor(&(Int::from(multiplicity) * &m), &n);
        r *= prime.pow(usize::try_from(&q).expect("a small exponent"));
        if !rem.is_zero() {
            remainders.push((prime, rem));
        }
    }
    if remainders.is_empty() {
        return (r, Int::ONE, Int::ZERO);
    }
    let mut g: Int = Int::ZERO;
    for (_, rem) in &remainders {
        g = gcd(&g, rem);
    }
    let mut t: Int = Int::ONE;
    for (prime, rem) in &remainders {
        t *= prime.pow(usize::try_from(&div_floor(rem, &g)).expect("a small exponent"));
    }
    (r, t, g)
}

/// Whether `pow(base, exp)` keeps the node `Pow(base, exp)` for a positive
/// rational `base` and a rational `exp` with denominator `> 1` (the base is
/// then not a perfect power of the exponent's denominator, and the power is
/// irrational): an integer base above 1, `0 < exp < 1`, and
/// [`integer_root_parts`] giving `(1, base, numerator)`. This is what the
/// rational branch of `pow` decides; it is used by the assumptions until
/// `pow` is ported.
pub fn rational_power_is_kept(base: &Rat, exp: &Rat) -> bool {
    if !base.is_int() || *base <= Rat::ONE || *exp <= Rat::ZERO || *exp >= Rat::ONE {
        return false;
    }
    let (r, t, g) = integer_root_parts(base.numerator(), exp);
    r.is_one() && t == *base.numerator() && g == numer(exp)
}

pub(crate) fn pow_node(base: Basic, exp: Basic) -> Basic {
    Basic::new(Head::Pow, vec![base, exp])
}

pub(super) fn floor_rat(v: &Rat) -> Int {
    div_floor(&numer(v), &denom(v))
}

/// `(-1)**e` with the exponent reduced to `(0, 1]`, as SymPy.
pub fn minus_one_pow(e: &Rat) -> Basic {
    let two: Rat = rat(2, 1);
    // in (-1, 1]
    let mut reduced: Rat = e - &two * rat_from_int(&floor_rat(&((e + Rat::ONE) / &two)));
    let mut sign: i64 = 1;
    if rat_is_negative(&reduced) {
        reduced += Rat::ONE;
        sign = -1;
    }
    if reduced.is_zero() {
        return Basic::int(sign);
    }
    if reduced == Rat::ONE {
        return Basic::int(-sign);
    }
    if reduced == rat(1, 2) {
        return if sign > 0 {
            Basic::imaginary_unit()
        } else {
            Basic::new(Head::Mul, vec![Basic::negative_one(), Basic::imaginary_unit()])
        };
    }
    let base: Basic = pow_node(Basic::negative_one(), Basic::from_rational(reduced));
    if sign > 0 {
        base
    } else {
        Basic::new(Head::Mul, vec![Basic::negative_one(), base])
    }
}

/// `b**e` for a non-integer rational exponent (`_rational_pow`).
fn rational_pow(b: &Rat, e: &Rat) -> PolyResult<Basic> {
    if *b == Rat::ONE {
        return Ok(Basic::one());
    }
    if rat_is_negative(e) {
        // b**(-m/n) = b**(k - m/n) * b**(-k) with k = ceil(m/n)
        let k: Int = -floor_rat(e);
        let shifted: Rat = rat_from_int(&k) + e;
        let power: Rat = rat_from_parts(
            numer(b).pow(usize::try_from(&k).expect("a small exponent")),
            denom(b).pow(usize::try_from(&k).expect("a small exponent")),
        );
        return mul(&[rational_pow(b, &shifted)?, Basic::from_rational(recip(&power))]);
    }
    if denom(b) > Int::ONE {
        let k: Int = -floor_rat(&-e);
        let k_rat: Rat = rat_from_int(&k);
        let p: Int = numer(b);
        let q: Int = denom(b);
        let first: Basic = if p != Int::ONE {
            rational_pow(&rat_from_int(&p), e)?
        } else {
            Basic::one()
        };
        let second: Basic = if k_rat != *e {
            rational_pow(&rat_from_int(&q), &(&k_rat - e))?
        } else {
            Basic::one()
        };
        let third: Basic = Basic::from_rational(rat_from_parts(
            Int::ONE,
            q.pow(usize::try_from(&k).expect("a small exponent")),
        ));
        return mul(&[first, second, third]);
    }
    let integer_part: Int = floor_rat(e);
    let fraction: Rat = e - rat_from_int(&integer_part);
    let p: Int = numer(b);
    let (r, t, g) = integer_root_parts(&abs(&p), &fraction);
    let coefficient: Int = p.pow(usize::try_from(&integer_part).expect("a small exponent")) * &r;
    let coefficient_node: Basic = Basic::integer(coefficient.clone());
    let n: Int = denom(&fraction);
    if !rat_is_negative(b) {
        if t == Int::ONE {
            return Ok(coefficient_node);
        }
        let radical: Basic = pow_node(Basic::integer(t), Basic::from_rational(rat_from_parts(g, n)));
        if coefficient == Int::ONE {
            return Ok(radical);
        }
        return Ok(Basic::new(Head::Mul, vec![coefficient_node, radical]));
    }
    // a negative base: (-1)**f is I for a half-integer exponent, otherwise
    // the sign stays with the n-th power free part when it is not a perfect
    // power
    let unit: Basic = minus_one_pow(&fraction);
    let mut parts: Vec<Basic> = vec![coefficient_node];
    if unit.is_pow() && g == numer(&fraction) && t > Int::ONE {
        parts.push(pow_node(Basic::integer(-t), Basic::from_rational(fraction)));
    } else if t == Int::ONE {
        parts.push(unit);
    } else {
        parts.push(unit);
        parts.push(pow_node(Basic::integer(t), Basic::from_rational(rat_from_parts(g, n))));
    }
    mul(&parts)
}

/// A power with a float base or exponent (`_float_pow`): an integer
/// exponent which is not a float is exact; the other powers are mpmath's
/// ([`super::mpf::power`]) at 10 bits more, rounded.
fn float_pow(vb: &Rat, ve: &Rat, float_exponent: bool, prec: u32) -> PolyResult<Basic> {
    let exact_bits: Int = abs(&numer(ve)) * Int::from(bits(&numer(vb)) + bits(&denom(vb)));
    if ve.is_int() && !float_exponent && exact_bits <= Int::from(EXACT_FLOAT_POWER) {
        // (exactly, then rounded; a power whose exact value is long is
        // computed numerically below: 2.5**(10**12) exactly is 10**12
        // bits before the rounding)
        let n: Int = numer(ve);
        // (0 and the powers of 1 have few bits whatever the exponent)
        let k: usize = usize::try_from(abs(&n))
            .map_err(|_| crate::error::overflow(format!("the exponent {} of a float is too large", n)))?;
        let power: Rat = rat_from_parts(numer(vb).pow(k), denom(vb).pow(k));
        return Ok(Basic::float(&if is_negative(&n) { recip(&power) } else { power }, prec));
    }
    // mpmath's value is exact again (_mpf_to_fraction): OverflowError when
    // its binary exponent, about e*log2(|b|), is above the size allowed
    let log2_base: f64 = log2_abs(vb);
    let exponent: f64 = ve.to_f64().value() * log2_base;
    if exponent.abs() > (crate::error::MAX_EXACT_BITS + (1 << 20)) as f64 {
        return Err(crate::error::overflow(format!(
            "a floating point number with the binary exponent {} is an exact number of about {} bits, more than \
             the {} bits allowed",
            exponent as i128,
            exponent.abs() as u128,
            crate::error::MAX_EXACT_BITS
        )));
    }
    let work: usize = prec as usize + 10;
    let base: Mpf = Mpf::quotient(vb, work);
    let (real, imaginary) = super::mpf::power(&base, &Mpf::quotient(ve, work), work)?;
    let real: Basic = Basic::float(&real.to_rat()?, prec);
    if imaginary.is_zero() {
        return Ok(real);
    }
    let imaginary: Basic = Basic::float(&imaginary.to_rat()?, prec);
    add(&[real, mul(&[imaginary, Basic::imaginary_unit()])?])
}

/// Powers involving `oo`, `-oo` or `zoo` (`_infinite_pow`).
fn infinite_pow(b: &Basic, e: &Basic) -> PolyResult<Basic> {
    if let Some(ev) = e.exact_value() {
        let sign: i32 = e.number_sign();
        return Ok(match b.head() {
            Head::Infinity => {
                if sign > 0 {
                    Basic::oo()
                } else {
                    Basic::zero()
                }
            }
            Head::NegativeInfinity => {
                if sign < 0 {
                    Basic::zero()
                } else if ev.is_int() {
                    if bit(&numer(ev), 0) {
                        Basic::negative_oo()
                    } else {
                        Basic::oo()
                    }
                } else {
                    mul(&[Basic::oo(), number_pow(&Basic::negative_one(), e)?])?
                }
            }
            Head::ComplexInfinity => {
                if sign > 0 {
                    Basic::zoo()
                } else {
                    Basic::zero()
                }
            }
            _ => Basic::nan(),
        });
    }
    if matches!(e.head(), Head::ComplexInfinity) {
        return Ok(Basic::nan());
    }
    if !b.is_finite_number() {
        return Ok(match b.head() {
            Head::Infinity => {
                if matches!(e.head(), Head::Infinity) {
                    Basic::oo()
                } else {
                    Basic::zero()
                }
            }
            Head::NegativeInfinity => {
                if matches!(e.head(), Head::Infinity) {
                    Basic::nan()
                } else {
                    Basic::zero()
                }
            }
            _ => Basic::nan(),
        });
    }
    let Some(vb) = b.exact_value() else {
        return Ok(Basic::nan());
    };
    let one: Rat = Rat::ONE;
    let minus_one: Rat = -Rat::ONE;
    Ok(match e.head() {
        Head::Infinity => {
            if *vb > one {
                Basic::oo()
            } else if *vb == one || *vb == minus_one {
                Basic::nan()
            } else if *vb > minus_one && *vb < one {
                Basic::zero()
            } else {
                Basic::zoo()
            }
        }
        Head::NegativeInfinity => {
            if *vb > one || *vb < minus_one {
                Basic::zero()
            } else if *vb == one || *vb == minus_one {
                Basic::nan()
            } else if vb.is_zero() {
                Basic::zoo()
            } else if !rat_is_negative(vb) {
                Basic::oo()
            } else {
                Basic::zoo()
            }
        }
        _ => Basic::nan(),
    })
}

/// `b**e` for two numbers (the result need not be a number).
pub fn number_pow(b: &Basic, e: &Basic) -> PolyResult<Basic> {
    if matches!(e.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if e.as_rational().is_some_and(|v| v.is_zero()) {
        return Ok(Basic::one());
    }
    if matches!(b.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if is_rational_value(e, 1) {
        return Ok(b.clone());
    }
    if !b.is_finite_number() || !e.is_finite_number() {
        return infinite_pow(b, e);
    }
    let (vb, ve) = (
        b.exact_value().expect("a finite number"),
        e.exact_value().expect("a finite number"),
    );
    if *vb == Rat::ONE && !b.is_float() {
        return Ok(Basic::one());
    }
    if vb.is_zero() {
        if *ve > Rat::ZERO {
            return Ok(if b.is_float() && e.is_float() {
                Basic::float(&Rat::ZERO, 53)
            } else {
                Basic::zero()
            });
        }
        if divide_error() {
            return Err(zero_division("division by zero"));
        }
        return Ok(Basic::zoo());
    }
    if let Some(prec) = super::numbers::float_operand_precision(b, e) {
        return float_pow(vb, ve, e.is_float(), prec);
    }
    if ve.is_int() {
        let n: Int = numer(ve);
        check_power_size(vb, &n)?;
        if abs(&numer(vb)) == Int::ONE && denom(vb) == Int::ONE {
            // (-1)**n by the parity of n, whatever its size (Python's power of the integer)
            return Ok(if rat_is_negative(vb) && bit(&n, 0) {
                Basic::negative_one()
            } else {
                Basic::one()
            });
        }
        let k: usize = usize::try_from(abs(&n)).map_err(|_| not_ported("a rational to a huge integer power"))?;
        let power: Rat = rat_from_parts(numer(vb).pow(k), denom(vb).pow(k));
        return Ok(Basic::from_rational(if is_negative(&n) {
            recip(&power)
        } else {
            power
        }));
    }
    check_power_size(vb, &floor_rat(&rat_from_parts(abs(&numer(ve)), denom(ve))))?;
    rational_pow(vb, ve)
}

/// `OverflowError` when `base**exponent` is an exact number above the
/// size allowed (`_check_power_size`, [`crate::error::check_exact_size`]:
/// `3**(10**10)` is 2 GB of digits).
fn check_power_size(base: &Rat, exponent: &Int) -> PolyResult<()> {
    let size: u64 = bits(&numer(base)).max(bits(&denom(base))) - 1;
    let magnitude: Int = abs(exponent);
    if size > 0 && magnitude > Int::from(64u8) {
        let shown_base: String = if denom(base) == Int::ONE {
            shown(&numer(base))
        } else {
            format!("({}/{})", shown(&numer(base)), shown(&denom(base)))
        };
        crate::error::check_exact_size(
            &(Int::from(size) * &magnitude),
            &format!("the power {}**{}", shown_base, shown(exponent)),
        )?;
    }
    Ok(())
}

/// A possibly huge integer for a message (`_shown`: its decimal form may
/// not be affordable either).
fn shown(n: &Int) -> String {
    let size: u64 = bits(n);
    if size < 200 {
        n.to_string()
    } else {
        format!("an integer of {} bits", size)
    }
}

/// `log2(|v|)` for a nonzero rational of any size.
fn log2_abs(v: &Rat) -> f64 {
    let direct: f64 = v.to_f64().value().abs();
    if direct.is_finite() && direct > 0.0 {
        return direct.log2();
    }
    // (beyond the range of an f64: by the lengths of its terms)
    bits(&numer(v)) as f64 - bits(&denom(v)) as f64
}

/// The bits of the exact value of a float to an integer power above which
/// the power is computed numerically (`_EXACT_FLOAT_POWER`).
const EXACT_FLOAT_POWER: u64 = 1 << 20;

fn imaginary_unit_power(n: &Int) -> PolyResult<Basic> {
    let i: Basic = Basic::imaginary_unit();
    Ok(match u64::try_from(mod_floor(n, &int(4))).expect("a residue") {
        0 => Basic::one(),
        1 => i,
        2 => Basic::negative_one(),
        _ => mul(&[Basic::negative_one(), i])?,
    })
}

/// `1/(a + b*I)` as `(a - b*I)/(a**2 + b**2)` for rational `a`, `b`.
fn gaussian_inverse(base: &Basic) -> Option<Basic> {
    if base.args().len() != 2 {
        return None;
    }
    let mut real: Option<Rat> = None;
    let mut imaginary: Option<Rat> = None;
    for term in base.args() {
        if let Some(v) = term.as_rational() {
            real = Some(v.clone());
        } else if matches!(term.head(), Head::ImaginaryUnit) {
            imaginary = Some(Rat::ONE);
        } else if term.is_mul()
            && term.args().len() == 2
            && term.args()[0].as_rational().is_some()
            && matches!(term.args()[1].head(), Head::ImaginaryUnit)
        {
            imaginary = term.args()[0].as_rational().cloned();
        }
    }
    let (a, b) = (real?, imaginary?);
    let norm: Rat = recip(&(&a * &a + &b * &b));
    let real_node: Basic = Basic::from_rational(a);
    let conjugate: Basic = if b != -Rat::ONE {
        Basic::new(
            Head::Add,
            vec![
                real_node,
                Basic::new(Head::Mul, vec![Basic::from_rational(-b), Basic::imaginary_unit()]),
            ],
        )
    } else {
        Basic::new(Head::Add, vec![real_node, Basic::imaginary_unit()])
    };
    Some(Basic::new(Head::Mul, vec![Basic::from_rational(norm), conjugate]))
}

/// Whether `e` is half an integer (`_half`).
fn half(e: &Basic) -> PolyResult<bool> {
    if let Some(v) = e.as_rational() {
        if denom(v) == int(2) {
            return Ok(true);
        }
    }
    let (n, d) = super::expr::as_numer_denom(e)?;
    Ok(is_true(&n, Predicate::integer) && is_rational_value(&d, 2))
}

/// `Lt(Abs(e), bound).doit() is true` (`_lt(abs_(e), bound)`).
fn abs_below(e: &Basic, bound: i64) -> PolyResult<bool> {
    super::relational::lt_true(&abs_(e)?, &Basic::int(bound))
}

/// `(b**e)**expt` as `s*b**(e*expt)` when the factor `s` (the branch
/// correction) is known (`Pow._eval_power`); `None` otherwise.
fn power_of_power(b: &Basic, e: &Basic, expt: &Basic) -> PolyResult<Option<Basic>> {
    let mut b: Basic = b.clone();
    let mut s: Option<Basic> = None;
    if is_true(expt, Predicate::integer) || is_true(&b, Predicate::polar) {
        s = Some(Basic::one());
    } else if let Some(real) = is(e, Predicate::extended_real) {
        if !real {
            // exp(2*I*pi*expt*floor(1/2 - im(e*log(b))/(2*pi))), kept when it
            // is a real sign
            use crate::functions::elementary::{
                exponential::{exp, log},
                integers::floor,
            };
            let two_pi: Basic = mul(&[Basic::int(2), Basic::pi()])?;
            let angle: Basic = im(&mul(&[e.clone(), log(&b)?])?)?;
            let inner: Basic = add(&[
                Basic::half(),
                mul(&[Basic::negative_one(), angle, pow(&two_pi, &Basic::negative_one())?])?,
            ])?;
            let factor: Basic = exp(&mul(&[
                Basic::int(2),
                Basic::imaginary_unit(),
                Basic::pi(),
                expt.clone(),
                floor(&inner)?,
            ])?)?;
            return match real_sign(&factor)? {
                Some(s) => Ok(Some(mul(&[s, pow(&b, &mul(&[e.clone(), expt.clone()])?)?])?)),
                None => Ok(None),
            };
        }
        if is_rational_value(e, -1) {
            if half(expt)? {
                if is_true(&b, Predicate::negative) {
                    let a: Basic = pow(&Basic::negative_one(), expt)?;
                    let c: Basic = pow(
                        &mul(&[Basic::negative_one(), b.clone()])?,
                        &mul(&[e.clone(), expt.clone()])?,
                    )?;
                    return Ok(Some(mul(&[a, c])?));
                }
                if is_false(&b, Predicate::negative) {
                    return Ok(Some(pow(&b, &mul(&[Basic::negative_one(), expt.clone()])?)?));
                }
            }
        } else if is_true(e, Predicate::even) {
            if is_true(&b, Predicate::extended_real) {
                b = abs_(&b)?;
            }
            if is_true(&b, Predicate::imaginary) {
                b = mul(&[abs_(&im(&b)?)?, Basic::imaginary_unit()])?;
            }
        }
        if abs_below(e, 1)?
            || is_rational_value(e, 1)
            || is_true(&b, Predicate::extended_nonnegative)
            || (is_true(&re(&b)?, Predicate::extended_nonnegative) && abs_below(e, 2)?)
        {
            s = Some(Basic::one());
        } else if half(expt)? {
            // exp(2*pi*I*expt*floor(1/2 - e*arg(b)/(2*pi))), kept when it
            // is a real sign
            use crate::functions::elementary::{argument::arg, exponential::exp, integers::floor};
            let two_pi: Basic = mul(&[Basic::int(2), Basic::pi()])?;
            let inner: Basic = add(&[
                Basic::half(),
                mul(&[
                    Basic::negative_one(),
                    e.clone(),
                    arg(&b)?,
                    pow(&two_pi, &Basic::negative_one())?,
                ])?,
            ])?;
            let factor: Basic = exp(&mul(&[
                Basic::int(2),
                Basic::pi(),
                Basic::imaginary_unit(),
                expt.clone(),
                floor(&inner)?,
            ])?)?;
            s = real_sign(&factor)?;
        }
    }
    match s {
        Some(s) => Ok(Some(mul(&[s, pow(&b, &mul(&[e.clone(), expt.clone()])?)?])?)),
        None => Ok(None),
    }
}

/// The factor when it is a real sign (`_real_sign`): `sign(s)` when
/// `sign(s) - s` is zero (evaluated to 2 digits in Python: exactly zero).
fn real_sign(s: &Basic) -> PolyResult<Option<Basic>> {
    if !is_true(s, Predicate::extended_real) {
        return Ok(None);
    }
    let sg: Basic = crate::functions::elementary::complexes::sign(s)?;
    let difference: Basic = add(&[sg.clone(), mul(&[Basic::negative_one(), s.clone()])?])?;
    let zero: bool = difference == Basic::zero()
        || super::evalf::numeric_value(&difference, 7).is_some_and(|v| {
            let (re, im) = super::evalf::parts(&v);
            re == super::evalf::Real::ZERO && im == super::evalf::Real::ZERO
        });
    Ok(if zero { Some(sg) } else { None })
}

/// `(a*b)**e` distributed when the rules allow it (`_power_of_product`).
fn power_of_product(base: &Basic, exp: &Basic) -> PolyResult<Option<Basic>> {
    let commutative: Vec<Basic> = base
        .args()
        .iter()
        .filter(|f| !is_false(f, Predicate::commutative))
        .cloned()
        .collect();
    let noncommutative: Vec<Basic> = base
        .args()
        .iter()
        .filter(|f| is_false(f, Predicate::commutative))
        .cloned()
        .collect();
    if let Some(x) = exp.as_rational() {
        if x.is_int() {
            let mut parts: Vec<Basic> = Vec::new();
            for f in &commutative {
                parts.push(pow(f, exp)?);
            }
            if !noncommutative.is_empty() {
                parts.push(pow_node(mul(&noncommutative)?, exp.clone()));
            }
            return Ok(Some(mul(&parts)?));
        }
    }
    let Some(x) = exp.as_rational() else {
        return Ok(None);
    };
    if !noncommutative.is_empty() {
        return Ok(None);
    }
    if denom(x) == int(2) && is_true(base, Predicate::imaginary) {
        let imaginary: Basic = real_imag_parts(base)?.1;
        if let Some(v) = imaginary.as_rational() {
            let half_value: Rat = (if rat_is_negative(v) { -v.clone() } else { v.clone() }) / rat(2, 1);
            let (n, d) = (numer(&half_value), denom(&half_value));
            let (root_n, rest_n, _) = integer_root_parts(&n, &rat(1, 2));
            let (root_d, rest_d, _) = integer_root_parts(&d, &rat(1, 2));
            if rest_n == Int::ONE && rest_d == Int::ONE {
                // sqrt(2*I) is 1 + I
                let whole: Basic = Basic::integer(numer(x));
                let unit: Basic = mul(&[
                    Basic::int(if rat_is_negative(v) { -1 } else { 1 }),
                    Basic::imaginary_unit(),
                ])?;
                let sum: Basic = crate::core::add::add(&[Basic::one(), unit])?;
                return Ok(Some(crate::simplify::radsimp::unevaluated_mul(&[
                    pow(&Basic::from_rational(rat_from_parts(root_n, root_d)), &whole)?,
                    pow(&sum, &whole)?,
                ])?));
            }
        }
    }
    let (coefficient, rest) = as_coeff_mul(base);
    if coefficient.is_finite_number() && coefficient.number_sign() == 0 {
        // an unevaluated 0*3: the zero must not be lost (sqrt(0*3) is not sqrt(3))
        return Ok(None);
    }
    // SymPy's _eval_expand_power_base: the positive and the polar factors
    // come out of the power
    let positive_or_polar = |f: &Basic| is_true(f, Predicate::positive) || is_true(f, Predicate::polar);
    let positive: Vec<Basic> = factors_of(&rest).into_iter().filter(|f| positive_or_polar(f)).collect();
    let others: Vec<Basic> = factors_of(&rest)
        .into_iter()
        .filter(|f| !positive_or_polar(f))
        .collect();
    if coefficient.is_finite_number() && coefficient.number_sign() != 0 && !is_rational_value(&coefficient, 1) {
        if coefficient.number_sign() > 0 || others.is_empty() {
            let mut parts: Vec<Basic> = vec![pow(&coefficient, exp)?];
            for f in &positive {
                parts.push(pow(f, exp)?);
            }
            parts.push(if others.is_empty() {
                Basic::one()
            } else {
                pow(&mul(&others)?, exp)?
            });
            return Ok(Some(mul(&parts)?));
        }
        let negated: Basic = number_mul(&coefficient, &Basic::negative_one());
        if is_rational_value(&negated, 1) && positive.is_empty() {
            return Ok(None); // (-x)**e stays
        }
        let mut parts: Vec<Basic> = vec![pow(&negated, exp)?];
        for f in &positive {
            parts.push(pow(f, exp)?);
        }
        let mut negative_others: Vec<Basic> = vec![Basic::negative_one()];
        negative_others.extend(others);
        parts.push(pow(&mul(&negative_others)?, exp)?);
        return Ok(Some(mul(&parts)?));
    }
    if !positive.is_empty() && !others.is_empty() {
        let mut parts: Vec<Basic> = Vec::new();
        for f in &positive {
            parts.push(pow(f, exp)?);
        }
        parts.push(pow(&mul(&others)?, exp)?);
        return Ok(Some(mul(&parts)?));
    }
    if !positive.is_empty() {
        let mut parts: Vec<Basic> = Vec::new();
        for f in &positive {
            parts.push(pow(f, exp)?);
        }
        return Ok(Some(mul(&parts)?));
    }
    Ok(None)
}

/// The evaluated power `b**e`.
pub fn pow(base: &Basic, exp: &Basic) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(pow_node(base.clone(), exp.clone()));
    }
    if super::series::is_order(base) || super::series::is_order(exp) {
        return super::order::order_power(base, exp);
    }
    if base.is_number_node() && exp.is_number_node() {
        return number_pow(base, exp);
    }
    if exp.is_number_node() {
        if matches!(exp.head(), Head::NaN) {
            return Ok(Basic::nan());
        }
        if let Some(x) = exp.as_rational() {
            if x.is_zero() {
                return Ok(Basic::one());
            }
            if *x == Rat::ONE {
                return Ok(base.clone());
            }
        }
    }
    if exp.is_symbol()
        && is_true(exp, Predicate::integer)
        && (base.is_number_node() || (base.is_mul() && super::assumptions::is_number(base)))
        && super::printing::could_extract_minus_sign(base)
        && !(matches!(
            base.head(),
            Head::Rational {
                integer_class: true,
                ..
            }
        ) && is_rational_value(base, -1))
    {
        // Pow.__new__: a number base to an even or odd symbol ((-2)**n is
        // -2**n for an odd n)
        let negated: Basic = mul(&[Basic::negative_one(), base.clone()])?;
        if is_true(exp, Predicate::even) {
            return pow(&negated, exp);
        }
        if is_true(exp, Predicate::odd) {
            return mul(&[Basic::negative_one(), pow(&negated, exp)?]);
        }
    }
    if base.is_number_node() {
        if matches!(base.head(), Head::NaN) {
            return Ok(Basic::nan());
        }
        if is_rational_value(base, 1) {
            return Ok(Basic::one());
        }
        if matches!(
            base.head(),
            Head::Rational {
                integer_class: true,
                ..
            }
        ) && is_rational_value(base, -1)
        {
            // the parity of a symbolic exponent (NegativeOne._eval_power)
            if is_true(exp, Predicate::odd) {
                return Ok(Basic::negative_one());
            }
            if is_true(exp, Predicate::even) {
                return Ok(Basic::one());
            }
        }
        if base.as_rational().is_some_and(|v| v.is_zero()) {
            // Zero._eval_power
            if is_true(exp, Predicate::extended_positive) {
                return Ok(Basic::zero());
            }
            if is_true(exp, Predicate::extended_negative) {
                return Ok(Basic::zoo());
            }
            if is_false(exp, Predicate::extended_real) {
                return Ok(Basic::nan());
            }
            if is_true(exp, Predicate::zero) {
                return Ok(Basic::one());
            }
            // the leading number of the exponent is dropped
            let (c, rest) = as_coeff_mul(exp);
            if is_true(&c, Predicate::negative) {
                return pow(&Basic::zoo(), &rest);
            }
            if !is_rational_value(&c, 1) {
                return pow(base, &rest);
            }
            return Ok(pow_node(base.clone(), exp.clone()));
        }
    }
    if base.is_add()
        && base.args().len() == 2
        && base.args().iter().any(|t| is_true(t, Predicate::infinite))
        && is_false(exp, Predicate::zero)
        && *exp != Basic::one()
    {
        // Add._eval_power: a + I*b with real a, b and an infinite term
        let i: Basic = Basic::imaginary_unit();
        let (mut a, mut b) = (base.args()[0].clone(), base.args()[1].clone());
        if !is_zero_number(&coeff(&a, &i)?) {
            std::mem::swap(&mut a, &mut b);
        }
        let imaginary: Basic = coeff(&b, &i)?;
        if !is_zero_number(&imaginary)
            && is_true(&imaginary, Predicate::extended_real)
            && is_true(&a, Predicate::extended_real)
        {
            if is_true(exp, Predicate::extended_negative) {
                return Ok(Basic::zero());
            }
            if is_true(exp, Predicate::extended_positive) {
                return Ok(Basic::zoo());
            }
        }
    }
    if base.is_mul() {
        if let Some(x) = exp.as_rational() {
            if denom(x) != Int::ONE {
                let (coefficient, direction) = as_coeff_mul(base);
                if matches!(coefficient.head(), Head::Infinity | Head::NegativeInfinity)
                    && is_true(&direction, Predicate::finite)
                    && is_false(&direction, Predicate::zero)
                {
                    if rat_is_negative(x) {
                        return Ok(Basic::zero());
                    }
                    let sign: Basic = if matches!(coefficient.head(), Head::Infinity) {
                        Basic::one()
                    } else {
                        Basic::negative_one()
                    };
                    return mul(&[Basic::oo(), pow(&mul(&[sign, direction])?, exp)?]);
                }
            }
        }
    }
    if super::accumbounds::is_bounds(exp) && matches!(base.head(), Head::Exp1) {
        // Pow.__new__: E**AccumBounds
        use crate::functions::elementary::exponential::exp as exponential;
        return super::accumbounds::accum_bounds(&exponential(&exp.args()[0])?, &exponential(&exp.args()[1])?);
    }
    if super::accumbounds::is_bounds(base) {
        // AccumulationBounds._eval_power
        return super::accumbounds::ab_pow(base, exp);
    }
    if matches!(base.head(), Head::Piecewise) {
        // Piecewise._eval_power
        return crate::functions::elementary::piecewise::piecewise_power(base, exp);
    }
    if base.is_function(super::basic::Function::KroneckerDelta) {
        if let Some(own) = crate::functions::special::tensor_functions::kronecker_power(base, exp)? {
            return Ok(own);
        }
    }
    if base.is_function(super::basic::Function::ExpPolar) {
        // ExpPolar._eval_power_node
        return crate::functions::elementary::polar::exp_polar_power(base, exp);
    }
    if base.is_function(super::basic::Function::Abs) {
        if let Some(own) = crate::functions::elementary::complexes::abs_power(base, exp)? {
            return Ok(own);
        }
    }
    if matches!(base.head(), Head::Infinity) && !exp.is_number_node() {
        // Infinity._eval_power
        if is_true(exp, Predicate::extended_positive) {
            return Ok(Basic::oo());
        }
        if is_true(exp, Predicate::extended_negative) {
            return Ok(Basic::zero());
        }
        if is_false(exp, Predicate::extended_real) && super::assumptions::is_number(exp) {
            let real: Basic = re(exp)?;
            if is_true(&real, Predicate::positive) {
                return Ok(Basic::zoo());
            }
            if is_true(&real, Predicate::negative) {
                return Ok(Basic::zero());
            }
            if is_true(&real, Predicate::zero) {
                return Ok(Basic::nan());
            }
        }
    }
    if matches!(base.head(), Head::Exp1) {
        // E**a is exp(a)
        return crate::functions::elementary::exponential::exp(exp);
    }
    if matches!(base.head(), Head::ImaginaryUnit) {
        if let Some(x) = exp.as_rational() {
            if x.is_int() {
                return imaginary_unit_power(&numer(x));
            }
            let two: Rat = rat(2, 1);
            let reduced: Rat = x - &two * rat_from_int(&floor_rat(&(x / &two)));
            let k: Int = floor_rat(&(x / &two));
            let power: Basic = pow_node(Basic::imaginary_unit(), Basic::from_rational(reduced));
            let even: bool = mod_floor(&k, &int(2)).is_zero();
            return Ok(if even {
                power
            } else {
                Basic::new(Head::Mul, vec![Basic::negative_one(), power])
            });
        }
    }
    if base.is_add() && is_rational_value(exp, -1) && exp.as_rational().is_some_and(|x| x.is_int()) {
        if let Some(inverse) = gaussian_inverse(base) {
            return Ok(inverse);
        }
    }
    if base.is_pow() || base.is_function(super::basic::Function::Exp) {
        let (inner_base, inner_exp) = as_base_exp(base)?;
        if let Some(denested) = power_of_power(&inner_base, &inner_exp, exp)? {
            return Ok(denested);
        }
    }
    if base.is_mul() {
        if let Some(distributed) = power_of_product(base, exp)? {
            return Ok(distributed);
        }
    }
    Ok(pow_node(base.clone(), exp.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doctests() {
        assert_eq!(integer_root_parts(&int(12), &rat(1, 2)), (int(2), int(3), int(1)));
        assert_eq!(integer_root_parts(&int(48), &rat(1, 3)), (int(2), int(6), int(1)));
        assert_eq!(integer_root_parts(&int(32), &rat(1, 6)), (int(1), int(2), int(5)));
        assert_eq!(integer_root_parts(&int(72), &rat(1, 3)), (int(2), int(3), int(2)));
        assert!(rational_power_is_kept(&rat(2, 1), &rat(1, 2)));
        assert!(rational_power_is_kept(&rat(6, 1), &rat(2, 3)));
        assert!(!rational_power_is_kept(&rat(4, 1), &rat(1, 2)));
        assert!(!rational_power_is_kept(&rat(12, 1), &rat(1, 2)));
        assert!(!rational_power_is_kept(&rat(1, 2), &rat(1, 2)));
        assert!(!rational_power_is_kept(&rat(2, 1), &rat(3, 2)));
    }
}
