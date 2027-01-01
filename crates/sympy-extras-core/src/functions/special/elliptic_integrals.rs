//! The elliptic integrals, ported from
//! `sympy_extras.functions.special.elliptic_integrals`: `elliptic_k(m)`,
//! `elliptic_f(z, m)`, `elliptic_e(m)` and `elliptic_e(z, m)`,
//! `elliptic_pi(n, m)` and `elliptic_pi(n, z, m)` with SymPy's special
//! values, the parity in `z`, the multiples of `pi/2`, the derivatives, the
//! conjugates off the cut `m > 1` and the values (mpmath's: `K` by the
//! complex AGM with principal square roots, the complete `E` by mpmath's
//! finite difference of `K`, the incomplete `F` and `E` by Carlson's `RF`
//! and `RD`, `elliptic_pi` by `RF` and `RJ` as `third_kind_value`, `RJ`
//! integrated around its singularities where Carlson's duplication is not
//! proved).

// PORTED FROM SYMPY: sympy/functions/special/elliptic_integrals.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.
// The values follow mpmath (BSD license): libhyper.mpc_ellipk, mpc_ellipe,
// libelefun.mpc_agm, functions.elliptic.ellipf, ellipe, ellippi, RF_calc, RJ_calc.

use crate::core::add::{add, sub};
use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, complex_sqrt, parts, real_int, Complex, Real};
use crate::core::expr::{is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::functions::elementary::trigonometric::{sin, tan};
use crate::numbers::Int;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(n.into())
}

fn neg(e: &Basic) -> PolyResult<Basic> {
    mul(&[Basic::negative_one(), e.clone()])
}

fn sqrt(e: &Basic) -> PolyResult<Basic> {
    pow(e, &Basic::half())
}

/// The elliptic integrals.
pub fn is_elliptic(f: Function) -> bool {
    matches!(
        f,
        Function::EllipticK | Function::EllipticF | Function::EllipticE | Function::EllipticPi
    )
}

/// Whether the arguments fit the head.
pub fn arity_fits(f: Function, n: usize) -> bool {
    match f {
        Function::EllipticK => n == 1,
        Function::EllipticF => n == 2,
        Function::EllipticE => n == 1 || n == 2,
        _ => n == 2 || n == 3,
    }
}

pub fn elliptic_k(m: &Basic) -> PolyResult<Basic> {
    elliptic(Function::EllipticK, std::slice::from_ref(m))
}

pub fn elliptic_f(z: &Basic, m: &Basic) -> PolyResult<Basic> {
    elliptic(Function::EllipticF, &[z.clone(), m.clone()])
}

pub(crate) fn elliptic_e1(m: &Basic) -> PolyResult<Basic> {
    elliptic(Function::EllipticE, std::slice::from_ref(m))
}

fn elliptic_e2(z: &Basic, m: &Basic) -> PolyResult<Basic> {
    elliptic(Function::EllipticE, &[z.clone(), m.clone()])
}

fn elliptic_pi2(n: &Basic, m: &Basic) -> PolyResult<Basic> {
    elliptic(Function::EllipticPi, &[n.clone(), m.clone()])
}

fn elliptic_pi3(n: &Basic, z: &Basic, m: &Basic) -> PolyResult<Basic> {
    elliptic(Function::EllipticPi, &[n.clone(), z.clone(), m.clone()])
}

fn is_real_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}

fn extended_real_infinite(e: &Basic) -> bool {
    is_true(e, Predicate::extended_real) && is_true(e, Predicate::infinite)
}

/// `2*z/pi` when it is an integer.
fn two_z_over_pi_integer(z: &Basic) -> PolyResult<Option<Basic>> {
    let k: Basic = div(&mul(&[int(2), z.clone()])?, &Basic::pi())?;
    Ok(if is_true(&k, Predicate::integer) { Some(k) } else { None })
}

/// The integer nearest to `re(z)/pi` for a number `z`, `None` for another
/// argument or halfway between two (`_periods`).
fn periods(z: &Basic) -> Option<i64> {
    if !crate::core::assumptions::is_number(z) {
        return None;
    }
    let value: Complex = crate::core::evalf::numeric_value(z, CHECK_PRECISION)?;
    let turns: f64 = parts(&value).0.to_f64().value() / std::f64::consts::PI;
    let nearest: f64 = turns.round();
    if nearest.abs() < 1e15 && (turns - nearest).abs() < 0.5 - 2f64.powi(-(CHECK_TOLERANCE_BITS as i32)) {
        Some(nearest as i64)
    } else {
        None
    }
}

/// The product evaluated left to right (`_lmul`).
fn lmul(factors: &[Basic]) -> PolyResult<Basic> {
    let mut result: Basic = factors[0].clone();
    for f in &factors[1..] {
        result = mul(&[result, f.clone()])?;
    }
    Ok(result)
}

/// `sqrt(1 - m*sin(z)**2)`.
fn delta(m: &Basic, z: &Basic) -> PolyResult<Basic> {
    sqrt(&sub(&Basic::one(), &mul(&[m.clone(), pow(&sin(z)?, &int(2))?])?)?)
}

/// SymPy's `(m.is_real and (m - 1).is_positive) is False`.
fn off_cut(m: &Basic) -> PolyResult<bool> {
    let first: Option<bool> = is(m, Predicate::real);
    if first == Some(true) {
        return Ok(is(&sub(m, &Basic::one())?, Predicate::positive) == Some(false));
    }
    Ok(first == Some(false))
}

/// `EllipticPi._eval_nseries` (not SymPy's, which has none: `elliptic_pi(1/3, 1
/// - x)` at 0 was a PoleError): the complete integral as `m` tends to 1 and as
/// `n` tends to `-oo` (`elliptic_asymptotics.rs`); `None` elsewhere.
pub fn elliptic_pi_nseries(
    e: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    if !e.is_function(Function::EllipticPi) || e.args().len() != 2 {
        return Ok(None);
    }
    super::elliptic_asymptotics::elliptic_pi_series(&e.args()[0], &e.args()[1], x, n, logx, cdir)
}

/// The evaluating function of the elliptic integrals.
pub fn elliptic(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(elliptic_rules(f, args)?)
}

/// The rules of [`elliptic`] (`eval`).
fn elliptic_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if let Some(value) = eval(f, args)? {
        return Ok(value);
    }
    Ok(node(f, args.to_vec()))
}

fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::sign;
    use crate::functions::elementary::inverse::atanh;
    use crate::functions::special::gamma_functions::gamma;
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    let pi: Basic = Basic::pi();
    let i: Basic = Basic::imaginary_unit();
    Ok(Some(match (f, args.len()) {
        (Function::EllipticK, _) => {
            let m: &Basic = &args[0];
            if is_true(m, Predicate::zero) {
                mul(&[pi, half])?
            } else if *m == half {
                div(
                    &mul(&[int(8), pow(&pi, &Basic::rational(Int::from(3), Int::from(2))?)?])?,
                    &pow(&gamma(&Basic::rational(Int::from(-1), Int::from(4))?)?, &int(2))?,
                )?
            } else if *m == one {
                Basic::zoo()
            } else if *m == Basic::negative_one() {
                div(
                    &pow(&gamma(&Basic::rational(Int::from(1), Int::from(4))?)?, &int(2))?,
                    &mul(&[int(4), sqrt(&mul(&[int(2), pi])?)?])?,
                )?
            } else if is_real_infinity(m)
                || matches!(m.head(), Head::ComplexInfinity)
                || *m == mul(&[i.clone(), Basic::oo()])?
                || *m == mul(&[i, Basic::negative_oo()])?
            {
                Basic::zero()
            } else {
                return Ok(None);
            }
        }
        (Function::EllipticF, _) => {
            let (z, m) = (&args[0], &args[1]);
            if is_true(z, Predicate::zero) {
                Basic::zero()
            } else if is_true(m, Predicate::zero) {
                z.clone()
            } else if let Some(k) = two_z_over_pi_integer(z)? {
                mul(&[k, elliptic_k(m)?])?
            } else if is_real_infinity(m) {
                Basic::zero()
            } else if could_extract_minus_sign(z) {
                neg(&elliptic_f(&neg(z)?, m)?)?
            } else {
                return Ok(None);
            }
        }
        (Function::EllipticE, 2) => {
            let (z, m) = (&args[0], &args[1]);
            if is_true(m, Predicate::zero) {
                z.clone()
            } else if is_true(z, Predicate::zero) {
                Basic::zero()
            } else if let Some(k) = two_z_over_pi_integer(z)? {
                mul(&[k, elliptic_e1(m)?])?
            } else if is_real_infinity(m) {
                Basic::zoo()
            } else if could_extract_minus_sign(z) {
                neg(&elliptic_e2(&neg(z)?, m)?)?
            } else {
                return Ok(None);
            }
        }
        (Function::EllipticE, _) => {
            let m: &Basic = &args[0];
            if is_true(m, Predicate::zero) {
                mul(&[pi, half])?
            } else if *m == one {
                one
            } else {
                match m.head() {
                    Head::Infinity => mul(&[i, Basic::oo()])?,
                    Head::NegativeInfinity => Basic::oo(),
                    Head::ComplexInfinity => Basic::zoo(),
                    _ => return Ok(None),
                }
            }
        }
        (_, 3) => {
            let (n, z, m) = (&args[0], &args[1], &args[2]);
            if is_true(n, Predicate::zero) {
                elliptic_f(z, m)?
            } else if *n == one {
                let inner: Basic = sub(&mul(&[delta(m, z)?, tan(z)?])?, &elliptic_e2(z, m)?)?;
                add(&[elliptic_f(z, m)?, div(&inner, &sub(&one, m)?)?])?
            } else if let Some(k) = two_z_over_pi_integer(z)? {
                mul(&[k, elliptic_pi2(n, m)?])?
            } else if let Some(k) = if is_true(m, Predicate::zero) { periods(z) } else { None } {
                // (for z between -pi/2 and pi/2 and the periods apart: SymPy has the first for any z, and
                // elliptic_pi(1/3, 2, 0) was -1.298..., 2.549... less a period)
                let inner: Basic = sub(z, &mul(&[int(k), pi])?)?;
                let root: Basic = sqrt(&sub(n, &one)?)?;
                add(&[
                    mul(&[int(2 * k), elliptic_pi2(n, m)?])?,
                    div(&atanh(&mul(&[root.clone(), tan(&inner)?])?)?, &root)?,
                ])?
            } else if n == m {
                add(&[
                    sub(&elliptic_f(z, n)?, &elliptic_pi3(&one, z, n)?)?,
                    div(&tan(z)?, &delta(n, z)?)?,
                ])?
            } else if is_real_infinity(n) || is_real_infinity(m) {
                Basic::zero()
            } else if could_extract_minus_sign(z) {
                neg(&elliptic_pi3(n, &neg(z)?, m)?)?
            } else if extended_real_infinite(m) || extended_real_infinite(n) {
                Basic::zero()
            } else {
                return Ok(None);
            }
        }
        _ => {
            let (n, m) = (&args[0], &args[1]);
            if is_true(n, Predicate::zero) {
                elliptic_k(m)?
            } else if *n == one {
                Basic::zoo()
            } else if is_true(m, Predicate::zero) {
                div(&pi, &mul(&[int(2), sqrt(&sub(&one, n)?)?])?)?
            } else if *m == one {
                div(&Basic::negative_oo(), &sign(&sub(n, &one)?)?)?
            } else if n == m {
                div(&elliptic_e1(n)?, &sub(&one, n)?)?
            } else if is_real_infinity(n)
                || is_real_infinity(m)
                || extended_real_infinite(m)
                || extended_real_infinite(n)
            {
                Basic::zero()
            } else {
                return Ok(None);
            }
        }
    }))
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn elliptic_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    let one: Basic = Basic::one();
    match (f, args.len()) {
        (Function::EllipticK, _) => {
            let m: &Basic = &args[0];
            let top: Basic = sub(&elliptic_e1(m)?, &mul(&[sub(&one, m)?, elliptic_k(m)?])?)?;
            div(&top, &mul(&[int(2), m.clone(), sub(&one, m)?])?)
        }
        (Function::EllipticF, _) => {
            let (z, m) = (&args[0], &args[1]);
            let fm: Basic = delta(m, z)?;
            if argindex == 1 {
                return div(&one, &fm);
            }
            add(&[
                div(&elliptic_e2(z, m)?, &mul(&[int(2), m.clone(), sub(&one, m)?])?)?,
                neg(&div(&elliptic_f(z, m)?, &mul(&[int(2), m.clone()])?)?)?,
                neg(&div(
                    &sin(&mul(&[int(2), z.clone()])?)?,
                    &lmul(&[int(4), sub(&one, m)?, fm])?,
                )?)?,
            ])
        }
        (Function::EllipticE, 2) => {
            let (z, m) = (&args[0], &args[1]);
            if argindex == 1 {
                return delta(m, z);
            }
            div(
                &sub(&elliptic_e2(z, m)?, &elliptic_f(z, m)?)?,
                &mul(&[int(2), m.clone()])?,
            )
        }
        (Function::EllipticE, _) => {
            let m: &Basic = &args[0];
            div(&sub(&elliptic_e1(m)?, &elliptic_k(m)?)?, &mul(&[int(2), m.clone()])?)
        }
        (_, 3) => {
            let (n, z, m) = (&args[0], &args[1], &args[2]);
            let fm: Basic = delta(m, z)?;
            let fn_: Basic = sub(&one, &mul(&[n.clone(), pow(&sin(z)?, &int(2))?])?)?;
            let sin2z: Basic = sin(&mul(&[int(2), z.clone()])?)?;
            if argindex == 1 {
                let top: Basic = add(&[
                    elliptic_e2(z, m)?,
                    div(&mul(&[sub(m, n)?, elliptic_f(z, m)?])?, n)?,
                    div(&mul(&[sub(&pow(n, &int(2))?, m)?, elliptic_pi3(n, z, m)?])?, n)?,
                    neg(&div(&mul(&[n.clone(), fm, sin2z])?, &mul(&[int(2), fn_])?)?)?,
                ])?;
                return div(&top, &lmul(&[int(2), sub(m, n)?, sub(n, &one)?])?);
            }
            if argindex == 2 {
                return div(&one, &mul(&[fm, fn_])?);
            }
            let top: Basic = add(&[
                div(&elliptic_e2(z, m)?, &sub(m, &one)?)?,
                elliptic_pi3(n, z, m)?,
                neg(&div(&mul(&[m.clone(), sin2z])?, &lmul(&[int(2), sub(m, &one)?, fm])?)?)?,
            ])?;
            div(&top, &mul(&[int(2), sub(n, m)?])?)
        }
        _ => {
            let (n, m) = (&args[0], &args[1]);
            if argindex == 1 {
                let top: Basic = add(&[
                    elliptic_e1(m)?,
                    div(&mul(&[sub(m, n)?, elliptic_k(m)?])?, n)?,
                    div(&mul(&[sub(&pow(n, &int(2))?, m)?, elliptic_pi2(n, m)?])?, n)?,
                ])?;
                return div(&top, &lmul(&[int(2), sub(m, n)?, sub(n, &one)?])?);
            }
            let top: Basic = add(&[div(&elliptic_e1(m)?, &sub(m, &one)?)?, elliptic_pi2(n, m)?])?;
            div(&top, &mul(&[int(2), sub(n, m)?])?)
        }
    }
}

/// The conjugate (`_eval_conjugate`); `None` on the cut (no rule).
pub fn elliptic_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    let args: &[Basic] = e.args();
    let allowed: bool = match (f, args.len()) {
        (Function::EllipticPi, 3) => off_cut(&args[0])? && off_cut(&args[2])?,
        // (not SymPy's, which had the value itself for the conjugate of elliptic_pi(5/2, 1/2))
        (Function::EllipticPi, _) => off_cut(&args[0])? && off_cut(&args[1])?,
        _ => off_cut(args.last().expect("an argument"))?,
    };
    if !allowed {
        return Ok(None);
    }
    let mut conjugated: Vec<Basic> = Vec::new();
    for a in args {
        conjugated.push(conjugate(a)?);
    }
    Ok(Some(elliptic(f, &conjugated)?))
}

/// The facts (`_eval_facts`).
pub fn elliptic_facts(f: Function, args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    let zero: bool = match f {
        Function::EllipticK => is_true(&args[0], Predicate::infinite),
        Function::EllipticF => is_true(&args[0], Predicate::zero) || extended_real_infinite(&args[1]),
        _ => false,
    };
    if zero {
        facts.set(Predicate::zero, true);
    }
    facts
}

// ---------------------------------------------------------------------
// the values (mpmath's algorithms)

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

fn zero_real(wp: usize) -> Real {
    Real::ZERO.with_precision(wp).value()
}

fn raise(z: &Complex, wp: usize) -> Complex {
    let (a, b) = parts(z);
    complex(a.with_precision(wp).value(), b.with_precision(wp).value())
}

fn is_zero(z: &Complex) -> bool {
    let (a, b) = parts(z);
    a == Real::ZERO && b == Real::ZERO
}

fn modulus(z: &Complex) -> f64 {
    let (a, b) = parts(z);
    a.to_f64().value().hypot(b.to_f64().value())
}

/// mpmath's `mag`: about `log2|z| + 1`.
fn mag(z: &Complex) -> i64 {
    let m: f64 = modulus(z);
    if m == 0.0 {
        return i64::MIN / 4;
    }
    m.log2().floor() as i64 + 1
}

fn pi_complex(wp: usize) -> Complex {
    complex_real(Real::pi(wp), wp)
}

/// `cos` and `sin` by `exp` (real for a real argument).
fn cos_sin(z: &Complex, wp: usize) -> (Complex, Complex) {
    let i: Complex = complex(zero_real(wp), real_int(&Int::ONE, wp));
    let iz: Complex = &i * z;
    let (a, b) = (iz.exp(), (-&iz).exp());
    let c: Complex = &(&a + &b) / &c_int(2, wp);
    let s: Complex = &(&a - &b) / &(&c_int(2, wp) * &i);
    if parts(z).1 == Real::ZERO {
        return (complex(parts(&c).0, zero_real(wp)), complex(parts(&s).0, zero_real(wp)));
    }
    (c, s)
}

/// mpmath's complex AGM `agm(1, a)`: principal square roots.
fn agm1(a: &Complex, wp: usize) -> Option<Complex> {
    if is_zero(a) {
        return None;
    }
    let one: Complex = c_int(1, wp);
    if -a == one {
        return None;
    }
    let mut x: Complex = one;
    let mut y: Complex = a.clone();
    let eps: f64 = -((wp as f64) - 10.0);
    for _ in 0..(4 * wp + 100) {
        let x1: Complex = &(&x + &y) / &c_int(2, wp);
        let y1: Complex = complex_sqrt(&(&x * &y), wp);
        x = x1;
        y = y1;
        let size: f64 = modulus(&x).max(modulus(&y));
        let err: f64 = modulus(&(&x - &y));
        if size == 0.0 || err == 0.0 || err.log2() < eps + size.log2() {
            return Some(x);
        }
    }
    None
}

/// `K(m) = pi/(2*agm(1, sqrt(1 - m)))`; `None` at `m = 1`.
fn ellipk(m: &Complex, wp: usize) -> Option<Complex> {
    let m: Complex = raise(m, wp);
    let one: Complex = c_int(1, wp);
    if m == one {
        return None;
    }
    let a: Complex = complex_sqrt(&(&one - &m), wp);
    let v: Complex = agm1(&a, wp)?;
    if is_zero(&v) {
        return None;
    }
    Some(&(&pi_complex(wp) / &v) / &c_int(2, wp))
}

/// mpmath's complete `E(m) = (1 - m)*(K(m) + 2*m*K'(m))`, `K'` by a finite
/// difference (backward on the real line up to 1, forward elsewhere).
fn ellipe(m: &Complex, wp: usize) -> Option<Complex> {
    let m: Complex = raise(m, wp);
    let (re, im) = parts(&m);
    let one: Complex = c_int(1, wp);
    if is_zero(&m) {
        return Some(&pi_complex(wp) / &c_int(2, wp));
    }
    if m == one {
        return Some(one);
    }
    let magnitude: i64 = mag(&m);
    let real_line: bool = im == Real::ZERO && re <= Real::ONE;
    if real_line && magnitude < -(wp as i64) {
        return Some(&pi_complex(wp) / &c_int(2, wp));
    }
    let p: i64 = magnitude.max(0) - wp as i64;
    let h: Complex = complex_real(
        Real::ONE.with_precision(2 * wp).value() * Real::from(2).powi(p.into()),
        2 * wp,
    );
    let k: Complex = ellipk(&m, 2 * wp)?;
    let difference: Complex = if real_line {
        &k - &ellipk(&(&raise(&m, 2 * wp) - &h), 2 * wp)?
    } else {
        &ellipk(&(&raise(&m, 2 * wp) + &h), 2 * wp)? - &k
    };
    let kdiff: Complex = &difference / &h;
    let t: Complex = &one - &m;
    let b: Complex = &(&kdiff * &m) * &c_int(2, wp);
    Some(&t * &(&k + &b))
}

/// Carlson's `RF(x, y, z)` (mpmath's `RF_calc`).
fn rf(x: &Complex, y: &Complex, z: &Complex, wp: usize) -> Option<Complex> {
    if y == z {
        return rc(x, y, wp);
    }
    if x == z {
        return rc(y, x, wp);
    }
    if x == y {
        return rc(z, x, wp);
    }
    let quarter: Complex = &c_int(1, wp) / &c_int(4, wp);
    let a0: Complex = &(&(x + y) + z) / &c_int(3, wp);
    let spread: f64 = modulus(&(&a0 - x)).max(modulus(&(&a0 - y))).max(modulus(&(&a0 - z)));
    // Q = (3r)**(-1/6)*spread with r = 2**(-wp + 10)
    let log_q: f64 = ((wp as f64) - 10.0 - 3f64.log2()) / 6.0 + spread.max(f64::MIN_POSITIVE).log2();
    let (mut xm, mut ym, mut zm) = (x.clone(), y.clone(), z.clone());
    let mut am: Complex = a0.clone();
    let mut pow4: Complex = c_int(1, wp);
    let mut log_pow4: f64 = 0.0;
    for _ in 0..(wp + 100) {
        let (xs, ys, zs) = (complex_sqrt(&xm, wp), complex_sqrt(&ym, wp), complex_sqrt(&zm, wp));
        let lm: Complex = &(&(&xs * &ys) + &(&xs * &zs)) + &(&ys * &zs);
        let am1: Complex = &(&am + &lm) * &quarter;
        xm = &(&xm + &lm) * &quarter;
        ym = &(&ym + &lm) * &quarter;
        zm = &(&zm + &lm) * &quarter;
        if spread == 0.0 || log_pow4 + log_q < modulus(&am).log2() {
            break;
        }
        am = am1;
        pow4 = &pow4 * &quarter;
        log_pow4 -= 2.0;
    }
    let t: Complex = &pow4 / &am;
    let xx: Complex = &(&a0 - x) * &t;
    let yy: Complex = &(&a0 - y) * &t;
    let zz: Complex = -&(&xx + &yy);
    let e2: Complex = &(&xx * &yy) - &(&zz * &zz);
    let e3: Complex = &(&xx * &yy) * &zz;
    let series: Complex = &(&(&(&(&c_int(9240, wp) - &(&c_int(924, wp) * &e2)) + &(&c_int(385, wp) * &(&e2 * &e2)))
        + &(&c_int(660, wp) * &e3))
        - &(&c_int(630, wp) * &(&e2 * &e3)))
        / &c_int(9240, wp);
    Some(&series / &complex_sqrt(&am, wp))
}

/// Carlson's `RC(x, y)` by its duplication (the principal value for a
/// negative real `y`, as mpmath's `RC_calc`).
fn rc(x: &Complex, y: &Complex, wp: usize) -> Option<Complex> {
    if is_zero(y) {
        return None;
    }
    let (yr, yi) = parts(y);
    if yi == Real::ZERO && yr < Real::ZERO {
        let factor: Complex = complex_sqrt(&(x / &(x - y)), wp);
        return Some(&factor * &rc(&(x - y), &(-y), wp)?);
    }
    if x == y {
        return Some(&c_int(1, wp) / &complex_sqrt(x, wp));
    }
    if is_zero(x) {
        return Some(&(&pi_complex(wp) / &complex_sqrt(y, wp)) / &c_int(2, wp));
    }
    let quarter: Complex = &c_int(1, wp) / &c_int(4, wp);
    let a0: Complex = &(x + &(y * &c_int(2, wp))) / &c_int(3, wp);
    let spread: f64 = modulus(&(&a0 - x));
    let log_q: f64 = ((wp as f64) - 10.0 - 3f64.log2()) / 8.0 + spread.max(f64::MIN_POSITIVE).log2();
    let (mut xm, mut ym) = (x.clone(), y.clone());
    let mut am: Complex = a0.clone();
    let mut log_pow4: f64 = 0.0;
    let mut pow4: Complex = c_int(1, wp);
    for _ in 0..(wp + 100) {
        if spread == 0.0 || log_pow4 + log_q < modulus(&am).log2() {
            break;
        }
        let lm: Complex = &(&(&complex_sqrt(&xm, wp) * &complex_sqrt(&ym, wp)) * &c_int(2, wp)) + &ym;
        am = &(&am + &lm) * &quarter;
        xm = &(&xm + &lm) * &quarter;
        ym = &(&ym + &lm) * &quarter;
        pow4 = &pow4 * &quarter;
        log_pow4 -= 2.0;
    }
    let s: Complex = &(&(y - &a0) * &pow4) / &am;
    let coefficients: [(i64, i64); 7] = [(3, 10), (1, 7), (3, 8), (9, 22), (159, 208), (9, 8), (0, 1)];
    let mut series: Complex = c_int(1, wp);
    let mut power: Complex = &s * &s;
    for (p, q) in coefficients.iter().take(6) {
        series = &series + &(&(&power * &c_int(*p, wp)) / &c_int(*q, wp));
        power = &power * &s;
    }
    Some(&series / &complex_sqrt(&am, wp))
}

/// mpmath's `RC_calc` of complex arguments (the type of `1 + em` in its
/// `RJ_calc`): the Cauchy principal value for a negative real `y`, else
/// `acos(sqrt(x)/sqrt(y))/(sqrt(1 - x/y)*sqrt(y))`; `None` for an infinite
/// value.
fn rc_complex(x: &Complex, y: &Complex, wp: usize) -> Option<Complex> {
    if is_zero(y) {
        return None;
    }
    if is_zero(x) {
        return Some(&(&pi_complex(wp) / &complex_sqrt(y, wp)) / &c_int(2, wp));
    }
    // Cauchy principal value
    let (yr, yi) = parts(y);
    if yi == Real::ZERO && yr < Real::ZERO {
        let factor: Complex = complex_sqrt(&(x / &(x - y)), wp);
        return Some(&factor * &rc_complex(&(x - y), &(-y), wp)?);
    }
    if x == y {
        return Some(&c_int(1, wp) / &complex_sqrt(x, wp));
    }
    // (mpmath's extra precision for x next to y: the acos and the square root lose half of the digits there)
    // (capped: `mag` goes through f64, whose underflow would ask for unbounded precision)
    let extra: usize = ((2 * (mag(x) - mag(&(x - y))).max(0)) as usize).min(8 * wp);
    let wp2: usize = wp + extra;
    let (x, y) = (raise(x, wp2), raise(y, wp2));
    let (sx, sy) = (complex_sqrt(&x, wp2), complex_sqrt(&y, wp2));
    let angle: Complex = crate::functions::elementary::inverse::inverse_value(Function::Acos, &(&sx / &sy), wp2)?;
    let below: Complex = &complex_sqrt(&(&c_int(1, wp2) - &(&x / &y)), wp2) * &sy;
    if is_zero(&below) {
        return None;
    }
    Some(raise(&(&angle / &below), wp))
}

/// Carlson's `RD(x, y, z) = RJ(x, y, z, z)` (mpmath's `RJ_calc`; with
/// `p = z` no integration is needed).
fn rd(x: &Complex, y: &Complex, z: &Complex, wp: usize) -> Option<Complex> {
    rj_calc(x, y, z, z, wp, true)
}

/// Carlson's `RJ(x, y, z, p)` (mpmath's `RJ_calc`): with `integration`
/// mpmath's conditions are checked first, and where they fail the integral
/// is taken around the singularities up to a point from which the
/// duplication algorithm is right; without it the duplication algorithm
/// alone (mpmath's `integration=0`, "may be wrong for some values"). `None`
/// for an infinite value.
// PORTED FROM MPMATH: mpmath/functions/elliptic.py:RJ_calc
fn rj_calc(x: &Complex, y: &Complex, z: &Complex, p: &Complex, wp: usize, integration: bool) -> Option<Complex> {
    if is_zero(p) || (is_zero(x) as u8 + is_zero(y) as u8 + is_zero(z) as u8) > 1 {
        return None;
    }
    if integration {
        // Check conditions and fall back on integration for argument reduction if needed
        let re = |w: &Complex| parts(w).0;
        let im = |w: &Complex| parts(w).1;
        let conj = |w: &Complex| complex(parts(w).0, -parts(w).1);
        let mut ok: bool = re(x) >= Real::ZERO && re(y) >= Real::ZERO && re(z) >= Real::ZERO && re(p) > Real::ZERO;
        if !ok && (x == p || y == p || z == p) {
            ok = true;
        }
        if !ok && (im(p) != Real::ZERO || re(p) >= Real::ZERO) {
            if im(x) == Real::ZERO && re(x) >= Real::ZERO && conj(y) == *z {
                ok = true;
            }
            if im(y) == Real::ZERO && re(y) >= Real::ZERO && conj(x) == *z {
                ok = true;
            }
            if im(z) == Real::ZERO && re(z) >= Real::ZERO && conj(x) == *y {
                ok = true;
            }
        }
        if !ok {
            let (shift, start) = rj_initial_integral(x, y, z, p, wp)?;
            let rest: Complex = rj_calc(&(x + &shift), &(y + &shift), &(z + &shift), &(p + &shift), wp, false)?;
            return Some(&rest + &start);
        }
    }
    let quarter: Complex = &c_int(1, wp) / &c_int(4, wp);
    let a0: Complex = &(&(&(x + y) + z) + &(p * &c_int(2, wp))) / &c_int(5, wp);
    let delta: Complex = &(&(p - x) * &(p - y)) * &(p - z);
    let spread: f64 = modulus(&(&a0 - x))
        .max(modulus(&(&a0 - y)))
        .max(modulus(&(&a0 - z)))
        .max(modulus(&(&a0 - p)));
    // Q = (r/4)**(-1/6)*spread
    let log_q: f64 = ((wp as f64) - 10.0 + 2.0) / 6.0 + spread.max(f64::MIN_POSITIVE).log2();
    let (mut xm, mut ym, mut zm, mut pm) = (x.clone(), y.clone(), z.clone(), p.clone());
    let mut am: Complex = a0.clone();
    let mut pow4: Complex = c_int(1, wp);
    let mut log_pow4: f64 = 0.0;
    let mut sum: Complex = c_int(0, wp);
    let one: Complex = c_int(1, wp);
    for _ in 0..(wp + 100) {
        let (sx, sy, sz, sp) = (
            complex_sqrt(&xm, wp),
            complex_sqrt(&ym, wp),
            complex_sqrt(&zm, wp),
            complex_sqrt(&pm, wp),
        );
        let lm: Complex = &(&(&sx * &sy) + &(&sx * &sz)) + &(&sy * &sz);
        let am1: Complex = &(&am + &lm) * &quarter;
        xm = &(&xm + &lm) * &quarter;
        ym = &(&ym + &lm) * &quarter;
        zm = &(&zm + &lm) * &quarter;
        pm = &(&pm + &lm) * &quarter;
        let dm: Complex = &(&(&sp + &sx) * &(&sp + &sy)) * &(&sp + &sz);
        if is_zero(&dm) {
            return None;
        }
        // em = delta*4**(-3*m)/dm**2
        let em: Complex = &(&delta * &(&pow4 * &(&pow4 * &pow4))) / &(&dm * &dm);
        if spread == 0.0 || log_pow4 + log_q < modulus(&am).log2() {
            break;
        }
        // `1 + em` within rounding noise of zero (exactly zero for x = 0 and a
        // p on the negative real axis with em = -1, like n = 1 + sqrt(3)/2,
        // m = 1/4): the side of the logarithmic singularity of RC is the one
        // the rounding picks, and mpmath's value there is the one of its own
        // rounding; refused rather than a value on another side
        let shifted: Complex = &one + &em;
        if modulus(&shifted) < (-(wp as f64) / 2.0).exp2() {
            return None;
        }
        let t: Complex = &rc_complex(&one, &shifted, wp)? * &(&pow4 / &dm);
        sum = &sum + &t;
        pow4 = &pow4 * &quarter;
        log_pow4 -= 2.0;
        am = am1;
    }
    if is_zero(&am) {
        return None;
    }
    let t: Complex = &pow4 / &am;
    let xx: Complex = &(&a0 - x) * &t;
    let yy: Complex = &(&a0 - y) * &t;
    let zz: Complex = &(&a0 - z) * &t;
    let pp: Complex = &(-&(&(&xx + &yy) + &zz)) / &c_int(2, wp);
    let p2: Complex = &pp * &pp;
    let p3: Complex = &p2 * &pp;
    let xyz: Complex = &(&xx * &yy) * &zz;
    let e2: Complex = &(&(&(&xx * &yy) + &(&xx * &zz)) + &(&yy * &zz)) - &(&p2 * &c_int(3, wp));
    let e3: Complex = &(&xyz + &(&(&e2 * &pp) * &c_int(2, wp))) + &(&p3 * &c_int(4, wp));
    let e4: Complex = &(&(&(&xyz * &c_int(2, wp)) + &(&e2 * &pp)) + &(&p3 * &c_int(3, wp))) * &pp;
    let e5: Complex = &xyz * &p2;
    let series: Complex = &(&(&(&(&(&(&c_int(24024, wp) - &(&e2 * &c_int(5148, wp)))
        + &(&(&e2 * &e2) * &c_int(2457, wp)))
        + &(&e3 * &c_int(4004, wp)))
        - &(&(&e2 * &e3) * &c_int(4158, wp)))
        - &(&e4 * &c_int(3276, wp)))
        + &(&e5 * &c_int(2772, wp)))
        / &c_int(24024, wp);
    let root: Complex = complex_sqrt(&am, wp);
    let v1: Complex = &(&pow4 * &series) / &(&am * &root);
    Some(&v1 + &(&sum * &c_int(6, wp)))
}

/// The point `N` beyond the singularities of the integrand of `RJ`, off the
/// real axis, and the integral from 0 to `N`: the path passes above them, or
/// below when they are all in the lower half-plane.
fn rj_initial_integral(x: &Complex, y: &Complex, z: &Complex, p: &Complex, wp: usize) -> Option<(Complex, Complex)> {
    let four: [&Complex; 4] = [x, y, z, p];
    let positive = |t: &Complex| parts(t).0 > Real::ZERO;
    let mut least: Real = parts(x).0;
    for t in four {
        let re: Real = parts(t).0;
        if re < least {
            least = re;
        }
    }
    let one: Real = real_int(&Int::ONE, wp);
    let reach: Real = (-least).ceil() + &one;
    let margin: Real = if four.iter().all(|t| parts(t).1 >= Real::ZERO || positive(t)) {
        one
    } else if four.iter().all(|t| parts(t).1 < Real::ZERO || positive(t)) {
        -one
    } else {
        // through the upper half-plane, but low enough that any parameter starting in the lower plane does not cross
        // the branch cut
        let mut margin: Real = one;
        for t in four {
            let im: Real = parts(t).1;
            if im >= Real::ZERO || positive(t) {
                continue;
            }
            let half: Real = -im / Real::from(2);
            if half < margin {
                margin = half;
            }
        }
        margin
    };
    let end: Complex = complex(reach.with_precision(wp).value(), margin.with_precision(wp).value());
    let work: usize = wp + 25;
    let lifted: Vec<Complex> = four.iter().map(|t| raise(t, work)).collect();
    let long_end: Complex = raise(&end, work);
    let mut integrand = |u: &Real| -> Option<crate::integrals::quadrature::Value> {
        let t: Complex = &long_end * &complex_real(u.clone().with_precision(work).value(), work);
        let root = |v: &Complex| complex_sqrt(&(&t + v), work);
        let below: Complex = &(&(&root(&lifted[0]) * &root(&lifted[1])) * &root(&lifted[2])) * &(&t + &lifted[3]);
        if is_zero(&below) {
            return None;
        }
        Some(parts(&(&long_end / &below)))
    };
    let points: [Real; 2] = [real_int(&Int::ZERO, work), real_int(&Int::ONE, work)];
    let (re, im) = crate::integrals::quadrature::quadsubdiv(&mut integrand, &points, wp)?;
    let value: Complex = &(&complex(re, im) * &c_int(3, wp)) / &c_int(2, wp);
    Some((end, value))
}

/// The amplitude reduced into `|Re z| <= pi/2` (mpmath's `ellipf` and
/// `ellipe`): the shifted `z` and the number `d` of periods.
fn reduce(z: &Complex, wp: usize) -> (Complex, i64) {
    let (x, _) = parts(z);
    let half_pi: Real = Real::pi(wp) / Real::from(2);
    if x <= half_pi && -x.clone() <= half_pi {
        return (z.clone(), 0);
    }
    let ratio: Real = x / Real::pi(wp);
    let d: i64 = ratio.round().to_int().value().try_into().unwrap_or(0);
    (z - &(&pi_complex(wp) * &c_int(d, wp)), d)
}

fn ellipf(phi: &Complex, m: &Complex, wp: usize) -> Option<Complex> {
    if is_zero(m) {
        return Some(phi.clone());
    }
    if is_zero(phi) {
        return Some(c_int(0, wp));
    }
    let wp: usize = wp + mag(&complex_real(parts(phi).0, wp)).max(0) as usize;
    let (phi, m) = (raise(phi, wp), raise(m, wp));
    let (z, d) = reduce(&phi, wp);
    let one: Complex = c_int(1, wp);
    if m == one && d != 0 {
        return None;
    }
    let p: Complex = if d != 0 {
        &ellipk(&m, wp)? * &c_int(2 * d, wp)
    } else {
        c_int(0, wp)
    };
    let (c, s) = cos_sin(&z, wp);
    let value: Complex = &(&s * &rf(&(&c * &c), &(&one - &(&m * &(&s * &s))), &one, wp)?) + &p;
    Some(value)
}

fn ellipe_incomplete(phi: &Complex, m: &Complex, wp: usize) -> Option<Complex> {
    if is_zero(m) {
        return Some(phi.clone());
    }
    if is_zero(phi) {
        return Some(c_int(0, wp));
    }
    let wp: usize = wp + mag(&complex_real(parts(phi).0, wp)).max(0) as usize;
    let (phi, m) = (raise(phi, wp), raise(m, wp));
    let (z, d) = reduce(&phi, wp);
    let one: Complex = c_int(1, wp);
    let p: Complex = if d != 0 {
        &ellipe(&m, wp)? * &c_int(2 * d, wp)
    } else {
        c_int(0, wp)
    };
    let (c, s) = cos_sin(&z, wp);
    let (x, y) = (&c * &c, &one - &(&m * &(&s * &s)));
    let first: Complex = &s * &rf(&x, &y, &one, wp)?;
    let second: Complex = &(&(&(&m * &(&(&s * &s) * &s)) * &rd(&x, &y, &one, wp)?) / &c_int(3, wp)) * &c_int(-1, wp);
    Some(&(&first + &second) + &p)
}

/// The bits of an argument which are taken for rounding noise: an
/// imaginary part smaller than the modulus by the working precision less
/// these bits is the one of a real number (`_NOISE_BITS`).
const NOISE_BITS: usize = 16;

/// The precision of the check of Carlson's algorithm outside the region
/// where it is proved (`_CHECK_PRECISION`), and the agreement asked of it,
/// `2**(-30)` (`_CHECK_TOLERANCE`).
const CHECK_PRECISION: usize = 53;
const CHECK_TOLERANCE_BITS: i64 = 30;

/// `2**(-k)` at `wp` bits.
fn power_of_two(k: i64, wp: usize) -> Real {
    Real::ONE.with_precision(wp).value() * Real::from(2).powi((-k).into())
}

fn abs_real(x: &Real) -> Real {
    if *x < Real::ZERO {
        -x.clone()
    } else {
        x.clone()
    }
}

/// The modulus of `z` at `wp` bits.
fn abs_complex(z: &Complex, wp: usize) -> Real {
    let (a, b) = parts(z);
    let square: Real = &a * &a + &b * &b;
    if square == Real::ZERO {
        return zero_real(wp);
    }
    parts(&complex_sqrt(&complex_real(square, wp), wp)).0
}

fn max_one(x: Real) -> Real {
    if x < Real::ONE {
        Real::ONE
    } else {
        x
    }
}

/// `v` with the real and the imaginary part which are rounding noise
/// (below `noise`, the precision times the size of the terms whose
/// difference `v` is) removed (`_without_noise`).
fn without_noise(v: &Complex, noise: &Real, wp: usize) -> Complex {
    let (a, b) = parts(v);
    let real: Real = if abs_real(&a) <= *noise { zero_real(wp) } else { a };
    let imaginary: Real = if abs_real(&b) <= *noise { zero_real(wp) } else { b };
    complex(real, imaginary)
}

/// Carlson's integral `R_J(x, y, z, p)` with the values of
/// `mpmath.elliprj`, by the duplication algorithm wherever it gives them
/// (`carlson_rj`).
///
/// mpmath runs the algorithm when the real parts of `x, y, z` are not
/// negative and the one of `p` is positive, or two of `x, y, z` are
/// conjugate and the third is real and not negative, and integrates
/// numerically over a segment first otherwise; the integral is slow, and
/// does not end in minutes for a pole or a branch point next to the path,
/// which is where a characteristic `n > 1` with an imaginary part of
/// rounding noise puts it. Carlson proves more (B. C. Carlson, Numerical
/// computation of real or complex elliptic integrals, Numerical Algorithms
/// 10 (1995), 13-26, section 2): the algorithm is right for `x, y, z` real
/// and not negative, at most one of them zero, with any `p` off the
/// negative real axis (on it, its square roots are those of `p + 0*I`, the
/// side mpmath's path takes). Elsewhere the algorithm is run at the
/// working precision and checked against mpmath's integral at 53 bits,
/// which tells a wrong branch from the right one; mpmath's integral at the
/// working precision is the value only when they differ.
///
/// `wp` is the working precision (mpmath's `ctx.prec`).
fn carlson_rj(x: &Complex, y: &Complex, z: &Complex, p: &Complex, wp: usize) -> Option<Complex> {
    let triple: [&Complex; 3] = [x, y, z];
    let reals: bool = triple
        .iter()
        .all(|v| parts(v).1 == Real::ZERO && parts(v).0 >= Real::ZERO)
        && triple.iter().filter(|v| is_zero(v)).count() <= 1;
    if reals && !is_zero(p) {
        return rj_calc(x, y, z, p, wp, false);
    }
    let proved: bool =
        triple.iter().all(|v| parts(v).0 >= Real::ZERO) && (parts(p).0 > Real::ZERO || triple.contains(&p));
    // (every value here is finite and not a NaN: mpmath's isnormal(v) or v == 0 holds)
    if proved || wp <= CHECK_PRECISION + 20 {
        return rj_calc(x, y, z, p, wp, true);
    }
    let fast: Complex = rj_calc(x, y, z, p, wp, false)?;
    let safe: Option<Complex> = rj_calc(
        &raise(x, CHECK_PRECISION),
        &raise(y, CHECK_PRECISION),
        &raise(z, CHECK_PRECISION),
        &raise(p, CHECK_PRECISION),
        CHECK_PRECISION,
        true,
    );
    let agree: bool = safe.is_some_and(|safe| {
        let size: Real = abs_complex(&safe, wp);
        size != Real::ZERO
            && abs_complex(&(&raise(&fast, wp) - &raise(&safe, wp)), wp)
                <= power_of_two(CHECK_TOLERANCE_BITS, wp) * size
    });
    if agree {
        return Some(fast);
    }
    rj_calc(x, y, z, p, wp, true)
}

/// mpmath's `ellippi(n, m)` (no amplitude) and `ellippi(n, phi, m)` with
/// its own `elliprj`: `s*RF(c**2, 1 - m*s**2, 1) + n*s**3*RJ(c**2, 1 -
/// m*s**2, 1, 1 - n*s**2)/3` at the amplitude reduced into `|Re phi| <=
/// pi/2`, plus `2*d` complete integrals; `None` where it is infinite.
fn ellippi(n: &Complex, phi: Option<&Complex>, m: &Complex, wp: usize) -> Option<Complex> {
    let one: Complex = c_int(1, wp);
    let Some(phi) = phi else {
        let (n, m) = (raise(n, wp), raise(m, wp));
        if is_zero(&m) {
            if n == one {
                return None;
            }
            return Some(&pi_complex(wp) / &(&c_int(2, wp) * &complex_sqrt(&(&one - &n), wp)));
        }
        if is_zero(&n) {
            return ellipk(&m, wp);
        }
        if m == one {
            return None;
        }
        let zero: Complex = c_int(0, wp);
        let y: Complex = &one - &m;
        let first: Complex = rf(&zero, &y, &one, wp)?;
        let second: Complex = &(&n * &rj_calc(&zero, &y, &one, &(&one - &n), wp, true)?) / &c_int(3, wp);
        return Some(&first + &second);
    };
    if is_zero(phi) {
        return Some(c_int(0, wp));
    }
    let wp: usize = wp + mag(&complex_real(parts(phi).0, wp)).max(0) as usize;
    let (n, phi, m) = (raise(n, wp), raise(phi, wp), raise(m, wp));
    let (z, d) = reduce(&phi, wp);
    let one: Complex = c_int(1, wp);
    let p: Complex = if d != 0 {
        &ellippi(&n, None, &m, wp)? * &c_int(2 * d, wp)
    } else {
        c_int(0, wp)
    };
    let (c, s) = cos_sin(&z, wp);
    let s2: Complex = &s * &s;
    let (x, y) = (&c * &c, &one - &(&m * &s2));
    let first: Complex = &s * &rf(&x, &y, &one, wp)?;
    let rj_value: Complex = rj_calc(&x, &y, &one, &(&one - &(&n * &s2)), wp, true)?;
    let second: Complex = &(&(&n * &(&s2 * &s)) * &rj_value) / &c_int(3, wp);
    Some(&(&first + &second) + &p)
}

/// The value of `elliptic_pi(n, phi, m)`, of the complete `elliptic_pi(n,
/// m)` without `phi`, at the working precision `wp` (`third_kind_value`):
/// mpmath's `ellippi` with [`carlson_rj`] for its `R_J` (the reduction of
/// the amplitude to `(-pi/2, pi/2)` and the sum
/// `s*R_F(c**2, 1 - m*s**2, 1) + n*s**3*R_J(c**2, 1 - m*s**2, 1, 1 - n*s**2)/3`
/// are mpmath's; the
/// sum is taken at the working precision, where mpmath's `sum_accurately`
/// raises it until the sum is stable).
///
/// The real and imaginary parts of `c**2`, `1 - m*s**2` and `1 - n*s**2`
/// which are rounding noise (within 16 bits of the working precision, for
/// the size of the terms) are taken to be zero: the value is the one at
/// arguments within the rounding error of those given, and on a cut or at
/// a branch point it is the one of the real argument, not the one of the
/// side which the noise chooses (an amplitude with `m*sin(phi)**2 = 1` left
/// a branch point `1e-49` away from the path of mpmath's integral, which
/// did not end). `None` for an infinite value.
fn third_kind_value(n: &Complex, phi: Option<&Complex>, m: &Complex, wp: usize) -> Option<Complex> {
    let one: Complex = c_int(1, wp);
    // (every value here is finite: mpmath's isnormal is "not zero")
    let special: bool = is_zero(n) || is_zero(m) || phi.is_some_and(is_zero) || raise(m, wp) == one;
    if special {
        // (zeros, infinities, m = 1: no R_J)
        return ellippi(n, phi, m, wp);
    }
    let noise: Real = power_of_two((wp - NOISE_BITS) as i64, wp);
    let mut amplitude: Option<Complex> = phi.cloned();
    let mut period: Complex = c_int(0, wp);
    let extra: usize = match phi {
        Some(phi) if parts(phi).0 != Real::ZERO => mag(&complex_real(parts(phi).0, wp)).max(0) as usize,
        _ => 0,
    };
    let wp2: usize = wp + extra;
    let (n, m) = (raise(n, wp2), raise(m, wp2));
    if let Some(phi) = phi {
        let phi: Complex = raise(phi, wp2);
        let half_pi: Real = Real::pi(wp2) / Real::from(2);
        if abs_real(&parts(&phi).0) > half_pi {
            let ratio: Real = parts(&phi).0 / Real::pi(wp2);
            let turns: i64 = ratio.round().to_int().value().try_into().ok()?;
            amplitude = Some(&phi - &(&pi_complex(wp2) * &c_int(turns, wp2)));
            period = &c_int(2 * turns, wp2) * &third_kind_value(&n, None, &m, wp2)?;
        } else {
            amplitude = Some(phi);
        }
    }
    let (c, s) = match &amplitude {
        None => (c_int(0, wp2), c_int(1, wp2)),
        Some(amplitude) => cos_sin(amplitude, wp2),
    };
    let one: Complex = c_int(1, wp2);
    let s2: Complex = &s * &s;
    let x: Complex = without_noise(&(&c * &c), &(&noise * &max_one(abs_complex(&(&c * &c), wp2))), wp2);
    let ms2: Complex = &m * &s2;
    let y: Complex = without_noise(&(&one - &ms2), &(&noise * &max_one(abs_complex(&ms2, wp2))), wp2);
    let ns2: Complex = &n * &s2;
    let p: Complex = without_noise(&(&one - &ns2), &(&noise * &max_one(abs_complex(&ns2, wp2))), wp2);
    let first: Complex = &s * &rf(&x, &y, &one, wp2)?;
    let second: Complex = &(&(&n * &(&s2 * &s)) * &carlson_rj(&x, &y, &one, &p, wp2)?) / &c_int(3, wp2);
    Some(&(&first + &second) + &period)
}

// WAVE29: owned by base (functions/confirmed.rs)
/// The value of `compute(wp)` right to `prec` bits: evaluated at the working
/// precision `prec` plus `extra` bits, then at twice the precision until two
/// values agree, each part to the working precision relative to itself (a part
/// below the rounding error of the modulus at the higher precision is taken for
/// zero). `None` when no two values agree (`confirmed`).
pub(super) fn confirmed(compute: &dyn Fn(usize) -> Option<Complex>, prec: usize, extra: usize) -> Option<Complex> {
    use crate::integrals::quadrature::{log10_abs, log2_size};
    /// The bits, under the precision of the evaluation, below which a part of a value, relative to its modulus, is
    /// the rounding error of a part which is zero.
    const NOISE: f64 = 16.0;
    /// The most evaluations after the first.
    const DOUBLINGS: usize = 5;
    let size = |x: &Real| -> f64 { log10_abs(x) * std::f64::consts::LOG2_10 };
    let cleaned = |z: &Complex, wp: usize| -> (Real, Real) {
        let pair: (Real, Real) = parts(z);
        let floor: f64 = log2_size(&pair) + NOISE - wp as f64;
        let part = |x: Real| -> Real {
            if size(&x) > floor {
                x
            } else {
                zero_real(wp)
            }
        };
        (part(pair.0), part(pair.1))
    };
    let agree = |x: &Real, y: &Real| -> bool { x == y || size(&(x - y)) <= size(y) - prec as f64 };
    let mut wp: usize = prec + extra;
    let mut previous: (Real, Real) = cleaned(&compute(wp)?, wp);
    for _ in 0..DOUBLINGS {
        wp *= 2;
        let value: (Real, Real) = cleaned(&compute(wp)?, wp);
        if agree(&previous.0, &value.0) && agree(&previous.1, &value.1) {
            return Some(complex(
                value.0.with_precision(prec).value(),
                value.1.with_precision(prec).value(),
            ));
        }
        previous = value;
    }
    None
}

/// The value (`numeric`).
pub fn elliptic_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let wp: usize = prec + 40;
    if matches!(f, Function::EllipticK | Function::EllipticE) && parts(values.last()?).1 != Real::ZERO {
        // (confirmed at twice the precision: the finite difference of the value at a complex m next to 1 has no right
        // digit, elliptic_e(1 + I/10**25) was 0.99999999867 + 3.2e-5*I for 1.0 - 1.48e-24*I; sympy/sympy#32168 EC13)
        return confirmed(
            &|p| match values {
                [m] if f == Function::EllipticK => ellipk(m, p + 40),
                [m] => ellipe(m, p + 40),
                [z, m] => ellipe_incomplete(z, m, p + 40),
                _ => None,
            },
            prec,
            0,
        );
    }
    let value: Complex = match (f, values.len()) {
        (Function::EllipticK, _) => ellipk(&values[0], wp)?,
        (Function::EllipticE, 1) => ellipe(&values[0], wp)?,
        // (F(z, 1) diverges for a real |z| > pi/2 and mpmath's value is an
        // infinity: no value here, as every infinite value, since dashu's
        // floats have no arithmetic with infinities)
        (Function::EllipticF, _) => ellipf(&values[0], &values[1], wp)?,
        (Function::EllipticE, _) => ellipe_incomplete(&values[0], &values[1], wp)?,
        (Function::EllipticPi, 3) => third_kind_value(&values[0], Some(&values[1]), &values[2], wp)?,
        (Function::EllipticPi, _) => third_kind_value(&values[0], None, &values[1], wp)?,
        _ => return None,
    };
    let (re, im) = parts(&value);
    Some(complex(
        re.with_precision(prec).value(),
        im.with_precision(prec).value(),
    ))
}
