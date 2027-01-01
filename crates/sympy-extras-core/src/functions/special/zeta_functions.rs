//! Port of `sympy_extras/functions/special/zeta_functions.py`: the
//! Riemann and Hurwitz zeta [`Function::Zeta`], the Dirichlet eta
//! [`Function::DirichletEta`], the polylogarithm [`Function::PolyLog`],
//! the Lerch transcendent [`Function::LerchPhi`] (a node with its
//! derivatives), Riemann's xi [`Function::RiemannXi`] and the Stieltjes
//! constants [`Function::Stieltjes`]: evaluation, derivatives, facts and
//! values (zeta and eta by Euler-Maclaurin, xi through them, polylog and
//! lerchphi in [`super::lerch_numeric`]; stieltjes has no value here); the expansions of polylog and lerchphi
//! where the argument tends to 1 and of zeta at its pole, with their
//! leading terms. Not ported, as in Python: the polar arguments of
//! polylog.
//!
//! Not SymPy's: the Hurwitz zeta at the rationals of denominators 2, 3, 4, 6
//! ([`zeta_at_rational`]), more special values of the polylogarithm
//! ([`polylog_at_special_points`]), and no `zeta(s)` for `polylog(s, 1)` where
//! the series diverges ([`polylog_at_one`]): `zoo` for `re(s) < 1` and `s = 1`,
//! `nan` on the rest of the line `re(s) = 1` (docs/conventions.md, "Series at 1
//! where they diverge" and "Closed forms of the zeta functions at special
//! points").

use super::hyper::log2_size;
use crate::core::add::{add, sub};
use crate::core::assumptions::{facts_of, is_number, FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{complex, complex_real, parts, real_int, Complex, Real};
use crate::core::expr::{equals, is, is_true};
use crate::core::float::evaluated_floats;
use crate::core::mul::mul;
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::error::{not_ported, PolyResult};
use crate::functions::elementary::exponential::log;
use crate::numbers::{denom, numer, Int, Rat};

use super::gamma_numeric::{bernoulli, gamma as gamma_value, hurwitz_zeta};
use super::lerch_numeric::{lerchphi_value, polylog_value};

/// The largest index of a Bernoulli number or polynomial computed exactly when
/// a function is built (`bernoulli(n)`, `bernoulli(n, x)`, `zeta(n)` at an even
/// `n`, `zeta(-n, a)`, `harmonic(x, -n)`): `zeta(10**6)` computed
/// `bernoulli(10**6)` for minutes before it was evaluated numerically
/// (sympy/sympy#32168 EC23); beyond it the function stays, with its numerical
/// value.
pub const EXACT_BERNOULLI_LIMIT: i64 = 10_000;

/// The largest number of terms of a harmonic number (`harmonic(n, m)`,
/// `zeta(s, n)`, `polygamma` at the integers and at the rationals) and of
/// factors of `gamma` at a half-integer computed exactly when a function is
/// built: `gamma(10**20 + 1/2)` and `digamma(1/2 - 10**30)` never returned
/// (sympy/sympy#32168 EC23); beyond it the function stays, with its numerical
/// value.
pub const EXACT_TERMS_LIMIT: i64 = 10_000;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(Int::from(n))
}

fn number(r: &Rat) -> PolyResult<Basic> {
    if denom(r) == Int::ONE {
        return Ok(Basic::integer(numer(r)));
    }
    Basic::rational(numer(r), denom(r))
}

fn div(a: &Basic, b: &Basic) -> PolyResult<Basic> {
    mul(&[a.clone(), pow(b, &Basic::negative_one())?])
}

fn as_int(e: &Basic) -> Option<i64> {
    let v = e.as_rational()?;
    if denom(v) == Int::ONE {
        i64::try_from(&numer(v)).ok()
    } else {
        None
    }
}

/// The Bernoulli number with SymPy's convention `B_1 = 1/2`
/// (`bernoulli_number`).
pub fn bernoulli_number(n: u64) -> PolyResult<Rat> {
    if n == 1 {
        return Ok(crate::numbers::rat(1, 2));
    }
    if n > 256 {
        if n % 2 == 1 {
            return Ok(Rat::ZERO);
        }
        return crate::functions::combinatorial::exact::bernoulli(n);
    }
    Ok(bernoulli(n as usize))
}

/// `B_n(x) = sum(binomial(n, k)*b_k*x**(n - k))` with `b_1 = -1/2`
/// (`bernoulli_polynomial`).
pub fn bernoulli_polynomial(n: i64, x: &Basic) -> PolyResult<Basic> {
    if n > 20_000 {
        return Err(huge());
    }
    let mut terms: Vec<Basic> = Vec::new();
    // the largest number first: the table is computed once
    bernoulli((n - n % 2) as usize);
    let mut binomial: Int = Int::ONE;
    for k in 0..=n {
        let b: Rat = bernoulli(k as usize);
        if b != Rat::ZERO {
            let c: Rat = Rat::from(binomial.clone()) * b;
            terms.push(mul(&[number(&c)?, pow(x, &int(n - k))?])?);
        }
        binomial = binomial * Int::from(n - k) / Int::from(k + 1);
    }
    add(&terms)
}

fn has_zeta(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(Function::Zeta)) || e.args().iter().any(has_zeta)
}

fn huge() -> crate::error::PolyError {
    not_ported("a zeta of a huge integer")
}

/// The residue modulo 4 of an integer expression `c + 4*(an integer
/// expression)` with a number `c`; `None` when it is not of this form
/// (`_residue_modulo_four`).
fn residue_modulo_four(e: &Basic) -> Option<i64> {
    let (constant, rest) = crate::core::expr::as_coeff_add(e);
    let c: &Rat = constant.as_rational().filter(|c| denom(c) == Int::ONE)?;
    if !div(&rest, &int(4)).is_ok_and(|q| yes(&q, Predicate::integer)) {
        return None;
    }
    let residue: Int = crate::numbers::mod_floor(&numer(c), &Int::from(4));
    i64::try_from(&residue).ok()
}

fn real_part(s: &Basic) -> PolyResult<Basic> {
    crate::functions::elementary::complexes::re(s)
}

/// Whether the term `(a + k)**(-s)` of a series is infinite: `a` an integer
/// `<= 0` and `re(s) > 0` (`_infinite_term`).
fn infinite_term(s: &Basic, a: &Basic) -> PolyResult<bool> {
    Ok(as_int(a).is_some_and(|n| n <= 0) && is_true(&real_part(s)?, Predicate::positive))
}

/// The number of the terms up to the one which is singular when `a` tends
/// to an integer `<= 0` at `x = 0`; `None` elsewhere (`_terms_at_a_pole`).
fn terms_at_a_pole(a: &Basic, x: &Basic) -> PolyResult<Option<i64>> {
    if !a.has(x) {
        return Ok(None);
    }
    let at: Basic = crate::core::subs::subs(a, x, &Basic::zero())?;
    Ok(as_int(&at).filter(|n| (-64..=0).contains(n)).map(|n| 1 - n))
}

/// `sum(z**k*(a + k)**(-s), k < m) + z**m*rest` (`_shifted_sum`).
fn shifted_sum(z: &Basic, s: &Basic, a: &Basic, m: i64, rest: &Basic) -> PolyResult<Basic> {
    let minus_s: Basic = minus(s)?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..m {
        terms.push(mul(&[pow(z, &int(k))?, pow(&add(&[a.clone(), int(k)])?, &minus_s)?])?);
    }
    terms.push(mul(&[pow(z, &int(m))?, rest.clone()])?);
    add(&terms)
}

/// `dirichlet_eta(s, a)` and `lerchphi(z, s, a)` where `a` tends to a
/// non-positive integer at `x = 0`: the terms up to the singular one apart;
/// `None` elsewhere and for the other functions (`_regular_form`).
pub fn zeta_regular_form(f: Function, e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    match (f, e.args()) {
        (Function::DirichletEta, [s, a]) => {
            let Some(m) = terms_at_a_pole(a, x)?.filter(|_| !s.has(x)) else {
                return Ok(None);
            };
            let rest: Basic = dirichlet_eta(s, Some(&add(&[a.clone(), int(m)])?))?;
            Ok(Some(shifted_sum(&int(-1), s, a, m, &rest)?))
        }
        (Function::LerchPhi, [z, s, a]) => {
            let Some(m) = terms_at_a_pole(a, x)?.filter(|_| !s.has(x) && !z.has(x)) else {
                return Ok(None);
            };
            let rest: Basic = lerchphi(z, s, &add(&[a.clone(), int(m)])?)?;
            Ok(Some(shifted_sum(z, s, a, m, &rest)?))
        }
        _ => Ok(None),
    }
}

/// `Zeta.eval`.
fn zeta_eval(args: &[Basic]) -> PolyResult<Basic> {
    let s: &Basic = &args[0];
    let given: Option<&Basic> = args.get(1);
    if given == Some(&Basic::one()) {
        return zeta(s, None);
    }
    if matches!(s.head(), Head::NaN) || given.is_some_and(|g| matches!(g.head(), Head::NaN)) {
        return Ok(Basic::nan());
    }
    if *s == Basic::one() {
        return Ok(Basic::zoo());
    }
    if matches!(s.head(), Head::Infinity) {
        // the first term a**(-s) (SymPy has 1 for every a)
        return Ok(match given {
            None => Basic::one(),
            Some(a) => power_at_infinity(a)?.unwrap_or_else(|| node(Function::Zeta, args.to_vec())),
        });
    }
    if given.is_some_and(|g| matches!(g.head(), Head::Infinity)) {
        if is_true(&sub(&real_part(s)?, &Basic::one())?, Predicate::positive) {
            // a**(1 - s)/(s - 1) next to oo (DLMF 25.11.43): SymPy's value is 0 for every s
            return Ok(Basic::zero());
        }
        if is_true(&sub(s, &Basic::one())?, Predicate::negative) {
            return Ok(Basic::negative_oo());
        }
    }
    let a: Basic = given.cloned().unwrap_or_else(Basic::one);
    let n: Option<i64> = as_int(s);
    let unevaluated = || node(Function::Zeta, args.to_vec());
    if s.as_rational().is_some() && yes(s, Predicate::integer) && yes(s, Predicate::nonpositive) {
        // (the exact values up to the index EXACT_BERNOULLI_LIMIT: beyond, the function stays, sympy/sympy#32168
        // EC23)
        let Some(n) = n.filter(|n| *n > -EXACT_BERNOULLI_LIMIT) else {
            return Ok(unevaluated());
        };
        if a == Basic::one() && n < 0 {
            // B_(1 - n)(1) is the number
            let index: u64 = u64::try_from(1 - n).map_err(|_| huge())?;
            return div(&number(&bernoulli_number(index)?)?, &sub(s, &Basic::one())?);
        }
        return div(&bernoulli_polynomial(1 - n, &a)?, &sub(s, &Basic::one())?);
    }
    if a == Basic::one() {
        if n.is_none() && yes(s, Predicate::even) && yes(s, Predicate::negative) {
            // a trivial zero given by its properties (-4*j with a positive integer j): the expansions
            // took zeta(-4*j) for the leading term of zeta(-4*j, 1 + x)
            return Ok(Basic::zero());
        }
        if let Some(n) = n.filter(|n| n % 2 == 0 && *n <= EXACT_BERNOULLI_LIMIT) {
            let index: u64 = u64::try_from(n).map_err(|_| huge())?;
            let f: Int = crate::functions::combinatorial::exact::factorial(index)?;
            let coefficient: Rat = -bernoulli_number(index)? / Rat::from(Int::from(2) * f);
            let base: Basic = mul(&[int(2), Basic::pi(), Basic::imaginary_unit()])?;
            return mul(&[number(&coefficient)?, pow(&base, s)?]);
        }
        return Ok(unevaluated());
    }
    let k: Option<i64> = as_int(&a);
    if let (Some(n), Some(k)) = (n, k) {
        if 0 < k && k <= EXACT_TERMS_LIMIT {
            let (terms, order) = (
                u64::try_from(k - 1).map_err(|_| huge())?,
                u64::try_from(n).map_err(|_| huge())?,
            );
            let sum: Rat = crate::functions::combinatorial::exact::harmonic(terms, order)?;
            return sub(&zeta(s, None)?, &number(&sum)?);
        }
    }
    // (not for re(s) < 0, where the series has no infinite term: SymPy has nan for zeta(-1/2, -1) = zeta(-1/2) + I)
    if k.is_some_and(|k| k <= 0)
        && !is_true(&real_part(s)?, Predicate::negative)
        && (crate::core::expr::is_false(s, Predicate::integer)
            || crate::core::expr::is_false(s, Predicate::nonpositive))
    {
        return Ok(Basic::nan());
    }
    if let (Some(r), Some(order)) = (a.as_rational(), s.as_rational()) {
        // (not SymPy's, which keeps them: zeta(3, 1/2) is 7*zeta(3), zeta(2, 1/4) is pi**2 + 8*Catalan)
        return Ok(zeta_at_rational(s, order, r)?.unwrap_or_else(unevaluated));
    }
    Ok(unevaluated())
}

/// The largest order of the closed forms by the derivatives of `cot`
/// ([`reflection_difference`]: `zeta(n, 1/3)`, `polylog(n, I)`)
/// (`_REFLECTION_LIMIT`).
const REFLECTION_LIMIT: i64 = 200;

/// `cot(pi*p/q)` at the fractions of the denominators 3, 4, 6 of `(0, 1)`: a
/// rational factor and the radicand of its square root (`_COTANGENTS`).
fn cotangent(p: i64, q: i64) -> Option<(Rat, i64)> {
    use crate::numbers::rat;
    match (p, q) {
        (1, 3) => Some((rat(1, 3), 3)),
        (2, 3) => Some((rat(-1, 3), 3)),
        (1, 4) => Some((rat(1, 1), 1)),
        (3, 4) => Some((rat(-1, 1), 1)),
        (1, 6) => Some((rat(1, 1), 3)),
        (5, 6) => Some((rat(-1, 1), 3)),
        _ => None,
    }
}

/// The coefficients, lowest degree first, of the polynomial `P_k` with
/// `(d/da)**k cot(pi*a) = pi**k*P_k(cot(pi*a))`: `P_0 = c`, `P_(k + 1) = -(1 +
/// c**2)*P_k'(c)` (`_cot_derivative`).
fn cot_derivative(k: i64) -> Vec<Int> {
    let mut poly: Vec<Int> = vec![Int::ZERO, Int::ONE];
    for _ in 0..k {
        let mut new: Vec<Int> = vec![Int::ZERO; poly.len() + 1];
        for (i, c) in poly.iter().enumerate().skip(1) {
            let derived: Int = c * Int::from(i);
            new[i - 1] -= &derived;
            new[i + 1] -= derived;
        }
        poly = new;
    }
    poly
}

/// `zeta(n, r) - zeta(n, 1 - r)` for an odd `n >= 3` and `r = p/q` of the
/// denominators 3, 4, 6: `pi/(n - 1)!*(d/da)**(n - 1) cot(pi*a)` at `a = r`
/// (the reflection formula of the polygamma functions, DLMF 5.15.6 with
/// `zeta(n, a) = (-1)**n*polygamma(n - 1, a)/(n - 1)!`, 25.11.12)
/// (`_reflection_difference`).
fn reflection_difference(n: i64, p: i64, q: i64) -> PolyResult<Basic> {
    let (factor, radicand) =
        cotangent(p, q).ok_or_else(|| crate::error::value_error(format!("no cotangent at {}/{}", p, q)))?;
    let square: Rat = &factor * &factor * Rat::from(Int::from(radicand));
    // (an odd polynomial: c times a polynomial in c**2)
    let mut inner: Rat = Rat::ZERO;
    let mut power: Rat = Rat::ONE;
    for c in cot_derivative(n - 1).into_iter().skip(1).step_by(2) {
        inner += Rat::from(c) * &power;
        power *= &square;
    }
    let order: u64 = u64::try_from(n - 1).map_err(|_| huge())?;
    let rational: Rat = factor * inner / Rat::from(crate::functions::combinatorial::exact::factorial(order)?);
    mul(&[
        number(&rational)?,
        pow(&int(radicand), &Basic::half())?,
        pow(&Basic::pi(), &int(n))?,
    ])
}

/// `zeta(s, a)` at a rational `a` of the denominator 2 (every rational `s`:
/// `zeta(s, 1/2) = (2**s - 1)*zeta(s)`), or 3, 4, 6 (an odd integer `s >= 3`,
/// and `s = 2` for the denominator 4: `zeta(2, 1/4) = pi**2 + 8*Catalan`),
/// shifted by an integer of at most 100 (the terms `(a + k)**(-s)` with
/// principal powers); `None` elsewhere (the other values have no closed form
/// in the constants of the core).
///
/// For the denominators 3, 4, 6, `r` and `1 - r` are the fractions prime to
/// it, whose sum is `zeta(s)*q**s*prod(1 - p**(-s), p | q)` (the
/// multiplication theorem, DLMF 25.11.15) and whose difference is
/// [`reflection_difference`] (odd `s`) or `16*Catalan` (`s = 2`, `q = 4`:
/// Dirichlet's beta at 2, DLMF 25.11.35) (`_zeta_at_rational`).
fn zeta_at_rational(s: &Basic, order: &Rat, a: &Rat) -> PolyResult<Option<Basic>> {
    let Some(q) = i64::try_from(&denom(a)).ok().filter(|q| matches!(q, 2 | 3 | 4 | 6)) else {
        return Ok(None);
    };
    if *order == Rat::ONE {
        return Ok(None);
    }
    let Some(shift) = i64::try_from(&crate::numbers::rat_floor(a))
        .ok()
        .filter(|shift| (-100..=100).contains(shift))
    else {
        return Ok(None);
    };
    let r: Rat = a - Rat::from(Int::from(shift));
    let p: i64 = i64::try_from(&numer(&r)).map_err(|_| huge())?;
    let n: Option<i64> = as_int(s);
    let base: Basic = if q == 2 {
        mul(&[sub(&pow(&int(2), s)?, &Basic::one())?, zeta(s, None)?])?
    } else if let Some(n) = n.filter(|n| (3..=REFLECTION_LIMIT).contains(n) && n % 2 == 1) {
        let power = |b: i64| -> PolyResult<Int> { Ok(Int::from(b).pow(usize::try_from(n).map_err(|_| huge())?)) };
        let total: Int = match q {
            3 => power(3)? - Int::ONE,
            4 => power(4)? - power(2)?,
            _ => power(6)? - power(3)? - power(2)? + Int::ONE,
        };
        let doubled: Basic = add(&[
            mul(&[Basic::integer(total), zeta(s, None)?])?,
            reflection_difference(n, p, q)?,
        ])?;
        div(&doubled, &int(2))?
    } else if n == Some(2) && q == 4 {
        let sign: i64 = if p == 1 { 8 } else { -8 };
        add(&[pow(&Basic::pi(), &int(2))?, mul(&[int(sign), Basic::catalan()])?])?
    } else {
        return Ok(None);
    };
    let r: Basic = number(&r)?;
    let minus_s: Basic = minus(s)?;
    let mut terms: Vec<Basic> = vec![base];
    for k in 0..shift {
        terms.push(mul(&[int(-1), pow(&add(&[r.clone(), int(k)])?, &minus_s)?])?);
    }
    for k in 1..=-shift {
        terms.push(pow(&sub(&r, &int(k))?, &minus_s)?);
    }
    Ok(Some(add(&terms)?))
}

/// The limit of `a**(-s)` as `s` goes to `oo`, for `a` known to be above 1 or
/// between 0 and 1 (`_power_at_infinity`).
fn power_at_infinity(a: &Basic) -> PolyResult<Option<Basic>> {
    if matches!(a.head(), Head::NaN) {
        return Ok(Some(a.clone()));
    }
    let one: Basic = Basic::one();
    if yes(&sub(a, &one)?, Predicate::positive) {
        return Ok(Some(Basic::zero()));
    }
    if yes(a, Predicate::positive) && yes(&sub(&one, a)?, Predicate::positive) {
        return Ok(Some(Basic::oo()));
    }
    Ok(None)
}

/// `DirichletEta.eval`.
fn eta_eval(args: &[Basic]) -> PolyResult<Basic> {
    let s: &Basic = &args[0];
    let a: Option<&Basic> = args.get(1);
    if a == Some(&Basic::one()) {
        return dirichlet_eta(s, None);
    }
    let one: Basic = Basic::one();
    let two_power = || -> PolyResult<Basic> { pow(&int(2), &sub(&one, s)?) };
    match a {
        None => {
            if *s == one {
                return log(&int(2));
            }
            if s.is_float() {
                // (a float: evaluated numerically, not as (1 - 2**(1 - s))*zeta(s) in the arithmetic of floats, which
                // cancels next to s = 1: dirichlet_eta(1.0000001) was wrong from the 9th digit, sympy/sympy#32168
                // EC10)
                return Ok(node(Function::DirichletEta, args.to_vec()));
            }
            let z: Basic = zeta(s, None)?;
            if !has_zeta(&z) {
                return mul(&[sub(&one, &two_power()?)?, z]);
            }
            Ok(node(Function::DirichletEta, args.to_vec()))
        }
        Some(a) => {
            if matches!(a.head(), Head::Infinity)
                && is(s, Predicate::finite) != Some(false)
                && !matches!(s.head(), Head::NaN)
            {
                // a**(-s)/2 next to oo (the difference of the values of zeta was nan)
                if is_true(&real_part(s)?, Predicate::positive) {
                    return Ok(Basic::zero());
                }
                if is_true(s, Predicate::zero) {
                    return Ok(Basic::half());
                }
                if is_true(s, Predicate::negative) {
                    return Ok(a.clone());
                }
                return Ok(node(Function::DirichletEta, args.to_vec()));
            }
            if matches!(s.head(), Head::Infinity) {
                return Ok(power_at_infinity(a)?.unwrap_or_else(|| node(Function::DirichletEta, args.to_vec())));
            }
            if infinite_term(s, a)? {
                return Ok(Basic::zoo());
            }
            let half: Basic = div(&add(&[a.clone(), one.clone()])?, &int(2))?;
            if *s == one {
                use super::gamma_functions::digamma;
                return add(&[sub(&log(&int(2))?, &digamma(a)?)?, digamma(&half)?]);
            }
            let (z1, z2) = (zeta(s, Some(a))?, zeta(s, Some(&half))?);
            if !has_zeta(&z1) && !has_zeta(&z2) {
                return sub(&z1, &mul(&[two_power()?, z2])?);
            }
            Ok(node(Function::DirichletEta, args.to_vec()))
        }
    }
}

/// `polylog(2, z)` at special points (SymPy's `_dilogtable`).
fn dilogarithm_table() -> PolyResult<Vec<(Basic, Basic)>> {
    let one: Basic = Basic::one();
    let i: Basic = Basic::imaginary_unit();
    let pi: Basic = Basic::pi();
    let catalan: Basic = Basic::catalan();
    let five: Basic = pow(&int(5), &Basic::half())?;
    let half: Basic = Basic::half();
    let log2: Basic = log(&int(2))?;
    let g: Basic = div(&sub(&five, &one)?, &int(2))?;
    let big: Basic = div(&add(&[five.clone(), one.clone()])?, &int(2))?;
    let pi2: Basic = pow(&pi, &int(2))?;
    let sq = |e: &Basic| pow(e, &int(2));
    let neg = |e: &Basic| mul(&[Basic::negative_one(), e.clone()]);
    Ok(vec![
        (half, sub(&div(&pi2, &int(12))?, &div(&sq(&log2)?, &int(2))?)?),
        (
            int(2),
            sub(&div(&pi2, &int(4))?, &mul(&[i.clone(), pi.clone(), log2.clone()])?)?,
        ),
        (neg(&g)?, add(&[div(&pi2, &int(-15))?, div(&sq(&log(&g)?)?, &int(2))?])?),
        (neg(&big)?, sub(&div(&pi2, &int(-10))?, &sq(&log(&big)?)?)?),
        (
            div(&sub(&int(3), &five)?, &int(2))?,
            sub(&div(&pi2, &int(15))?, &sq(&log(&g)?)?)?,
        ),
        (g.clone(), sub(&div(&pi2, &int(10))?, &sq(&log(&g)?)?)?),
        (
            i.clone(),
            sub(&mul(&[i.clone(), catalan.clone()])?, &div(&pi2, &int(48))?)?,
        ),
        (
            neg(&i)?,
            sub(
                &mul(&[Basic::negative_one(), i.clone(), catalan.clone()])?,
                &div(&pi2, &int(48))?,
            )?,
        ),
        (
            sub(&one, &i)?,
            add(&[
                div(&pi2, &int(16))?,
                mul(&[Basic::negative_one(), i.clone(), catalan.clone()])?,
                mul(&[
                    Basic::negative_one(),
                    div(&mul(&[pi.clone(), i.clone()])?, &int(4))?,
                    log2.clone(),
                ])?,
            ])?,
        ),
        (
            add(&[one.clone(), i.clone()])?,
            add(&[
                div(&pi2, &int(16))?,
                mul(&[i.clone(), catalan.clone()])?,
                mul(&[div(&mul(&[pi.clone(), i.clone()])?, &int(4))?, log2.clone()])?,
            ])?,
        ),
        (
            div(&sub(&one, &i)?, &int(2))?,
            add(&[
                div(&sq(&log2)?, &int(-8))?,
                div(&mul(&[pi.clone(), i.clone(), log2.clone()])?, &int(8))?,
                div(&mul(&[int(5), pi2.clone()])?, &int(96))?,
                mul(&[Basic::negative_one(), i.clone(), catalan.clone()])?,
            ])?,
        ),
        // (not in SymPy's table: the conjugate of the last one, and the golden ratio G and G**2 on the cut, from the
        // inversion formula Li2(z) + Li2(1/z) = -pi**2/6 - log(-z)**2/2 (DLMF 25.12.4) with the values at 1/G and
        // 1/G**2, the principal log(-z) = log(z) + I*pi: the limit from below the cut, as at 2)
        (
            div(&add(&[one.clone(), i.clone()])?, &int(2))?,
            add(&[
                div(&sq(&log2)?, &int(-8))?,
                div(&mul(&[pi.clone(), i.clone(), log2.clone()])?, &int(-8))?,
                div(&mul(&[int(5), pi2.clone()])?, &int(96))?,
                mul(&[i.clone(), catalan.clone()])?,
            ])?,
        ),
        (
            big.clone(),
            add(&[
                div(&mul(&[int(7), pi2.clone()])?, &int(30))?,
                div(&sq(&log(&big)?)?, &int(2))?,
                mul(&[Basic::negative_one(), i.clone(), pi.clone(), log(&big)?])?,
            ])?,
        ),
        (
            div(&add(&[int(3), five.clone()])?, &int(2))?,
            add(&[
                div(&mul(&[int(4), pi2.clone()])?, &int(15))?,
                neg(&sq(&log(&big)?)?)?,
                mul(&[int(-2), i.clone(), pi.clone(), log(&big)?])?,
            ])?,
        ),
    ])
}

/// `polylog(3, z)` at `1/2` (`7*zeta(3)/8 - pi**2*log(2)/12 + log(2)**3/6`)
/// and at `1/G**2 = (3 - sqrt(5))/2` (`4*zeta(3)/5 + 2*log(G)**3/3 -
/// 2*pi**2*log(G)/15`), `G` the golden ratio: Landen's values (L. Lewin,
/// *Polylogarithms and associated functions*, North Holland, 1981, section
/// 6.4; not in SymPy) (`_trilogarithm_table`).
fn trilogarithm_table() -> PolyResult<Vec<(Basic, Basic)>> {
    let five: Basic = pow(&int(5), &Basic::half())?;
    let log2: Basic = log(&int(2))?;
    let log_g: Basic = log(&div(&add(&[five.clone(), Basic::one()])?, &int(2))?)?;
    let pi2: Basic = pow(&Basic::pi(), &int(2))?;
    let zeta3: Basic = zeta(&int(3), None)?;
    Ok(vec![
        (
            Basic::half(),
            add(&[
                div(&mul(&[int(7), zeta3.clone()])?, &int(8))?,
                div(&mul(&[pi2.clone(), log2.clone()])?, &int(-12))?,
                div(&pow(&log2, &int(3))?, &int(6))?,
            ])?,
        ),
        (
            div(&sub(&int(3), &five)?, &int(2))?,
            add(&[
                div(&mul(&[int(4), zeta3])?, &int(5))?,
                div(&mul(&[int(2), pow(&log_g, &int(3))?])?, &int(3))?,
                div(&mul(&[int(-2), pi2, log_g])?, &int(15))?,
            ])?,
        ),
    ])
}

/// The value at `z = 1` of `polylog(s, z)` and `lerchphi(z, s, a)`, whose
/// series `sum(z**k/(k + a)**s)` converges at 1 for `re(s) > 1` only: `value`
/// (`zeta(s)`, `zeta(s, a)`) there, `zoo` where the function is unbounded next
/// to 1 (`re(s) < 1` and `s = 1`: it grows like `gamma(1 - s)*(1 - z)**(s -
/// 1)`, Erdelyi 1.11 (8)), `nan` on the line `re(s) = 1` but at 1 (bounded
/// there, with no limit: `(1 - z)**(I*t)` turns around 0); for an order whose
/// real part is not compared with 1, `value` when the order is symbolic (the
/// analytic continuation in `s`, SymPy's `polylog(s, 1) = zeta(s)`, as Gauss's
/// formula is the generic value of `hyper((a, b), (c,), 1)`), `None` when it
/// is a number (docs/conventions.md).
///
/// SymPy's and mpmath's value is `zeta(s)` for every `s`: `polylog(0, 1)` was
/// `-1/2` (`polylog(0, z) = z/(1 - z)`) and `polylog(1/2, 1)` was `zeta(1/2)`
/// (`_polylog_at_one`).
pub(crate) fn polylog_at_one(s: &Basic, value: &Basic) -> PolyResult<Option<Basic>> {
    use Predicate as P;
    if matches!(s.head(), Head::NaN) {
        return Ok(Some(Basic::nan()));
    }
    if matches!(s.head(), Head::Infinity) {
        // (the terms 1/k**s for k > 1 vanish: polylog(oo, z) = z)
        return Ok(Some(value.clone()));
    }
    let one: Basic = Basic::one();
    let excess: Basic = sub(&real_part(s)?, &one)?;
    if is_true(&excess, P::positive) {
        return Ok(Some(value.clone()));
    }
    let nonpositive: bool = is_true(&excess, P::nonpositive);
    if is_true(&excess, P::negative) || *s == one || (is_true(s, P::extended_real) && nonpositive) {
        return Ok(Some(Basic::zoo()));
    }
    if is_true(&excess, P::zero) && is(&sub(s, &one)?, P::zero) == Some(false) {
        return Ok(Some(Basic::nan()));
    }
    if is_number(s) || nonpositive {
        return Ok(None);
    }
    Ok(Some(value.clone()))
}

/// Whether the series of `polylog(s, 1)` (and `lerchphi(1, s, a)`) diverges:
/// `re(s) <= 1`; the numerical routines have `zeta(s)` there, which is not the
/// value of the function ([`polylog_at_one`]) (`_diverges_at_one`).
fn diverges_at_one(s: &Complex) -> bool {
    parts(s).0 <= real_int(&Int::ONE, 64)
}

/// `polylog(s, z)` at the numbers `z` where it has a closed form which SymPy
/// does not give (SymPy keeps these nodes):
///
/// - a negative integer `s >= -200` and a rational `z`: the rational number
///   `sum(k**(-s)*z**k)` ([`polylog_of_negative_order`]);
/// - `s = 3` at `1/2` and `(3 - sqrt(5))/2` ([`trilogarithm_table`]);
/// - an odd `s >= 3` at `I` and `-I`: `-2**(-s)*dirichlet_eta(s) +-
///   I*beta(s)`, the even and the odd terms of the series, with Dirichlet's
///   `beta(s)` a rational multiple of `pi**s` ([`beta_odd`]; `polylog(3, I) =
///   -3*zeta(3)/32 + I*pi**3/32`).
///
/// (`_polylog_at_special_points`)
fn polylog_at_special_points(s: &Basic, z: &Basic) -> PolyResult<Option<Basic>> {
    let Some(n) = as_int(s) else {
        return Ok(None);
    };
    if let Some(at) = z.as_rational().filter(|_| (-200..=-2).contains(&n)) {
        return Ok(Some(number(&polylog_of_negative_order(-n, at))?));
    }
    if n == 3 {
        if let Some((_, value)) = trilogarithm_table()?.into_iter().find(|(key, _)| key == z) {
            return Ok(Some(value));
        }
    }
    if (3..=REFLECTION_LIMIT).contains(&n) && n % 2 == 1 {
        let i: Basic = Basic::imaginary_unit();
        let minus_i: Basic = minus(&i)?;
        if *z == i || *z == minus_i {
            let even: Basic = mul(&[int(-1), pow(&int(2), &int(-n))?, dirichlet_eta(s, None)?])?;
            return Ok(Some(add(&[even, mul(&[z.clone(), beta_odd(n)?])?])?));
        }
    }
    Ok(None)
}

/// Dirichlet's beta at an odd `n >= 3`, `(zeta(n, 1/4) - zeta(n, 3/4))/4**n`
/// (DLMF 25.11.35): a rational multiple of `pi**n` (`_beta_odd`).
fn beta_odd(n: i64) -> PolyResult<Basic> {
    div(&reflection_difference(n, 1, 4)?, &pow(&int(4), &int(n))?)
}

/// `polylog(-m, z) = sum(k**m*z**k)`, the rational function `N_m(z)/(1 -
/// z)**(m + 1)` with `N_0 = z` and `N_(j + 1) = z*((1 - z)*N_j' + (j + 1)*N_j)`
/// (the operator `z*d/dz`), at a rational `z != 1`
/// (`_polylog_of_negative_order`).
fn polylog_of_negative_order(m: i64, z: &Rat) -> Rat {
    let mut numerator: Vec<Int> = vec![Int::ZERO, Int::ONE];
    for j in 0..m {
        // (the coefficient k of z*inner is the coefficient k - 1 of inner)
        let mut next: Vec<Int> = vec![Int::ZERO; numerator.len() + 1];
        for (i, c) in numerator.iter().enumerate() {
            let derived: Int = c * Int::from(i);
            next[i] += &derived;
            next[i + 1] += c * Int::from(j + 1) - derived;
        }
        numerator = next;
    }
    let mut value: Rat = Rat::ZERO;
    for c in numerator.into_iter().rev() {
        value = value * z + Rat::from(c);
    }
    let complement: Rat = Rat::ONE - z;
    for _ in 0..=m {
        value /= &complement;
    }
    value
}

/// `PolyLog.eval`.
fn polylog_eval(s: &Basic, z: &Basic) -> PolyResult<Basic> {
    if matches!(z.head(), Head::NegativeInfinity) && is_true(s, Predicate::positive) {
        // not SymPy's, which keeps polylog(s, -oo), a node which counts as a finite number in the limit of
        // a product: polylog(s, -t) ~ -log(t)**s/gamma(s + 1)
        return Ok(Basic::negative_oo());
    }
    let one: Basic = Basic::one();
    let unevaluated = || node(Function::PolyLog, vec![s.clone(), z.clone()]);
    if is_number(z) {
        if *z == one {
            return Ok(polylog_at_one(s, &zeta(s, None)?)?.unwrap_or_else(unevaluated));
        }
        if *z == Basic::negative_one() {
            return mul(&[Basic::negative_one(), dirichlet_eta(s, None)?]);
        }
        if is_true(z, Predicate::zero) {
            return Ok(Basic::zero());
        }
        if *s == int(2) {
            for (key, value) in dilogarithm_table()? {
                if key == *z {
                    return Ok(value);
                }
            }
        }
        if let Some(special) = polylog_at_special_points(s, z)? {
            return Ok(special);
        }
    }
    if is_true(z, Predicate::zero) {
        return Ok(Basic::zero());
    }
    let is_one: bool = equals(z, &one)?;
    if is_one {
        return Ok(polylog_at_one(s, &zeta(s, None)?)?.unwrap_or_else(unevaluated));
    }
    if is_true(s, Predicate::zero) {
        return div(z, &sub(&one, z)?);
    }
    if *s == Basic::negative_one() {
        return div(z, &pow(&sub(&one, z)?, &int(2))?);
    }
    // polylog is branched, but not over the unit disk
    let polar: bool = z
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(Function::ExpPolar | Function::PolarLift)));
    if polar {
        let inside: bool = is_one || {
            let size: Basic = crate::functions::elementary::complexes::abs_(z)?;
            crate::core::relational::le(&size, &one)? == crate::core::logic::true_()
        };
        if inside {
            return polylog(s, &crate::functions::elementary::polar::unpolarify(z, false)?);
        }
    }
    Ok(unevaluated())
}

/// `RiemannXi.eval`.
fn xi_eval(s: &Basic) -> PolyResult<Basic> {
    use super::gamma_functions::gamma;
    let z: Basic = zeta(s, None)?;
    if *s == Basic::zero() || *s == Basic::one() {
        return Ok(Basic::half());
    }
    if yes(s, Predicate::even) && yes(s, Predicate::negative) {
        // xi(s) = xi(1 - s) (DLMF 25.4.4): a pole of gamma(s/2) times a zero of zeta (nan in SymPy)
        return riemann_xi(&sub(&Basic::one(), s)?);
    }
    if !matches!(z.head(), Head::Function(Function::Zeta)) {
        let half_s: Basic = div(s, &int(2))?;
        let top: Basic = mul(&[mul(&[s.clone(), sub(s, &Basic::one())?])?, gamma(&half_s)?, z])?;
        return div(&top, &mul(&[int(2), pow(&Basic::pi(), &half_s)?])?);
    }
    Ok(node(Function::RiemannXi, vec![s.clone()]))
}

/// The integer `e`, of any size.
fn integer_of(e: &Basic) -> Option<Int> {
    let v: &Rat = e.as_rational()?;
    (denom(v) == Int::ONE).then(|| numer(v))
}

/// `Stieltjes.eval`.
fn stieltjes_eval(args: &[Basic]) -> PolyResult<Basic> {
    let n: &Basic = &args[0];
    let a: Option<&Basic> = args.get(1);
    if let Some(a) = a {
        if matches!(a.head(), Head::NaN) {
            return Ok(Basic::nan());
        }
        if integer_of(a).is_some_and(|k| k <= Int::ZERO) {
            return Ok(Basic::zoo());
        }
    }
    let default_a: bool = a.map_or(true, |a| *a == Basic::one());
    if n.is_number_node() {
        if matches!(n.head(), Head::NaN) {
            return Ok(Basic::nan());
        }
        if is_true(n, Predicate::negative) {
            return Ok(Basic::zoo());
        }
        if integer_of(n).is_none() {
            return Ok(Basic::zoo());
        }
        if is_true(n, Predicate::zero) && default_a {
            return Ok(Basic::euler_gamma());
        }
    }
    if is_true(n, Predicate::extended_negative) {
        return Ok(Basic::zoo());
    }
    if is_true(n, Predicate::zero) && default_a {
        return Ok(Basic::euler_gamma());
    }
    if crate::core::expr::is_false(n, Predicate::integer) {
        return Ok(Basic::zoo());
    }
    Ok(node(Function::Stieltjes, args.to_vec()))
}

/// The heads of the module.
pub fn is_zeta_function(f: Function) -> bool {
    matches!(
        f,
        Function::Zeta
            | Function::DirichletEta
            | Function::PolyLog
            | Function::LerchPhi
            | Function::RiemannXi
            | Function::Stieltjes
    )
}

/// The evaluating function of the heads of the module.
pub fn zeta_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    evaluated_floats(zeta_function_rules(f, args)?)
}

/// The rules of [`zeta_function`] (`eval`).
fn zeta_function_rules(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    match f {
        Function::Zeta => zeta_eval(args),
        Function::DirichletEta => eta_eval(args),
        Function::PolyLog => polylog_eval(&args[0], &args[1]),
        Function::RiemannXi => xi_eval(&args[0]),
        Function::Stieltjes => stieltjes_eval(args),
        // the first term of the series sum(z**n/(n + a)**s)
        Function::LerchPhi
            if is(&args[0], Predicate::zero) == Some(true) && is(&args[2], Predicate::zero) == Some(false) =>
        {
            pow(&args[2], &minus(&args[1])?)
        }
        // (not SymPy's: no value; at a = 0 the infinite term is the first one, z**0/0**s, whatever z: lerchphi(x, 1,
        // 0) stayed, and (n + 1)*lerchphi(x, 1, n + 1) was 0 at n = -1, so that the sum of x**k*rf(0,
        // k)/factorial(k) from -2 to n was 1 at n = -1, where its two terms are 0)
        Function::LerchPhi
            if (is(&args[0], Predicate::zero) == Some(false) || is(&args[2], Predicate::zero) == Some(true))
                && infinite_term(&args[1], &args[2])? =>
        {
            Ok(Basic::zoo())
        }
        _ => Ok(node(f, args.to_vec())),
    }
}

/// `zeta(s)` or `zeta(s, a)`, evaluated.
pub fn zeta(s: &Basic, a: Option<&Basic>) -> PolyResult<Basic> {
    match a {
        None => zeta_function(Function::Zeta, std::slice::from_ref(s)),
        Some(a) => zeta_function(Function::Zeta, &[s.clone(), a.clone()]),
    }
}

/// `dirichlet_eta(s)` or `dirichlet_eta(s, a)`, evaluated.
pub fn dirichlet_eta(s: &Basic, a: Option<&Basic>) -> PolyResult<Basic> {
    match a {
        None => zeta_function(Function::DirichletEta, std::slice::from_ref(s)),
        Some(a) => zeta_function(Function::DirichletEta, &[s.clone(), a.clone()]),
    }
}

pub fn polylog(s: &Basic, z: &Basic) -> PolyResult<Basic> {
    zeta_function(Function::PolyLog, &[s.clone(), z.clone()])
}

pub fn lerchphi(z: &Basic, s: &Basic, a: &Basic) -> PolyResult<Basic> {
    zeta_function(Function::LerchPhi, &[z.clone(), s.clone(), a.clone()])
}

pub fn riemann_xi(s: &Basic) -> PolyResult<Basic> {
    zeta_function(Function::RiemannXi, std::slice::from_ref(s))
}

pub fn stieltjes(n: &Basic, a: Option<&Basic>) -> PolyResult<Basic> {
    match a {
        None => zeta_function(Function::Stieltjes, std::slice::from_ref(n)),
        Some(a) => zeta_function(Function::Stieltjes, &[n.clone(), a.clone()]),
    }
}

/// `DefinedFunction.fdiff`: `Derivative(f(x), x)` when the argument is a
/// symbol found in no other argument.
fn generic_fdiff(e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    let a: &Basic = &args[argindex - 1];
    let elsewhere: bool = args
        .iter()
        .enumerate()
        .any(|(i, v)| i != argindex - 1 && v.free_symbols().contains(a));
    if a.is_symbol() && !elsewhere {
        return Ok(crate::core::function::derivative_node(e, &[(a.clone(), 1)]));
    }
    Ok(crate::core::function::subs_fdiff(e, argindex))
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn zeta_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    let one: Basic = Basic::one();
    match (f, argindex) {
        (Function::Zeta, 2) => {
            let (s, a) = (&args[0], &args[1]);
            mul(&[
                Basic::negative_one(),
                s.clone(),
                zeta(&add(&[s.clone(), one])?, Some(a))?,
            ])
        }
        (Function::PolyLog, 2) => {
            let (s, z) = (&args[0], &args[1]);
            div(&polylog(&sub(s, &one)?, z)?, z)
        }
        (Function::LerchPhi, 3) => {
            let (z, s, a) = (&args[0], &args[1], &args[2]);
            mul(&[
                Basic::negative_one(),
                s.clone(),
                lerchphi(z, &add(&[s.clone(), one])?, a)?,
            ])
        }
        (Function::LerchPhi, 1) => {
            let (z, s, a) = (&args[0], &args[1], &args[2]);
            let top: Basic = sub(
                &lerchphi(z, &sub(s, &one)?, a)?,
                &mul(&[a.clone(), lerchphi(z, s, a)?])?,
            )?;
            div(&top, z)
        }
        _ => generic_fdiff(e, argindex),
    }
}

/// The facts (`_eval_facts`).
pub fn zeta_facts(f: Function, args: &[Basic]) -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    match f {
        Function::Zeta => {
            let excess: Option<Basic> = sub(&args[0], &Basic::one()).ok();
            match excess.as_ref().and_then(|d| is(d, Predicate::zero)) {
                Some(true) => facts.set(Predicate::finite, false),
                Some(false)
                    if !yes(&args[0], Predicate::infinite)
                        && (args.len() == 1
                            || yes(&args[1], Predicate::positive)
                            || is(&args[1], Predicate::integer) == Some(false)
                            || real_part(&args[0]).is_ok_and(|r| yes(&r, Predicate::nonpositive))) =>
                {
                    // (not SymPy's, which looks at s = 1 only: zeta(2, a) is infinite at a = 0, -1, ..., and
                    // zeta(-oo) has no value)
                    facts.set(Predicate::finite, true);
                }
                _ => {}
            }
            // a sum of positive terms for s > 1 and a > 0 (not in SymPy: the sign of zeta(q + 1)*oo was asked for)
            if excess.as_ref().is_some_and(|d| yes(d, Predicate::positive))
                && (args.len() == 1 || yes(&args[1], Predicate::positive))
            {
                facts.set(Predicate::positive, true);
            } else if args.len() == 1
                && matches!(residue_modulo_four(&args[0]), Some(1 | 3))
                && yes(&args[0], Predicate::negative)
            {
                // at a negative odd integer 1 - 2*m the value is -B(2*m)/(2*m), of the sign (-1)**m: positive
                // at the integers which are 1 modulo 4 (zeta(-3) = 1/120), negative at the others (zeta(-1) =
                // -1/12)
                facts.set(Predicate::real, true);
                let positive: bool = residue_modulo_four(&args[0]) == Some(1);
                facts.set(
                    if positive {
                        Predicate::positive
                    } else {
                        Predicate::negative
                    },
                    true,
                );
            } else if args.len() == 1 && yes(&args[0], Predicate::odd) && yes(&args[0], Predicate::negative) {
                // -B(2*m)/(2*m) at 1 - 2*m, and no Bernoulli number of an even index vanishes
                facts.update(&[(Predicate::real, true), (Predicate::zero, false)]);
            } else if args.len() == 1 {
                // the Riemann zeta of an argument known to lie between two consecutive zeros or poles of the real
                // line (a BoundedDummy): negative on (-2, 1), and of alternating sign between the trivial zeros
                // -2, -4, ..., positive on (-4, -2) (the functional equation, DLMF 25.4.1: the sign of
                // sin(pi*s/2) for s < 0)
                let interval: Option<(Rat, Rat)> = crate::core::assumptions::open_interval(&args[0]);
                if let Some((low, high)) = interval.filter(|(_, high)| *high <= Rat::ONE) {
                    if low >= crate::numbers::rat(-2, 1) {
                        facts.update(&[(Predicate::real, true), (Predicate::negative, true)]);
                    } else if high <= crate::numbers::rat(-2, 1) {
                        let k: Int = crate::numbers::div_floor(&crate::numbers::rat_floor(&-high), &Int::from(2));
                        if low >= crate::numbers::rat_from_int(&(Int::from(-2) * &k - Int::from(2))) {
                            facts.set(Predicate::real, true);
                            let odd: bool = crate::numbers::mod_floor(&k, &Int::from(2)) == Int::ONE;
                            facts.set(if odd { Predicate::positive } else { Predicate::negative }, true);
                        }
                    }
                }
            }
        }
        Function::PolyLog if facts_of(&args[1]).get(&Predicate::zero) == Some(&true) => {
            facts.set(Predicate::zero, true);
        }
        _ => {}
    }
    facts
}

fn c_int(n: i64, wp: usize) -> Complex {
    complex_real(real_int(&Int::from(n), wp), wp)
}

fn is_value(z: &Complex, n: i64) -> bool {
    let (re, im) = parts(z);
    im == Real::ZERO && re == real_int(&Int::from(n), 64)
}

/// The value (`numeric`).
/// Whether the series at the numbers `s` and `a` has an infinite term
/// (`zeta(3/2, 0)`) (`_infinite_at`).
fn infinite_at(s: &Complex, a: &Complex) -> bool {
    let (re, im) = parts(a);
    im == Real::ZERO && re <= Real::ZERO && re.clone() == re.floor() && parts(s).0 > Real::ZERO
}

pub fn zeta_value(f: Function, values: &[Complex], prec: usize) -> Option<Complex> {
    let wp: usize = prec + 40;
    match f {
        Function::Zeta => {
            let a: Complex = values.get(1).cloned().unwrap_or_else(|| c_int(1, wp));
            if infinite_at(&values[0], &a) {
                return None;
            }
            if parts(&a).1 != Real::ZERO {
                // (the corrections of the Euler-Maclaurin sum are taken to an absolute precision, and at a complex a of
                // a large modulus the value is small: zeta(20, 20*I), sympy/sympy#32168 EC14: confirmed at twice the
                // precision)
                let small: f64 = -log2_size(&hurwitz_zeta(&values[0], &a, prec)?);
                let extra: usize = if small.is_finite() { small.max(0.0) as usize } else { 0 };
                return super::elliptic_integrals::confirmed(&|wp| hurwitz_zeta(&values[0], &a, wp), prec, extra);
            }
            hurwitz_zeta(&values[0], &a, prec)
        }
        Function::DirichletEta => {
            let s: &Complex = &values[0];
            // (next to s = 1 the poles cancel, and the digits of s - 1 with them: as many bits more)
            let near: f64 = -log2_size(&(s - &c_int(1, wp)));
            let near: usize = if near.is_finite() {
                2 * near.max(0.0) as usize
            } else {
                0
            };
            let wp: usize = wp + near;
            let one: Complex = c_int(1, wp);
            let two_power: Complex = (&(&one - s) * &c_int(2, wp).ln()).exp();
            match values.get(1) {
                None => {
                    if is_value(s, 1) {
                        // altzeta(1) = log(2)
                        let l: Complex = c_int(2, wp).ln();
                        let (re, _) = parts(&l);
                        return Some(complex(re.with_precision(prec).value(), real_int(&Int::ZERO, prec)));
                    }
                    let z: Complex = hurwitz_zeta(s, &one, prec + 20 + near)?;
                    let value: Complex = &(&one - &two_power) * &z;
                    let (re, im) = parts(&value);
                    Some(complex(
                        re.with_precision(prec).value(),
                        im.with_precision(prec).value(),
                    ))
                }
                Some(a) => {
                    if infinite_at(s, a) {
                        return None;
                    }
                    let half: Complex = &(a + &one) / &c_int(2, wp);
                    if is_value(s, 1) {
                        // the poles cancel
                        let psi = |v: &Complex| super::gamma_numeric::polygamma(0, v, wp);
                        return Some(&(&c_int(2, wp).ln() - &psi(a)?) + &psi(&half)?);
                    }
                    // (the bits lost recorded for the evaluation to raise the precision)
                    let pair: [Complex; 2] = [
                        hurwitz_zeta(s, a, prec + 20 + near)?,
                        -(&two_power * &hurwitz_zeta(s, &half, prec + 20 + near)?),
                    ];
                    let value: Complex = &pair[0] + &pair[1];
                    crate::core::evalf::record_cancellation(&pair, &value, prec);
                    let (re, im) = parts(&value);
                    Some(complex(
                        re.with_precision(prec).value(),
                        im.with_precision(prec).value(),
                    ))
                }
            }
        }
        Function::PolyLog if is_value(&values[1], 1) && diverges_at_one(&values[0]) => None,
        Function::PolyLog => polylog_value(&values[0], &values[1], prec),
        // (the value of the numerical routine is zeta(s, a), which the function is not: polylog_at_one)
        Function::LerchPhi if is_value(&values[0], 1) && diverges_at_one(&values[1]) => None,
        Function::LerchPhi => lerchphi_value(&values[0], &values[1], &values[2], prec),
        Function::RiemannXi => {
            let s: &Complex = &values[0];
            if is_value(s, 0) || is_value(s, 1) {
                return Some(complex(
                    crate::core::evalf::real_rat(&crate::numbers::rat(1, 2), prec),
                    real_int(&Int::ZERO, prec),
                ));
            }
            let one: Complex = c_int(1, wp);
            let reflected: Complex = &one - s;
            let s: &Complex = if parts(s).0 < Real::ZERO { &reflected } else { s };
            let half_s: Complex = s / &c_int(2, wp);
            let pi: Complex = complex_real(Real::pi(wp), wp);
            let top: Complex =
                &(&(s * &(s - &one)) * &gamma_value(&half_s, prec + 20)?) * &hurwitz_zeta(s, &one, prec + 20)?;
            let bottom: Complex = &c_int(2, wp) * &(&half_s * &pi.ln()).exp();
            let value: Complex = &top / &bottom;
            let (re, im) = parts(&value);
            Some(complex(
                re.with_precision(prec).value(),
                im.with_precision(prec).value(),
            ))
        }
        Function::Stieltjes => {
            let n: i64 = {
                let (re, im) = parts(&values[0]);
                if im != Real::ZERO || re.clone() != re.floor() || re < Real::ZERO {
                    return None;
                }
                re.to_int().value().try_into().ok()?
            };
            let a: Complex = values.get(1).cloned().unwrap_or_else(|| c_int(1, wp));
            stieltjes_value(n, &a, prec)
        }
        _ => None,
    }
}

/// `stieltjes(n, a)`, the coefficient of the Laurent series of the Hurwitz
/// zeta function at its pole, for `n >= 0`: `log(a)**n/(2*a) - log(a)**(n +
/// 1)/(n + 1) + I*int_0^oo (g(a + I*x) - g(a - I*x))/(exp(2*pi*x) - 1) dx`
/// with `g(t) = log(t)**n/t`, after the terms before a shift with a positive
/// real part.
///
/// mpmath's integral is twice the real part of `-I*g(a - I*x)`, the same for
/// a positive `a`; for a complex `a` its value is wrong (`stieltjes(0, a)`
/// is `-digamma(a)`, which mpmath 1.3.0 does not give at `a = (1 + 2*I)/3`),
/// and for a negative one its quadrature does not end.
// PORTED FROM MPMATH: mpmath/functions/zeta.py:stieltjes
fn stieltjes_value(n: i64, a: &Complex, prec: usize) -> Option<Complex> {
    use crate::integrals::quadrature::{quad_to_degree, Point, Rule, Value};
    let is_one: bool = is_value(a, 1);
    if n == 0 && is_one {
        return Some(complex_real(crate::core::evalf::euler_gamma(prec), prec));
    }
    let wp: usize = prec + 30 + (n as f64).sqrt() as usize;
    let lift = |v: &Complex, p: usize| -> Complex {
        let (re, im) = parts(v);
        complex(re.with_precision(p).value(), im.with_precision(p).value())
    };
    let raised = |base: &Complex, k: i64| -> Complex {
        // (0**0 = 1: log(1)**0)
        if k == 0 {
            c_int(1, wp)
        } else {
            base.powi(Int::from(k))
        }
    };
    let mut a: Complex = lift(a, wp);
    let real: bool = parts(&a).1 == Real::ZERO;
    let mut total: Complex = c_int(0, wp);
    let mut steps: usize = 0;
    let positive: bool = real && parts(&a).0 > Real::ZERO;
    let result_is_real: bool = positive;
    while parts(&a).0 <= Real::ZERO {
        // (a pole at a nonpositive integer; the logarithm of a negative number)
        if a.is_zero() || steps > 100_000 {
            return None;
        }
        crate::timeout::check_infallible();
        let (re, im) = parts(&a);
        let logarithm: Complex = if im == Real::ZERO {
            complex((-re).ln(), Real::pi(wp))
        } else {
            a.ln()
        };
        total = &total + &(&raised(&logarithm, n) / &a);
        a = &a + &c_int(1, wp);
        steps += 1;
    }
    let i: Complex = complex(real_int(&Int::ZERO, wp), real_int(&Int::ONE, wp));
    let two_pi: Real = Real::pi(wp) * Real::from(2);
    let symmetric: bool = parts(&a).1 == Real::ZERO;
    let mut magnitude: Real = real_int(&Int::ONE, wp);
    let integral = |scale: &Real, precision: usize, degree: usize| -> Option<Complex> {
        let mut f = |x: &Real| -> Option<Value> {
            let zero = || -> Value { (real_int(&Int::ZERO, wp), real_int(&Int::ZERO, wp)) };
            if x.to_f64().value() > (wp as f64 + 60.0 + 12.0 * n as f64) {
                return Some(zero());
            }
            let x: Real = x.clone().with_precision(wp).value();
            let step: Complex = &i * &complex_real(x.clone(), wp);
            let g = |t: &Complex| -> Complex { &raised(&t.ln(), n) / t };
            let bottom: Real = super::lerch_numeric::exp_minus_one(&(&two_pi * &x), wp) * scale;
            if bottom == Real::ZERO {
                return Some(zero());
            }
            let value: Complex = if symmetric {
                // 2*re(I*g(a + I*x))
                complex_real(-(parts(&g(&(&a + &step))).1 * Real::from(2)), wp)
            } else {
                &i * &(&g(&(&a + &step)) - &g(&(&a - &step)))
            };
            Some(parts(&(&value / &complex_real(bottom, wp))))
        };
        let points: [Point; 2] = [Point::Finite(real_int(&Int::ZERO, wp)), Point::PosInf];
        let ((re, im), _) = quad_to_degree(&mut f, &points, precision, Rule::TanhSinh, Some(degree))?;
        Some(complex(re, im))
    };
    // the integrand normalised by its approximate magnitude, for a quadrature with an absolute error
    if n > 50 {
        let (re, im) = parts(&integral(&magnitude, 20, 3)?);
        let size: Real = (&re * &re + &im * &im).sqrt();
        if size > Real::ZERO {
            magnitude = size.with_precision(wp).value();
        }
    }
    let value: Complex = &integral(&magnitude, wp - 10, 20)? * &complex_real(magnitude, wp);
    let logarithm: Complex = if is_value(&a, 1) { c_int(0, wp) } else { a.ln() };
    total = &total + &(&raised(&logarithm, n) / &(&a * &c_int(2, wp)));
    total = &total - &(&raised(&logarithm, n + 1) / &c_int(n + 1, wp));
    total = &total + &value;
    let (re, im) = parts(&total);
    let im: Real = if result_is_real { real_int(&Int::ZERO, prec) } else { im };
    Some(complex(
        re.with_precision(prec).value(),
        im.with_precision(prec).value(),
    ))
}

// -- the expansions at the argument 1 and at the pole

/// Whether `e` is one of the errors which the expansions of this module
/// catch (`ValueError`, `NotImplementedError`, `PoleError`); a gap of the
/// port is not one of them.
fn expansion_refused(e: &crate::error::PolyError) -> bool {
    match e {
        crate::error::PolyError::Value(_) | crate::error::PolyError::Pole(_) => true,
        crate::error::PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        _ => false,
    }
}

fn not_implemented(message: &str) -> crate::error::PolyError {
    crate::error::PolyError::NotImplemented(message.to_string())
}

fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}

fn minus(e: &Basic) -> PolyResult<Basic> {
    mul(&[int(-1), e.clone()])
}

fn integer_factorial(k: i64) -> Basic {
    let mut f: Int = Int::ONE;
    for i in 2..=k {
        f *= Int::from(i);
    }
    Basic::integer(f)
}

fn order_term(x: &Basic, n: i64) -> PolyResult<Basic> {
    crate::core::order::order_at_zero(&pow(x, &int(n))?, x)
}

/// The number of powers of `distance` needed for `O(x**n)`, from the
/// exponent of its leading term (`-((-max(n, 1)*q)//p) + 1`); `message`
/// when the exponent is not a positive rational number.
fn terms_of_distance(
    distance: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
    message: &str,
) -> PolyResult<i64> {
    let exponent: Basic = match crate::core::series::leadterm(distance, x, logx, cdir) {
        Ok((_, exponent)) => exponent,
        Err(e) if expansion_refused(&e) => return Err(not_implemented(message)),
        Err(e) => return Err(e),
    };
    let Some(ratio) = exponent.as_rational().filter(|r| **r > Rat::ZERO) else {
        return Err(not_implemented(message));
    };
    super::polynomials::terms_for(n, ratio).ok_or_else(|| not_implemented(message))
}

/// `s - 1` when `s` depends on `x` and tends to the pole 1 at `x = 0` while
/// `a` is a positive constant (`Zeta._pole_distance`).
fn zeta_pole_distance(f: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let s: &Basic = &f.args()[0];
    let a: Basic = if f.args().len() > 1 {
        f.args()[1].clone()
    } else {
        int(1)
    };
    if a.free_symbols().contains(x) || !yes(&a, Predicate::positive) {
        return Ok(None);
    }
    if !argument_at_one(&int(0), &a, s, x, cdir)? {
        return Ok(None);
    }
    Ok(Some(sub(s, &int(1))?))
}

/// `zeta(s, a)` written `sum((a + k)**(-s), k = 0 ... n) + zeta(s, a + n +
/// 1)` when `a` depends on `x` and tends to a non-positive integer `-n` at
/// `x = 0` while `s` does not depend on it (DLMF 25.11.3): the term `(a +
/// n)**(-s)` is singular there for `re(s) > 0`, the rest is regular.
/// `None` otherwise (`Zeta._without_singular_terms`).
fn zeta_without_singular_terms(f: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    if f.args().len() < 2 {
        return Ok(None);
    }
    let (s, a) = (&f.args()[0], &f.args()[1]);
    if s.free_symbols().contains(x) || !a.free_symbols().contains(x) {
        return Ok(None);
    }
    let mut at: Basic = crate::core::subs::subs(a, x, &int(0))?;
    if matches!(at.head(), Head::NaN) {
        let direction: &str = if yes(cdir, Predicate::negative) { "-" } else { "+" };
        at = match crate::core::limits::limit(a, x, &int(0), direction) {
            Ok(found) => found,
            Err(e) if expansion_refused(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
    }
    let Some(n) = as_int(&at) else {
        return Ok(None);
    };
    if !(-64..=0).contains(&n) {
        return Ok(None);
    }
    let excess: Basic = sub(s, &int(1))?;
    if is(&excess, Predicate::zero) != Some(false) {
        // zeta(1, a) is infinite whatever a: the cases are made from the sign (as for x**s at 0)
        return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", excess)));
    }
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..(-n + 1) {
        terms.push(pow(&add(&[a.clone(), int(k)])?, &mul(&[int(-1), s.clone()])?)?);
    }
    terms.push(node(Function::Zeta, vec![s.clone(), add(&[a.clone(), int(1 - n)])?]));
    Ok(Some(add(&terms)?))
}

/// `Zeta._eval_as_leading_term` before SymPy's rule: at the pole `s = 1`
/// the leading term of `1/(s - 1)` (the limit of `zeta(x)` at 1 was `zoo`
/// from either side, and that of `(x - 1)*zeta(x)` was not found), and
/// where `a` tends to a non-positive integer: the terms `(a + k)**(-s)`
/// apart (the limit of `zeta(2, x)` at 0 stayed unevaluated); `None`
/// elsewhere (SymPy's rule).
pub fn zeta_leading_term_at_pole(
    f: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    if !matches!(f.head(), Head::Function(Function::Zeta)) {
        return Ok(None);
    }
    let Some(distance) = zeta_pole_distance(f, x, cdir)? else {
        if let Some(shifted) = zeta_without_singular_terms(f, x, cdir)? {
            return Ok(Some(crate::core::series::as_leading_term(
                &shifted,
                std::slice::from_ref(x),
                logx,
                cdir,
            )?));
        }
        if let Some((expanded, _)) = zeta_at_infinity(f, x, 0, cdir)? {
            return Ok(Some(crate::core::series::as_leading_term(
                &expanded,
                std::slice::from_ref(x),
                logx,
                cdir,
            )?));
        }
        if let Some(hurwitz) = zeta_symbolic_order_at_infinity(f, x, cdir)? {
            return Ok(Some(crate::core::series::as_leading_term(
                &hurwitz,
                std::slice::from_ref(x),
                logx,
                cdir,
            )?));
        }
        if let Some(vanishing) = zeta_first_term_at_a_zero(f, x)? {
            return Ok(Some(crate::core::series::as_leading_term(
                &vanishing,
                std::slice::from_ref(x),
                logx,
                cdir,
            )?));
        }
        return Ok(None);
    };
    let inverse: Basic = pow(&distance, &int(-1))?;
    Ok(Some(crate::core::series::as_leading_term(
        &inverse,
        std::slice::from_ref(x),
        logx,
        cdir,
    )?))
}

/// The terms `a**(1 - s)/(s - 1) + a**(-s)/2 + sum(B(2*k)*rf(s, 2*k -
/// 1)*a**(1 - s - 2*k)/(2*k)!)` (DLMF 25.11.43) up to `x**n` and the next one
/// when `a` goes to `oo` as `x` goes to 0, for a real number `s` (the
/// function was a constant there: `zeta(1/2, x)` went to 0 at `oo`, not to
/// `-oo`) (`Zeta._at_infinity`).
fn zeta_at_infinity(f: &Basic, x: &Basic, n: i64, cdir: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if f.args().len() < 2 {
        return Ok(None);
    }
    let (s, a) = (&f.args()[0], &f.args()[1]);
    if s.as_rational().is_none() || *s == Basic::one() || !a.free_symbols().contains(x) {
        return Ok(None);
    }
    let (c, exponent) = match crate::core::series::leadterm(a, x, None, cdir) {
        Ok(found) => found,
        Err(e) if expansion_refused(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let sign: Basic = int(if yes(cdir, Predicate::negative) { -1 } else { 1 });
    let side: Basic = pow(&sign, &exponent)?;
    if !exponent.as_rational().is_some_and(|r| *r < Rat::ZERO) || !yes(&mul(&[c, side])?, Predicate::positive) {
        return Ok(None);
    }
    let mut terms: Vec<Basic> = vec![
        div(&pow(a, &sub(&int(1), s)?)?, &sub(s, &int(1))?)?,
        div(&pow(a, &minus(s)?)?, &int(2))?,
    ];
    let mut rising: Basic = s.clone();
    let mut k: i64 = 1;
    loop {
        let power: Basic = sub(&int(1 - 2 * k), s)?;
        let term: Basic = div(
            &mul(&[
                number(&bernoulli_number(2 * k.unsigned_abs())?)?,
                rising.clone(),
                pow(a, &power)?,
            ])?,
            &integer_factorial(2 * k),
        )?;
        if yes(
            &sub(&mul(&[exponent.clone(), power])?, &int(n))?,
            Predicate::nonnegative,
        ) {
            return Ok(Some((add(&terms)?, term)));
        }
        terms.push(term);
        rising = mul(&[
            rising,
            add(&[s.clone(), int(2 * k - 1)])?,
            add(&[s.clone(), int(2 * k)])?,
        ])?;
        k += 1;
    }
}

/// The limit of `e` at `x = 0` from the side of `cdir`; `None` where it is
/// refused.
fn limit_on_the_side(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let direction: &str = if yes(cdir, Predicate::negative) { "-" } else { "+" };
    match crate::core::limits::limit(e, x, &int(0), direction) {
        Ok(found) => Ok(Some(found)),
        Err(e) if expansion_refused(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// `a**(1 - s)/(s - 1)`, the first term of DLMF 25.11.43, where `a` goes to an
/// infinity off the negative axis and `s` (not 1) is not a rational number
/// ([`zeta_at_infinity`] takes those); `None` otherwise (task AS1)
/// (`Zeta._symbolic_order_at_infinity`).
fn zeta_symbolic_order_at_infinity(f: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    if f.args().len() < 2 {
        return Ok(None);
    }
    let (s, a) = (&f.args()[0], &f.args()[1]);
    if s.as_rational().is_some()
        || s.free_symbols().contains(x)
        || !a.free_symbols().contains(x)
        || yes(&sub(s, &int(1))?, Predicate::zero)
    {
        return Ok(None);
    }
    let Some(point) = limit_on_the_side(a, x, cdir)? else {
        return Ok(None);
    };
    match crate::functions::asymptotic_rules::ray(&point)? {
        Some(r) if r.compare((1, 1)) == Some(-1) => div(&pow(a, &sub(&int(1), s)?)?, &sub(s, &int(1))?).map(Some),
        _ => Ok(None),
    }
}

/// The first term of Taylor's series in `a` which is not zero,
/// `(-1)**k*rf(s, k)*zeta(s + k, a0)*(a - a0)**k/k!`, when `a` tends to
/// `a0` at `x = 0` and the value `zeta(s, a0)` is known to vanish
/// (`zeta(-4*j, 1 + x)` with a positive integer `j`: the value was taken
/// for the leading term, and the limit of `x**(-4*j)*zeta(-4*j, 1 + x)` at
/// 0 was 0). `None` otherwise (`Zeta._first_term_at_a_zero`).
fn zeta_first_term_at_a_zero(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if f.args().len() < 2 {
        return Ok(None);
    }
    let (s, a) = (&f.args()[0], &f.args()[1]);
    if s.free_symbols().contains(x) || !a.free_symbols().contains(x) {
        return Ok(None);
    }
    let at: Basic = crate::core::subs::subs(a, x, &int(0))?;
    if !yes(&at, Predicate::finite) || !yes(&zeta(s, Some(&at))?, Predicate::zero) {
        return Ok(None);
    }
    let mut factor: Basic = Basic::one();
    for k in 1..9 {
        factor = div(&mul(&[int(-1), factor, add(&[s.clone(), int(k - 1)])?])?, &int(k))?;
        let value: Basic = mul(&[factor.clone(), zeta(&add(&[s.clone(), int(k)])?, Some(&at))?])?;
        match is(&value, Predicate::zero) {
            Some(false) => return Ok(Some(mul(&[value, pow(&sub(a, &at)?, &int(k))?])?)),
            Some(true) => {}
            None => break,
        }
    }
    Err(not_implemented("the first term of zeta at a zero is not known"))
}

/// `Zeta._eval_nseries` at the pole `s = 1`: the Laurent series
/// `1/(s - 1) + sum((-1)**k*stieltjes(k, a)*(s - 1)**k/k!)` (DLMF 25.2.4, 25.11;
/// `stieltjes(0, a) = -digamma(a)`), and the one of
/// [`zeta_without_singular_terms`] where `a` tends to a non-positive
/// integer; `None` elsewhere (the generic expansion).
fn zeta_nseries_at_pole(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::digamma;
    let Some(distance) = zeta_pole_distance(f, x, cdir)? else {
        if let Some(shifted) = zeta_without_singular_terms(f, x, cdir)? {
            return Ok(Some(crate::core::series::eval_nseries(&shifted, x, n, logx, cdir)?));
        }
        if let Some((expanded, _)) = zeta_at_infinity(f, x, n, cdir)? {
            let series: Basic = crate::core::series::eval_nseries(&expanded, x, n, logx, cdir)?;
            return Ok(Some(add(&[series, order_term(x, n)?])?));
        }
        return Ok(None);
    };
    let a: Basic = if f.args().len() > 1 {
        f.args()[1].clone()
    } else {
        int(1)
    };
    let terms: i64 = terms_of_distance(&distance, x, n, logx, cdir, "no series at the pole for this argument")?;
    let mut parts: Vec<Basic> = vec![pow(&distance, &int(-1))?];
    for k in 0..terms {
        let mut constant: Basic = if a == int(1) {
            stieltjes(&int(k), None)?
        } else {
            stieltjes(&int(k), Some(&a))?
        };
        if k == 0 && a != int(1) {
            constant = mul(&[int(-1), digamma(&a)?])?;
        }
        let sign: i64 = if k % 2 == 0 { 1 } else { -1 };
        parts.push(div(
            &mul(&[int(sign), constant, pow(&distance, &int(k))?])?,
            &integer_factorial(k),
        )?);
    }
    let expanded: Basic = crate::core::series::eval_nseries(&add(&parts)?, x, n, logx, cdir)?;
    Ok(Some(add(&[expanded, order_term(x, n)?])?))
}

/// The expansion of `w**a*lerchphi(w, s, a)` at `w = 1` in `mu = log(w)`,
/// with the powers `mu**k` for `k < terms` and the singular term whole
/// (Erdelyi, Higher Transcendental Functions, vol. 1, 1.11 (8), (9); for
/// `a = 1` the function is `polylog(s, w)`):
///
/// - `gamma(1 - s)*(-mu)**(s - 1) + sum(zeta(s - k, a)*mu**k/k!)` when `s`
///   is not a positive integer,
/// - `sum(zeta(m - k, a)*mu**k/k!, k != m - 1) + (digamma(m) - digamma(a)
///   - log(-mu))*mu**(m - 1)/(m - 1)!` when it is one, `m`,
///
/// for `abs(mu) < 2*pi`, the principal branches being those of the
/// function on its cut `w > 1`. An order which is only known to exceed
/// `terms` (`s = 2 + q` with `q > 0` and `terms = 2`) gives the powers
/// alone, `sum(zeta(s - k, a)*mu**k/k!)`: whether it is an integer or not,
/// the singular term is `o(mu**(terms - 1))` and none of the coefficients
/// is at the pole of zeta. `None` when `s` is not known to be a positive
/// integer, not one, or above `terms`, or `a` is not known to be positive
/// (`lerch_expansion_at_one`).
///
/// The series `sum(w**n/(n + a)**s)` converges at `w = 1` only for `re(s) >
/// 1`: the singular term leads for `re(s) < 1` (and the logarithm at `s =
/// 1`), where the function is unbounded.
pub fn lerch_expansion_at_one(s: &Basic, a: &Basic, w: &Basic, terms: i64) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::{digamma, gamma};
    if !yes(a, Predicate::positive) {
        return Ok(None);
    }
    let mu: Basic = log(w)?;
    let m: Option<i64> = as_int(s);
    let mut parts: Vec<Basic> = Vec::new();
    if let Some(m) = m.filter(|m| *m >= 1) {
        for k in 0..terms {
            if k != m - 1 {
                parts.push(div(
                    &mul(&[hurwitz(&sub(s, &int(k))?, a)?, pow(&mu, &int(k))?])?,
                    &integer_factorial(k),
                )?);
            }
        }
        let bracket: Basic = sub(&sub(&digamma(s)?, &digamma(a)?)?, &log(&minus(&mu)?)?)?;
        parts.push(div(
            &mul(&[bracket, pow(&mu, &int(m - 1))?])?,
            &integer_factorial(m - 1),
        )?);
        return Ok(Some(add(&parts)?));
    }
    if !(is(s, Predicate::integer) == Some(false)
        || is(s, Predicate::positive) == Some(false)
        || yes(&sub(s, &int(1))?, Predicate::negative))
    {
        if yes(&sub(s, &int(terms))?, Predicate::positive) {
            // an order above the number of terms, an integer or not: the singular term, mu**(s - 1) (times
            // log(-mu) at an integer), comes after every power which is kept, and the coefficients
            // zeta(s - k, a) of these have s - k > 1
            for k in 0..terms {
                parts.push(div(
                    &mul(&[hurwitz(&sub(s, &int(k))?, a)?, pow(&mu, &int(k))?])?,
                    &integer_factorial(k),
                )?);
            }
            return Ok(Some(add(&parts)?));
        }
        return Ok(None);
    }
    parts.push(mul(&[
        gamma(&sub(&int(1), s)?)?,
        pow(&minus(&mu)?, &sub(s, &int(1))?)?,
    ])?);
    for k in 0..terms {
        parts.push(div(
            &mul(&[hurwitz(&sub(s, &int(k))?, a)?, pow(&mu, &int(k))?])?,
            &integer_factorial(k),
        )?);
    }
    Ok(Some(add(&parts)?))
}

/// `zeta(s)` for `a = 1`, else `zeta(s, a)` (`_hurwitz`).
fn hurwitz(s: &Basic, a: &Basic) -> PolyResult<Basic> {
    if *a == int(1) {
        zeta(s, None)
    } else {
        zeta(s, Some(a))
    }
}

/// Whether `w` depends on `x` and tends to 1 at `x = 0` while `s` and `a`
/// do not depend on it (`_argument_at_one`).
fn argument_at_one(s: &Basic, a: &Basic, w: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    if s.free_symbols().contains(x) || a.free_symbols().contains(x) || !w.free_symbols().contains(x) {
        return Ok(false);
    }
    let mut at: Basic = crate::core::subs::subs(w, x, &int(0))?;
    if matches!(at.head(), Head::NaN) {
        let direction: &str = if yes(cdir, Predicate::negative) { "-" } else { "+" };
        at = match crate::core::limits::limit(w, x, &int(0), direction) {
            Ok(found) => found,
            Err(e) if expansion_refused(&e) => return Ok(false),
            Err(e) => return Err(e),
        };
    }
    Ok(at == int(1))
}

/// The leading term of `lerchphi(w, s, a)` where `w` tends to 1: `zeta(s,
/// a)` for `re(s) > 1` only, the singular term of
/// [`lerch_expansion_at_one`] for `re(s) < 1` and at `s = 1`; `None` when
/// `w` does not tend to 1. With the sign of `re(s) - 1` unknown
/// `UnknownSignError` is raised (the limits under assumptions make the
/// cases from it) (`_leading_term_at_one`).
fn leading_term_at_one(
    s: &Basic,
    a: &Basic,
    w: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma;
    if !argument_at_one(s, a, w, x, cdir)? {
        return Ok(None);
    }
    if !yes(a, Predicate::positive) {
        return Err(not_implemented("no leading term at 1 for this parameter"));
    }
    let excess: Basic = sub(&crate::functions::elementary::complexes::re(s)?, &int(1))?;
    if yes(&excess, Predicate::positive) {
        return Ok(Some(hurwitz(s, a)?));
    }
    let mut singular: Option<Basic> = None;
    if *s == int(1) {
        singular = if *a == int(1) {
            Some(minus(&log(&sub(&int(1), w)?)?)?)
        } else {
            lerch_expansion_at_one(s, a, w, 1)?
        };
    } else if yes(&excess, Predicate::negative) {
        singular = Some(mul(&[
            gamma(&sub(&int(1), s)?)?,
            pow(&minus(&log(w)?)?, &sub(s, &int(1))?)?,
        ])?);
    } else if yes(&excess, Predicate::zero) {
        return Err(not_implemented("no leading term at 1 on the line re(s) = 1"));
    }
    let Some(singular) = singular else {
        return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", excess)));
    };
    Ok(Some(crate::core::series::as_leading_term(
        &singular,
        std::slice::from_ref(x),
        logx,
        cdir,
    )?))
}

/// The expansion of `w**a*lerchphi(w, s, a)` in `x` to `O(x**n)` where `w`
/// tends to 1, from [`lerch_expansion_at_one`] (not expanded yet: the
/// caller multiplies it); `None` when `w` does not tend to 1
/// (`_nseries_at_one`).
fn nseries_at_one(
    s: &Basic,
    a: &Basic,
    w: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    if !argument_at_one(s, a, w, x, cdir)? {
        return Ok(None);
    }
    let terms: i64 = terms_of_distance(&sub(w, &int(1))?, x, n, logx, cdir, "no series at 1 for this argument")?;
    if *s == int(1) && *a == int(1) {
        // the function is -log(1 - w): whole, so that it cancels where it is subtracted
        return Ok(Some(minus(&log(&sub(&int(1), w)?)?)?));
    }
    let Some(expansion) = lerch_expansion_at_one(s, a, w, terms)? else {
        let excess: Basic = sub(&crate::functions::elementary::complexes::re(s)?, &int(1))?;
        if yes(a, Predicate::positive)
            && is(&excess, Predicate::positive).is_none()
            && is(&excess, Predicate::negative).is_none()
            && is(&excess, Predicate::zero).is_none()
        {
            // (Gruntz's algorithm asks for the series where the leading term was refused)
            return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", excess)));
        }
        if yes(a, Predicate::positive) && yes(&excess, Predicate::positive) && yes(s, Predicate::real) {
            // an order above 1 which may be an integer: the powers before the singular term are known
            // once the order is compared with their number (the cases s > j, s = j, s < j of the limits
            // under assumptions; between two integers the order is no integer)
            for j in 2..(terms + 1) {
                let above: Basic = sub(s, &int(j))?;
                if yes(&above, Predicate::positive) {
                    continue;
                }
                if is(&above, Predicate::negative).is_none() && is(&above, Predicate::zero).is_none() {
                    return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", above)));
                }
                break;
            }
        }
        return Err(not_implemented("no series at 1 for these parameters"));
    };
    if matches!(w.head(), Head::Function(Function::Exp)) {
        // (task AS1: mu = log(exp(e)) is e itself as e tends to 0; expanded as the logarithm of the series of the
        // exponential, polylog(2, exp(I*x)).series(x, 0, 3) took minutes)
        return crate::core::subs::subs(&expansion, &log(w)?, &w.args()[0]).map(Some);
    }
    Ok(Some(expansion))
}

/// Whether the argument of `lerchphi(z, s, a)` tends to 0 at `x = 0` with
/// fixed parameters, `a` not 0 (`LerchPhi._vanishing_argument`).
fn lerch_vanishing_argument(z: &Basic, s: &Basic, a: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(z.has(x)
        && !s.has(x)
        && !a.has(x)
        && !yes(a, Predicate::zero)
        && yes(&crate::core::subs::subs(z, x, &int(0))?, Predicate::zero))
}

/// The class methods `_eval_as_leading_term` of `PolyLog` (its part at the
/// argument 1: at the argument 1 the function is `zeta(s)` for `re(s) > 1`
/// only; `polylog(1/2, x)` had the limit `zeta(1/2) = -1.46` at 1 from
/// below, where it grows like `sqrt(pi)/sqrt(1 - x)`) and of `LerchPhi`
/// (`zeta(s, a)` for `re(s) > 1` only, else the singular term;
/// `lerchphi(x, 1/2, 2)` had the limit `lerchphi(1, 1/2, 2)` at 1 and is
/// unbounded there); `None` where the rule of functions follows.
pub fn leading_term_at_the_argument_one(
    f: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    match f.head() {
        Head::Function(Function::PolyLog) => leading_term_at_one(&f.args()[0], &int(1), &f.args()[1], x, logx, cdir),
        Head::Function(Function::LerchPhi) => {
            let (z, s, a) = (&f.args()[0], &f.args()[1], &f.args()[2]);
            if let Some(leading) = leading_term_at_one(s, a, z, x, logx, cdir)? {
                return Ok(Some(leading));
            }
            if lerch_vanishing_argument(z, s, a, x)? {
                return Ok(Some(pow(a, &minus(s)?)?));
            }
            if a.free_symbols().contains(x) && !z.has(x) && !s.has(x) {
                // (as a goes to oo: a**(-s)/(1 - z), the first term of the binomial series; task AS1)
                let point: Basic = limit_on_the_side(a, x, cdir)?.unwrap_or_else(|| int(0));
                if crate::functions::asymptotic_rules::lerch_at_infinity(z, s, a, &point, 1, x, logx)?.is_some() {
                    let first: Basic = mul(&[pow(a, &minus(s)?)?, div(&int(1), &sub(&int(1), z)?)?])?;
                    return crate::core::series::as_leading_term(&first, std::slice::from_ref(x), logx, cdir).map(Some);
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// The class methods `_eval_nseries` of `Zeta` (the Laurent series at the
/// pole), `PolyLog` (SymPy's expansion, but where the argument tends to 1:
/// the one of [`lerch_expansion_at_one`] there; the expansion by the
/// derivatives took `zeta(s)` for the value and `zeta(s - 1)` for the
/// derivative, whatever `s`) and `LerchPhi` (the same, and where the argument
/// tends to 0 the defining series `sum(z**k/(k + a)**s)`: SymPy divides by the
/// argument in the derivative, `nan`); `None` where the
/// expansion of `DefinedFunction` follows.
pub fn zeta_class_nseries(
    f: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    match f.head() {
        Head::Function(Function::Zeta) => zeta_nseries_at_pole(f, x, n, logx, cdir),
        Head::Function(Function::PolyLog) => {
            let (s, z) = (&f.args()[0], &f.args()[1]);
            let Some(expansion) = nseries_at_one(s, &int(1), z, x, n, logx, cdir)? else {
                return Ok(None);
            };
            let expanded: Basic = crate::core::series::eval_nseries(&expansion, x, n, logx, cdir)?;
            Ok(Some(add(&[expanded, order_term(x, n)?])?))
        }
        Head::Function(Function::LerchPhi) => {
            let (z, s, a) = (&f.args()[0], &f.args()[1], &f.args()[2]);
            if lerch_vanishing_argument(z, s, a, x)? {
                let (_, exponent) = crate::core::series::leadterm(z, x, logx, cdir)?;
                if let Some(ratio) = exponent.as_rational().filter(|r| **r > Rat::ZERO) {
                    let count: i64 = super::polynomials::terms_for(n, ratio)
                        .ok_or_else(|| not_implemented("no series for this argument"))?
                        - 1;
                    let terms: Basic = shifted_sum(z, s, a, count, &int(0))?;
                    let expanded: Basic = crate::core::series::eval_nseries(&terms, x, n, logx, cdir)?;
                    return Ok(Some(add(&[expanded, order_term(x, n)?])?));
                }
            }
            let Some(expansion) = nseries_at_one(s, a, z, x, n, logx, cdir)? else {
                return Ok(None);
            };
            let whole: Basic = mul(&[pow(z, &minus(a)?)?, expansion])?;
            let expanded: Basic = crate::core::series::eval_nseries(&whole, x, n, logx, cdir)?;
            Ok(Some(add(&[expanded, order_term(x, n)?])?))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod noon_round_tests {
    use super::*;
    use crate::numbers::rat;

    #[test]
    fn derivatives_of_the_cotangent() {
        // P_1 = -(1 + c**2), P_2 = 2*c + 2*c**3
        let ints = |v: &[i64]| -> Vec<Int> { v.iter().map(|k| Int::from(*k)).collect() };
        assert_eq!(cot_derivative(0), ints(&[0, 1]));
        assert_eq!(cot_derivative(1), ints(&[-1, 0, -1]));
        assert_eq!(cot_derivative(2), ints(&[0, 2, 0, 2]));
    }

    #[test]
    fn polylogarithms_of_negative_order() {
        // sum(k**2/2**k) = 6, sum(k**3/2**k) = 26, polylog(-1, z) = z/(1 - z)**2
        assert_eq!(polylog_of_negative_order(2, &rat(1, 2)), rat(6, 1));
        assert_eq!(polylog_of_negative_order(3, &rat(1, 2)), rat(26, 1));
        assert_eq!(polylog_of_negative_order(1, &rat(-1, 3)), rat(-3, 16));
    }

    #[test]
    fn values_at_special_points() {
        let text = |e: PolyResult<Basic>| e.expect("a value").to_string();
        assert_eq!(text(zeta(&int(3), Some(&Basic::half()))), "7*zeta(3)");
        assert_eq!(text(polylog(&Basic::zero(), &Basic::one())), "zoo");
        assert_eq!(text(polylog(&Basic::half(), &Basic::one())), "zoo");
        assert_eq!(text(polylog(&int(-2), &Basic::half())), "6");
        assert_eq!(text(polylog(&int(2), &Basic::one())), "pi**2/6");
    }
}
