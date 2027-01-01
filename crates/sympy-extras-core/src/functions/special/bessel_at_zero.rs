//! The Bessel functions of a symbolic or complex order at an argument
//! going to 0: leading terms and series of `besselk`, `bessely`,
//! `hankel1`, `hankel2` (and of `besselj`, `besseli` of a negative
//! symbolic order), called by the series code (`BesselBase` in Python; gaps
//! round, task LS). Port of `sympy_extras/functions/special/_bessel_at_zero.py`.
//!
//! For an order `nu` which is not an integer (DLMF 10.2.2, 10.2.3,
//! 10.4.7, 10.4.8, 10.25.2, 10.27.4 and the reflection formula of
//! `gamma`):
//!
//! ```text
//! f(nu, z) = c_A*(z/2)**(-nu)*sum(s**k*(z/2)**(2*k)/(k!*rf(1 - nu, k)))
//!          + c_B*(z/2)**nu*sum(s**k*(z/2)**(2*k)/(k!*rf(1 + nu, k)))
//! ```
//!
//! with `s = 1` for `besseli` and `besselk`, `s = -1` for the others,
//! and
//!
//! ```text
//! function      c_A                    c_B
//! besselj   0                      1/gamma(1 + nu)
//! besseli   0                      1/gamma(1 + nu)
//! besselk   gamma(nu)/2            gamma(-nu)/2
//! bessely   -gamma(nu)/pi          -cos(pi*nu)*gamma(-nu)/pi
//! hankel1   -I*gamma(nu)/pi        -I*exp(-I*pi*nu)*gamma(-nu)/pi
//! hankel2   I*gamma(nu)/pi         I*exp(I*pi*nu)*gamma(-nu)/pi
//! ```
//!
//! Decisions:
//!
//! - Leading terms (those of the limits). For `re(nu) > 0` the first part
//!   leads: `c_A*(z/2)**(-nu)` (DLMF 10.7.7, 10.30.2), which holds at the
//!   integers as well; for `re(nu) < 0` the second: `c_B*(z/2)**nu`, at
//!   the integers too (`bessely(-n, z) = (-1)**n*bessely(n, z)`), and for
//!   `bessely` at a half-odd order, where `cos(pi*nu)` is zero, the first
//!   part again. Where `cos(pi*nu)` may vanish but is not known to, the
//!   `bessely` term is the generic one, as the limits are (a coefficient
//!   which vanishes at isolated orders; `limit(..., cases=True)` is the
//!   way to the cases). `nu = 0` keeps its logarithmic term (the existing
//!   rules); `re(nu) = 0` with `nu` not zero is refused (the two parts are
//!   of one size: the function oscillates in `log(z)`, with no leading term
//!   `c*x**e`), and an unknown sign of `re(nu)` raises
//!   `UnknownSignError` naming it, which
//!   `limit(..., cases=True)` splits on. `besselj` and `besseli` keep
//!   their rules (`(z/2)**nu/gamma(nu + 1)`, exact at every order but the
//!   negative integers, which have their own).
//! - Series. Each part is written as its power of `z/2` times its series to
//!   the relative order `x**n` (`(z/2)**(-nu)*(gamma(nu)/2 + ... +
//!   O(x**n))`): the orders of the two parts cannot be compared without the
//!   sign of `re(nu)`, and the count of terms of an absolute order would
//!   depend on `nu`. The series of `besselk`, `bessely`, `hankel1`,
//!   `hankel2` is given for an order known not to be an integer only: at
//!   the integers the coefficients have poles and the function has
//!   logarithmic terms (DLMF 10.8.1, 10.31.1), so an order which may be an
//!   integer (`nu` positive, or plain) is refused, as are the generic
//!   formulas at isolated parameter values elsewhere. `besselj` and
//!   `besseli` of an order with a negative real part (whose series SymPy
//!   writes with a count of terms `ceiling(-nu) + n`) have theirs at every
//!   order, with `1/gamma(nu + k + 1)`, which is zero at the poles.
//! - Numeric real orders keep the existing rules.
//!
//! References
//! ==========
//!
//! .. [DLMF] F. W. J. Olver et al. (eds.), *NIST Digital Library of
//!    Mathematical Functions*, https://dlmf.nist.gov, 10.2, 10.4, 10.7, 10.8,
//!    10.25, 10.27, 10.30, 10.31.

use crate::core::add::add;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_expr, is_false, is_true};
use crate::core::mul::{div, mul};
use crate::core::power::pow;
use crate::core::series::caught;
use crate::error::{unknown_sign, value_error, PolyError, PolyResult};
use crate::functions::combinatorial::factorials::factorial;
use crate::functions::elementary::complexes::re;
use crate::functions::elementary::exponential::exp;
use crate::functions::elementary::trigonometric::cos;
use crate::functions::special::gamma_functions::gamma;
use crate::numbers::{rat, rat_ceil, Int, Rat};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}

fn minus(e: &Basic) -> R {
    mul(&[Basic::negative_one(), e.clone()])
}

/// The functions of two parts (`_TWO_PARTS`).
fn has_two_parts(f: Function) -> bool {
    matches!(
        f,
        Function::BesselK | Function::BesselY | Function::Hankel1 | Function::Hankel2
    )
}

/// `besselj`, `besseli` (`_ONE_PART`).
fn has_one_part(f: Function) -> bool {
    matches!(f, Function::BesselJ | Function::BesselI)
}

/// `(c_A, c_B, s)` of the module documentation for the head `f` and the order
/// `nu` (`bessel_parts`): `(gamma(nu)/2, gamma(-nu)/2, 1)` for `BesselK`,
/// `(-I*gamma(nu)/pi, -I*exp(-I*pi*nu)*gamma(-nu)/pi, -1)` for `Hankel1`.
pub fn bessel_parts(f: Function, nu: &Basic) -> PolyResult<(Basic, Basic, i64)> {
    let pi: Basic = Basic::pi();
    let i: Basic = Basic::imaginary_unit();
    let first: Basic = gamma(nu)?;
    let second: Basic = gamma(&minus(nu)?)?;
    if has_one_part(f) {
        let c: Basic = div(&Basic::one(), &gamma(&add(&[nu.clone(), Basic::one()])?)?)?;
        return Ok((Basic::zero(), c, if f == Function::BesselI { 1 } else { -1 }));
    }
    match f {
        Function::BesselK => Ok((div(&first, &int(2))?, div(&second, &int(2))?, 1)),
        Function::BesselY => {
            let turned: Basic = cos(&mul(&[pi.clone(), nu.clone()])?)?;
            Ok((
                div(&minus(&first)?, &pi)?,
                div(&mul(&[Basic::negative_one(), turned, second])?, &pi)?,
                -1,
            ))
        }
        Function::Hankel1 => {
            let phase: Basic = exp(&mul(&[Basic::negative_one(), i.clone(), pi.clone(), nu.clone()])?)?;
            Ok((
                div(&mul(&[Basic::negative_one(), i.clone(), first])?, &pi)?,
                div(&mul(&[Basic::negative_one(), i, phase, second])?, &pi)?,
                -1,
            ))
        }
        Function::Hankel2 => {
            let phase: Basic = exp(&mul(&[i.clone(), pi.clone(), nu.clone()])?)?;
            Ok((
                div(&mul(&[i.clone(), first])?, &pi)?,
                div(&mul(&[i, phase, second])?, &pi)?,
                -1,
            ))
        }
        _ => Err(value_error(format!("no parts for {:?}", f))),
    }
}

/// The leading term `c*x**e` of `z` and `e`, a positive rational number, with
/// `c` free of `x`; `None` otherwise (`_vanishing`).
fn vanishing(z: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Rat)>> {
    if !z.has(x) {
        return Ok(None);
    }
    let lead: Basic = match crate::core::series::as_leading_term(z, std::slice::from_ref(x), None, &Basic::zero()) {
        Ok(lead) => lead,
        Err(err) if caught(&err, true, true, false, false) => return Ok(None),
        Err(err) => return Err(err),
    };
    let (c, e) = crate::solvers::solvers::as_coeff_exponent(&lead, x)?;
    if c.has(x) || !is_false(&c, Predicate::zero) {
        return Ok(None);
    }
    Ok(e.as_rational()
        .filter(|q| e.is_rational_class() && **q > Rat::ZERO)
        .cloned()
        .map(|q| (lead, q)))
}

/// The head of `f`, its order and its argument when `f` is one of the
/// functions of this module, of an order free of `x` which is not a real number
/// (`_applies`).
fn applies(f: &Basic, x: &Basic) -> PolyResult<Option<(Function, Basic, Basic)>> {
    let Head::Function(g) = f.head() else { return Ok(None) };
    let g: Function = *g;
    if !has_two_parts(g) && !has_one_part(g) {
        return Ok(None);
    }
    let (nu, z) = (&f.args()[0], &f.args()[1]);
    if !is_expr(nu) || !is_expr(z) || nu.has(x) || (is_number(nu) && is_true(nu, Predicate::extended_real)) {
        return Ok(None);
    }
    // (besselj, besseli: the rules hold but at an order of a negative real part, not a number)
    if has_one_part(g) && (is_number(nu) || !is_true(&re(nu)?, Predicate::negative)) {
        return Ok(None);
    }
    Ok(Some((g, nu.clone(), z.clone())))
}

fn real_part_sign(nu: &Basic) -> PolyResult<Option<i64>> {
    let r: Basic = re(nu)?;
    Ok(if is_true(&r, Predicate::positive) {
        Some(1)
    } else if is_true(&r, Predicate::negative) {
        Some(-1)
    } else if is_true(&r, Predicate::zero) {
        Some(0)
    } else {
        None
    })
}

/// The expression whose sign decides: the order, or its real part.
fn deciding(nu: &Basic) -> R {
    if is_true(nu, Predicate::extended_real) {
        Ok(nu.clone())
    } else {
        re(nu)
    }
}

/// The leading term of `besselk`, `bessely`, `hankel1` or `hankel2` at an
/// argument going to 0, for an order which is not a real number (module
/// documentation); `None` where the existing rules apply (another function, a
/// real number or zero as the order, an argument which does not vanish)
/// (`leading_term_at_zero`). That of `besselk(nu, x)` for a negative `nu` is
/// `x**nu*gamma(-nu)/(2*2**nu)`; that of `besselk(t, x)` raises
/// `UnknownSignError`, `Cannot proceed without knowing the sign of re(t)`.
pub fn leading_term_at_zero(f: &Basic, x: &Basic) -> OptR {
    let Some((g, nu, z)) = applies(f, x)? else {
        return Ok(None);
    };
    if !has_two_parts(g) || is_true(&nu, Predicate::zero) {
        return Ok(None);
    }
    let Some((lead, _)) = vanishing(&z, x)? else {
        return Ok(None);
    };
    let Some(sign) = real_part_sign(&nu)? else {
        return Err(unknown_sign(format!(
            "Cannot proceed without knowing the sign of {}",
            deciding(&nu)?
        )));
    };
    if sign == 0 {
        return Err(PolyError::NotImplemented(format!(
            "{} oscillates as its argument goes to 0 (the order has no real part): no leading term",
            f
        )));
    }
    let (c_a, c_b, _) = bessel_parts(g, &nu)?;
    let first: bool = sign > 0
        || (g == Function::BesselY && is_true(&cos(&mul(&[Basic::pi(), nu.clone()])?)?, Predicate::zero));
    let (coefficient, power): (Basic, Basic) = if first { (c_a, minus(&nu)?) } else { (c_b, nu) };
    mul(&[coefficient, power_of(&lead, &power, x)?]).map(Some)
}

/// `(lead/2)**power` for the leading term `lead = c*x**e` of the argument, as
/// `(c/2)**power*(x**e)**power` where `c` or `x` is positive (exact: a
/// positive factor comes out of any power), so that the coefficient of the
/// power of `x` is seen (`leadterm` found none in `(x/2)**nu`) (`_power_of`).
fn power_of(lead: &Basic, power: &Basic, x: &Basic) -> R {
    let (c, e) = crate::solvers::solvers::as_coeff_exponent(lead, x)?;
    if is_true(&c, Predicate::positive) || is_true(x, Predicate::positive) {
        return mul(&[pow(&div(&c, &int(2))?, power)?, pow(&pow(x, &e)?, power)?]);
    }
    pow(&div(lead, &int(2))?, power)
}

/// `sum(coefficients[k]*(z/2)**(2*k)) + O(x**n)`, expanded in `x` (the series'
/// own order term when it stops earlier) (`_part_series`).
fn part_series(coefficients: &[Basic], z: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let quarter: Basic = div(&pow(z, &int(2))?, &int(4))?;
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in coefficients.iter().enumerate() {
        terms.push(mul(&[c.clone(), pow(&quarter, &int(k as i64))?])?);
    }
    let found: Basic = crate::core::series::eval_nseries(&add(&terms)?, x, n, logx, cdir)?;
    if crate::core::order::get_o(&found)?.is_none() {
        let bound: Basic = crate::core::order::order(&pow(x, &int(n))?, &[(x.clone(), Basic::zero())])?;
        return add(&[found, bound]);
    }
    Ok(found)
}

/// The series of the module documentation at an argument going to 0, each part
/// to the relative order `x**n`; `None` where the existing rules apply
/// (`nseries_at_zero`). An order which may be an integer is refused
/// (`NotImplementedError`) for `besselk`, `bessely`, `hankel1`, `hankel2`. The
/// series of `besselk(s, x)` for a positive `s` which is no integer is
/// `(x/2)**s*(gamma(-s)/2 + x**2*gamma(-s)/(8*(s + 1)) + O(x**3)) +
/// (gamma(s)/2 + x**2*gamma(s)/(8*(1 - s)) + O(x**3))/(x/2)**s`.
pub fn nseries_at_zero(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> OptR {
    let Some((g, nu, z)) = applies(f, x)? else {
        return Ok(None);
    };
    if is_true(&nu, Predicate::zero) {
        return Ok(None);
    }
    let Some((_, e)) = vanishing(&z, x)? else {
        return Ok(None);
    };
    // (z/2)**(2*k) is x**(2*k*e): the terms k < n/(2*e)
    let needed: Int = rat_ceil(&(rat(n, 2) / &e));
    let count: i64 = i64::try_from(&needed)
        .map_err(|_| PolyError::NotImplemented(format!("a series of {} terms", needed)))?
        .max(1);
    let one: Basic = Basic::one();
    let half: Basic = div(&z, &int(2))?;
    if has_one_part(g) {
        let s: i64 = if g == Function::BesselI { 1 } else { -1 };
        // 1/gamma(nu + k + 1), zero at the poles (the negative integers among the orders)
        let mut ones: Vec<Basic> = Vec::new();
        for k in 0..count {
            let divisor: Basic = mul(&[factorial(&int(k))?, gamma(&add(&[nu.clone(), int(k + 1)])?)?])?;
            ones.push(div(&pow(&int(s), &int(k))?, &divisor)?);
        }
        return mul(&[pow(&half, &nu)?, part_series(&ones, &z, x, n, logx, cdir)?]).map(Some);
    }
    if is(&nu, Predicate::integer) != Some(false) {
        if real_part_sign(&nu)?.is_none() {
            // (the leading term needs that sign: limit(..., cases=True) splits on it, and in each case the
            // leading term is found where this series is refused)
            return Err(unknown_sign(format!(
                "the expansion of {} at 0 is implemented for an order known not to be an integer; its leading term \
                 depends on the sign of {}",
                f,
                deciding(&nu)?
            )));
        }
        return Err(PolyError::NotImplemented(format!(
            "the expansion of {} at 0 is implemented for an order known not to be an integer (at the integers it has \
             logarithmic terms)",
            f
        )));
    }
    let (c_a, c_b, sign) = bessel_parts(g, &nu)?;
    let mut first: Vec<Basic> = Vec::new();
    let mut second: Vec<Basic> = Vec::new();
    let mut rising_a: Basic = one.clone();
    let mut rising_b: Basic = one.clone();
    for k in 0..count {
        if k > 0 {
            rising_a = mul(&[rising_a, add(&[one.clone(), minus(&nu)?, int(k - 1)])?])?;
            rising_b = mul(&[rising_b, add(&[one.clone(), nu.clone(), int(k - 1)])?])?;
        }
        let base: Basic = mul(&[
            pow(&int(sign), &int(k))?,
            pow(&factorial(&int(k))?, &Basic::negative_one())?,
        ])?;
        first.push(div(&mul(&[c_a.clone(), base.clone()])?, &rising_a)?);
        second.push(div(&mul(&[c_b.clone(), base])?, &rising_b)?);
    }
    add(&[
        mul(&[
            pow(&half, &minus(&nu)?)?,
            part_series(&first, &z, x, n, logx, cdir)?,
        ])?,
        mul(&[pow(&half, &nu)?, part_series(&second, &z, x, n, logx, cdir)?])?,
    ])
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::symbol::Symbol;

    #[test]
    fn leading_terms_by_the_sign_of_the_order() {
        let x: Basic = Symbol::new("x", &[(Predicate::positive, true)]).0;
        let nu: Basic = Symbol::new("nu", &[(Predicate::negative, true)]).0;
        let e: Basic = crate::functions::special::bessel::besselk(&nu, &x).expect("the node");
        let found: Basic = leading_term_at_zero(&e, &x).expect("no error").expect("a term");
        assert_eq!(found.to_string(), "x**nu*gamma(-nu)/(2*2**nu)");
        let t: Basic = Symbol::new("t", &[]).0;
        let unknown: Basic = crate::functions::special::bessel::besselk(&t, &x).expect("the node");
        let refused: PolyError = leading_term_at_zero(&unknown, &x).expect_err("the sign is not known");
        assert!(crate::error::is_unknown_sign(&refused));
        assert!(refused.to_string().ends_with("the sign of re(t)"));
    }

    #[test]
    fn real_orders_keep_their_rules() {
        let x: Basic = Symbol::new("x", &[]).0;
        let e: Basic = crate::functions::special::bessel::besselk(&int(2), &x).expect("the node");
        assert!(leading_term_at_zero(&e, &x).expect("no error").is_none());
        assert!(nseries_at_zero(&e, &x, 3, None, &Basic::zero()).expect("no error").is_none());
    }
}
