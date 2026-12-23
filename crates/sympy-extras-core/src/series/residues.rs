//! Port of `sympy_extras/series/residues.py` (SymPy's `residue`): the
//! coefficient of `1/(x - x0)` in the Laurent series.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{factors_of, is, terms_of};
use crate::error::{PolyError, PolyResult};

fn coeff_mul(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    if e.is_mul() {
        let free: Vec<Basic> = e.args().iter().filter(|f| !f.has(x)).cloned().collect();
        let dep: Vec<Basic> = e.args().iter().filter(|f| f.has(x)).cloned().collect();
        return Ok((crate::core::mul::mul(&free)?, crate::core::mul::mul(&dep)?));
    }
    if e.has(x) {
        return Ok((Basic::one(), e.clone()));
    }
    Ok((e.clone(), Basic::one()))
}

/// The residue at 0 of a sum of products of integer powers of `x` and of
/// functions of `1/x` which are entire (exponentials, sines, ... of
/// polynomials in `1/x`), when one of these occurs: such a function is
/// analytic in `w = 1/x` for every `w` but 0, so that its Laurent series in
/// `x` at 0 is the one in `w` at 0, and the residue is the coefficient of
/// `w`; `None` for another expression (`_essential_residue`).
///
/// `x**2*exp(1/x)` had the residue 0 (in SymPy too), and has 1/6.
fn essential_residue(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::function::expand_method;
    let entire = |n: &Basic| {
        [
            Function::Exp,
            Function::Sin,
            Function::Cos,
            Function::Sinh,
            Function::Cosh,
        ]
        .iter()
        .any(|f| n.is_function(*f))
    };
    if !e.preorder().iter().any(entire) {
        return Ok(None);
    }
    let w: Basic = crate::core::symbol::Dummy::new("w", &[]).0;
    let g: Basic = crate::core::subs::subs(e, x, &crate::core::power::pow(&w, &Basic::negative_one())?)?;
    let mut found: bool = false;
    let mut least: i64 = 0;
    for term in terms_of(&g) {
        let mut shift: i64 = 0;
        for factor in factors_of(&term) {
            if !factor.has(&w) {
                continue;
            }
            let (base, exponent): (Basic, Basic) = if factor.is_function(Function::Exp) {
                (factor.clone(), Basic::one())
            } else {
                crate::core::expr::as_base_exp(&factor)?
            };
            let power: Option<i64> = if exponent.is_integer_value() {
                exponent
                    .as_rational()
                    .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
            } else {
                None
            };
            let Some(power) = power else {
                return Ok(None);
            };
            if base == w {
                shift = match shift.checked_add(power) {
                    Some(total) => total,
                    None => return Ok(None),
                };
                continue;
            }
            if power < 0 || !entire(&base) {
                return Ok(None);
            }
            let polynomial: bool = crate::core::expr::polynomial_like(
                &base.args()[0],
                std::slice::from_ref(&w),
                crate::core::expr::PolynomialKind::Polynomial,
            ) == Some(true);
            if !polynomial {
                return Ok(None);
            }
            found = true;
        }
        least = least.min(shift);
    }
    if !found {
        return Ok(None);
    }
    // (the orders below w are lost by the powers of w in the denominators)
    let raised: Basic = crate::core::mul::mul(&[g, crate::core::power::pow(&w, &Basic::int(-least))?])?;
    let series: Basic = crate::core::series::series(
        &expand_method(&raised)?,
        Some(&w),
        &Basic::zero(),
        2 - least,
        "+",
        None,
        &Basic::zero(),
    )?;
    let expansion: Basic = expand_method(&crate::core::order::remove_o(&series)?)?;
    crate::core::expr::coeff(&expansion, &crate::core::power::pow(&w, &Basic::int(1 - least))?).map(Some)
}

/// The residue of `expr` at `x = x0` (`residue`; `NotImplemented` for a
/// series of another form).
pub fn residue(expr: &Basic, x: &Basic, x0: &Basic) -> PolyResult<Basic> {
    let mut e: Basic = expr.clone();
    if *x0 != Basic::zero() {
        e = crate::core::subs::subs(&e, x, &crate::core::add::add(&[x.clone(), x0.clone()])?)?;
    }
    if let Some(essential) = essential_residue(&e, x)? {
        return Ok(essential);
    }
    let mut s: Basic = e.clone();
    for n in [0i64, 1, 2, 4, 8, 16, 32] {
        s = crate::core::series::nseries(&e, x, n, None, &Basic::zero())?;
        let order: Option<Basic> = crate::core::order::getn(&s)?;
        let has_order: bool = s.preorder().iter().any(crate::core::series::is_order);
        if !has_order
            || order
                .as_ref()
                .is_some_and(|o| is(o, Predicate::nonnegative) == Some(true))
        {
            break;
        }
    }
    let collected: Basic = crate::simplify::radsimp::collect(
        &crate::core::order::remove_o(&s)?,
        std::slice::from_ref(x),
        None,
        Some(false),
    )?;
    let inverse: Basic = crate::core::power::pow(x, &Basic::negative_one())?;
    let mut res: Basic = Basic::zero();
    for arg in terms_of(&collected) {
        let (c, m) = coeff_mul(&arg, x)?;
        let integer_power: bool = m.is_pow() && m.args()[1].is_integer_value() && m.args()[1].is_number_class();
        if !(m == Basic::one() || m == *x || integer_power) {
            return Err(PolyError::NotImplemented(format!("term of unexpected form: {}", m)));
        }
        if m == inverse {
            res = crate::core::add::add(&[res, c])?;
        }
    }
    Ok(res)
}
