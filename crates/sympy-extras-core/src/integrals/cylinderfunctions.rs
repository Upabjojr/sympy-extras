//! Port of `sympy_extras/integrals/cylinderfunctions.py`: antiderivatives
//! of the Bessel function of the second kind and of the modified Bessel
//! function of the second kind of integer order, in Struve functions (DLMF
//! 10.22.2 and 10.43.2 at `nu = 0`):
//!
//! `int Y_0 = pi*z/2*(Y_0*H_{-1} + Y_1*H_0)`,
//! `int K_0 = pi*z/2*(K_0*L_{-1} + K_1*L_0)`,
//!
//! right on the plane cut along the negative real axis and on the cut
//! itself with the principal values, where the G-function antiderivatives
//! of the Meijer route hold for `re(z) > 0` only. The other integer orders
//! follow from the recurrences `Y_{n-1} - Y_{n+1} = 2*Y_n'` and `K_{n-1} +
//! K_{n+1} = -2*K_n'` (DLMF 10.6.1, 10.29.1), the negative orders from
//! `Y_{-n} = (-1)**n*Y_n` and `K_{-n} = K_n`. The functions of the first
//! kind are left to the Meijer route, whose hypergeometric antiderivatives
//! are entire; the Hankel functions are not taken, their values on the real
//! line being complex, where the check of the antiderivatives has its
//! points.

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, is, terms_of};
use crate::error::PolyResult;
use crate::functions::special::bessel::{besselk, bessely};
use crate::functions::special::struve::{struveh, struvel};

type R = PolyResult<Basic>;

/// The order beyond which the recurrence is not unrolled (`_MAX_ORDER`).
const MAX_ORDER: i64 = 40;

/// The functions whose antiderivatives are given (`_KINDS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Y,
    K,
}

impl Kind {
    fn of(e: &Basic) -> Option<Kind> {
        match e.head() {
            Head::Function(Function::BesselY) => Some(Kind::Y),
            Head::Function(Function::BesselK) => Some(Kind::K),
            _ => None,
        }
    }

    fn at(self, order: i64, u: &Basic) -> R {
        match self {
            Kind::Y => bessely(&Basic::int(order), u),
            Kind::K => besselk(&Basic::int(order), u),
        }
    }

    fn struve(self, order: i64, u: &Basic) -> R {
        match self {
            Kind::Y => struveh(&Basic::int(order), u),
            Kind::K => struvel(&Basic::int(order), u),
        }
    }
}

fn product(factors: &[Basic]) -> R {
    crate::core::mul::mul(factors)
}

/// The slope `alpha` of `u == alpha*x + beta`, not zero, with `alpha` and
/// `beta` free of `x`; `None` otherwise (`_linear`).
fn linear_slope(u: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let alpha: Basic = crate::core::function::derivative(u, x)?;
    if alpha.has(x) || is(&alpha, Predicate::zero) == Some(true) {
        return Ok(None);
    }
    let line: Basic = product(&[alpha.clone(), x.clone()])?;
    let beta: Basic = crate::core::function::expand_default(&crate::core::add::sub(u, &line)?)?;
    Ok(if beta.has(x) { None } else { Some(alpha) })
}

/// An antiderivative in `u` of the function of order 0 (`_order_zero`).
fn order_zero(kind: Kind, u: &Basic) -> R {
    let sum: Basic = crate::core::add::add(&[
        product(&[kind.at(0, u)?, kind.struve(-1, u)?])?,
        product(&[kind.at(1, u)?, kind.struve(0, u)?])?,
    ])?;
    crate::core::mul::div(&product(&[Basic::pi(), u.clone(), sum])?, &Basic::int(2))
}

/// An antiderivative in `u` of the function of the integer order `n >= 0`,
/// by the recurrences (`_of_order`).
fn of_order(kind: Kind, n: i64, u: &Basic) -> R {
    let mut lower: Basic = order_zero(kind, u)?;
    let mut upper: Basic = crate::core::mul::neg(&kind.at(0, u)?)?;
    if n == 0 {
        return Ok(lower);
    }
    for k in 1..n {
        // the integral of the order k + 1 from those of k - 1 and k
        let start: Basic = match kind {
            Kind::K => crate::core::mul::neg(&lower)?,
            Kind::Y => lower,
        };
        let following: Basic = crate::core::add::sub(&start, &product(&[Basic::int(2), kind.at(k, u)?])?)?;
        lower = upper;
        upper = following;
    }
    Ok(upper)
}

/// The antiderivative of `c*Z(n, alpha*x + beta)`, `None` when the term is
/// not of that form (`_term`).
fn term_antiderivative(term: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (constant, rest) = as_independent(term, x, false)?;
    let Some(kind) = Kind::of(&rest) else {
        return Ok(None);
    };
    let order: Option<i64> = rest.args()[0]
        .as_rational()
        .filter(|r| r.is_int())
        .and_then(|r| i64::try_from(&crate::numbers::numer(r)).ok())
        .filter(|n| n.abs() <= MAX_ORDER);
    let Some(order) = order else {
        return Ok(None);
    };
    let argument: &Basic = &rest.args()[1];
    let Some(alpha) = linear_slope(argument, x)? else {
        return Ok(None);
    };
    // (Y_{-n} = (-1)**n Y_n, K_{-n} = K_n)
    let sign: i64 = if order < 0 && kind == Kind::Y && order % 2 != 0 {
        -1
    } else {
        1
    };
    let factor: Basic = product(&[Basic::int(sign), constant])?;
    let whole: Basic = product(&[factor, of_order(kind, order.abs(), argument)?])?;
    Ok(Some(crate::core::mul::div(&whole, &alpha)?))
}

/// An antiderivative of `f`, a sum of terms `c*Z(n, alpha*x + beta)` with
/// `Z` one of `bessely` and `besselk`, `n` an integer and `c`, `alpha != 0`,
/// `beta` free of `x`, in Struve functions; `None` when `f` is not of this
/// form. It holds on the whole plane cut along the half-line where `alpha*x
/// + beta` is negative, and for real `x` on both sides of it
/// (`cylinder_antiderivative`).
pub fn cylinder_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    for term in terms_of(f) {
        match term_antiderivative(&term, x)? {
            Some(integrated) => found.push(integrated),
            None => return Ok(None),
        }
    }
    Ok(Some(crate::core::add::add(&found)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    fn text(f: &Basic, x: &Basic) -> String {
        cylinder_antiderivative(f, x).unwrap().unwrap().to_string()
    }

    #[test]
    fn the_orders_and_the_arguments() {
        let (x, a) = (symbol("x"), symbol("a"));
        let y = |n: i64, u: &Basic| bessely(&Basic::int(n), u).unwrap();
        let k = |n: i64, u: &Basic| besselk(&Basic::int(n), u).unwrap();
        assert_eq!(
            text(&y(0, &x), &x),
            "pi*x*(bessely(0, x)*struveh(-1, x) + bessely(1, x)*struveh(0, x))/2"
        );
        let double: Basic = product(&[Basic::int(2), x.clone()]).unwrap();
        assert_eq!(
            text(&k(0, &double), &x),
            "pi*x*(besselk(0, 2*x)*struvel(-1, 2*x) + besselk(1, 2*x)*struvel(0, 2*x))/2"
        );
        assert_eq!(text(&y(3, &x), &x), "-bessely(0, x) - 2*bessely(2, x)");
        assert_eq!(
            text(&k(1, &product(&[a.clone(), x.clone()]).unwrap()), &x),
            "-besselk(0, a*x)/a"
        );
    }

    #[test]
    fn the_other_integrands_are_left_alone() {
        let x = symbol("x");
        let third: Basic = Basic::from_rational(crate::numbers::rat(1, 3));
        let square: Basic = crate::core::power::pow(&x, &Basic::int(2)).unwrap();
        let y0: Basic = bessely(&Basic::zero(), &x).unwrap();
        for f in [
            bessely(&third, &x).unwrap(),
            bessely(&Basic::zero(), &square).unwrap(),
            crate::core::add::add(&[y0, x.clone()]).unwrap(),
        ] {
            assert_eq!(cylinder_antiderivative(&f, &x).unwrap(), None, "{f}");
        }
    }
}
