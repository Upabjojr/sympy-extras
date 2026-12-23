//! The arithmetic operators of the Python expressions for the long formulas
//! of this package: `ex(&a) * &b + 1` is `a*b + 1` with the operations of
//! the core one by one, as Python evaluates them, and the first error of the
//! chain is the result of [`E::get`].

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::core::basic::Basic;
use crate::error::PolyResult;

/// An expression, or the error of the operation which should have given it.
#[derive(Debug, Clone)]
pub struct E(PolyResult<Basic>);

/// `e` as the first operand of a formula.
pub fn ex(e: impl Into<E>) -> E {
    e.into()
}

impl E {
    /// The value of the formula.
    pub fn get(self) -> PolyResult<Basic> {
        self.0
    }

    /// `self**n`.
    pub fn pow(self, n: impl Into<E>) -> E {
        self.with(n.into(), crate::core::power::pow)
    }

    fn with(self, other: E, operation: fn(&Basic, &Basic) -> PolyResult<Basic>) -> E {
        match (self.0, other.0) {
            (Ok(a), Ok(b)) => E(operation(&a, &b)),
            (Err(e), _) | (_, Err(e)) => E(Err(e)),
        }
    }
}

impl From<Basic> for E {
    fn from(e: Basic) -> E {
        E(Ok(e))
    }
}

impl From<&Basic> for E {
    fn from(e: &Basic) -> E {
        E(Ok(e.clone()))
    }
}

impl From<i64> for E {
    fn from(n: i64) -> E {
        E(Ok(Basic::integer(crate::numbers::Int::from(n))))
    }
}

impl From<PolyResult<Basic>> for E {
    fn from(e: PolyResult<Basic>) -> E {
        E(e)
    }
}

impl<T: Into<E>> Add<T> for E {
    type Output = E;
    fn add(self, other: T) -> E {
        self.with(other.into(), |a, b| crate::core::add::add(&[a.clone(), b.clone()]))
    }
}

impl<T: Into<E>> Sub<T> for E {
    type Output = E;
    fn sub(self, other: T) -> E {
        self.with(other.into(), crate::core::add::sub)
    }
}

impl<T: Into<E>> Mul<T> for E {
    type Output = E;
    fn mul(self, other: T) -> E {
        self.with(other.into(), |a, b| crate::core::mul::mul(&[a.clone(), b.clone()]))
    }
}

impl<T: Into<E>> Div<T> for E {
    type Output = E;
    fn div(self, other: T) -> E {
        self.with(other.into(), |a, b| {
            let inverse: Basic = crate::core::power::pow(b, &Basic::negative_one())?;
            crate::core::mul::mul(&[a.clone(), inverse])
        })
    }
}

impl Neg for E {
    type Output = E;
    fn neg(self) -> E {
        E(self.0.and_then(|a| crate::core::mul::neg(&a)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_operators_are_those_of_the_core() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let value: Basic = ((ex(&x) + 1).pow(2) / 2 - 3).get().unwrap();
        assert_eq!(value.to_string(), "(x + 1)**2/2 - 3");
        assert_eq!((-ex(&x) * 2).get().unwrap().to_string(), "-2*x");
    }
}
