//! Port of `sympy_extras/matrices/norms.py`: the norms and the condition
//! number of a matrix of expressions.
//!
//! The table of SymPy's `MatrixBase.norm`, with the extreme singular values
//! of a matrix of numbers taken by their numerical order rather than by
//! `Max`/`Min` of radicals: SymPy cannot compare the forms in radicals of the
//! roots of a cubic with three real roots, written through complex numbers,
//! and raises `ValueError` on most 3 x 3 integer matrices
//! (sympy/sympy#31979).
//!
//! | ord     | norm of a matrix       | norm of a vector            |
//! |---------|------------------------|-----------------------------|
//! | `None`  | Frobenius norm         | 2-norm                      |
//! | `'fro'` | Frobenius norm         | 2-norm                      |
//! | `oo`    | maximum row sum        | `max(abs(x))`               |
//! | `-oo`   | --                     | `min(abs(x))`               |
//! | 1       | maximum column sum     | `sum(abs(x))`               |
//! | 2       | largest singular value | 2-norm                      |
//! | -2      | smallest singular value| `sum(abs(x)**-2)**(-1/2)`   |
//! | other   | --                     | `sum(abs(x)**ord)**(1/ord)` |
//!
//! A matrix with one row or one column is a vector. The orders marked `--`
//! raise `ValueError`.

// PORTED FROM SYMPY: sympy/matrices/matrixbase.py (SymPy 1.14), through
// sympy_extras; BSD 3-clause license, see sympy_extras/LICENSE-SymPy.

use crate::core::add::add;
use crate::core::basic::{Basic, Head};
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::error::{value_error, PolyResult};
use crate::functions::elementary::complexes::abs_;
use crate::functions::elementary::miscellaneous::{max_, min_};
use crate::matrices::dense::ExprMatrix;
use crate::numeric::reliable_complex;

type R = PolyResult<Basic>;

/// The order of a norm (`NormOrder`).
#[derive(Debug, Clone, PartialEq)]
pub enum NormOrder {
    /// `None`: Frobenius, the 2-norm of a vector
    Default,
    /// the name of the norm, as `'fro'`
    Name(String),
    Order(Basic),
}

const FROBENIUS: [&str; 4] = ["f", "fro", "frobenius", "vector"];

/// The values (real numbers) in increasing order of their reliable numerical
/// values at 30 digits; `None` when one has a free symbol or no reliable
/// value (`_ordered`).
fn ordered(values: &[Basic]) -> Option<Vec<Basic>> {
    let mut keyed: Vec<(f64, usize)> = Vec::new();
    for (i, v) in values.iter().enumerate() {
        if !v.free_symbols().is_empty() {
            return None;
        }
        keyed.push((reliable_complex(v, 30, &[])?.0, i));
    }
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Some(keyed.into_iter().map(|(_, i)| values[i].clone()).collect())
}

fn largest(values: &[Basic]) -> R {
    match ordered(values).and_then(|v| v.last().cloned()) {
        Some(v) => Ok(v),
        None => max_(values),
    }
}

fn smallest(values: &[Basic]) -> R {
    match ordered(values).and_then(|v| v.first().cloned()) {
        Some(v) => Ok(v),
        None => min_(values),
    }
}

/// `sum(abs(v)**order)`.
fn power_sum(values: &[Basic], order: &Basic) -> R {
    let terms: Vec<Basic> = values
        .iter()
        .map(|v| pow(&abs_(v)?, order))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

/// The Frobenius norm, the 2-norm of a vector.
fn frobenius(values: &[Basic]) -> R {
    pow(&power_sum(values, &Basic::int(2))?, &Basic::half())
}

fn absolute(values: &[Basic]) -> PolyResult<Vec<Basic>> {
    values.iter().map(abs_).collect()
}

/// The norm of `m` of order `ord` (see the table of the module);
/// `ValueError` for an order which is not a norm of a matrix (`norm`).
// PORTED FROM SYMPY: sympy/matrices/matrixbase.py:MatrixBase.norm
pub fn norm(m: &ExprMatrix, ord: &NormOrder) -> R {
    let values: Vec<Basic> = if m.entries.is_empty() {
        vec![Basic::zero()]
    } else {
        m.entries.clone()
    };
    let order: &Basic = match ord {
        NormOrder::Default => return frobenius(&values),
        NormOrder::Name(name) => {
            if !FROBENIUS.contains(&name.to_lowercase().as_str()) {
                return Err(value_error(format!("unknown norm '{}'", name)));
            }
            return frobenius(&values);
        }
        NormOrder::Order(order) => order,
    };
    let is = |n: i64| *order == Basic::int(n);
    if m.rows == 1 || m.cols == 1 {
        if is(2) {
            return frobenius(&values);
        }
        if is(1) {
            return add(&absolute(&values)?);
        }
        if matches!(order.head(), Head::Infinity) {
            return largest(&absolute(&values)?);
        }
        if matches!(order.head(), Head::NegativeInfinity) {
            return smallest(&absolute(&values)?);
        }
        if is(0) {
            return Err(value_error("a norm of order 0".to_string()));
        }
        return pow(&power_sum(&values, order)?, &pow(order, &Basic::negative_one())?);
    }
    let row_sums =
        |a: &ExprMatrix| -> PolyResult<Vec<Basic>> { (0..a.rows).map(|i| add(&absolute(a.row(i))?)).collect() };
    if is(1) {
        return largest(&row_sums(&m.transpose())?);
    }
    if matches!(order.head(), Head::Infinity) {
        return largest(&row_sums(m)?);
    }
    if is(2) {
        return largest(&crate::matrices::svd::singular_values(m)?);
    }
    if is(-2) {
        return smallest(&crate::matrices::svd::singular_values(m)?);
    }
    Err(value_error(format!(
        "no matrix norm of order {} (1, 2, -2, oo or the Frobenius norm)",
        order
    )))
}

/// The largest singular value over the smallest: `oo` when the smallest is
/// zero (a singular square matrix, or one of deficient rank; SymPy's
/// `zoo`), `0` for an empty matrix (`condition_number`).
// PORTED FROM SYMPY: sympy/matrices/matrixbase.py:MatrixBase.condition_number
pub fn condition_number(m: &ExprMatrix) -> R {
    if m.entries.is_empty() {
        return Ok(Basic::zero());
    }
    let values: Vec<Basic> = crate::matrices::svd::singular_values(m)?;
    let (top, bottom): (Basic, Basic) = (largest(&values)?, smallest(&values)?);
    if bottom.is_number_class() && bottom == Basic::zero() {
        return Ok(Basic::oo());
    }
    mul(&[top, pow(&bottom, &Basic::negative_one())?])
}
