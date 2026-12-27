//! Port of `sympy_extras/functions/special/whittaker.py`: the Whittaker
//! functions `whitm(k, m, z)` and `whitw(k, m, z)`.
//!
//! Definitions (DLMF 13.14.2, 13.14.3):
//!
//! ```text
//! whitm(k, m, z) = exp(-z/2)*z**(m + 1/2)*hyper([m - k + 1/2], [2*m + 1], z)
//! whitw(k, m, z) = exp(-z/2)*z**(m + 1/2)*U(m - k + 1/2, 2*m + 1, z)
//! ```
//!
//! with `U` Kummer's (Tricomi's) function and the principal branches (a cut on
//! the negative real axis); `whitm` is not defined when `2*m` is a negative
//! integer (no case is made there), `whitw` is even in `m`, which the
//! evaluation makes nonnegative in form (DLMF 13.14.31). `whitm(k, m, 0) = 0`
//! for `re(m) > -1/2`. The derivatives are DLMF 13.15.20 and 13.15.26 with `n =
//! 1`. The series of `whitw` at 0 is DLMF 13.14.33 (by `whitm` of the orders
//! `m`, `-m`), for `2*m` not an integer. The G-function forms are in
//! [`super::rewrites_mb`].

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::{is_false, is_true};
use crate::core::printing::could_extract_minus_sign;
use crate::error::PolyResult;
use crate::integrals::expression::{ex, E};

use super::mb_common::mb_function;
use super::struve::{call, gamma_of, hyper_of};

type R = PolyResult<Basic>;

fn half() -> E {
    ex(Basic::half())
}

/// `exp` of a formula.
pub(crate) fn exp_of(e: E) -> E {
    ex(e.get().and_then(|a| crate::functions::elementary::exponential::exp(&a)))
}

/// `whitm(k, m, z)` by a `1F1` (DLMF 13.14.2) (`whittaker_m_hyper_form`).
pub fn whittaker_m_hyper_form(k: &Basic, m: &Basic, z: &Basic) -> R {
    (exp_of(-ex(z) / 2) * ex(z).pow(ex(m) + half()) * hyper_of(vec![ex(m) - k + half()], vec![ex(2) * m + 1], ex(z)))
        .get()
}

/// `whitw(k, m, z)` by `whitm` of the orders `m` and `-m` (DLMF 13.14.33; not
/// defined when `2*m` is an integer), each a `1F1` when `hyperform`
/// (`whittaker_w_by_m`).
pub fn whittaker_w_by_m(k: &Basic, m: &Basic, z: &Basic, hyperform: bool) -> R {
    let m_function = |order: &Basic| -> R {
        if hyperform {
            whittaker_m_hyper_form(k, order, z)
        } else {
            whitm(k, order, z)
        }
    };
    let minus_m: Basic = (-ex(m)).get()?;
    (gamma_of(ex(-2) * m) / gamma_of(half() - m - k) * m_function(m)
        + gamma_of(ex(2) * m) / gamma_of(half() + m - k) * m_function(&minus_m))
    .get()
}

/// `eval` of the Whittaker functions, the polar numbers of the arguments
/// removed.
pub(crate) fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::re;
    let (k, m, z) = (&args[0], &args[1], &args[2]);
    if f == Function::WhittakerW {
        if could_extract_minus_sign(m) {
            return whitw(k, &(-ex(m)).get()?, z).map(Some);
        }
        return Ok(None);
    }
    if is_true(z, Predicate::zero) && is_true(&(ex(re(m)) + half()).get()?, Predicate::positive) {
        return Ok(Some(Basic::zero()));
    }
    Ok(None)
}

/// The derivative in the argument (`fdiff(3)`).
pub(crate) fn fdiff(f: Function, e: &Basic) -> R {
    let (k, m, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    let own: E = (half() - ex(k) / z) * e;
    let raised: E = call(f, vec![ex(k) + 1, ex(m), ex(z)]);
    if f == Function::WhittakerW {
        return (own - raised / z).get();
    }
    (own + (half() + m + k) / z * raised).get()
}

/// The form whose series is that of the function at a zero of the argument.
pub(crate) fn series_form(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    let (k, m, z) = (&e.args()[0], &e.args()[1], &e.args()[2]);
    if f == Function::WhittakerM {
        return whittaker_m_hyper_form(k, m, z).map(Some);
    }
    if !is_false(&(ex(2) * m).get()?, Predicate::integer) {
        return Ok(None);
    }
    whittaker_w_by_m(k, m, z, true).map(Some)
}

/// `whitm(k, m, z)`, the Whittaker function `M`, evaluated.
pub fn whitm(k: &Basic, m: &Basic, z: &Basic) -> R {
    mb_function(Function::WhittakerM, &[k.clone(), m.clone(), z.clone()])
}

/// `whitw(k, m, z)`, the Whittaker function `W`, evaluated.
pub fn whitw(k: &Basic, m: &Basic, z: &Basic) -> R {
    mb_function(Function::WhittakerW, &[k.clone(), m.clone(), z.clone()])
}
