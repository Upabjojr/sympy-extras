//! WAVE12 scaffold: the values of the H-function are not translated yet.
use crate::core::basic::{Basic, Function};
use crate::core::evalf::Complex;

pub(crate) fn node_value(_e: &Basic, _prec: usize) -> Option<Complex> {
    None
}

pub(crate) fn applied_value(_f: Function, _e: &Basic, _values: &[Complex], _prec: usize) -> Option<Complex> {
    None
}
