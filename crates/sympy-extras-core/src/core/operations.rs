//! Port of the part of `sympy_extras/core/operations.py` which is not in
//! the heads themselves: the substitution in a lattice operation (`And`,
//! `Or`), whose zero decides the node whatever the other arguments become
//! (`LatticeOp._decided_first`).

use crate::error::{is_non_real_comparison, PolyError, PolyResult};

use super::basic::{Basic, Head};
use super::function::rebuild_evaluated;

/// Whether the node is a lattice operation (`LatticeOp`: `And`, `Or`).
pub fn is_lattice(e: &Basic) -> bool {
    matches!(e.head(), Head::And | Head::Or)
}

/// The node after a substitution in its arguments (`replace`), an argument
/// which becomes the zero of the operation (`false` in `And`, `true` in
/// `Or`) deciding the result whatever the others become: `(a >= 0) & (b <
/// -sqrt(a))` is `False` at `a = -1`, where the second relation alone is an
/// invalid comparison of numbers which are not real. The error of an
/// argument is raised when no argument decides (`_decided_first`).
pub fn decided_first(e: &Basic, replace: &dyn Fn(&Basic) -> PolyResult<Basic>) -> PolyResult<Basic> {
    let is_zero = |b: &Basic| match e.head() {
        Head::And => matches!(b.head(), Head::BooleanFalse),
        _ => matches!(b.head(), Head::BooleanTrue),
    };
    let mut args: Vec<Basic> = Vec::new();
    let mut error: Option<PolyError> = None;
    for a in e.args() {
        let replaced: Basic = match replace(a) {
            Ok(b) => b,
            Err(raised) if is_non_real_comparison(&raised) => {
                error = Some(raised);
                continue;
            }
            Err(raised) => return Err(raised),
        };
        if is_zero(&replaced) {
            return Ok(replaced);
        }
        args.push(replaced);
    }
    if let Some(raised) = error {
        return Err(raised);
    }
    if args.iter().zip(e.args()).all(|(a, b)| a.ptr_eq(b)) {
        return Ok(e.clone());
    }
    rebuild_evaluated(e, args)
}
