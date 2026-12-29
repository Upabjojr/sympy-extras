//! Port of `sympy_extras/concrete/_sum_methods.py`: the methods of summation
//! which [`eval_sum`](super::summations::eval_sum) tries after SymPy's own
//! ([`eval_sum_symbolic`](super::summations::eval_sum_symbolic)) have found
//! nothing (not in SymPy).
//!
//! Each method takes the summand `f` and the limits `(i, a, b)` of a sum whose
//! range is not a small number of terms, and returns its value, or `None` when
//! the method does not apply or finds nothing; it is never given a sum it must
//! evaluate term by term. A value is checked by the method itself: a wrong
//! value is worse than none. The cases of the parameters (the poles, the ends
//! of the range, the reversed ranges) are added to the value afterwards by
//! `eval_sum`, as for SymPy's methods.
//!
//! The methods are tried in the order of [`methods`].

use crate::core::basic::Basic;
use crate::error::PolyResult;

/// A method of summation: `(f, i, a, b)` to the value of the sum of `f` over
/// `a <= i <= b`, or `None` (`SumMethod`).
pub type SumMethod = fn(&Basic, &Basic, &Basic, &Basic) -> PolyResult<Option<Basic>>;

/// The methods of summation in the order they are tried (one line for each).
pub fn methods() -> Vec<SumMethod> {
    vec![
        // rational functions (and (-1)**k times one) by the polygamma functions of their poles
        super::rational::polygamma_sum,
        // Euler sums (harmonic numbers and polygamma functions) and series of zeta values
        super::eulersums::euler_series_method,
        // a Piecewise with conditions in the index (the cases an inner sum leaves in the index of a double sum)
        super::multisums::piecewise_sum,
        // q-hypergeometric terms (q-Gosper, q-Zeilberger, the q-summation theorems)
        super::qsums::q_sum,
        // task SB of the summation round: harmonic numbers and nested sums by Karr's algorithm in difference fields,
        // with new sums of a smaller depth where needed; powers and harmonic numbers of a symbolic order
        super::karr::difference_field_sum,
        // task SG: sums of C-finite terms (Fibonacci, Lucas, tribonacci numbers, Chebyshev polynomials of the index)
        super::cfinite::cfinite_sum_method,
        // known bugs, batch 30: creative telescoping (Zeilberger's recurrence solved in closed form), last as the
        // slowest, within a tenth of the time limit
        super::zeilberger::creative_telescoping_sum,
    ]
}

/// The value of the first method of [`methods`] which finds one.
pub fn sum_by_methods(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<Basic>> {
    for method in methods() {
        let value: Option<Basic> = method(f, i, a, b)?;
        if value.is_some() {
            return Ok(value);
        }
    }
    Ok(None)
}
