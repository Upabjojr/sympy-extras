//! The calls of `logic_call` for `integrals/realparts.py` and
//! `integrals/gaussian_laurent.py`.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use sympy_extras_core::core::basic::{Basic, Head};
use sympy_extras_core::core::logic::boolean;
use sympy_extras_core::integrals::conditions::ConditionalValue;
use sympy_extras_core::integrals::{gaussian_laurent as gl, realparts as rp};

use crate::convert::err;

fn tuple(items: Vec<Basic>) -> Basic {
    Basic::new(Head::Tuple, items)
}

fn none() -> Basic {
    sympy_extras_core::core::Symbol::new("NONE", &[]).0
}

fn value(found: Option<ConditionalValue>) -> Basic {
    found.map_or_else(none, |c| tuple(vec![c.value, c.condition]))
}

fn arguments(a: &[Basic], count: usize) -> PyResult<()> {
    if a.len() < count {
        return Err(PyTypeError::new_err(format!("{} arguments are expected", count)));
    }
    Ok(())
}

/// `realparts` with an operation: `(needs, f, x, a, b, negative_bases)` -> a
/// boolean; `(segment, f, x, a, b)` and `(renamed, f, x, a, b)` -> `Tuple(g,
/// t)` or `NONE`; `(form, f, x, a, b, Tuple(assumptions))` ->
/// `Tuple(Tuple(Tuple(left, right, variable, integrand), ...), condition)` or
/// `NONE`; `(integral, f, x, a, b, Tuple(assumptions))` -> `Tuple(value,
/// condition)` or `NONE`.
pub fn realparts(a: &[Basic]) -> PyResult<Basic> {
    arguments(a, 5)?;
    let (f, x, lower, upper) = (&a[1], &a[2], &a[3], &a[4]);
    let assumptions: &[Basic] = a.get(5).map_or(&[], |facts| facts.args());
    let pair = |found: Option<(Basic, Basic)>| found.map_or_else(none, |(g, t)| tuple(vec![g, t]));
    Ok(match a[0].to_string().as_str() {
        "needs" => {
            let negative_bases: bool = a.get(5).is_some_and(|flag| matches!(flag.head(), Head::BooleanTrue));
            boolean(rp::needs_real_parts(f, x, lower, upper, negative_bases).map_err(err)?)
        }
        "segment" => pair(rp::segment_integrand(f, x, lower, upper).map_err(err)?),
        "renamed" => pair(rp::bound_variable_renamed(f, x, lower, upper).map_err(err)?),
        "form" => match rp::real_form(f, x, lower, upper, assumptions).map_err(err)? {
            None => none(),
            Some(form) => {
                let pieces: Vec<Basic> = form
                    .pieces
                    .into_iter()
                    .map(|p| tuple(vec![p.left, p.right, p.variable, p.integrand]))
                    .collect();
                tuple(vec![tuple(pieces), form.condition])
            }
        },
        "integral" => value(rp::real_parts_integral(f, x, lower, upper, assumptions, None).map_err(err)?),
        other => return Err(PyTypeError::new_err(format!("no function {} of realparts", other))),
    })
}

/// `gaussian_laurent` with an operation: `(antiderivative, f, x,
/// Tuple(assumptions))` -> the antiderivative or `NONE`; `(integral, f, x, a,
/// b, Tuple(assumptions))` -> `Tuple(value, condition)` or `NONE`.
pub fn gaussian_laurent(a: &[Basic]) -> PyResult<Basic> {
    arguments(a, 4)?;
    Ok(match a[0].to_string().as_str() {
        "antiderivative" => gl::gaussian_laurent_antiderivative(&a[1], &a[2], a[3].args())
            .map_err(err)?
            .unwrap_or_else(none),
        "integral" => {
            arguments(a, 6)?;
            value(gl::gaussian_laurent_integral(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(err)?)
        }
        other => {
            return Err(PyTypeError::new_err(format!(
                "no function {} of gaussian_laurent",
                other
            )))
        }
    })
}
