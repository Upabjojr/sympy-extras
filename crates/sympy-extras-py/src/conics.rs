//! `sympy_extras_rs.solvers.conics`: the integer zeros of ternary quadratic
//! forms.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyModule};

use sympy_extras_core::numbers::Int;
use sympy_extras_core::solvers::conics as co;

use crate::convert::{extract_int, out_int, tuple};

fn form_of(form: &Bound<'_, PyAny>) -> PyResult<co::TernaryForm> {
    let mut coefficients: Vec<Int> = Vec::new();
    for c in form.try_iter()? {
        coefficients.push(extract_int(&c?)?);
    }
    coefficients
        .try_into()
        .map_err(|_| PyValueError::new_err("a ternary form has six coefficients"))
}

fn triple<'py>(py: Python<'py>, v: &[Int; 3]) -> PyResult<Bound<'py, PyAny>> {
    tuple(py, v.iter().map(|c| out_int(py, c)).collect::<PyResult<_>>()?)
}

/// `cone_point(form)`.
#[pyfunction]
fn cone_point<'py>(py: Python<'py>, form: &Bound<'py, PyAny>) -> PyResult<(bool, Option<Bound<'py, PyAny>>)> {
    let (decided, point) = co::cone_point(&form_of(form)?).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((decided, point.map(|p| triple(py, &p)).transpose()?))
}

/// `cone_families(form)`.
#[pyfunction]
fn cone_families<'py>(py: Python<'py>, form: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyList>>> {
    let Some(families) = co::cone_families(&form_of(form)?) else {
        return Ok(None);
    };
    let items: Vec<Bound<'py, PyAny>> = families
        .iter()
        .map(|family| tuple(py, family.iter().map(|g| triple(py, g)).collect::<PyResult<_>>()?))
        .collect::<PyResult<_>>()?;
    PyList::new(py, items).map(Some)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cone_point, m)?)?;
    m.add_function(wrap_pyfunction!(cone_families, m)?)?;
    Ok(())
}
