//! `sympy_extras_rs.solvers.exponential_diophantine`: Pillai's equation, the
//! integer zeros of exponential polynomials, the sums of powers and the equations
//! of Ramanujan-Nagell type.

use pyo3::prelude::*;
use pyo3::types::{PyList, PyModule, PySet, PyTuple};

use sympy_extras_core::numbers::{Int, Rat};
use sympy_extras_core::polys::domains::RationalField;
use sympy_extras_core::solvers::exponential_diophantine as ed;

use crate::convert::{err, extract_int, out_int, tuple, Bridge};

/// `pillai(a, b, c, r=1, s=1)`.
#[pyfunction]
#[pyo3(signature = (a, b, c, r = None, s = None))]
fn pillai<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    r: Option<&Bound<'py, PyAny>>,
    s: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let r: Int = match r {
        Some(v) => extract_int(v)?,
        None => Int::ONE,
    };
    let s: Int = match s {
        Some(v) => extract_int(v)?,
        None => Int::ONE,
    };
    let solutions = ed::pillai(&extract_int(a)?, &extract_int(b)?, &extract_int(c)?, &r, &s).map_err(err)?;
    let items: Vec<Bound<'py, PyAny>> = solutions
        .iter()
        .map(|(x, y)| {
            tuple(
                py,
                vec![x.into_pyobject(py)?.into_any(), y.into_pyobject(py)?.into_any()],
            )
        })
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.into_any())
}

#[pyfunction]
fn exponential_polynomial_roots(terms: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut parsed: Vec<ed::ExponentialTerm> = Vec::new();
    for item in terms.try_iter()? {
        let item = item?;
        let mut coefficients: Vec<Rat> = Vec::new();
        for c in item.get_item(0)?.try_iter()? {
            coefficients.push(RationalField.extract(&c?)?);
        }
        parsed.push((coefficients, RationalField.extract(&item.get_item(1)?)?));
    }
    ed::exponential_polynomial_roots(&parsed).map_err(err)
}

/// `power_sum_solutions(terms, bounds)`: `(points, families)`, a set of tuples and a
/// list of `(offset, directions, nonnegative)`.
#[pyfunction]
fn power_sum_solutions<'py>(
    py: Python<'py>,
    terms: &Bound<'py, PyAny>,
    bounds: Vec<ed::Bounds>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut parsed: Vec<ed::RationalPowerTerm> = Vec::new();
    for item in terms.try_iter()? {
        let item = item?;
        let mut bases: Vec<Rat> = Vec::new();
        for base in item.get_item(1)?.try_iter()? {
            bases.push(RationalField.extract(&base?)?);
        }
        parsed.push((RationalField.extract(&item.get_item(0)?)?, bases));
    }
    let (points, families) = ed::power_sum_solutions(&parsed, &bounds).map_err(err)?;
    let found = PySet::empty(py)?;
    for point in &points {
        found.add(PyTuple::new(py, point)?)?;
    }
    let lines = PyList::empty(py);
    for (offset, directions, nonnegative) in &families {
        let directions: Vec<Bound<'py, PyTuple>> = directions
            .iter()
            .map(|d| PyTuple::new(py, d))
            .collect::<PyResult<_>>()?;
        lines.append((PyTuple::new(py, offset)?, PyTuple::new(py, directions)?, *nonnegative))?;
    }
    Ok((found, lines).into_pyobject(py)?.into_any())
}

/// `cancelling_pair_solutions(c, a, d, b)`: a set of `(z, u, y, v)`.
#[pyfunction]
fn cancelling_pair_solutions<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let solutions =
        ed::cancelling_pair_solutions(&extract_int(c)?, &extract_int(a)?, &extract_int(d)?, &extract_int(b)?)
            .map_err(err)?;
    let found = PySet::empty(py)?;
    for solution in solutions {
        found.add(solution)?;
    }
    Ok(found.into_any())
}

/// `ramanujan_nagell(D, K, c)`.
#[pyfunction]
fn ramanujan_nagell<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyAny>,
    k: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let solutions = ed::ramanujan_nagell(&extract_int(d)?, &extract_int(k)?, &extract_int(c)?).map_err(err)?;
    let found = PyList::empty(py);
    for (x, n) in &solutions {
        found.append((out_int(py, x)?, *n))?;
    }
    Ok(found.into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pillai, m)?)?;
    m.add_function(wrap_pyfunction!(exponential_polynomial_roots, m)?)?;
    m.add_function(wrap_pyfunction!(power_sum_solutions, m)?)?;
    m.add_function(wrap_pyfunction!(cancelling_pair_solutions, m)?)?;
    m.add_function(wrap_pyfunction!(ramanujan_nagell, m)?)?;
    Ok(())
}
