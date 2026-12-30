//! The polynomial functions of the integration round 29 for the comparison
//! tests: the modular gcds and the norms over number fields, Kronecker's
//! products, the Hermite normal forms modulo a polynomial and the
//! arithmetic of function fields, the Laurent series over number fields
//! and the evaluation along Puiseux branches. The polynomials are lists of
//! coefficients (highest degree first), as in Python.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule};

use sympy_extras_core::core::basic::Basic;
use sympy_extras_core::numbers::{Int, Rat};
use sympy_extras_core::polys::domains::algebraicfield::kronecker_product as kronecker;
use sympy_extras_core::polys::domains::rationalfield::QQ;
use sympy_extras_core::polys::domains::{FracElement, FractionField, PolynomialRing, RationalField, ZZ};
use sympy_extras_core::polys::functionfields as ff;
use sympy_extras_core::polys::numberfields::{modgcd, norms};
use sympy_extras_core::polys::puiseux as px;

use crate::algebraic::PyAlgebraicField;
use crate::convert::{err, out_poly, out_polys, poly, tuple, Bridge};
use crate::core::from_python;

type Obj<'py> = Bound<'py, PyAny>;

#[pyfunction]
#[allow(non_snake_case)]
fn dup_algebraic_gcd<'py>(py: Python<'py>, f: &Obj<'py>, g: &Obj<'py>, K: &PyAlgebraicField) -> PyResult<Obj<'py>> {
    let found = modgcd::dup_algebraic_gcd(&K.elements(f)?, &K.elements(g)?, &K.inner).map_err(err)?;
    K.out_elements(py, &found)
}

#[pyfunction]
fn dup_zz_modular_gcd<'py>(py: Python<'py>, f: &Obj<'py>, g: &Obj<'py>) -> PyResult<Option<Obj<'py>>> {
    modgcd::dup_zz_modular_gcd(&poly(&ZZ, f)?, &poly(&ZZ, g)?)
        .map(|h| out_poly(&ZZ, py, &h))
        .transpose()
}

#[pyfunction]
#[allow(non_snake_case)]
fn dup_norm<'py>(py: Python<'py>, f: &Obj<'py>, K: &PyAlgebraicField) -> PyResult<Obj<'py>> {
    out_poly(&QQ, py, &norms::dup_norm(&K.elements(f)?, &K.inner))
}

/// `algebraicfield.kronecker_product(f, g, k, count)`.
#[pyfunction]
fn kronecker_product<'py>(py: Python<'py>, f: &Obj<'py>, g: &Obj<'py>, k: usize, count: usize) -> PyResult<Obj<'py>> {
    let coordinates = |h: &Obj<'py>| -> PyResult<Vec<Vec<Int>>> { h.try_iter()?.map(|c| poly(&ZZ, &c?)).collect() };
    out_polys(&ZZ, py, &kronecker(&coordinates(f)?, &coordinates(g)?, k, count))
}

// ---------------------------------------------------------------------
// function fields over the rationals

fn ring() -> PolynomialRing<RationalField> {
    PolynomialRing::new(QQ, "x")
}

fn matrix<K: Bridge>(k: &K, rows: &Obj<'_>) -> PyResult<Vec<Vec<K::Elem>>> {
    rows.try_iter()?.map(|row| poly(k, &row?)).collect()
}

type NormalForm = fn(
    &ff::Matrix<Vec<Rat>>,
    &Vec<Rat>,
    usize,
    &PolynomialRing<RationalField>,
    &RationalField,
) -> sympy_extras_core::error::PolyResult<ff::Matrix<Vec<Rat>>>;

fn normal_form<'py>(py: Python<'py>, f: NormalForm, rows: &Obj<'py>, d: &Obj<'py>, m: usize) -> PyResult<Obj<'py>> {
    let r = ring();
    let found = f(&matrix(&r, rows)?, &poly(&QQ, d)?, m, &r, &QQ).map_err(err)?;
    out_polys(&r, py, &found)
}

/// `_hnf_squarefree(rows, D, m, QQ[x], QQ)`.
#[pyfunction]
fn hnf_squarefree<'py>(py: Python<'py>, rows: &Obj<'py>, d: &Obj<'py>, m: usize) -> PyResult<Obj<'py>> {
    normal_form(py, ff::hnf_squarefree, rows, d, m)
}

/// `_hnf_modulo(rows, D, m, QQ[x], QQ)`.
#[pyfunction]
fn hnf_modulo<'py>(py: Python<'py>, rows: &Obj<'py>, d: &Obj<'py>, m: usize) -> PyResult<Obj<'py>> {
    normal_form(py, ff::hnf_modulo, rows, d, m)
}

/// `_inverse(M, QQ(x))`.
#[pyfunction]
fn inverse_matrix<'py>(py: Python<'py>, m: &Obj<'py>) -> PyResult<Obj<'py>> {
    let field = FractionField::new(ring());
    let found = ff::inverse_matrix(&matrix(&field, m)?, &field).map_err(err)?;
    out_polys(&field, py, &found)
}

/// The coordinates of `a b` and of `1/a` in the function field of the curve
/// `F(x, y) = 0` over the rationals, `a` and `b` given by theirs.
#[pyfunction]
fn product_and_inverse<'py>(
    py: Python<'py>,
    f: &Obj<'py>,
    x: &Obj<'py>,
    y: &Obj<'py>,
    a: &Obj<'py>,
    b: &Obj<'py>,
) -> PyResult<Obj<'py>> {
    let field = ff::function_field(&from_python(f)?, &from_python(x)?, &from_python(y)?, QQ).map_err(err)?;
    let element = |e: &Obj<'py>| -> PyResult<ff::Element<RationalField>> {
        let coefficients: Vec<FracElement<Rat>> = poly(&field.kx, e)?;
        Ok(field.element_of(coefficients))
    };
    let (a, b) = (element(a)?, element(b)?);
    let inverse = field.invert(&a).map_err(err)?;
    tuple(
        py,
        vec![
            out_poly(&field.kx, py, &field.mul(&a, &b).coefficients)?,
            out_poly(&field.kx, py, &inverse.coefficients)?,
        ],
    )
}

// ---------------------------------------------------------------------
// Laurent series and Puiseux branches

#[allow(non_snake_case)]
fn series(K: &PyAlgebraicField, terms: &Obj<'_>, order: Option<i64>) -> PyResult<px::LaurentSeries> {
    let mut found: BTreeMap<i64, px::Number> = BTreeMap::new();
    for (exponent, c) in terms.downcast::<PyDict>()?.iter() {
        found.insert(exponent.extract::<i64>()?, K.element(&c)?);
    }
    Ok(px::LaurentSeries::new(K.inner.clone(), found, order))
}

/// `(terms, order)` of a series.
fn out_series<'py>(py: Python<'py>, s: &px::LaurentSeries) -> PyResult<Obj<'py>> {
    let terms: Bound<'py, PyDict> = PyDict::new(py);
    for (exponent, c) in &s.terms {
        terms.set_item(*exponent, s.field.to_py(py, c)?)?;
    }
    tuple(py, vec![terms.into_any(), s.order.into_pyobject(py)?.into_any()])
}

/// The product of the series of `terms_a` and `terms_b` over `K`.
#[pyfunction]
#[pyo3(signature = (K, terms_a, order_a, terms_b, order_b))]
#[allow(non_snake_case)]
fn series_product<'py>(
    py: Python<'py>,
    K: &PyAlgebraicField,
    terms_a: &Obj<'py>,
    order_a: Option<i64>,
    terms_b: &Obj<'py>,
    order_b: Option<i64>,
) -> PyResult<Obj<'py>> {
    out_series(py, &series(K, terms_a, order_a)?.mul(&series(K, terms_b, order_b)?))
}

/// The inverse of the series of `terms` over `K`, `order` terms.
#[pyfunction]
#[pyo3(signature = (K, terms, known, order))]
#[allow(non_snake_case)]
fn series_inverse<'py>(
    py: Python<'py>,
    K: &PyAlgebraicField,
    terms: &Obj<'py>,
    known: Option<i64>,
    order: i64,
) -> PyResult<Obj<'py>> {
    out_series(py, &series(K, terms, known)?.inverse(order).map_err(err)?)
}

/// `G` along the branches of `F(x, y) = 0` above `point` (known to `order`),
/// evaluated to each of `orders`: a list of `(terms, order)` per branch.
#[pyfunction]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn evaluate_along_branches<'py>(
    py: Python<'py>,
    F: &Obj<'py>,
    x: &Obj<'py>,
    y: &Obj<'py>,
    point: &Obj<'py>,
    order: i64,
    G: &Obj<'py>,
    orders: Vec<Option<i64>>,
) -> PyResult<Obj<'py>> {
    let (x, y): (Basic, Basic) = (from_python(x)?, from_python(y)?);
    let g: Basic = from_python(G)?;
    let rationals = px::rationals();
    let branches =
        px::puiseux_expansions(&from_python(F)?, &x, &y, &from_python(point)?, order, &rationals).map_err(err)?;
    let mut result: Vec<Obj<'py>> = Vec::new();
    for branch in &branches {
        let mut values: Vec<Obj<'py>> = Vec::new();
        for o in &orders {
            values.push(out_series(py, &branch.evaluate_expr(&g, *o).map_err(err)?)?);
        }
        result.push(PyList::new(py, values)?.into_any());
    }
    Ok(PyList::new(py, result)?.into_any())
}

pub fn register_modgcd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dup_algebraic_gcd, m)?)?;
    m.add_function(wrap_pyfunction!(dup_zz_modular_gcd, m)?)?;
    Ok(())
}

pub fn register_norms(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dup_norm, m)?)?;
    m.add_function(wrap_pyfunction!(kronecker_product, m)?)?;
    Ok(())
}

pub fn register_functionfields(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hnf_squarefree, m)?)?;
    m.add_function(wrap_pyfunction!(hnf_modulo, m)?)?;
    m.add_function(wrap_pyfunction!(inverse_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(product_and_inverse, m)?)?;
    Ok(())
}

pub fn register_puiseux(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(series_product, m)?)?;
    m.add_function(wrap_pyfunction!(series_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_along_branches, m)?)?;
    Ok(())
}
