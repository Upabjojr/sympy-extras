//! The calls of the agree tests of the core methods, of `sympify`, of the
//! parser and of the printers on Python values: one function
//! `core_extra_call(name, *args)`.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple};

use sympy_extras_core::core as rc;
use sympy_extras_core::core::basic::Basic;
use sympy_extras_core::core::multidimensional::{vectorize, Vectorized};
use sympy_extras_core::core::sympify::Sympifiable;
use sympy_extras_core::numbers::{rat_from_parts, Int, Rat};
use sympy_extras_core::printing::values::Printable;

use crate::convert::{err, extract_int, out_int};
use crate::core::{from_python, to_python, with_floats};

type Obj<'py> = Bound<'py, PyAny>;

fn class_name(ob: &Obj<'_>) -> PyResult<String> {
    Ok(ob.get_type().name()?.to_string())
}

fn fraction(ob: &Obj<'_>) -> PyResult<Rat> {
    let p: Int = extract_int(&ob.getattr("numerator")?)?;
    let q: Int = extract_int(&ob.getattr("denominator")?)?;
    Ok(rat_from_parts(p, q))
}

/// What the printers accept: a node, a matrix, a polynomial, a Python
/// value, a container of them.
pub(crate) fn printable(ob: &Obj<'_>) -> PyResult<Printable> {
    let items = |o: &Obj<'_>| -> PyResult<Vec<Printable>> { o.try_iter()?.map(|a| printable(&a?)).collect() };
    if ob.is_none() {
        return Ok(Printable::None);
    }
    if ob.is_instance_of::<PyBool>() {
        return Ok(Printable::Bool(ob.extract()?));
    }
    if ob.is_instance_of::<PyInt>() {
        return Ok(Printable::Integer(extract_int(ob)?));
    }
    if ob.is_instance_of::<PyFloat>() {
        return Ok(Printable::Float(ob.extract()?));
    }
    if ob.is_instance_of::<PyString>() {
        return Ok(Printable::Str(ob.extract()?));
    }
    if ob.is_instance_of::<PyTuple>() {
        return Ok(Printable::Tuple(items(ob)?));
    }
    if ob.is_instance_of::<PyList>() {
        return Ok(Printable::List(items(ob)?));
    }
    if ob.is_instance_of::<PySet>() || ob.is_instance_of::<PyFrozenSet>() {
        return Ok(Printable::Set {
            elements: items(ob)?,
            frozen: ob.is_instance_of::<PyFrozenSet>(),
        });
    }
    if let Ok(d) = ob.downcast::<PyDict>() {
        let mut pairs: Vec<(Printable, Printable)> = Vec::new();
        for (k, v) in d.iter() {
            pairs.push((printable(&k)?, printable(&v)?));
        }
        return Ok(Printable::Mapping(pairs));
    }
    match class_name(ob)?.as_str() {
        "Fraction" => Ok(Printable::Fraction(fraction(ob)?)),
        "ExprMatrix" => {
            let entries: Vec<Basic> = ob
                .getattr("entries")?
                .try_iter()?
                .map(|a| from_python(&a?))
                .collect::<PyResult<_>>()?;
            let (m, n): (usize, usize) = (ob.getattr("rows")?.extract()?, ob.getattr("cols")?.extract()?);
            Ok(Printable::Matrix(
                sympy_extras_core::matrices::dense::ExprMatrix::new(m, n, entries).map_err(err)?,
            ))
        }
        "Poly" => {
            let expr: Basic = from_python(&ob.call_method0("as_expr")?)?;
            let gens: Vec<Basic> = ob
                .getattr("gens")?
                .try_iter()?
                .map(|a| from_python(&a?))
                .collect::<PyResult<_>>()?;
            use sympy_extras_core::polys::polytools::{Extension, Poly};
            // (over a number field: that of its atoms)
            let extension: Extension = if ob.getattr("is_algebraic")?.is_truthy()? {
                let atoms = ob.getattr("_domain")?.getattr("atoms")?;
                Extension::Numbers(atoms.try_iter()?.map(|a| from_python(&a?)).collect::<PyResult<_>>()?)
            } else {
                Extension::None
            };
            Ok(Printable::Poly(
                Poly::with_extension(&expr, &gens, &extension).map_err(err)?,
            ))
        }
        // (an element of a sparse ring prints as its expression)
        "SparseFracElement" => {
            // the numerator over the denominator, an element of a ring without one
            let numerator: Basic = from_python(&ob.getattr("numer")?.call_method0("to_expr")?)?;
            let denominator: Basic = from_python(&ob.getattr("denom")?.call_method0("to_expr")?)?;
            if denominator == Basic::one() {
                return Ok(Printable::Node(numerator));
            }
            let inverse: Basic = rc::power::pow(&denominator, &Basic::negative_one()).map_err(err)?;
            Ok(Printable::Node(rc::mul::mul(&[numerator, inverse]).map_err(err)?))
        }
        "PolyElement" => Ok(Printable::Node(from_python(&ob.call_method0("to_expr")?)?)),
        _ => Ok(Printable::Node(from_python(ob)?)),
    }
}

fn sympifiable(ob: &Obj<'_>) -> PyResult<Sympifiable> {
    if ob.is_instance_of::<PyBool>() {
        return Ok(Sympifiable::Bool(ob.extract()?));
    }
    if ob.is_instance_of::<PyInt>() {
        return Ok(Sympifiable::Integer(extract_int(ob)?));
    }
    if ob.is_instance_of::<PyFloat>() {
        return Ok(Sympifiable::Float(ob.extract()?));
    }
    if ob.is_instance_of::<PyString>() {
        return Ok(Sympifiable::Str(ob.extract()?));
    }
    if ob.is_instance_of::<PyTuple>() || ob.is_instance_of::<PyList>() {
        return Ok(Sympifiable::Sequence(
            ob.try_iter()?.map(|a| sympifiable(&a?)).collect::<PyResult<_>>()?,
        ));
    }
    if let Ok(d) = ob.downcast::<PyDict>() {
        let mut pairs: Vec<(Sympifiable, Sympifiable)> = Vec::new();
        for (k, v) in d.iter() {
            pairs.push((sympifiable(&k)?, sympifiable(&v)?));
        }
        return Ok(Sympifiable::Mapping(pairs));
    }
    if class_name(ob)? == "Fraction" {
        return Ok(Sympifiable::Fraction(fraction(ob)?));
    }
    Ok(Sympifiable::Basic(from_python(ob)?))
}

fn vectorized(ob: &Obj<'_>) -> PyResult<Vectorized<Basic>> {
    if ob.is_instance_of::<PyTuple>() || ob.is_instance_of::<PyList>() {
        return Ok(Vectorized::List(
            ob.try_iter()?.map(|a| vectorized(&a?)).collect::<PyResult<_>>()?,
        ));
    }
    Ok(Vectorized::Value(from_python(ob)?))
}

fn out_vectorized<'py>(py: Python<'py>, v: &Vectorized<Basic>) -> PyResult<Obj<'py>> {
    Ok(match v {
        Vectorized::Value(e) => to_python(py, e)?,
        Vectorized::List(items) => {
            let out: Vec<Obj<'py>> = items.iter().map(|i| out_vectorized(py, i)).collect::<PyResult<_>>()?;
            PyList::new(py, out)?.into_any()
        }
    })
}

fn boolean(py: Python<'_>, b: bool) -> Obj<'_> {
    PyBool::new(py, b).to_owned().into_any()
}

fn optional(py: Python<'_>, b: Option<bool>) -> Obj<'_> {
    match b {
        Some(b) => boolean(py, b),
        None => py.None().into_bound(py),
    }
}

fn list<'py>(py: Python<'py>, items: &[Basic]) -> PyResult<Obj<'py>> {
    let out: Vec<Obj<'py>> = items.iter().map(|e| to_python(py, e)).collect::<PyResult<_>>()?;
    Ok(PyList::new(py, out)?.into_any())
}

fn pairs<'py>(py: Python<'py>, items: &[(Basic, Basic)]) -> PyResult<Obj<'py>> {
    let out: Vec<Obj<'py>> = items
        .iter()
        .map(|(k, v)| Ok(PyTuple::new(py, [to_python(py, k)?, to_python(py, v)?])?.into_any()))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, out)?.into_any())
}

/// The call `name` of the core on Python objects.
#[pyfunction]
#[pyo3(signature = (name, *args))]
pub fn core_extra_call<'py>(py: Python<'py>, name: &str, args: &Bound<'py, PyTuple>) -> PyResult<Obj<'py>> {
    let args: Vec<Obj<'py>> = args.iter().collect();
    with_floats(|| call(py, name, &args))
}

fn call<'py>(py: Python<'py>, name: &str, args: &[Obj<'py>]) -> PyResult<Obj<'py>> {
    use rc::{exprtools, lambda, methods, parsing, printing};
    let get = |i: usize| -> PyResult<&Obj<'py>> {
        args.get(i)
            .ok_or_else(|| PyTypeError::new_err(format!("{} needs more than {} arguments", name, i)))
    };
    let node = |i: usize| -> PyResult<Basic> { from_python(get(i)?) };
    let nodes = |i: usize| -> PyResult<Vec<Basic>> { get(i)?.try_iter()?.map(|a| from_python(&a?)).collect() };
    let flag = |i: usize| -> PyResult<bool> { args.get(i).map_or(Ok(false), |o| o.extract()) };
    let order = |i: usize| -> PyResult<printing::PrintOrder> {
        let given: Option<String> = args.get(i).map_or(Ok(None), |o| o.extract())?;
        printing::PrintOrder::parse(given.as_deref()).map_err(err)
    };
    let text = |s: String| -> Obj<'py> { PyString::new(py, &s).into_any() };
    let value: Basic = match name {
        "srepr" => {
            if let Printable::Poly(p) = printable(get(0)?)? {
                return Ok(text(p.srepr().map_err(err)?));
            }
            return Ok(text(printing::srepr(&node(0)?)));
        }
        "sstr" => return Ok(text(printing::sstr_ordered(&node(0)?, order(1)?))),
        "printed_terms" => return list(py, &printing::printed_terms(&nodes(0)?, order(1)?)),
        "printed_factors" => return list(py, &printing::printed_factors(&nodes(0)?, order(1)?)),
        "sympify" => rc::sympify::sympify(&sympifiable(get(0)?)?).map_err(err)?,
        "parse" => parsing::parse(&get(0)?.extract::<String>()?, get(1)?.extract()?).map_err(err)?,
        "parse_boolean" => parsing::parse_boolean(&get(0)?.extract::<String>()?, get(1)?.extract()?).map_err(err)?,
        "lambda" => lambda::lambda(&nodes(0)?, &node(1)?).map_err(err)?,
        "lambda_call" => lambda::call(&node(0)?, &nodes(1)?).map_err(err)?,
        "rcall" => lambda::rcall(&node(0)?, &nodes(1)?).map_err(err)?,
        "factor_nc" => exprtools::factor_nc(&node(0)?).map_err(err)?,
        "nfloat" => rc::function::nfloat(&node(0)?, get(1)?.extract()?, flag(2)?).map_err(err)?,
        "subs" => {
            let mut rule: Vec<(Basic, Basic)> = Vec::new();
            for (k, v) in get(1)?.downcast::<PyDict>()?.iter() {
                rule.push((from_python(&k)?, from_python(&v)?));
            }
            rc::subs::subs_mapping(&node(0)?, &rule).map_err(err)?
        }
        "free_symbols" => {
            let free: Vec<Basic> = node(0)?.free_symbols().into_iter().collect();
            return list(py, &free);
        }
        "diff" => rc::function::diff(&node(0)?, &[(node(1)?, 1)]).map_err(err)?,
        "canonical_variables" => return pairs(py, &methods::canonical_variables(&node(0)?)),
        "as_dummy" => methods::as_dummy(&node(0)?).map_err(err)?,
        "dummy_eq" => {
            let symbol: Option<Basic> = args.get(2).map(from_python).transpose()?;
            return Ok(boolean(
                py,
                methods::dummy_eq(&node(0)?, &node(1)?, symbol.as_ref()).map_err(err)?,
            ));
        }
        "has_free" => return Ok(boolean(py, methods::has_free(&node(0)?, &nodes(1)?).map_err(err)?)),
        "has_xfree" => return Ok(boolean(py, methods::has_xfree(&node(0)?, &nodes(1)?))),
        "count" => {
            let n: usize = methods::count(&node(0)?, &node(1)?).map_err(err)?;
            return Ok(n.into_pyobject(py)?.into_any());
        }
        "find" => return list(py, &methods::find(&node(0)?, &node(1)?).map_err(err)?),
        "replace" => {
            let (result, mapping) = methods::replace_pattern(&node(0)?, &node(1)?, &node(2)?, flag(3)?).map_err(err)?;
            return Ok(PyTuple::new(py, [to_python(py, &result)?, pairs(py, &mapping)?])?.into_any());
        }
        "as_two_terms" => {
            let (a, b) = methods::as_two_terms(&node(0)?);
            return list(py, &[a, b]);
        }
        "as_independent" => {
            let (a, b) = rc::expr::as_independent(&node(0)?, &node(1)?, flag(2)?).map_err(err)?;
            return list(py, &[a, b]);
        }
        "normal" => methods::normal(&node(0)?).map_err(err)?,
        "floor_div" => methods::floor_div(&node(0)?, &node(1)?).map_err(err)?,
        "coeff" => methods::coeff_of_power(&node(0)?, &node(1)?, get(2)?.extract()?, flag(3)?).map_err(err)?,
        "as_terms" => {
            let (terms, gens) = methods::as_terms(&node(0)?).map_err(err)?;
            let mut rows: Vec<Obj<'py>> = Vec::new();
            for t in &terms {
                let monomial: Vec<Obj<'py>> = t.monomial.iter().map(|n| out_int(py, n)).collect::<PyResult<_>>()?;
                let nc: Vec<Obj<'py>> = t
                    .noncommutative
                    .iter()
                    .map(|f| to_python(py, f))
                    .collect::<PyResult<_>>()?;
                let info = (t.coefficient, PyTuple::new(py, monomial)?, PyTuple::new(py, nc)?);
                rows.push((to_python(py, &t.term)?, info).into_pyobject(py)?.into_any());
            }
            let result = (PyList::new(py, rows)?, list(py, &gens)?);
            return Ok(result.into_pyobject(py)?.into_any());
        }
        "invert" => methods::invert(&node(0)?, &node(1)?, &nodes(2)?).map_err(err)?,
        "integrate" => {
            let mut specs: Vec<methods::IntegrationSpec> = Vec::new();
            for s in &args[1..] {
                if s.is_instance_of::<PyTuple>() {
                    let (x, a, b): (Obj<'py>, Obj<'py>, Obj<'py>) = s.extract()?;
                    specs.push((from_python(&x)?, Some((from_python(&a)?, from_python(&b)?))));
                } else {
                    specs.push((from_python(s)?, None));
                }
            }
            methods::integrate(&node(0)?, &specs).map_err(err)?
        }
        "is_hypergeometric" => {
            return Ok(optional(
                py,
                methods::is_hypergeometric(&node(0)?, &node(1)?).map_err(err)?,
            ))
        }
        "symbols" => {
            let (found, single) = methods::symbols(&get(0)?.extract::<String>()?, &[]).map_err(err)?;
            if single {
                return to_python(py, &found[0]);
            }
            let out: Vec<Obj<'py>> = found.iter().map(|s| to_python(py, s)).collect::<PyResult<_>>()?;
            return Ok(PyTuple::new(py, out)?.into_any());
        }
        "assumptions" | "common_assumptions" => {
            // (the names to check or None, then the expressions); the pairs (name, value)
            use rc::assumptions::{assumptions, common_assumptions, Predicate};
            let names: Option<Vec<String>> = get(0)?.extract()?;
            let check: Option<Vec<Predicate>> =
                names.map(|given| given.iter().filter_map(|n| Predicate::from_name(n)).collect());
            let exprs: Vec<Basic> = args[1..].iter().map(from_python).collect::<PyResult<_>>()?;
            let out: Vec<(&str, Option<bool>)> = if name == "assumptions" {
                exprs.first().map_or_else(Vec::new, |e| {
                    let known = assumptions(e, check.as_deref());
                    known.into_iter().map(|(p, v)| (p.name(), v)).collect()
                })
            } else {
                let common = common_assumptions(&exprs, check.as_deref());
                common.into_iter().map(|(p, v)| (p.name(), Some(v))).collect()
            };
            return Ok(PyList::new(py, out)?.into_any());
        }
        "comp" => {
            let tol: Option<f64> = args.get(2).map_or(Ok(None), |o| o.extract())?;
            return Ok(boolean(py, methods::comp(&node(0)?, &node(1)?, tol).map_err(err)?));
        }
        "vectorize_mul" => {
            // the product of the arguments, vectorized in the positions given
            let positions: Vec<usize> = get(0)?.extract()?;
            let given: Vec<Vectorized<Basic>> = args[1..].iter().map(vectorized).collect::<PyResult<_>>()?;
            let product = |values: &[Vectorized<Basic>]| {
                let factors: Vec<Basic> = values
                    .iter()
                    .filter_map(|v| match v {
                        Vectorized::Value(e) => Some(e.clone()),
                        Vectorized::List(_) => None,
                    })
                    .collect();
                rc::mul::mul(&factors)
            };
            return out_vectorized(py, &vectorize(&positions, &product, &given).map_err(err)?);
        }
        "random_complex_number" | "verify_numerically" | "test_derivative_numerically" => {
            use rc::random as rd;
            let mut rng = sympy_extras_core::random::PyRandom::from_int(&extract_int(get(0)?)?);
            let region = rd::Rectangle::default();
            let agree: bool = match name {
                "random_complex_number" => {
                    let tolerance: Option<f64> = args.get(2).map_or(Ok(None), |o| o.extract())?;
                    let z: Basic = rd::random_complex_number(&mut rng, region, flag(1)?, tolerance).map_err(err)?;
                    return to_python(py, &z);
                }
                "verify_numerically" => {
                    rd::verify_numerically(&mut rng, &node(1)?, &node(2)?, None, 1e-6, region).map_err(err)?
                }
                _ => rd::derivative_agrees_numerically(&mut rng, &node(1)?, &node(2)?, 1e-6, region).map_err(err)?,
            };
            return Ok(boolean(py, agree));
        }
        other => return Err(PyTypeError::new_err(format!("unknown call {}", other))),
    };
    to_python(py, &value)
}
