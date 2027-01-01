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

/// `e`, or `None`.
fn optional_node<'py>(py: Python<'py>, e: Option<&Basic>) -> PyResult<Obj<'py>> {
    match e {
        Some(e) => to_python(py, e),
        None => Ok(py.None().into_bound(py)),
    }
}

/// The calls `mb`, `foxh_node`, `foxh_method`: the functions of `functions.special` related to the Meijer
/// G-function and the Fox H-function; `None` for another name.
fn special_call<'py>(py: Python<'py>, name: &str, args: &[Obj<'py>]) -> PyResult<Option<Obj<'py>>> {
    use rc::basic::Function as F;
    use sympy_extras_core::functions::special::{foxh, mb_common, parabolic_cylinder};
    let op: String = match (name, args.first()) {
        ("mb" | "foxh_node" | "foxh_method", Some(op)) => op.extract()?,
        _ => return Ok(None),
    };
    let nodes = || -> PyResult<Vec<Basic>> { args[1..].iter().map(from_python).collect() };
    if name == "foxh_node" {
        // the evaluating function with the four lists of pairs and the argument
        let list = |i: usize| -> PyResult<Vec<foxh::HPair>> {
            args[i]
                .try_iter()?
                .map(|pair| {
                    let (a, scale): (Obj<'py>, Obj<'py>) = pair?.extract()?;
                    Ok((from_python(&a)?, from_python(&scale)?))
                })
                .collect()
        };
        if args.len() != 6 {
            return Err(PyTypeError::new_err("foxh_node: four lists and an argument"));
        }
        let lists: foxh::HLists = [list(1)?, list(2)?, list(3)?, list(4)?];
        let found: Basic = foxh::foxh(&lists, &from_python(&args[5])?).map_err(err)?;
        return to_python(py, &found).map(Some);
    }
    let a: Vec<Basic> = nodes()?;
    let least: usize = if name == "foxh_method" { 1 } else { 2 };
    if a.len() < least {
        return Err(PyTypeError::new_err("wrong number of arguments"));
    }
    let found: Option<Basic> = match (name, op.as_str()) {
        ("foxh_method", "a_star") => Some(foxh::a_star(&a[0]).map_err(err)?),
        ("foxh_method", "Delta") => Some(foxh::delta(&a[0]).map_err(err)?),
        ("foxh_method", "mu") => Some(foxh::mu(&a[0]).map_err(err)?),
        ("foxh_method", "radius") => Some(foxh::radius(&a[0]).map_err(err)?),
        ("foxh_method", "as_meijerg") => foxh::as_meijerg(&a[0]).map_err(err)?,
        ("foxh_method", "as_wright") => foxh::as_wright(&a[0]).map_err(err)?,
        ("foxh_method", "to_foxh") => Some(foxh::to_foxh(&a[0]).map_err(err)?),
        ("foxh_method", "wright_phi_as_foxh") => foxh::wright_phi_as_foxh(&a[0]).map_err(err)?,
        ("foxh_method", "mittag_leffler_as_foxh") => foxh::mittag_leffler_as_foxh(&a[0]).map_err(err)?,
        ("mb", "wright_phi") if a.len() == 3 => Some(foxh::wright_phi(&a[0], &a[1], &a[2]).map_err(err)?),
        ("mb", "mittag_leffler") if a.len() == 3 => Some(foxh::mittag_leffler(&a[0], &a[1], &a[2]).map_err(err)?),
        ("mb", "pcfu") if a.len() == 2 => Some(parabolic_cylinder::pcfu(&a[0], &a[1]).map_err(err)?),
        ("mb", function) => {
            let f: F = match function {
                "struveh" => F::StruveH,
                "struvel" => F::StruveL,
                "angerj" => F::AngerJ,
                "webere" => F::WeberE,
                "lommels1" => F::LommelS1,
                "lommels2" => F::LommelS2,
                "ber" => F::KelvinBer,
                "bei" => F::KelvinBei,
                "ker" => F::KelvinKer,
                "kei" => F::KelvinKei,
                "whitm" => F::WhittakerM,
                "whitw" => F::WhittakerW,
                "pcfd" => F::ParabolicCylinderD,
                "pcfv" => F::ParabolicCylinderV,
                other => return Err(PyTypeError::new_err(format!("unknown function {}", other))),
            };
            Some(mb_common::mb_function(f, &a).map_err(err)?)
        }
        (_, other) => return Err(PyTypeError::new_err(format!("unknown method {}", other))),
    };
    optional_node(py, found.as_ref()).map(Some)
}

/// The calls `special_value`, `summation_theorems`, `special_constants`, `single_series_at_one`, `multisection`, `multisection_expansion`, `second_kind_2f1`:
/// the modules of `simplify` behind `hyperexpand`; `None` for another name.
fn summation_call<'py>(py: Python<'py>, name: &str, args: &[Obj<'py>]) -> PyResult<Option<Obj<'py>>> {
    use sympy_extras_core::simplify::{
        hyperexpand::{self, HyperFunction},
        hypersum, meijerlog, multisection,
    };
    let nodes = |i: usize| -> PyResult<Vec<Basic>> {
        args.get(i)
            .ok_or_else(|| PyTypeError::new_err("wrong number of arguments"))?
            .try_iter()?
            .map(|a| from_python(&a?))
            .collect()
    };
    let last = || -> PyResult<Basic> {
        args.last()
            .map_or_else(|| Err(PyTypeError::new_err("wrong number of arguments")), from_python)
    };
    let found: Option<Basic> = match name {
        "special_value" => hypersum::special_value(&nodes(0)?, &nodes(1)?, &last()?).map_err(err)?,
        "summation_theorems" => {
            let theorems = hypersum::summation_theorems().map_err(err)?;
            let names: Vec<&str> = theorems.iter().map(|t| t.name).collect();
            return Ok(Some(PyList::new(py, names)?.into_any()));
        }
        // the values at 1 which are not products of gamma functions, as (ap, bq, value)
        "special_constants" => {
            let rows: Vec<_> = hypersum::special_constants()
                .map_err(err)?
                .iter()
                .map(|(ap, bq, value)| Ok((list(py, ap)?, list(py, bq)?, to_python(py, value)?)))
                .collect::<PyResult<_>>()?;
            return Ok(Some(PyList::new(py, rows)?.into_any()));
        }
        // (an, aother, bm, bother): the Meijer G-function at 1 by one 3F2 at 1, which may stay (allow_hyper)
        "single_series_at_one" => {
            hyperexpand::single_series_at_one(&nodes(0)?, &nodes(1)?, &nodes(2)?, &nodes(3)?, true).map_err(err)?
        }
        "multisection" => {
            let function: HyperFunction = HyperFunction::new(&nodes(0)?, &nodes(1)?).map_err(err)?;
            let Some(m) = multisection::multisection(&function).map_err(err)? else {
                return Ok(Some(py.None().into_bound(py)));
            };
            let parts = (
                m.k,
                to_python(py, &m.scale)?,
                list(py, &m.function.ap)?,
                list(py, &m.function.bq)?,
            );
            return Ok(Some(parts.into_pyobject(py)?.into_any()));
        }
        "multisection_expansion" => {
            let function: HyperFunction = HyperFunction::new(&nodes(0)?, &nodes(1)?).map_err(err)?;
            multisection::multisection_expansion(&function, &last()?).map_err(err)?
        }
        "second_kind_2f1" => {
            let (an, ap, bm, bq) = (nodes(0)?, nodes(1)?, nodes(2)?, nodes(3)?);
            meijerlog::second_kind_2f1(&an, &ap, &bm, &bq, &last()?).map_err(err)?
        }
        _ => return Ok(None),
    };
    optional_node(py, found.as_ref()).map(Some)
}

/// `pure(op, f, ...)`: a pure function crosses as a `Lambda` of one variable, or as another expression (a
/// constant). `text` is its printed form, `diff` takes the order and `evaluate`, `call` a value, the other
/// operations a second function.
fn pure_call<'py>(py: Python<'py>, args: &[Obj<'py>]) -> PyResult<Obj<'py>> {
    use rc::purefunction::{pure, FunctionLike, PureFunction};
    let get = |i: usize| -> PyResult<&Obj<'py>> {
        args.get(i)
            .ok_or_else(|| PyTypeError::new_err("wrong number of arguments"))
    };
    let function =
        |i: usize| -> PyResult<PureFunction> { pure(&FunctionLike::Expression(&from_python(get(i)?)?)).map_err(err) };
    let op: String = get(0)?.extract()?;
    let f: PureFunction = function(1)?;
    let result = match op.as_str() {
        "text" => return Ok(PyString::new(py, &f.text().map_err(err)?).into_any()),
        "call" => return to_python(py, &f.call(&from_python(get(2)?)?).map_err(err)?),
        "eq" => return Ok(boolean(py, f == function(2)?)),
        "free_symbols" => {
            let free: Vec<Basic> = f.free_symbols().into_iter().collect();
            return list(py, &free);
        }
        "diff" => f.diff(get(2)?.extract()?, get(3)?.extract()?),
        "doit" => f.doit(),
        "neg" => f.neg(),
        "add" => f.add(&function(2)?),
        "sub" => f.sub(&function(2)?),
        "mul" => f.mul(&function(2)?),
        "div" => f.div(&function(2)?),
        "pow" => f.pow(&function(2)?),
        "compose" => f.compose(&function(2)?),
        other => return Err(PyTypeError::new_err(format!("unknown operation {}", other))),
    };
    to_python(py, &result.and_then(|f| f.as_lambda(None)).map_err(err)?)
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
    if name == "pure" {
        return pure_call(py, args);
    }
    if let Some(found) = special_call(py, name, args)? {
        return Ok(found);
    }
    if let Some(found) = summation_call(py, name, args)? {
        return Ok(found);
    }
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
        "as_numer_denom" => {
            let (numerator, denominator) = rc::expr::as_numer_denom(&node(0)?).map_err(err)?;
            return list(py, &[numerator, denominator]);
        }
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

/// The functions of `integrals/superelliptic.py` for the agree tests, a
/// polynomial the `Tuple` of its coefficients, highest degree first:
/// `(genus, n, d)`, `(good_reduction, P, n, p)`, `(point_counts, P, n, p,
/// count)`, `(l_polynomial, P, n, p)`, `(jacobian_order, L, p, f)`,
/// `(integral_minimal_polynomial, minpoly)`, `(residue_degree, minpoly, p)`,
/// `(torsion_bound, P, n[, minpoly])`, `(torsion_orders, bound)`,
/// `(l_polynomial_by_counts | character_l_polynomial, P, n, p)`,
/// `(counted_degree, n, d, p)`, `(is_countable, P, n, p)`; and of
/// `integrals/trager.py`: `(order_above_abscissae, P, n, p, abscissae,
/// coefficients)` (`_modular_order`, and the least multiple by the linear
/// algebra), `(norm_polynomial, D, A, B)`, `(root_parts, value, n,
/// parameters[, bases])` (a base `()` or `(u, v)` for each parameter); lists
/// are `Tuple`s, `NONE` stands for `None`.
pub(crate) fn superelliptic(a: &[Basic]) -> PyResult<Basic> {
    use sympy_extras_core::core::basic::Head;
    use sympy_extras_core::integrals::{superelliptic as se, trager as tg};
    use sympy_extras_core::polys::{domains::QQ, polyclasses::DensePoly};
    let wrong = |v: &Basic| PyTypeError::new_err(format!("{} is not of the expected kind", v));
    let at = |i: usize| a.get(i).ok_or_else(|| PyTypeError::new_err("an argument is missing"));
    let natural = |i: usize| -> PyResult<u64> {
        let v: &Basic = at(i)?;
        v.to_string().parse::<u64>().map_err(|_| wrong(v))
    };
    let rationals = |i: usize| -> PyResult<Vec<Rat>> {
        at(i)?
            .args()
            .iter()
            .map(|c| c.as_rational().cloned().ok_or_else(|| wrong(c)))
            .collect()
    };
    let integers = |v: &[Int]| Basic::new(Head::Tuple, v.iter().cloned().map(Basic::integer).collect());
    let none = || rc::symbol::Symbol::new("NONE", &[]).0;
    let truth = |b: bool| if b { rc::logic::true_() } else { rc::logic::false_() };
    let operation: String = at(0)?.to_string();
    Ok(match operation.as_str() {
        "genus" => Basic::integer(Int::from(se::genus(natural(1)?, natural(2)?))),
        "good_reduction" => se::good_reduction(&rationals(1)?, natural(2)?, natural(3)?)
            .map_err(err)?
            .map(|p| integers(&p.into_iter().map(Int::from).collect::<Vec<Int>>()))
            .unwrap_or_else(none),
        "point_counts" => {
            let counts = se::point_counts(&rationals(1)?, natural(2)?, natural(3)?, natural(4)? as usize);
            integers(&counts.map_err(err)?.into_iter().map(Int::from).collect::<Vec<Int>>())
        }
        "l_polynomial" => integers(&se::l_polynomial(&rationals(1)?, natural(2)?, natural(3)?).map_err(err)?),
        "l_polynomial_by_counts" => {
            integers(&se::l_polynomial_by_counts(&rationals(1)?, natural(2)?, natural(3)?).map_err(err)?)
        }
        "character_l_polynomial" => se::character_l_polynomial(&rationals(1)?, natural(2)?, natural(3)?)
            .map_err(err)?
            .map(|l| integers(&l))
            .unwrap_or_else(none),
        "counted_degree" => Basic::integer(Int::from(se::counted_degree(natural(1)?, natural(2)?, natural(3)?))),
        "is_countable" => truth(se::is_countable(&rationals(1)?, natural(2)?, natural(3)?)),
        "order_above_abscissae" => {
            let abscissae: Vec<u64> = at(4)?
                .args()
                .iter()
                .map(|v| v.to_string().parse::<u64>().map_err(|_| wrong(v)))
                .collect::<PyResult<Vec<u64>>>()?;
            let (order, least) =
                tg::order_above_abscissae(&rationals(1)?, natural(2)?, natural(3)?, &abscissae, &rationals(5)?)
                    .map_err(err)?;
            Basic::new(
                Head::Tuple,
                vec![
                    order.map(Basic::integer).unwrap_or_else(none),
                    least.map(|m| Basic::integer(Int::from(m))).unwrap_or_else(none),
                ],
            )
        }
        "norm_polynomial" => {
            let x = rc::symbol::Symbol::new("x", &[]);
            let z: Basic = rc::symbol::Symbol::new("z", &[]).0;
            let p = |i: usize| -> PyResult<_> { Ok(DensePoly::new(&rationals(i)?, QQ, x.clone())) };
            let found = tg::norm_polynomial(&p(1)?, &p(2)?, &p(3)?, &z).map_err(err)?;
            Basic::new(Head::Tuple, found.rep.into_iter().map(Basic::from_rational).collect())
        }
        "root_parts" => {
            let base = |pair: &Basic| -> PyResult<Option<tg::LinearBase>> {
                match pair.args() {
                    [] => Ok(None),
                    [u, v] => {
                        let part = |c: &Basic| -> PyResult<Int> {
                            c.as_rational()
                                .map(sympy_extras_core::numbers::numer)
                                .ok_or_else(|| wrong(c))
                        };
                        Ok(Some((part(u)?, part(v)?)))
                    }
                    _ => Err(wrong(pair)),
                }
            };
            let fixed: Option<Vec<Option<tg::LinearBase>>> = match a.get(4) {
                Some(bases) => Some(bases.args().iter().map(base).collect::<PyResult<_>>()?),
                None => None,
            };
            match tg::root_parts(at(1)?, natural(2)? as i64, at(3)?.args(), fixed.as_deref()).map_err(err)? {
                Some(parts) => {
                    let exponents: Vec<Int> = parts.exponents.iter().map(|e| Int::from(*e)).collect();
                    let bases: Vec<Basic> = parts
                        .bases
                        .iter()
                        .map(|base| match base {
                            Some((u, v)) => integers(&[u.clone(), v.clone()]),
                            None => integers(&[]),
                        })
                        .collect();
                    Basic::new(
                        Head::Tuple,
                        vec![
                            parts.constant,
                            integers(&exponents),
                            parts.rest,
                            Basic::new(Head::Tuple, bases),
                        ],
                    )
                }
                None => none(),
            }
        }
        "jacobian_order" => {
            let l: Vec<Int> = rationals(1)?.iter().map(sympy_extras_core::numbers::numer).collect();
            Basic::integer(se::jacobian_order(&l, natural(3)? as usize))
        }
        "integral_minimal_polynomial" => {
            let (m, c) = se::integral_minimal_polynomial(&rationals(1)?).map_err(err)?;
            Basic::new(Head::Tuple, vec![integers(&m), Basic::integer(c)])
        }
        "residue_degree" => se::residue_degree(Some(&rationals(1)?), natural(2)?)
            .map_err(err)?
            .map(|f| Basic::integer(Int::from(f)))
            .unwrap_or_else(none),
        "torsion_bound" => {
            let minpoly: Option<Vec<Rat>> = if a.len() > 3 { Some(rationals(3)?) } else { None };
            se::torsion_bound(&rationals(1)?, natural(2)?, minpoly.as_deref())
                .map_err(err)?
                .map(Basic::integer)
                .unwrap_or_else(none)
        }
        "torsion_orders" => integers(&se::torsion_orders(&Int::from(natural(1)?)).map_err(err)?),
        _ => {
            return Err(PyTypeError::new_err(format!(
                "no function {} of superelliptic",
                operation
            )))
        }
    })
}

fn missing(name: &str, i: usize) -> PyErr {
    PyTypeError::new_err(format!("{}: argument {} is missing", name, i))
}

/// The calls on `integrals/branchcuts.py` (`logic_call('antiderivative',
/// ['branchcuts', ...])`): (cut_arguments, F, x) -> Tuple(Tuple, Tuple) or NONE;
/// (cut_points, F, x, a, b) -> Tuple or NONE; (side_limit, F, x, point, 1 | -1) and
/// (integral, f, x, a, b[, antiderivative]) -> the value or NONE; (complex_valued,
/// f, x, a, b) -> bool; (without_checks, ...) the same with
/// `configure(numerical_checks=False)`.
pub(crate) fn branchcuts(a: &[Basic]) -> PyResult<Basic> {
    use sympy_extras_core::core::basic::Head;
    use sympy_extras_core::integrals::branchcuts as bc;
    let none = || rc::symbol::Symbol::new("NONE", &[]).0;
    let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
    let at = |i: usize| a.get(i).ok_or_else(|| missing("branchcuts", i));
    Ok(match at(0)?.to_string().as_str() {
        "without_checks" => {
            let _guard = sympy_extras_core::settings::configure(&sympy_extras_core::settings::Changes {
                numerical_checks: Some(false),
                ..Default::default()
            })
            .map_err(err)?;
            branchcuts(&a[1..])?
        }
        "cut_arguments" => bc::cut_arguments(at(1)?, at(2)?)
            .map_err(err)?
            .map(|(cuts, zeros)| tuple(vec![tuple(cuts), tuple(zeros)]))
            .unwrap_or_else(none),
        "cut_points" => bc::cut_points(at(1)?, at(2)?, at(3)?, at(4)?)
            .map_err(err)?
            .map(tuple)
            .unwrap_or_else(none),
        "side_limit" => {
            let side: i32 = if *at(4)? == Basic::one() { 1 } else { -1 };
            bc::side_limit(at(1)?, at(2)?, at(3)?, side, &[])
                .map_err(err)?
                .unwrap_or_else(none)
        }
        "complex_valued" => rc::logic::boolean(bc::complex_valued(at(1)?, at(2)?, at(3)?, at(4)?).map_err(err)?),
        "integral" => bc::continuous_definite_integral(at(1)?, at(2)?, at(3)?, at(4)?, a.get(5), &[])
            .map_err(err)?
            .unwrap_or_else(none),
        other => {
            return Err(PyTypeError::new_err(format!("no function {} of branchcuts", other)));
        }
    })
}

/// The calls on `integrals/symbolic_order.py` (`logic_call('antiderivative',
/// ['symbolic_order', ...])`): (integral | half_integer, f, x, a, b,
/// Tuple(assumptions)) -> Tuple(value, condition) or NONE; (elementary, f).
pub(crate) fn symbolic_order(a: &[Basic]) -> PyResult<Basic> {
    use sympy_extras_core::core::basic::Head;
    use sympy_extras_core::integrals::symbolic_order as so;
    let at = |i: usize| a.get(i).ok_or_else(|| missing("symbolic_order", i));
    let found = match at(0)?.to_string().as_str() {
        "elementary" => return so::elementary_bessel(at(1)?).map_err(err),
        "integral" => so::symbolic_order_integral(at(1)?, at(2)?, at(3)?, at(4)?, at(5)?.args()),
        "half_integer" => so::half_integer_bessel_integral(at(1)?, at(2)?, at(3)?, at(4)?, at(5)?.args()),
        other => {
            return Err(PyTypeError::new_err(format!("no function {} of symbolic_order", other)));
        }
    }
    .map_err(err)?;
    Ok(match found {
        Some(c) => Basic::new(Head::Tuple, vec![c.value, c.condition]),
        None => rc::symbol::Symbol::new("NONE", &[]).0,
    })
}

/// A rule for `Integral(f, (x, a, b))` under assumptions.
type PlainRule =
    fn(
        &Basic,
        &Basic,
        &Basic,
        &Basic,
        &[Basic],
    ) -> sympy_extras_core::error::PolyResult<Option<sympy_extras_core::integrals::conditions::ConditionalValue>>;

/// The definite integrals with plain (complex) parameters and ends:
/// `(definite, plain, name, args...)` of `logic_call`. The rules
/// `exponential_polynomial`, `gaussian`, `exponential_substitution`,
/// `plain_parameter`, `continued` and `segment_rational` take `(f, x, a, b,
/// Tuple(assumptions))` and give `Tuple(value, condition)` or `NONE`;
/// `checked_on_segment` takes `(value, condition, f, x, a, b,
/// Tuple(assumptions))`; `analytic_on_tube` takes `(e, Tuple(variables),
/// Tuple(Tuple(Tuple(coefficients), constant), ...))`, a coefficient for each
/// variable.
pub(crate) fn plain_integrals(a: &[Basic]) -> PyResult<Basic> {
    use sympy_extras_core::core::basic::Head;
    use sympy_extras_core::integrals::conditions::ConditionalValue;
    use sympy_extras_core::integrals::{definite, plainparameters as pp, segments as sg};
    let none = || rc::Symbol::new("NONE", &[]).0;
    let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
    let truth = rc::logic::boolean;
    let name: String = a[0].to_string();
    let b: &[Basic] = &a[1..];
    let rule: Option<PlainRule> = match name.as_str() {
        "exponential_polynomial" => Some(pp::exponential_polynomial_integral),
        "gaussian" => Some(pp::gaussian_integral),
        "exponential_substitution" => Some(pp::exponential_substitution_integral),
        "plain_parameter" => Some(pp::plain_parameter_integral),
        "segment_rational" => Some(sg::segment_rational_integral),
        _ => None,
    };
    let value = |found: Option<ConditionalValue>| match found {
        None => none(),
        Some(c) => tuple(vec![c.value, c.condition]),
    };
    if let Some(rule) = rule {
        return Ok(value(rule(&b[0], &b[1], &b[2], &b[3], b[4].args()).map_err(err)?));
    }
    Ok(match name.as_str() {
        "continued" => {
            let integrate = |g: &Basic, y: &Basic, lower: &Basic, upper: &Basic, at: &[Basic]| {
                definite::conditional_integral(g, y, lower, upper, at, false, false, false)
            };
            value(pp::continued_integral(&b[0], &b[1], &b[2], &b[3], b[4].args(), &integrate).map_err(err)?)
        }
        "checked_on_segment" => {
            let found = ConditionalValue::new(b[0].clone(), b[1].clone());
            value(sg::checked_on_segment(Some(found), &b[2], &b[3], &b[4], &b[5], b[6].args()).map_err(err)?)
        }
        // (e, x, Tuple(assumptions)); (Tuple(expressions), Tuple(assumptions)); (f, x, a, b)
        "plain_parameters" => tuple(pp::plain_parameters(&b[0], &b[1], b[2].args()).map_err(err)?),
        "positive_real_parts" => pp::positive_real_parts(b[0].args(), b[1].args()).map_err(err)?,
        "divergent" => truth(pp::divergent_exponential_polynomial(&b[0], &b[1], &b[2], &b[3]).map_err(err)?),
        "analytic_on_tube" => {
            let variables: &[Basic] = b[1].args();
            let mut inequalities: Vec<pp::Inequality> = Vec::new();
            for item in b[2].args() {
                let mut coefficients: Vec<(Basic, Rat)> = Vec::new();
                for (q, c) in variables.iter().zip(item.args()[0].args()) {
                    let c: &Rat = c
                        .as_rational()
                        .ok_or_else(|| PyTypeError::new_err("a rational coefficient is expected"))?;
                    if *c != Rat::ZERO {
                        coefficients.push((q.clone(), c.clone()));
                    }
                }
                inequalities.push((coefficients, item.args()[1].clone()));
            }
            truth(pp::analytic_on_tube(&b[0], &pp::Tube::new(variables, inequalities)).map_err(err)?)
        }
        // (x, a, b, Tuple(assumptions)); (s, a, b, Tuple(plain)); (f, x)
        "end_parameters" => tuple(sg::end_parameters(&b[0], &b[1], &b[2], b[3].args()).map_err(err)?),
        "not_on_segment" => sg::not_on_segment(&b[0], &b[1], &b[2], b[3].args())
            .map_err(err)?
            .unwrap_or_else(none),
        "singular_points" => sg::singular_points(&b[0], &b[1])
            .map_err(err)?
            .map(tuple)
            .unwrap_or_else(none),
        _ => return Err(PyTypeError::new_err(format!("no function {} of plain_integrals", name))),
    })
}
