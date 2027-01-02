//! `sympy_extras_rs.core`: the bridge between the expressions of the Python
//! core (`sympy_extras.core`) and the nodes of the Rust core, and the
//! functions of the Rust core on it.
//!
//! An expression of the Python core is read by its class name and its
//! arguments (numbers by value, symbols by name and given assumptions) and
//! rebuilt on the way back with the unevaluating classes of the Python core
//! (`Add(*args)` keeps its arguments). A Python `Dummy` and its Rust node are
//! kept in a registry, in both directions, so that a dummy stays itself over
//! round trips. The classes the Rust core does not have yet are a
//! `TypeError`.

use std::collections::HashMap;
use std::sync::Mutex;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule, PyTuple};

use sympy_extras_core::core::assumptions::{facts_of, is_number, Predicate};
use sympy_extras_core::core::basic::RelOp;
use sympy_extras_core::core::evalf::{numeric_value, parts, Real};
use sympy_extras_core::core::{self as rust_core, Basic, Dummy, Function, Head, Symbol};
use sympy_extras_core::functions::elementary::{complexes, exponential, hyperbolic, trigonometric};
#[allow(unused_imports)]
use sympy_extras_core::numbers::rat;
use sympy_extras_core::numbers::{denom, rat_from_parts, Int, Rat};

use crate::convert::{extract_int, out_int};

/// The dummies met: the Python `dummy_index` to the Rust node, and the Rust
/// index to the Python object.
struct Dummies {
    from_python: HashMap<i64, Basic>,
    to_python: HashMap<u64, Py<PyAny>>,
}

static DUMMIES: Mutex<Option<Dummies>> = Mutex::new(None);

thread_local! {
    /// Whether a Python `Float` may become a Rust node: only the entry
    /// points which handle floats open it (`with_floats`); elsewhere a float
    /// stays a `TypeError`, as before the Rust core had them.
    static FLOATS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` with the Python floats converted.
pub(crate) fn with_floats<T>(f: impl FnOnce() -> T) -> T {
    let before: bool = FLOATS.with(|c| c.replace(true));
    let result: T = f();
    FLOATS.with(|c| c.set(before));
    result
}

fn with_dummies<T>(f: impl FnOnce(&mut Dummies) -> T) -> T {
    let mut guard = DUMMIES.lock().expect("an unpoisoned registry");
    let dummies: &mut Dummies = guard.get_or_insert_with(|| Dummies {
        from_python: HashMap::new(),
        to_python: HashMap::new(),
    });
    f(dummies)
}

fn core_module<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyModule>> {
    py.import(format!("sympy_extras.core.{}", name))
}

fn given_assumptions(ob: &Bound<'_, PyAny>) -> PyResult<Vec<(Predicate, bool)>> {
    let mut result: Vec<(Predicate, bool)> = Vec::new();
    let given: Bound<'_, PyAny> = ob.getattr("given_assumptions")?;
    let items: Bound<'_, PyAny> = if given.is_callable() { given.call0()? } else { given };
    let dict: &Bound<'_, PyDict> = items.downcast::<PyDict>()?;
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        let Some(p) = Predicate::from_name(&name) else {
            return Err(PyTypeError::new_err(format!("unknown assumption {}", name)));
        };
        result.push((p, v.is_truthy()?));
    }
    Ok(result)
}

/// The Rust node of a Python core expression.
pub fn from_python(ob: &Bound<'_, PyAny>) -> PyResult<Basic> {
    let class: String = ob.get_type().name()?.to_string();
    let args = || -> PyResult<Vec<Basic>> {
        let mut result: Vec<Basic> = Vec::new();
        for a in ob.getattr("args")?.try_iter()? {
            result.push(from_python(&a?)?);
        }
        Ok(result)
    };
    Ok(match class.as_str() {
        "Integer" | "Zero" | "One" | "NegativeOne" => Basic::integer(extract_int(&ob.getattr("p")?)?),
        "Rational" | "Half" => {
            // the class Rational even with denominator one (Rational(3, 1))
            let p: Int = extract_int(&ob.getattr("p")?)?;
            let q: Int = extract_int(&ob.getattr("q")?)?;
            Basic::rational(p, q).map_err(crate::convert::err)?
        }
        "Float" if FLOATS.with(|c| c.get()) => {
            let value = ob.call_method0("as_fraction")?;
            let p: Int = extract_int(&value.getattr("numerator")?)?;
            let q: Int = extract_int(&value.getattr("denominator")?)?;
            let prec: u32 = ob.getattr("precision")?.extract()?;
            Basic::float(&rat_from_parts(p, q), prec)
        }
        "Infinity" => Basic::oo(),
        "NegativeInfinity" => Basic::negative_oo(),
        "ComplexInfinity" => Basic::zoo(),
        "NaN" => Basic::nan(),
        "Pi" => Basic::pi(),
        "Exp1" => Basic::e(),
        "EulerGammaType" | "EulerGamma" => Basic::euler_gamma(),
        "CatalanType" => Basic::catalan(),
        "GoldenRatioType" | "GoldenRatio" => Basic::golden_ratio(),
        "TribonacciConstantType" | "TribonacciConstant" => Basic::tribonacci_constant(),
        "ImaginaryUnit" => Basic::imaginary_unit(),
        "Symbol" => Symbol::new(&ob.getattr("name")?.extract::<String>()?, &given_assumptions(ob)?).0,
        "WildFunction" => {
            let given = ob.getattr("nargs")?;
            let nargs: Option<Vec<usize>> = if given.is_none() {
                None
            } else {
                let mut n: Vec<usize> = Vec::new();
                for k in given.try_iter()? {
                    n.push(k?.extract()?);
                }
                Some(n)
            };
            let name: String = ob.getattr("name")?.extract()?;
            Basic::atom(Head::WildFunction(std::sync::Arc::new(
                sympy_extras_core::core::basic::WildFunctionData::new(&name, nargs),
            )))
        }
        "Wild" => {
            if ob.getattr("properties")?.len()? > 0 {
                return Err(PyTypeError::new_err("the properties of a wild are not converted"));
            }
            let mut exclude: Vec<Basic> = Vec::new();
            for item in ob.getattr("exclude")?.try_iter()? {
                exclude.push(from_python(&item?)?);
            }
            let name: String = ob.getattr("name")?.extract()?;
            sympy_extras_core::core::Wild::new(&name, exclude, Vec::new(), &given_assumptions(ob)?).0
        }
        "Dummy" | "BoundedDummy" | "ExponentialAtom" => {
            let index: i64 = ob.getattr("dummy_index")?.extract()?;
            if let Some(found) = with_dummies(|d| d.from_python.get(&index).cloned()) {
                return Ok(found);
            }
            let name: String = ob.getattr("name")?.extract()?;
            let node: Dummy = if ob.get_type().name()? == "BoundedDummy" {
                // the open interval of rational ends (two Fractions)
                let end = |attribute: &str| -> PyResult<sympy_extras_core::numbers::Rat> {
                    let f = ob.getattr(attribute)?;
                    let p: Int = extract_int(&f.getattr("numerator")?)?;
                    let q: Int = extract_int(&f.getattr("denominator")?)?;
                    Ok(rat_from_parts(p, q))
                };
                let bounded = sympy_extras_core::core::symbol::BoundedDummy::new(&name, &end("low")?, &end("high")?)
                    .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
                Dummy(bounded.0)
            } else if ob.get_type().name()? == "ExponentialAtom" {
                let exponent: Basic = from_python(&ob.getattr("exponent")?)?;
                Dummy(sympy_extras_core::integrals::risch::constants::ExponentialAtom::new(&exponent).0)
            } else {
                Dummy::new(&name, &given_assumptions(ob)?)
            };
            let rust_index: u64 = node.dummy_index();
            let object: Py<PyAny> = ob.clone().unbind();
            with_dummies(|d| {
                d.from_python.insert(index, node.0.clone());
                d.to_python.insert(rust_index, object);
            });
            node.0
        }
        "BooleanTrue" => sympy_extras_core::core::logic::true_(),
        "BooleanFalse" => sympy_extras_core::core::logic::false_(),
        "bool" => sympy_extras_core::core::logic::boolean(ob.extract::<bool>()?),
        "And" => Basic::new(Head::And, args()?),
        "Or" => Basic::new(Head::Or, args()?),
        "Not" => Basic::new(Head::Not, args()?),
        "Xor" => Basic::new(Head::Xor, args()?),
        "Implies" => Basic::new(Head::Implies, args()?),
        "Equivalent" => Basic::new(Head::Equivalent, args()?),
        "ITE" => Basic::new(Head::Ite, args()?),
        "Eq" | "Equality" => Basic::new(Head::Relational(RelOp::Eq), args()?),
        "Ne" | "Unequality" => Basic::new(Head::Relational(RelOp::Ne), args()?),
        "Lt" | "StrictLessThan" => Basic::new(Head::Relational(RelOp::Lt), args()?),
        "Le" | "LessThan" => Basic::new(Head::Relational(RelOp::Le), args()?),
        "Gt" | "StrictGreaterThan" => Basic::new(Head::Relational(RelOp::Gt), args()?),
        "Ge" | "GreaterThan" => Basic::new(Head::Relational(RelOp::Ge), args()?),
        "Add" => Basic::new(Head::Add, args()?),
        "Mul" => Basic::new(Head::Mul, args()?),
        "Pow" => Basic::new(Head::Pow, args()?),
        "AppliedUndef" => {
            let function: Bound<'_, PyAny> = ob.getattr("function")?;
            let name: String = function.getattr("name")?.extract()?;
            let nargs_ob: Bound<'_, PyAny> = function.getattr("nargs")?;
            let nargs: Option<Vec<usize>> = if nargs_ob.is_none() {
                None
            } else {
                let mut n: Vec<usize> = Vec::new();
                for k in nargs_ob.try_iter()? {
                    n.push(k?.extract()?);
                }
                Some(n)
            };
            let mut assumptions: Vec<(Predicate, bool)> = Vec::new();
            let given: Bound<'_, PyAny> = function.getattr("assumptions")?;
            for (k, v) in given.downcast::<PyDict>()?.iter() {
                let key: String = k.extract()?;
                let Some(p) = Predicate::from_name(&key) else {
                    return Err(PyTypeError::new_err(format!("unknown assumption {}", key)));
                };
                assumptions.push((p, v.extract()?));
            }
            let u = std::sync::Arc::new(sympy_extras_core::core::basic::UndefinedFunction::new(
                &name,
                nargs,
                &assumptions,
            ));
            Basic::new(Head::Undefined(u), args()?)
        }
        "Tuple" => Basic::new(Head::Tuple, args()?),
        "Dict" => sympy_extras_core::core::containers::rebuild_dict(&args()?).map_err(crate::convert::err)?,
        "Lambda" => sympy_extras_core::core::lambda::rebuild_lambda(&args()?).map_err(crate::convert::err)?,
        "AlgebraicNumber" => {
            use sympy_extras_core::core::algebraic_number as an;
            let root: Basic = from_python(&ob.getattr("root")?)?;
            let mut coeffs: Vec<Basic> = Vec::new();
            for c in ob.call_method0("coeffs")?.try_iter()? {
                coeffs.push(from_python(&c?)?);
            }
            let given = ob.getattr("alias")?;
            let alias: Option<Basic> = if given.is_none() {
                None
            } else {
                Some(from_python(&given)?)
            };
            an::algebraic_number(&root, Some(&coeffs), alias.as_ref()).map_err(crate::convert::err)?
        }
        "EmptySequence"
        | "SeqFormula"
        | "SeqPer"
        | "RecursiveSeq"
        | "SeqAdd"
        | "SeqMul"
        | "FourierSeries"
        | "FiniteFourierSeries"
        | "FormalPowerSeries"
        | "FormalPowerSeriesProduct"
        | "FormalPowerSeriesCompose"
        | "FormalPowerSeriesInverse" => {
            let Some(head) = sympy_extras_core::core::basic::SeriesClass::from_name(class.as_str()) else {
                return Err(PyTypeError::new_err(format!("unknown class {}", class)));
            };
            Basic::new(Head::Series(head), args()?)
        }
        "Derivative" => Basic::new(Head::Derivative, args()?),
        "Subs" => Basic::new(Head::Subs, args()?),
        "IndexedRoot" => Basic::new(Head::IndexedRoot, args()?),
        "EmptySetClass" => sympy_extras_core::sets::sets::empty_set(),
        "UniversalSetClass" => sympy_extras_core::sets::sets::universal_set(),
        "RealsClass" => sympy_extras_core::sets::sets::reals(),
        "Interval" => Basic::new(Head::Interval, args()?),
        "FiniteSet" => Basic::new(Head::FiniteSet, args()?),
        "Union" => Basic::new(Head::Union, args()?),
        "Intersection" => Basic::new(Head::Intersection, args()?),
        "Complement" => Basic::new(Head::Complement, args()?),
        "Contains" => Basic::new(Head::Contains, args()?),
        "ProductSet" => Basic::new(Head::ProductSet, args()?),
        "PointSet" => Basic::new(Head::PointSet, args()?),
        "SetOfSets" => Basic::new(Head::SetOfSets, args()?),
        "PowerSet" => Basic::new(Head::PowerSet, args()?),
        "NaturalsClass" => Basic::atom(Head::Naturals),
        "Naturals0Class" => Basic::atom(Head::Naturals0),
        "IntegersClass" => Basic::atom(Head::Integers),
        "RationalsClass" => Basic::atom(Head::Rationals),
        "ComplexesClass" => Basic::atom(Head::Complexes),
        "ImageSet" => Basic::new(Head::ImageSet, args()?),
        "Order" => Basic::new(Head::Order, args()?),
        "Limit" => Basic::new(Head::Limit, args()?),
        "Sum" => Basic::new(Head::Sum, args()?),
        "Integral" => Basic::new(Head::Integral, args()?),
        "NonElementaryIntegral" => Basic::new(Head::NonElementaryIntegral, args()?),
        "IntegralByRanges" => Basic::new(Head::IntegralByRanges, args()?),
        "Product" => Basic::new(Head::Product, args()?),
        "TranscendentalRoot" => Basic::new(Head::TranscendentalRoot, args()?),
        "RootSum" => {
            // RootSum(f, Lambda(var, body), t): the Lambda flattened
            let fun = ob.getattr("fun")?;
            let var: Basic = from_python(&fun.getattr("variables")?.get_item(0)?)?;
            let body: Basic = from_python(&fun.getattr("expr")?)?;
            let f: Basic = from_python(&ob.getattr("expr")?)?;
            let t: Basic = from_python(&ob.getattr("variable")?)?;
            sympy_extras_core::polys::rootoftools::node(&f, &var, &body, &t)
        }
        "ComplexRootOf" => {
            let a: Vec<Basic> = args()?;
            sympy_extras_core::polys::complexrootof::complex_root_of(&a[0], &a[1]).map_err(crate::convert::err)?
        }
        "ConditionSet" => Basic::new(Head::ConditionSet, args()?),
        "AccumBounds" | "AccumulationBounds" => Basic::new(Head::AccumBounds, args()?),
        "Piecewise" => Basic::new(Head::Piecewise, args()?),
        "ExprCondPair" => Basic::new(Head::ExprCondPair, args()?),
        "Exp" => Basic::new(Head::Function(Function::Exp), args()?),
        "Log" => Basic::new(Head::Function(Function::Log), args()?),
        "LambertW" => Basic::new(Head::Function(Function::LambertW), args()?),
        "Re" => Basic::new(Head::Function(Function::Re), args()?),
        "Im" => Basic::new(Head::Function(Function::Im), args()?),
        "Conjugate" => Basic::new(Head::Function(Function::Conjugate), args()?),
        "Transpose" => Basic::new(Head::Function(Function::Transpose), args()?),
        "Adjoint" => Basic::new(Head::Function(Function::Adjoint), args()?),
        "Rem" => Basic::new(Head::Function(Function::Rem), args()?),
        "Sign" => Basic::new(Head::Function(Function::Sign), args()?),
        "Abs" => Basic::new(Head::Function(Function::Abs), args()?),
        "Sin" => Basic::new(Head::Function(Function::Sin), args()?),
        "Cos" => Basic::new(Head::Function(Function::Cos), args()?),
        "Tan" => Basic::new(Head::Function(Function::Tan), args()?),
        "Cot" => Basic::new(Head::Function(Function::Cot), args()?),
        "Sec" => Basic::new(Head::Function(Function::Sec), args()?),
        "Csc" => Basic::new(Head::Function(Function::Csc), args()?),
        "Sinc" => Basic::new(Head::Function(Function::Sinc), args()?),
        "Sinh" => Basic::new(Head::Function(Function::Sinh), args()?),
        "Arg" => Basic::new(Head::Function(Function::Arg), args()?),
        "ExpPolar" => Basic::new(Head::Function(Function::ExpPolar), args()?),
        "PolarLift" => Basic::new(Head::Function(Function::PolarLift), args()?),
        "PeriodicArgument" => Basic::new(Head::Function(Function::PeriodicArgument), args()?),
        "PrincipalBranch" => Basic::new(Head::Function(Function::PrincipalBranch), args()?),
        "Max" => Basic::new(Head::Function(Function::Max), args()?),
        "Floor" => Basic::new(Head::Function(Function::Floor), args()?),
        "DiracDelta" => Basic::new(Head::Function(Function::DiracDelta), args()?),
        "Factorial" => Basic::new(Head::Function(Function::Factorial), args()?),
        "Binomial" => Basic::new(Head::Function(Function::Binomial), args()?),
        "RisingFactorial" => Basic::new(Head::Function(Function::RisingFactorial), args()?),
        "FallingFactorial" => Basic::new(Head::Function(Function::FallingFactorial), args()?),
        "Subfactorial" => Basic::new(Head::Function(Function::Subfactorial), args()?),
        "Factorial2" => Basic::new(Head::Function(Function::Factorial2), args()?),
        "Gamma" => Basic::new(Head::Function(Function::Gamma), args()?),
        "LogGamma" => Basic::new(Head::Function(Function::LogGamma), args()?),
        "PolyGamma" => Basic::new(Head::Function(Function::PolyGamma), args()?),
        "SingularityFunctionNode" => Basic::new(Head::Function(Function::SingularityFunction), args()?),
        "YnmNode" => Basic::new(Head::Function(Function::Ynm), args()?),
        "Legendre" => Basic::new(Head::Function(Function::Legendre), args()?),
        "ChebyshevT" => Basic::new(Head::Function(Function::ChebyshevT), args()?),
        "ChebyshevU" => Basic::new(Head::Function(Function::ChebyshevU), args()?),
        "Hermite" => Basic::new(Head::Function(Function::Hermite), args()?),
        "Laguerre" => Basic::new(Head::Function(Function::Laguerre), args()?),
        "AssocLaguerre" => Basic::new(Head::Function(Function::AssocLaguerre), args()?),
        "Jacobi" => Basic::new(Head::Function(Function::Jacobi), args()?),
        "Gegenbauer" => Basic::new(Head::Function(Function::Gegenbauer), args()?),
        "AssocLegendre" => Basic::new(Head::Function(Function::AssocLegendre), args()?),
        "HermiteProb" => Basic::new(Head::Function(Function::HermiteProb), args()?),
        "AppellF1" => Basic::new(Head::Function(Function::AppellF1), args()?),
        "QPochhammer" => Basic::new(Head::Function(Function::QPochhammer), args()?),
        "Coeff" => Basic::new(Head::Function(Function::Coeff), args()?),
        "BesselJ" => Basic::new(Head::Function(Function::BesselJ), args()?),
        "BesselY" => Basic::new(Head::Function(Function::BesselY), args()?),
        "BesselI" => Basic::new(Head::Function(Function::BesselI), args()?),
        "BesselK" => Basic::new(Head::Function(Function::BesselK), args()?),
        "Hankel1" => Basic::new(Head::Function(Function::Hankel1), args()?),
        "Hankel2" => Basic::new(Head::Function(Function::Hankel2), args()?),
        "BesselIs" => Basic::new(Head::Function(Function::BesselIs), args()?),
        "Erfs" => Basic::new(Head::Function(Function::Erfs), args()?),
        "Eis" => Basic::new(Head::Function(Function::Eis), args()?),
        "LerchTail" => Basic::new(Head::Function(Function::LerchTail), args()?),
        "UpperGammaTail" => Basic::new(Head::Function(Function::UpperGammaTail), args()?),
        "IncompleteGammaShifted" => Basic::new(Head::Function(Function::IncompleteGammaShifted), args()?),
        "IncompleteGammaTail" => Basic::new(Head::Function(Function::IncompleteGammaTail), args()?),
        "StruveTail" => Basic::new(Head::Function(Function::StruveTail), args()?),
        "ConfluentTail" => Basic::new(Head::Function(Function::ConfluentTail), args()?),
        "AiryAis" => Basic::new(Head::Function(Function::AiryAis), args()?),
        "AiryBis" => Basic::new(Head::Function(Function::AiryBis), args()?),
        "BesselKs" => Basic::new(Head::Function(Function::BesselKs), args()?),
        "SphericalJ" => Basic::new(Head::Function(Function::SphericalJ), args()?),
        "SphericalY" => Basic::new(Head::Function(Function::SphericalY), args()?),
        "SphericalHankel1" => Basic::new(Head::Function(Function::SphericalHankel1), args()?),
        "SphericalHankel2" => Basic::new(Head::Function(Function::SphericalHankel2), args()?),
        "AiryAi" => Basic::new(Head::Function(Function::AiryAi), args()?),
        "AiryBi" => Basic::new(Head::Function(Function::AiryBi), args()?),
        "AiryAiPrime" => Basic::new(Head::Function(Function::AiryAiPrime), args()?),
        "AiryBiPrime" => Basic::new(Head::Function(Function::AiryBiPrime), args()?),
        "MarcumQ" => Basic::new(Head::Function(Function::MarcumQ), args()?),
        "HyperRep_power1" => Basic::new(Head::Function(Function::HyperRepPower1), args()?),
        "HyperRep_power2" => Basic::new(Head::Function(Function::HyperRepPower2), args()?),
        "HyperRep_log1" => Basic::new(Head::Function(Function::HyperRepLog1), args()?),
        "HyperRep_atanh" => Basic::new(Head::Function(Function::HyperRepAtanh), args()?),
        "HyperRep_asin1" => Basic::new(Head::Function(Function::HyperRepAsin1), args()?),
        "HyperRep_asin2" => Basic::new(Head::Function(Function::HyperRepAsin2), args()?),
        "HyperRep_sqrts1" => Basic::new(Head::Function(Function::HyperRepSqrts1), args()?),
        "HyperRep_sqrts2" => Basic::new(Head::Function(Function::HyperRepSqrts2), args()?),
        "HyperRep_log2" => Basic::new(Head::Function(Function::HyperRepLog2), args()?),
        "HyperRep_cosasin" => Basic::new(Head::Function(Function::HyperRepCosasin), args()?),
        "HyperRep_sinasin" => Basic::new(Head::Function(Function::HyperRepSinasin), args()?),
        "Hyper" => Basic::new(Head::Hyper, args()?),
        "ForAll" => Basic::new(Head::ForAll, args()?),
        "Predicate" => {
            let name: String = ob.getattr("name")?.extract()?;
            let arity: usize = ob.getattr("_arity")?.extract()?;
            let defined: bool = ob.getattr("_defined")?.extract()?;
            if defined {
                sympy_extras_core::core::assume::q(&name, arity)
            } else {
                sympy_extras_core::core::assume::predicate(&name, arity)
            }
        }
        "AppliedPredicate" => Basic::new(Head::AppliedPredicate, args()?),
        "Exists" => Basic::new(Head::Exists, args()?),
        "MeijerG" => Basic::new(Head::MeijerG, args()?),
        "EllipticK" => Basic::new(Head::Function(Function::EllipticK), args()?),
        "EllipticF" => Basic::new(Head::Function(Function::EllipticF), args()?),
        "EllipticE" => Basic::new(Head::Function(Function::EllipticE), args()?),
        "EllipticPi" => Basic::new(Head::Function(Function::EllipticPi), args()?),
        "MathieuS" => Basic::new(Head::Function(Function::MathieuS), args()?),
        "MathieuC" => Basic::new(Head::Function(Function::MathieuC), args()?),
        "MathieuSPrime" => Basic::new(Head::Function(Function::MathieuSPrime), args()?),
        "MathieuCPrime" => Basic::new(Head::Function(Function::MathieuCPrime), args()?),
        "ZnmNode" => Basic::new(Head::Function(Function::Znm), args()?),
        "LowerGamma" => Basic::new(Head::Function(Function::LowerGamma), args()?),
        "UpperGamma" => Basic::new(Head::Function(Function::UpperGamma), args()?),
        "MultiGamma" => Basic::new(Head::Function(Function::MultiGamma), args()?),
        "DiGamma" => Basic::new(Head::Function(Function::DiGamma), args()?),
        "TriGamma" => Basic::new(Head::Function(Function::TriGamma), args()?),
        "Zeta" => Basic::new(Head::Function(Function::Zeta), args()?),
        "DirichletEta" => Basic::new(Head::Function(Function::DirichletEta), args()?),
        "PolyLog" => Basic::new(Head::Function(Function::PolyLog), args()?),
        "LerchPhi" => Basic::new(Head::Function(Function::LerchPhi), args()?),
        "RiemannXi" => Basic::new(Head::Function(Function::RiemannXi), args()?),
        "Stieltjes" => Basic::new(Head::Function(Function::Stieltjes), args()?),
        "Mod" => Basic::new(Head::Function(Function::Mod), args()?),
        "KroneckerDeltaNode" => Basic::new(Head::Function(Function::KroneckerDelta), args()?),
        "LeviCivitaNode" => Basic::new(Head::Function(Function::LeviCivita), args()?),
        "Catalan" => Basic::new(Head::Function(Function::Catalan), args()?),
        "Fibonacci" => Basic::new(Head::Function(Function::Fibonacci), args()?),
        "Lucas" => Basic::new(Head::Function(Function::Lucas), args()?),
        "Harmonic" => Basic::new(Head::Function(Function::Harmonic), args()?),
        "Bernoulli" => Basic::new(Head::Function(Function::Bernoulli), args()?),
        "Euler" => Basic::new(Head::Function(Function::Euler), args()?),
        "Bell" => Basic::new(Head::Function(Function::Bell), args()?),
        "Genocchi" => Basic::new(Head::Function(Function::Genocchi), args()?),
        "Partition" => Basic::new(Head::Function(Function::Partition), args()?),
        "Totient" => Basic::new(Head::Function(Function::Totient), args()?),
        "ReducedTotient" => Basic::new(Head::Function(Function::ReducedTotient), args()?),
        "DivisorSigma" => Basic::new(Head::Function(Function::DivisorSigma), args()?),
        "UDivisorSigma" => Basic::new(Head::Function(Function::UDivisorSigma), args()?),
        "PrimeNu" => Basic::new(Head::Function(Function::PrimeNu), args()?),
        "PrimeOmega" => Basic::new(Head::Function(Function::PrimeOmega), args()?),
        "Mobius" => Basic::new(Head::Function(Function::Mobius), args()?),
        "PrimePi" => Basic::new(Head::Function(Function::PrimePi), args()?),
        "LegendreSymbol" => Basic::new(Head::Function(Function::LegendreSymbol), args()?),
        "JacobiSymbol" => Basic::new(Head::Function(Function::JacobiSymbol), args()?),
        "KroneckerSymbol" => Basic::new(Head::Function(Function::KroneckerSymbol), args()?),
        "Tribonacci" => Basic::new(Head::Function(Function::Tribonacci), args()?),
        "Motzkin" => Basic::new(Head::Function(Function::Motzkin), args()?),
        "Andre" => Basic::new(Head::Function(Function::Andre), args()?),
        "Beta" => Basic::new(Head::Function(Function::Beta), args()?),
        "BetaInc" => Basic::new(Head::Function(Function::BetaInc), args()?),
        "BetaIncRegularized" => Basic::new(Head::Function(Function::BetaIncRegularized), args()?),
        "Erf" => Basic::new(Head::Function(Function::Erf), args()?),
        "Erfc" => Basic::new(Head::Function(Function::Erfc), args()?),
        "Erfi" => Basic::new(Head::Function(Function::Erfi), args()?),
        "Erfinv" => Basic::new(Head::Function(Function::Erfinv), args()?),
        "Erfcinv" => Basic::new(Head::Function(Function::Erfcinv), args()?),
        "Erf2" => Basic::new(Head::Function(Function::Erf2), args()?),
        "Erf2inv" => Basic::new(Head::Function(Function::Erf2inv), args()?),
        "Expint" => Basic::new(Head::Function(Function::Expint), args()?),
        "EiNode" => Basic::new(Head::Function(Function::Ei), args()?),
        "SiNode" => Basic::new(Head::Function(Function::Si), args()?),
        "CiNode" => Basic::new(Head::Function(Function::Ci), args()?),
        "ShiNode" => Basic::new(Head::Function(Function::Shi), args()?),
        "ChiNode" => Basic::new(Head::Function(Function::Chi), args()?),
        "LiNode" => Basic::new(Head::Function(Function::LogIntegral), args()?),
        "OffsetLiNode" => Basic::new(Head::Function(Function::OffsetLogIntegral), args()?),
        "FresnelS" => Basic::new(Head::Function(Function::FresnelS), args()?),
        "FresnelC" => Basic::new(Head::Function(Function::FresnelC), args()?),
        "StruveH" => Basic::new(Head::Function(Function::StruveH), args()?),
        "StruveL" => Basic::new(Head::Function(Function::StruveL), args()?),
        "AngerJ" => Basic::new(Head::Function(Function::AngerJ), args()?),
        "WeberE" => Basic::new(Head::Function(Function::WeberE), args()?),
        "LommelS1" => Basic::new(Head::Function(Function::LommelS1), args()?),
        "LommelS2" => Basic::new(Head::Function(Function::LommelS2), args()?),
        "KelvinBer" => Basic::new(Head::Function(Function::KelvinBer), args()?),
        "KelvinBei" => Basic::new(Head::Function(Function::KelvinBei), args()?),
        "KelvinKer" => Basic::new(Head::Function(Function::KelvinKer), args()?),
        "KelvinKei" => Basic::new(Head::Function(Function::KelvinKei), args()?),
        "WhittakerM" => Basic::new(Head::Function(Function::WhittakerM), args()?),
        "WhittakerW" => Basic::new(Head::Function(Function::WhittakerW), args()?),
        "ParabolicCylinderD" => Basic::new(Head::Function(Function::ParabolicCylinderD), args()?),
        "ParabolicCylinderV" => Basic::new(Head::Function(Function::ParabolicCylinderV), args()?),
        "WrightPhi" => Basic::new(Head::Function(Function::WrightPhi), args()?),
        "MittagLeffler" => Basic::new(Head::Function(Function::MittagLeffler), args()?),
        "FoxH" => Basic::new(Head::FoxH, args()?),
        "Heaviside" => Basic::new(Head::Function(Function::Heaviside), args()?),
        "Ceiling" => Basic::new(Head::Function(Function::Ceiling), args()?),
        "Frac" => Basic::new(Head::Function(Function::Frac), args()?),
        "Min" => Basic::new(Head::Function(Function::Min), args()?),
        "Atan2" => Basic::new(Head::Function(Function::Atan2), args()?),
        "Asin" => Basic::new(Head::Function(Function::Asin), args()?),
        "Acos" => Basic::new(Head::Function(Function::Acos), args()?),
        "Atan" => Basic::new(Head::Function(Function::Atan), args()?),
        "Acot" => Basic::new(Head::Function(Function::Acot), args()?),
        "Asec" => Basic::new(Head::Function(Function::Asec), args()?),
        "Acsc" => Basic::new(Head::Function(Function::Acsc), args()?),
        "Asinh" => Basic::new(Head::Function(Function::Asinh), args()?),
        "Acosh" => Basic::new(Head::Function(Function::Acosh), args()?),
        "Atanh" => Basic::new(Head::Function(Function::Atanh), args()?),
        "Acoth" => Basic::new(Head::Function(Function::Acoth), args()?),
        "Asech" => Basic::new(Head::Function(Function::Asech), args()?),
        "Acsch" => Basic::new(Head::Function(Function::Acsch), args()?),
        "Cosh" => Basic::new(Head::Function(Function::Cosh), args()?),
        "Tanh" => Basic::new(Head::Function(Function::Tanh), args()?),
        "Coth" => Basic::new(Head::Function(Function::Coth), args()?),
        "Sech" => Basic::new(Head::Function(Function::Sech), args()?),
        "Csch" => Basic::new(Head::Function(Function::Csch), args()?),
        other => return Err(PyTypeError::new_err(format!("the Rust core has no {} yet", other))),
    })
}

fn kwargs<'py>(py: Python<'py>, assumptions: &[(Predicate, bool)]) -> PyResult<Bound<'py, PyDict>> {
    let d: Bound<'py, PyDict> = PyDict::new(py);
    for (p, v) in assumptions {
        d.set_item(p.name(), *v)?;
    }
    Ok(d)
}

/// The Python core expression of a Rust node.
pub fn to_python<'py>(py: Python<'py>, e: &Basic) -> PyResult<Bound<'py, PyAny>> {
    let numbers = core_module(py, "numbers")?;
    let class = |module: &str, name: &str| -> PyResult<Bound<'py, PyAny>> { core_module(py, module)?.getattr(name) };
    let rebuilt = |name: &str, module: &str| -> PyResult<Bound<'py, PyAny>> {
        let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
        class(module, name)?.call1(PyTuple::new(py, items)?)
    };
    Ok(match e.head() {
        Head::Rational { value, integer_class } => {
            if *integer_class {
                numbers.getattr("Integer")?.call1((out_int(py, value.numerator())?,))?
            } else {
                numbers
                    .getattr("Rational")?
                    .call1((out_int(py, value.numerator())?, out_int(py, &denom(value))?))?
            }
        }
        Head::Float { value, prec } => {
            let exact = numbers
                .getattr("Rational")?
                .call1((out_int(py, value.numerator())?, out_int(py, &denom(value))?))?;
            let kwargs: Bound<'py, PyDict> = PyDict::new(py);
            kwargs.set_item("precision", *prec)?;
            numbers.getattr("Float")?.call((exact,), Some(&kwargs))?
        }
        Head::Infinity => numbers.getattr("oo")?,
        Head::NegativeInfinity => numbers.getattr("oo")?.call_method0("__neg__")?,
        Head::ComplexInfinity => numbers.getattr("zoo")?,
        Head::NaN => numbers.getattr("nan")?,
        Head::Pi => numbers.getattr("pi")?,
        Head::Exp1 => numbers.getattr("E")?,
        Head::EulerGamma => numbers.getattr("EulerGamma")?,
        Head::Catalan => numbers.getattr("Catalan")?,
        Head::GoldenRatio => numbers.getattr("GoldenRatio")?,
        Head::TribonacciConstant => numbers.getattr("TribonacciConstant")?,
        Head::ImaginaryUnit => numbers.getattr("I")?,
        Head::Symbol(data) => {
            let given: Vec<(Predicate, bool)> = Symbol(e.clone()).given_assumptions().to_vec();
            class("symbol", "Symbol")?.call((data.name.clone(),), Some(&kwargs(py, &given)?))?
        }
        Head::Dummy(data, index) => match with_dummies(|d| d.to_python.get(index).map(|o| o.clone_ref(py))) {
            Some(object) => object.into_bound(py),
            None => {
                // a dummy made in Rust: a new Python dummy, registered both ways
                let given: Vec<(Predicate, bool)> = data.given.clone();
                let object: Bound<'py, PyAny> = match &data.interval {
                    Some((low, high)) => {
                        let fraction = py.import("fractions")?.getattr("Fraction")?;
                        let end = |r: &sympy_extras_core::numbers::Rat| {
                            fraction.call1((out_int(py, r.numerator())?, out_int(py, &denom(r))?))
                        };
                        class("symbol", "BoundedDummy")?.call1((data.name.clone(), end(low)?, end(high)?))?
                    }
                    None => match &data.exponent {
                        Some(exponent) => py
                            .import("sympy_extras.integrals.risch.constants")?
                            .getattr("ExponentialAtom")?
                            .call1((to_python(py, exponent)?,))?,
                        None => class("symbol", "Dummy")?.call((data.name.clone(),), Some(&kwargs(py, &given)?))?,
                    },
                };
                let python_index: i64 = object.getattr("dummy_index")?.extract()?;
                let unbound: Py<PyAny> = object.clone().unbind();
                with_dummies(|d| {
                    d.from_python.insert(python_index, e.clone());
                    d.to_python.insert(*index, unbound);
                });
                object
            }
        },
        Head::WildFunction(w) => {
            let kwargs: Bound<'py, PyDict> = PyDict::new(py);
            if let Some(n) = &w.nargs {
                kwargs.set_item("nargs", PyList::new(py, n)?)?;
            }
            class("function", "WildFunction")?.call((w.name.clone(),), Some(&kwargs))?
        }
        Head::Wild(data) => {
            if !data.properties.is_empty() {
                return Err(PyTypeError::new_err("the properties of a wild are not converted"));
            }
            let exclude: Vec<Bound<'py, PyAny>> =
                data.exclude.iter().map(|x| to_python(py, x)).collect::<PyResult<_>>()?;
            let kw = kwargs(py, &data.symbol.given)?;
            kw.set_item("exclude", PyTuple::new(py, exclude)?)?;
            class("symbol", "Wild")?.call((data.symbol.name.clone(),), Some(&kw))?
        }
        Head::Add => rebuilt("Add", "add")?,
        Head::Mul => rebuilt("Mul", "mul")?,
        Head::Pow => rebuilt("Pow", "power")?,
        Head::Undefined(u) => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            let given: Vec<(Predicate, bool)> = u.assumptions.clone();
            let nargs: Bound<'py, PyAny> = match &u.nargs {
                None => py.None().into_bound(py),
                Some(n) => PyTuple::new(py, n.iter().copied())?.into_any(),
            };
            let function: Bound<'py, PyAny> =
                class("function", "Function")?.call((u.name.clone(), nargs), Some(&kwargs(py, &given)?))?;
            function.call1(PyTuple::new(py, items)?)?
        }
        Head::Tuple => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            class("containers", "Tuple")?.call1(PyTuple::new(py, items)?)?
        }
        Head::Dict => {
            let d: Bound<'py, PyDict> = PyDict::new(py);
            for (k, v) in sympy_extras_core::core::containers::items(e) {
                d.set_item(to_python(py, &k)?, to_python(py, &v)?)?;
            }
            class("containers", "Dict")?.call1((d,))?
        }
        Head::Lambda => {
            use sympy_extras_core::core::lambda as lm;
            let names: Vec<Bound<'py, PyAny>> = lm::variables(e)
                .iter()
                .map(|a| to_python(py, a))
                .collect::<PyResult<_>>()?;
            class("function", "Lambda")?.call1((PyTuple::new(py, names)?, to_python(py, lm::body(e))?))?
        }
        Head::AlgebraicNumber => {
            use sympy_extras_core::core::algebraic_number as an;
            let coeffs: Vec<Bound<'py, PyAny>> = an::coeffs(e)
                .iter()
                .map(|a| to_python(py, a))
                .collect::<PyResult<_>>()?;
            let alias: Bound<'py, PyAny> = match an::alias(e) {
                Some(a) => to_python(py, a)?,
                None => py.None().into_bound(py),
            };
            numbers
                .getattr("AlgebraicNumber")?
                .call1((to_python(py, an::root(e))?, coeffs, alias))?
        }
        Head::Series(c) => {
            use sympy_extras_core::core::basic::SeriesClass;
            let mut items: Vec<Bound<'py, PyAny>> =
                e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            let module: &str = if c.is_sequence() {
                "sympy_extras.series.sequences"
            } else if matches!(c, SeriesClass::FourierSeries | SeriesClass::FiniteFourierSeries) {
                "sympy_extras.series.fourier"
            } else {
                "sympy_extras.series.formal"
            };
            if *c == SeriesClass::RecursiveSeq {
                // the initial values are a sequence of expressions
                items[3] = items[3].getattr("args")?;
            }
            py.import(module)?.getattr(c.name())?.call1(PyTuple::new(py, items)?)?
        }
        Head::Derivative => rebuilt("Derivative", "function")?,
        Head::Subs => rebuilt("Subs", "function")?,
        Head::BooleanTrue => class("logic", "true")?,
        Head::BooleanFalse => class("logic", "false")?,
        Head::And | Head::Or | Head::Not | Head::Xor | Head::Implies | Head::Equivalent | Head::Ite => {
            rebuilt(e.class_name(), "logic")?
        }
        Head::Relational(op) => rebuilt(op.class_name(), "relational")?,
        Head::EmptySet | Head::UniversalSet | Head::Reals => {
            let name: &str = match e.head() {
                Head::EmptySet => "EmptySet",
                Head::UniversalSet => "UniversalSet",
                _ => "Reals",
            };
            py.import("sympy_extras.sets.sets")?.getattr(name)?
        }
        Head::Interval
        | Head::FiniteSet
        | Head::Union
        | Head::Intersection
        | Head::Complement
        | Head::Contains
        | Head::ProductSet
        | Head::PointSet => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.sets.sets")?
                .getattr(e.class_name())?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::AccumBounds => rebuilt("AccumBounds", "accumbounds")?,
        Head::Piecewise | Head::ExprCondPair => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            let name: &str = if matches!(e.head(), Head::Piecewise) {
                "Piecewise"
            } else {
                "ExprCondPair"
            };
            py.import("sympy_extras.functions.elementary.piecewise")?
                .getattr(name)?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Naturals | Head::Naturals0 | Head::Integers | Head::Rationals | Head::Complexes => py
            .import("sympy_extras.sets.fancysets")?
            .getattr(sympy_extras_core::sets::fancysets::set_name(e))?,
        Head::RootSum => {
            let (f, var, body, t) = sympy_extras_core::polys::rootoftools::parts(e);
            let lambda = py
                .import("sympy_extras.core.function")?
                .getattr("Lambda")?
                .call1((to_python(py, var)?, to_python(py, body)?))?;
            py.import("sympy_extras.polys.rootoftools")?
                .getattr("RootSum")?
                .call1((to_python(py, f)?, lambda, to_python(py, t)?))?
        }
        Head::TranscendentalRoot => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.solvers.isolation")?
                .getattr("TranscendentalRoot")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Sum | Head::Product => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            let name: &str = if matches!(e.head(), Head::Sum) {
                "Sum"
            } else {
                "Product"
            };
            py.import("sympy_extras.concrete.expr_with_limits")?
                .getattr(name)?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Integral => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.integrals.integral")?
                .getattr("Integral")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::IntegralByRanges => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.integrals.regions")?
                .getattr("IntegralByRanges")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::NonElementaryIntegral => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.integrals.risch.risch")?
                .getattr("NonElementaryIntegral")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Limit => {
            // (the direction is a symbol named as the side, or a number off the real axis)
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.core.limits")?
                .getattr("Limit")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Order => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.core.order")?
                .getattr("Order")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::ImageSet => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.sets.fancysets")?
                .getattr("ImageSet")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::ComplexRootOf(_) => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.polys.complexrootof")?
                .getattr("ComplexRootOf")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::SetOfSets => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.sets.sets")?
                .getattr("SetOfSets")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::PowerSet => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.sets.powerset")?
                .getattr("PowerSet")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Predicate(p) => {
            let assume = core_module(py, "assume")?;
            if p.defined {
                let keys = core_module(py, "ask")?.getattr("Q")?;
                match keys.getattr(p.name.as_str()) {
                    Ok(found) => found,
                    Err(_) => assume
                        .getattr("Predicate")?
                        .getattr("_known")?
                        .call1((p.name.as_str(), p.arity))?,
                }
            } else {
                assume.getattr("Predicate")?.call1((p.name.as_str(), p.arity))?
            }
        }
        Head::AppliedPredicate => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            core_module(py, "assume")?
                .getattr("AppliedPredicate")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::ForAll | Head::Exists => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.assumptions.quantifiers")?
                .getattr(e.class_name())?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Hyper => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.functions.special.hyper")?
                .getattr("Hyper")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::MeijerG | Head::FoxH => {
            let (first, second) = (&e.args()[0], &e.args()[1]);
            let mut items: Vec<Bound<'py, PyAny>> = Vec::new();
            for t in [
                &first.args()[0],
                &first.args()[1],
                &second.args()[0],
                &second.args()[1],
                &e.args()[2],
            ] {
                items.push(to_python(py, t)?);
            }
            let module: &str = if matches!(e.head(), Head::FoxH) {
                "foxh"
            } else {
                "hyper"
            };
            py.import(format!("sympy_extras.functions.special.{}", module))?
                .getattr(e.class_name())?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::ConditionSet => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.sets.conditionset")?
                .getattr("ConditionSet")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::IndexedRoot => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.polys.cad.indexedroot")?
                .getattr("IndexedRoot")?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Function(Function::Mod) => rebuilt("Mod", "mod")?,
        Head::Function(f @ (Function::KroneckerDelta | Function::LeviCivita)) => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            py.import("sympy_extras.functions.special.tensor_functions")?
                .getattr(f.class_name())?
                .call1(PyTuple::new(py, items)?)?
        }
        Head::Function(f) => {
            let items: Vec<Bound<'py, PyAny>> = e.args().iter().map(|a| to_python(py, a)).collect::<PyResult<_>>()?;
            if *f == Function::Coeff {
                // the class of series/formal.py, which does not evaluate
                return py
                    .import("sympy_extras.series.formal")?
                    .getattr("Coeff")?
                    .call1(PyTuple::new(py, items)?);
            }
            if *f == Function::QPochhammer {
                // the class of concrete/qhyper.py, which does not evaluate
                return py
                    .import("sympy_extras.concrete.qhyper")?
                    .getattr("QPochhammer")?
                    .call1(PyTuple::new(py, items)?);
            }
            let module: &str = match f {
                Function::Exp | Function::Log | Function::LambertW | Function::ExpPolar => "exponential",
                Function::Sin
                | Function::Cos
                | Function::Tan
                | Function::Cot
                | Function::Sec
                | Function::Csc
                | Function::Sinc => "trigonometric",
                Function::Max | Function::Min | Function::Rem => "miscellaneous",
                Function::Floor | Function::Ceiling | Function::Frac => "integers",
                Function::Catalan
                | Function::Fibonacci
                | Function::Lucas
                | Function::Harmonic
                | Function::Bernoulli
                | Function::Euler
                | Function::Bell
                | Function::Genocchi
                | Function::Partition
                | Function::Totient
                | Function::ReducedTotient
                | Function::DivisorSigma
                | Function::UDivisorSigma
                | Function::PrimeNu
                | Function::PrimeOmega
                | Function::Mobius
                | Function::PrimePi
                | Function::LegendreSymbol
                | Function::JacobiSymbol
                | Function::KroneckerSymbol
                | Function::Tribonacci
                | Function::Motzkin
                | Function::Andre => "numbers",
                Function::Beta | Function::BetaInc | Function::BetaIncRegularized => "beta_functions",
                Function::Erf
                | Function::Erfc
                | Function::Erfi
                | Function::Erfinv
                | Function::Erfcinv
                | Function::Erf2
                | Function::Erf2inv => "error_functions",
                Function::Expint
                | Function::Ei
                | Function::Si
                | Function::Ci
                | Function::Shi
                | Function::Chi
                | Function::LogIntegral
                | Function::OffsetLogIntegral
                | Function::FresnelS
                | Function::FresnelC
                | Function::Erfs
                | Function::Eis => "error_functions",
                f if sympy_extras_core::functions::special::tractable::is_tractable_helper(*f) => "_tractable",
                f if sympy_extras_core::functions::special::mb_common::is_mb_function(*f) => {
                    sympy_extras_core::functions::special::mb_common::module_of(*f)
                }
                Function::SingularityFunction => "singularity_functions",
                Function::Ynm | Function::Znm => "spherical_harmonics",
                Function::Legendre
                | Function::ChebyshevT
                | Function::ChebyshevU
                | Function::Hermite
                | Function::Laguerre
                | Function::AssocLaguerre
                | Function::Jacobi
                | Function::Gegenbauer
                | Function::AssocLegendre
                | Function::HermiteProb => "polynomials",
                Function::AppellF1 => "hyper",
                f if sympy_extras_core::functions::special::hyperrep::is_hyperrep(*f) => "hyperrep",
                f if sympy_extras_core::functions::special::bessel::is_bessel(*f)
                    || sympy_extras_core::functions::special::bessel::is_airy(*f)
                    || matches!(f, Function::MarcumQ | Function::AiryAis | Function::AiryBis) =>
                {
                    "bessel"
                }
                Function::EllipticK | Function::EllipticF | Function::EllipticE | Function::EllipticPi => {
                    "elliptic_integrals"
                }
                Function::MathieuS | Function::MathieuC | Function::MathieuSPrime | Function::MathieuCPrime => {
                    "mathieu_functions"
                }
                Function::DiracDelta | Function::Heaviside => "delta_functions",
                Function::Zeta
                | Function::DirichletEta
                | Function::PolyLog
                | Function::LerchPhi
                | Function::RiemannXi
                | Function::Stieltjes => "zeta_functions",
                Function::LowerGamma | Function::UpperGamma | Function::MultiGamma => "gamma_functions",
                Function::Gamma | Function::LogGamma | Function::PolyGamma | Function::DiGamma | Function::TriGamma => {
                    "gamma_functions"
                }
                Function::Factorial
                | Function::Binomial
                | Function::RisingFactorial
                | Function::FallingFactorial
                | Function::Subfactorial
                | Function::Factorial2 => "factorials",
                f if sympy_extras_core::functions::elementary::inverse::is_inverse_trigonometric(*f) => "trigonometric",
                f if sympy_extras_core::functions::elementary::inverse::is_inverse(*f) => "hyperbolic",
                Function::Sinh | Function::Cosh | Function::Tanh | Function::Coth | Function::Sech | Function::Csch => {
                    "hyperbolic"
                }
                _ => "complexes",
            };
            let package: &str = if matches!(f, Function::DiracDelta | Function::Heaviside)
                || sympy_extras_core::functions::special::gamma_functions::is_gamma_function(*f)
                || sympy_extras_core::functions::special::gamma_functions::is_incomplete_gamma(*f)
                || *f == Function::SingularityFunction
                || sympy_extras_core::functions::special::mb_common::is_mb_function(*f)
                || sympy_extras_core::functions::special::spherical_harmonics::is_spherical_harmonic(*f)
                || sympy_extras_core::functions::special::mathieu_functions::is_mathieu(*f)
                || sympy_extras_core::functions::special::polynomials::is_orthogonal(*f)
                || *f == Function::AppellF1
                || sympy_extras_core::functions::special::hyperrep::is_hyperrep(*f)
                || sympy_extras_core::functions::special::bessel::is_bessel(*f)
                || sympy_extras_core::functions::special::bessel::is_airy(*f)
                || matches!(f, Function::MarcumQ | Function::AiryAis | Function::AiryBis)
                || sympy_extras_core::functions::special::elliptic_integrals::is_elliptic(*f)
                || sympy_extras_core::functions::special::zeta_functions::is_zeta_function(*f)
                || sympy_extras_core::functions::special::beta_functions::is_beta_function(*f)
                || sympy_extras_core::functions::special::error_functions::is_error_function(*f)
                || sympy_extras_core::functions::special::error_functions::is_integral_function(*f)
                || matches!(f, Function::Erfs | Function::Eis)
                || sympy_extras_core::functions::special::tractable::is_tractable_helper(*f)
            {
                "special"
            } else if sympy_extras_core::functions::combinatorial::factorials::is_combinatorial(*f)
                || sympy_extras_core::functions::combinatorial::numbers::is_combinatorial_number(*f)
                || sympy_extras_core::functions::combinatorial::numbertheory::is_number_theoretic(*f)
            {
                "combinatorial"
            } else {
                "elementary"
            };
            py.import(format!("sympy_extras.functions.{}.{}", package, module))?
                .getattr(f.class_name())?
                .call1(PyTuple::new(py, items)?)?
        }
    })
}

/// The round trip `to_python(from_python(e))`.
#[pyfunction]
fn roundtrip<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| to_python(py, &from_python(e)?))
}

/// The facts of `facts_of`, as a dict of predicate names.
#[pyfunction]
fn facts<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let node: Basic = with_floats(|| from_python(e))?;
    let d: Bound<'py, PyDict> = PyDict::new(py);
    for (p, v) in facts_of(&node) {
        d.set_item(p.name(), *v)?;
    }
    Ok(d)
}

#[pyfunction(name = "is_number")]
fn is_number_py(e: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_number(&with_floats(|| from_python(e))?))
}

/// An exact rational of a binary float.
fn real_to_fraction<'py>(py: Python<'py>, x: &Real) -> PyResult<Bound<'py, PyAny>> {
    let repr = x.repr();
    let significand: Int = repr.significand().clone();
    let exponent: isize = repr.exponent();
    let value: Rat = if exponent >= 0 {
        Rat::from(significand * (Int::ONE << exponent as usize))
    } else {
        rat_from_parts(significand, Int::ONE << (-exponent) as usize)
    };
    py.import("fractions")?
        .getattr("Fraction")?
        .call1((out_int(py, value.numerator())?, out_int(py, &denom(&value))?))
}

/// `numeric_value(e, prec)` as `(re, im)` exact fractions of the binary
/// floats, or `None`.
#[pyfunction(name = "numeric_value")]
fn numeric_value_py<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, prec: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(z) = numeric_value(&with_floats(|| from_python(e))?, prec) else {
        return Ok(None);
    };
    let (re, im) = parts(&z);
    Ok(Some(
        PyTuple::new(py, [real_to_fraction(py, &re)?, real_to_fraction(py, &im)?])?.into_any(),
    ))
}

/// `a.compare(b)`.
#[pyfunction]
fn compare(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<i32> {
    with_floats(|| Ok(from_python(a)?.compare(&from_python(b)?)))
}

#[pyfunction]
fn count_nodes(e: &Bound<'_, PyAny>) -> PyResult<usize> {
    Ok(from_python(e)?.count_nodes())
}

/// The free symbols, in the order of the Rust set (sort them to compare).
#[pyfunction]
fn free_symbols<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let items: Vec<Bound<'py, PyAny>> = from_python(e)?
        .free_symbols()
        .iter()
        .map(|s| to_python(py, s))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.into_any())
}

/// Equality of the two Rust nodes (Python's structural `==`).
#[pyfunction]
fn equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
    with_floats(|| Ok(from_python(a)? == from_python(b)?))
}

/// The domain rule named by a symbol: `formula` (the default), `branch`, or
/// `NONE` for no rule.
fn domain_rule(
    name: Option<&Basic>,
) -> Result<Option<sympy_extras_core::solvers::domainrule::DomainRule>, sympy_extras_core::error::PolyError> {
    let name: Option<String> = name.map(|b| b.to_string());
    let rule: Option<&str> = match name.as_deref() {
        None => Some("formula"),
        Some("NONE") => None,
        Some(other) => Some(other),
    };
    sympy_extras_core::solvers::domainrule::check_domain_rule(rule)
}

fn nodes(args: &Bound<'_, PyTuple>) -> PyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    for a in args.iter() {
        result.push(from_python(&a)?);
    }
    Ok(result)
}

/// `add(*args)` of the Rust core.
#[pyfunction(signature = (*args))]
fn add<'py>(py: Python<'py>, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| to_python(py, &rust_core::add::add(&nodes(args)?).map_err(crate::convert::err)?))
}

/// `mul(*args)` of the Rust core.
#[pyfunction(signature = (*args))]
fn mul<'py>(py: Python<'py>, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| to_python(py, &rust_core::mul::mul(&nodes(args)?).map_err(crate::convert::err)?))
}

#[pyfunction]
fn pow<'py>(py: Python<'py>, b: &Bound<'py, PyAny>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::power::pow(&from_python(b)?, &from_python(e)?).map_err(crate::convert::err)?,
        )
    })
}

#[pyfunction]
fn sub<'py>(py: Python<'py>, a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::add::sub_operator(&from_python(a)?, &from_python(b)?).map_err(crate::convert::err)?,
        )
    })
}

#[pyfunction]
fn div<'py>(py: Python<'py>, a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::mul::div_operator(&from_python(a)?, &from_python(b)?).map_err(crate::convert::err)?,
        )
    })
}

#[pyfunction]
fn neg<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::mul::neg_operator(&from_python(a)?).map_err(crate::convert::err)?,
        )
    })
}

/// `str(e)` printed by the Rust core.
#[pyfunction]
fn sstr(e: &Bound<'_, PyAny>) -> PyResult<String> {
    with_floats(|| Ok(rust_core::printing::sstr(&from_python(e)?)))
}

/// `latex(e, **settings)` printed by the Rust core (the settings as a dict:
/// the strings, booleans and the float `long_frac_ratio` of the Python
/// `latex`).
#[pyfunction]
#[pyo3(signature = (e, settings=None))]
fn latex(e: &Bound<'_, PyAny>, settings: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<String> {
    let mut s = sympy_extras_core::printing::latex::LatexSettings::default();
    if let Some(d) = settings {
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            let text = |v: &Bound<'_, PyAny>| -> PyResult<Option<String>> {
                if v.is_none() {
                    Ok(None)
                } else {
                    Ok(Some(v.extract::<String>()?))
                }
            };
            match key.as_str() {
                "mode" => s.mode = v.extract()?,
                "fold_frac_powers" => s.fold_frac_powers = v.extract()?,
                "fold_func_brackets" => s.fold_func_brackets = v.extract()?,
                "fold_short_frac" => s.fold_short_frac = if v.is_none() { None } else { Some(v.extract()?) },
                "inv_trig_style" => s.inv_trig_style = v.extract()?,
                "itex" => s.itex = v.extract()?,
                "ln_notation" => s.ln_notation = v.extract()?,
                "long_frac_ratio" => s.long_frac_ratio = if v.is_none() { None } else { Some(v.extract()?) },
                "mul_symbol" => s.mul_symbol = text(&v)?,
                "order" => s.order = text(&v)?,
                "root_notation" => s.root_notation = v.extract()?,
                "imaginary_unit" => s.imaginary_unit = v.extract()?,
                "gothic_re_im" => s.gothic_re_im = v.extract()?,
                "decimal_separator" => s.decimal_separator = v.extract()?,
                "parenthesize_super" => s.parenthesize_super = v.extract()?,
                "diff_operator" => s.diff_operator = v.extract()?,
                "full_prec" => s.full_prec = v.extract()?,
                "min" => s.min = if v.is_none() { None } else { Some(v.extract()?) },
                "max" => s.max = if v.is_none() { None } else { Some(v.extract()?) },
                "mat_delim" => s.mat_delim = text(&v)?,
                "mat_str" => s.mat_str = text(&v)?,
                "symbol_names" => {
                    for (symbol, name) in v.downcast::<PyDict>()?.iter() {
                        s.symbol_names.insert(from_python(&symbol)?, name.extract()?);
                    }
                }
                other => {
                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                        "not ported: the LaTeX setting {}",
                        other
                    )))
                }
            }
        }
    }
    let value = with_floats(|| crate::core_extra::printable(e))?;
    sympy_extras_core::printing::values::latex_value(&value, s).map_err(crate::convert::err)
}

/// `pretty(e, **settings)` printed by the Rust core (the settings as a
/// dict: `use_unicode`, `wrap_line`, `num_columns`, `order`,
/// `root_notation`, `use_unicode_sqrt_char`, `imaginary_unit`).
#[pyfunction]
#[pyo3(signature = (e, settings=None))]
fn pretty(e: &Bound<'_, PyAny>, settings: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<String> {
    let mut s = sympy_extras_core::printing::pretty::engine::PrettySettings::default();
    if let Some(d) = settings {
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            match key.as_str() {
                "use_unicode" => s.use_unicode = v.extract()?,
                "wrap_line" => s.wrap_line = v.extract()?,
                "num_columns" => s.num_columns = if v.is_none() { None } else { Some(v.extract()?) },
                "order" => s.order = if v.is_none() { None } else { Some(v.extract()?) },
                "root_notation" => s.root_notation = v.extract()?,
                "use_unicode_sqrt_char" => s.use_unicode_sqrt_char = v.extract()?,
                "imaginary_unit" => s.imaginary_unit = v.extract()?,
                "full_prec" => s.full_prec = if v.is_none() { None } else { Some(v.extract()?) },
                other => {
                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                        "not ported: the pretty setting {}",
                        other
                    )))
                }
            }
        }
    }
    let value = with_floats(|| crate::core_extra::printable(e))?;
    sympy_extras_core::printing::values::pretty_value(&value, s).map_err(crate::convert::err)
}

#[pyfunction]
fn exp<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| to_python(py, &exponential::exp(&from_python(x)?).map_err(crate::convert::err)?))
}

#[pyfunction]
#[pyo3(signature = (x, base=None))]
fn log<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, base: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let value = match base {
            None => exponential::log(&from_python(x)?),
            Some(b) => exponential::log_base(&from_python(x)?, &from_python(b)?),
        };
        to_python(py, &value.map_err(crate::convert::err)?)
    })
}

fn pair<'py>(py: Python<'py>, value: PyResult<(Basic, Basic)>) -> PyResult<Bound<'py, PyTuple>> {
    let (a, b) = value?;
    PyTuple::new(py, [to_python(py, &a)?, to_python(py, &b)?])
}

#[pyfunction]
fn as_numer_denom<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    with_floats(|| {
        pair(
            py,
            rust_core::expr::as_numer_denom(&from_python(e)?).map_err(crate::convert::err),
        )
    })
}

#[pyfunction]
fn fraction<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    with_floats(|| {
        pair(
            py,
            sympy_extras_core::simplify::radsimp::fraction(&from_python(e)?).map_err(crate::convert::err),
        )
    })
}

#[pyfunction]
#[pyo3(signature = (e, deep=true))]
fn expand_mul<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, deep: bool) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::function::expand_mul(&from_python(e)?, deep).map_err(crate::convert::err)?,
        )
    })
}

#[pyfunction]
#[pyo3(signature = (e, deep=true))]
fn expand_multinomial<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, deep: bool) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::function::expand_multinomial(&from_python(e)?, deep).map_err(crate::convert::err)?,
        )
    })
}

/// A unary function whose argument may hold floats (`with_floats`).
macro_rules! unary_float {
    ($name:ident, $path:path) => {
        #[pyfunction]
        fn $name<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
            with_floats(|| to_python(py, &$path(&from_python(x)?).map_err(crate::convert::err)?))
        }
    };
}

unary_float!(re, complexes::re);
unary_float!(im, complexes::im);
unary_float!(conjugate, complexes::conjugate);
unary_float!(sign, complexes::sign);
unary_float!(abs_, complexes::abs_);
unary_float!(sin, trigonometric::sin);
unary_float!(cos, trigonometric::cos);
unary_float!(tan, trigonometric::tan);
unary_float!(cot, trigonometric::cot);
unary_float!(sec, trigonometric::sec);
unary_float!(csc, trigonometric::csc);
unary_float!(sinh, hyperbolic::sinh);
unary_float!(arg, sympy_extras_core::functions::elementary::argument::arg);

#[pyfunction]
fn atan2<'py>(py: Python<'py>, y: &Bound<'py, PyAny>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let value = sympy_extras_core::functions::elementary::argument::atan2(&from_python(y)?, &from_python(x)?);
        to_python(py, &value.map_err(crate::convert::err)?)
    })
}
unary_float!(asin, sympy_extras_core::functions::elementary::inverse::asin);
unary_float!(acos, sympy_extras_core::functions::elementary::inverse::acos);
unary_float!(atan, sympy_extras_core::functions::elementary::inverse::atan);
unary_float!(acot, sympy_extras_core::functions::elementary::inverse::acot);
unary_float!(asec, sympy_extras_core::functions::elementary::inverse::asec);
unary_float!(acsc, sympy_extras_core::functions::elementary::inverse::acsc);
unary_float!(asinh, sympy_extras_core::functions::elementary::inverse::asinh);
unary_float!(floor, sympy_extras_core::functions::elementary::integers::floor);

/// `dirac_delta(x, k)` (`k` omitted: one argument).
#[pyfunction]
#[pyo3(signature = (x, k=None))]
fn dirac_delta<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    k: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let k: Option<Basic> = k.as_ref().map(from_python).transpose()?;
        let value = sympy_extras_core::functions::special::delta_functions::dirac_delta(&from_python(x)?, k.as_ref())
            .map_err(crate::convert::err)?;
        to_python(py, &value)
    })
}

/// `heaviside(x, H0)` (`H0` omitted: 1/2).
#[pyfunction]
#[pyo3(signature = (x, h0=None))]
fn heaviside<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    h0: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let h0: Option<Basic> = h0.as_ref().map(from_python).transpose()?;
        let value = sympy_extras_core::functions::special::delta_functions::heaviside(&from_python(x)?, h0.as_ref())
            .map_err(crate::convert::err)?;
        to_python(py, &value)
    })
}
unary_float!(ceiling, sympy_extras_core::functions::elementary::integers::ceiling);
unary_float!(frac, sympy_extras_core::functions::elementary::integers::frac);
unary_float!(acosh, sympy_extras_core::functions::elementary::inverse::acosh);
unary_float!(atanh, sympy_extras_core::functions::elementary::inverse::atanh);
unary_float!(acoth, sympy_extras_core::functions::elementary::inverse::acoth);
unary_float!(asech, sympy_extras_core::functions::elementary::inverse::asech);
unary_float!(acsch, sympy_extras_core::functions::elementary::inverse::acsch);

unary_float!(cosh, hyperbolic::cosh);
unary_float!(tanh, hyperbolic::tanh);
unary_float!(coth, hyperbolic::coth);
unary_float!(sech, hyperbolic::sech);
unary_float!(csch, hyperbolic::csch);

#[pyfunction]
fn as_real_imag<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    with_floats(|| {
        pair(
            py,
            complexes::real_imag_parts(&from_python(e)?).map_err(crate::convert::err),
        )
    })
}

fn terms_to_py<'py, K: crate::convert::Bridge>(
    py: Python<'py>,
    k: &K,
    terms: &sympy_extras_core::polys::rings::Terms<K::Elem>,
) -> PyResult<Bound<'py, PyDict>> {
    let d: Bound<'py, PyDict> = PyDict::new(py);
    for (m, c) in terms {
        d.set_item(PyTuple::new(py, m.iter().copied())?, k.to_py(py, c)?)?;
    }
    Ok(d)
}

fn terms_from_py<K: crate::convert::Bridge>(
    k: &K,
    d: &Bound<'_, PyDict>,
) -> PyResult<sympy_extras_core::polys::rings::Terms<K::Elem>> {
    let mut terms = sympy_extras_core::polys::rings::Terms::new();
    for (m, c) in d.iter() {
        let monomial: Vec<u32> = m.extract()?;
        terms.insert(monomial, k.extract(&c)?);
    }
    Ok(terms)
}

/// `polyutils.dict_from_expr` over `ZZ`, `QQ`, `ZZ_I`, `QQ_I` or `GF(p)`
/// (the domain given by its name, or by the prime `p`).
#[pyfunction]
fn dict_from_expr<'py>(
    py: Python<'py>,
    expr: &Bound<'py, PyAny>,
    gens: Vec<String>,
    domain: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::polys::domains as d;
    use sympy_extras_core::polys::polyutils::dict_from_expr as convert;
    let e: Basic = from_python(expr)?;
    let e_ = crate::convert::err;
    if let Ok(p) = domain.extract::<u64>() {
        let k = d::finitefield::FiniteField::new(p).map_err(crate::convert::err)?;
        return terms_to_py(py, &k, &convert(&e, &gens, &k).map_err(e_)?);
    }
    let name: String = domain.extract()?;
    match name.as_str() {
        "ZZ" => terms_to_py(
            py,
            &d::integerring::ZZ,
            &convert(&e, &gens, &d::integerring::ZZ).map_err(e_)?,
        ),
        "QQ" => terms_to_py(
            py,
            &d::rationalfield::QQ,
            &convert(&e, &gens, &d::rationalfield::QQ).map_err(e_)?,
        ),
        "ZZ_I" => {
            let k = d::gaussiandomains::GaussianIntegerRing;
            terms_to_py(py, &k, &convert(&e, &gens, &k).map_err(e_)?)
        }
        "QQ_I" => {
            let k = d::gaussiandomains::GaussianRationalField;
            terms_to_py(py, &k, &convert(&e, &gens, &k).map_err(e_)?)
        }
        other => Err(PyTypeError::new_err(format!("no domain {}", other))),
    }
}

/// `polyutils.expr_from_dict` over the same domains.
#[pyfunction]
fn expr_from_dict<'py>(
    py: Python<'py>,
    terms: &Bound<'py, PyDict>,
    gens: Vec<String>,
    domain: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::polys::domains as d;
    use sympy_extras_core::polys::polyutils::expr_from_dict as convert;
    let e_ = crate::convert::err;
    let result: Basic = if let Ok(p) = domain.extract::<u64>() {
        let k = d::finitefield::FiniteField::new(p).map_err(crate::convert::err)?;
        convert(&terms_from_py(&k, terms)?, &gens, &k).map_err(e_)?
    } else {
        let name: String = domain.extract()?;
        match name.as_str() {
            "ZZ" => convert(&terms_from_py(&d::integerring::ZZ, terms)?, &gens, &d::integerring::ZZ).map_err(e_)?,
            "QQ" => convert(
                &terms_from_py(&d::rationalfield::QQ, terms)?,
                &gens,
                &d::rationalfield::QQ,
            )
            .map_err(e_)?,
            "ZZ_I" => {
                let k = d::gaussiandomains::GaussianIntegerRing;
                convert(&terms_from_py(&k, terms)?, &gens, &k).map_err(e_)?
            }
            "QQ_I" => {
                let k = d::gaussiandomains::GaussianRationalField;
                convert(&terms_from_py(&k, terms)?, &gens, &k).map_err(e_)?
            }
            other => return Err(PyTypeError::new_err(format!("no domain {}", other))),
        }
    };
    to_python(py, &result)
}

#[pyfunction]
#[pyo3(signature = (e, isprimitive=false, clear=true, fraction=true))]
fn gcd_terms<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    isprimitive: bool,
    clear: bool,
    fraction: bool,
) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let value = rust_core::exprtools::gcd_terms(&from_python(e)?, isprimitive, clear, fraction);
        to_python(py, &value.map_err(crate::convert::err)?)
    })
}

#[pyfunction]
#[pyo3(signature = (e, radical=false, clear=false, fraction=false, sign=true))]
fn factor_terms<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    radical: bool,
    clear: bool,
    fraction: bool,
    sign: bool,
) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let value = rust_core::exprtools::factor_terms(&from_python(e)?, radical, clear, fraction, sign);
        to_python(py, &value.map_err(crate::convert::err)?)
    })
}

#[pyfunction]
#[pyo3(signature = (e, radical=false, clear=true))]
fn as_content_primitive<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    radical: bool,
    clear: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    with_floats(|| {
        pair(
            py,
            rust_core::exprtools::as_content_primitive(&from_python(e)?, radical, clear).map_err(crate::convert::err),
        )
    })
}

#[pyfunction]
fn decompose_power<'py>(py: Python<'py>, e: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, i64)> {
    let (b, n) = rust_core::exprtools::decompose_power(&from_python(e)?).map_err(crate::convert::err)?;
    Ok((to_python(py, &b)?, n))
}

#[pyfunction]
#[pyo3(signature = (e, deep=false, fraction=true))]
fn together<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, deep: bool, fraction: bool) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        let value = sympy_extras_core::polys::rationaltools::together(&from_python(e)?, deep, fraction);
        to_python(py, &value.map_err(crate::convert::err)?)
    })
}

/// `diff(e, *spec)`: symbols, a symbol and a count, or `(symbol, n)`.
#[pyfunction(signature = (e, *spec))]
fn diff<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, spec: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| diff_inner(py, e, spec))
}

fn diff_inner<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, spec: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    let order = |n: &Bound<'py, PyAny>| -> PyResult<Basic> {
        match n.extract::<i64>() {
            Ok(n) => Ok(Basic::int(n)),
            Err(_) => from_python(n),
        }
    };
    let mut orders: Vec<(Basic, Basic)> = Vec::new();
    for item in spec.iter() {
        if let Ok(n) = item.extract::<u64>() {
            let Some(last) = orders.last_mut() else {
                return Err(PyTypeError::new_err("a count must follow a symbol"));
            };
            last.1 = Basic::int(n as i64);
        } else if let Ok(t) = item.downcast::<PyTuple>() {
            orders.push((from_python(&t.get_item(0)?)?, order(&t.get_item(1)?)?));
        } else {
            orders.push((from_python(&item)?, Basic::one()));
        }
    }
    to_python(
        py,
        &rust_core::function::diff_orders(&from_python(e)?, &orders).map_err(crate::convert::err)?,
    )
}

/// `e.subs(old, new)`, `e.subs([(old, new), ...])` or `e.subs({old: new})`.
#[pyfunction(signature = (e, *args))]
fn subs<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| subs_inner(py, e, args))
}

fn subs_inner<'py>(py: Python<'py>, e: &Bound<'py, PyAny>, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::core::subs as s;
    let expr: Basic = from_python(e)?;
    let result = if args.len() == 2 {
        s::subs(
            &expr,
            &from_python(&args.get_item(0)?)?,
            &from_python(&args.get_item(1)?)?,
        )
    } else if args.len() == 1 {
        let rules: Bound<'py, PyAny> = args.get_item(0)?;
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        if let Ok(d) = rules.downcast::<PyDict>() {
            for (k, v) in d.iter() {
                pairs.push((from_python(&k)?, from_python(&v)?));
            }
            s::subs_mapping(&expr, &pairs)
        } else {
            for item in rules.try_iter()? {
                let item = item?;
                pairs.push((from_python(&item.get_item(0)?)?, from_python(&item.get_item(1)?)?));
            }
            s::subs_pairs(&expr, &pairs)
        }
    } else {
        return Err(PyTypeError::new_err("subs takes (old, new), a mapping or pairs"));
    };
    to_python(py, &result.map_err(crate::convert::err)?)
}

fn expressions(items: &Bound<'_, PyAny>) -> PyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    for item in items.try_iter()? {
        result.push(from_python(&item?)?);
    }
    Ok(result)
}

fn expression_list<'py>(py: Python<'py>, items: &[Basic]) -> PyResult<Bound<'py, PyList>> {
    let converted: Vec<Bound<'py, PyAny>> = items.iter().map(|e| to_python(py, e)).collect::<PyResult<_>>()?;
    PyList::new(py, converted)
}

/// `linsolve.solve_linear_unique`.
#[pyfunction]
fn solve_linear_unique<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
    unknowns: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    use sympy_extras_core::solvers::linsolve as l;
    let found =
        l::solve_linear_unique(&expressions(equations)?, &expressions(unknowns)?).map_err(crate::convert::err)?;
    found.map(|values| expression_list(py, &values)).transpose()
}

/// `linsolve.linear_root`.
#[pyfunction]
fn linear_root<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    use sympy_extras_core::solvers::linsolve as l;
    let found = l::linear_root(&from_python(e)?, &from_python(v)?).map_err(crate::convert::err)?;
    found.map(|root| to_python(py, &root)).transpose()
}

/// `linsolve.solve_one`.
#[pyfunction]
fn solve_one<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    use sympy_extras_core::solvers::linsolve as l;
    let found = l::solve_one(&from_python(e)?, &from_python(v)?).map_err(crate::convert::err)?;
    found.map(|roots| expression_list(py, &roots)).transpose()
}

/// `linsolve.numeric_linear_solution`.
#[pyfunction]
fn numeric_linear_solution<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    use sympy_extras_core::solvers::linsolve as l;
    let found = l::numeric_linear_solution(&expressions(equations)?).map_err(crate::convert::err)?;
    let Some(pairs) = found else {
        return Ok(None);
    };
    let d: Bound<'py, PyDict> = PyDict::new(py);
    for (k, v) in pairs {
        d.set_item(to_python(py, &k)?, to_python(py, &v)?)?;
    }
    Ok(Some(d))
}

/// An equation as an expression: `lhs - rhs` of an `Equality`.
fn equation(ob: &Bound<'_, PyAny>) -> PyResult<Basic> {
    let class: String = ob.get_type().name()?.to_string();
    if class == "Equality" || class == "Eq" {
        return from_python(&ob.getattr("lhs")?.call_method1("__sub__", (ob.getattr("rhs")?,))?);
    }
    from_python(ob)
}

fn differential_ring(
    functions: &Bound<'_, PyAny>,
    variables: Option<&Bound<'_, PyAny>>,
    ranking: Option<&Bound<'_, PyAny>>,
    parameters: &Bound<'_, PyAny>,
) -> PyResult<sympy_extras_core::polys::differential::ring::DifferentialRing> {
    let functions: Vec<Basic> = expressions(functions)?;
    let variables: Option<Vec<Basic>> = variables.map(expressions).transpose()?;
    let ranking: Option<Vec<Vec<Basic>>> = match ranking {
        None => None,
        Some(r) => {
            let mut blocks: Vec<Vec<Basic>> = Vec::new();
            for block in r.try_iter()? {
                blocks.push(expressions(&block?)?);
            }
            Some(blocks)
        }
    };
    sympy_extras_core::polys::differential::ring::DifferentialRing::new(
        &functions,
        variables.as_deref(),
        ranking.as_deref(),
        &expressions(parameters)?,
    )
    .map_err(crate::convert::err)
}

fn jet_monomial<'py>(py: Python<'py>, m: &[((i64, Vec<u32>), u32)]) -> PyResult<Bound<'py, PyTuple>> {
    let mut items: Vec<Bound<'py, PyTuple>> = Vec::new();
    for ((a, j), e) in m {
        let jet: Bound<'py, PyTuple> = PyTuple::new(
            py,
            [
                a.into_pyobject(py)?.into_any(),
                PyTuple::new(py, j.iter().copied())?.into_any(),
            ],
        )?;
        items.push(PyTuple::new(py, [jet.into_any(), e.into_pyobject(py)?.into_any()])?);
    }
    PyTuple::new(py, items)
}

/// `DifferentialRing(functions, variables, ranking, parameters).terms(eq)`
/// as `[(monomial, coefficient expression)]`.
#[pyfunction]
#[pyo3(signature = (functions, eq, variables=None, ranking=None, parameters=None))]
fn differential_terms<'py>(
    py: Python<'py>,
    functions: &Bound<'py, PyAny>,
    eq: &Bound<'py, PyAny>,
    variables: Option<&Bound<'py, PyAny>>,
    ranking: Option<&Bound<'py, PyAny>>,
    parameters: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let empty = PyTuple::empty(py).into_any();
    let ring = differential_ring(functions, variables, ranking, parameters.unwrap_or(&empty))?;
    let terms = ring.terms(&equation(eq)?).map_err(crate::convert::err)?;
    let mut items: Vec<Bound<'py, PyTuple>> = Vec::new();
    for (m, c) in terms.iter() {
        let c_expr: Basic = ring.coefficient_expr(c).map_err(crate::convert::err)?;
        items.push(PyTuple::new(
            py,
            [jet_monomial(py, m)?.into_any(), to_python(py, &c_expr)?],
        )?);
    }
    PyList::new(py, items)
}

/// `...integral(ring.terms(eq))` as `[(monomial, integer coefficient expression)]`.
#[pyfunction]
#[pyo3(signature = (functions, eq, variables=None, ranking=None, parameters=None))]
fn differential_integral<'py>(
    py: Python<'py>,
    functions: &Bound<'py, PyAny>,
    eq: &Bound<'py, PyAny>,
    variables: Option<&Bound<'py, PyAny>>,
    ranking: Option<&Bound<'py, PyAny>>,
    parameters: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let empty = PyTuple::empty(py).into_any();
    let ring = differential_ring(functions, variables, ranking, parameters.unwrap_or(&empty))?;
    let terms = ring.integral(&ring.terms(&equation(eq)?).map_err(crate::convert::err)?);
    let mut items: Vec<Bound<'py, PyTuple>> = Vec::new();
    for (m, c) in terms.iter() {
        let c_expr: Basic = ring.integer_expr(c, None).map_err(crate::convert::err)?;
        items.push(PyTuple::new(
            py,
            [jet_monomial(py, m)?.into_any(), to_python(py, &c_expr)?],
        )?);
    }
    PyList::new(py, items)
}

/// `...leader(eq)` and the expression of the terms (`from_terms`).
#[pyfunction]
#[pyo3(signature = (functions, eq, variables=None, ranking=None, parameters=None))]
fn differential_leader<'py>(
    py: Python<'py>,
    functions: &Bound<'py, PyAny>,
    eq: &Bound<'py, PyAny>,
    variables: Option<&Bound<'py, PyAny>>,
    ranking: Option<&Bound<'py, PyAny>>,
    parameters: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let empty = PyTuple::empty(py).into_any();
    let ring = differential_ring(functions, variables, ranking, parameters.unwrap_or(&empty))?;
    let e: Basic = equation(eq)?;
    let leader: Basic = ring.leader(&e).map_err(crate::convert::err)?;
    let back: Basic = ring
        .from_terms(&ring.terms(&e).map_err(crate::convert::err)?)
        .map_err(crate::convert::err)?;
    Ok((to_python(py, &leader)?, to_python(py, &back)?))
}

/// The operations of `DifferentialPolynomial.from_expr(ring, eq)` as a
/// dict of expressions: `to_expr`, `leader`, `degree`, `initial`,
/// `separant`, `derivative_<i>`, and the pseudo-, partial and full
/// remainders by the polynomials of `chain` (whose leaders must differ).
#[pyfunction]
#[pyo3(signature = (functions, eq, chain, variables=None, ranking=None, parameters=None))]
fn differential_polynomial_ops<'py>(
    py: Python<'py>,
    functions: &Bound<'py, PyAny>,
    eq: &Bound<'py, PyAny>,
    chain: &Bound<'py, PyAny>,
    variables: Option<&Bound<'py, PyAny>>,
    ranking: Option<&Bound<'py, PyAny>>,
    parameters: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::polys::differential::polynomial::DifferentialPolynomial as P;
    let e_ = crate::convert::err;
    let empty = PyTuple::empty(py).into_any();
    let ring = std::rc::Rc::new(differential_ring(
        functions,
        variables,
        ranking,
        parameters.unwrap_or(&empty),
    )?);
    let p: P = P::from_expr(ring.clone(), &equation(eq)?).map_err(e_)?;
    let mut members: Vec<P> = Vec::new();
    for c in chain.try_iter()? {
        members.push(P::from_expr(ring.clone(), &equation(&c?)?).map_err(e_)?);
    }
    let d: Bound<'py, PyDict> = PyDict::new(py);
    d.set_item("to_expr", to_python(py, &p.to_expr().map_err(e_)?)?)?;
    if !p.is_ground() {
        d.set_item("leader", to_python(py, &p.leader_expr().map_err(e_)?)?)?;
        d.set_item("degree", p.degree().map_err(e_)?)?;
        d.set_item(
            "initial",
            to_python(py, &p.initial().map_err(e_)?.to_expr().map_err(e_)?)?,
        )?;
        d.set_item(
            "separant",
            to_python(py, &p.separant().map_err(e_)?.to_expr().map_err(e_)?)?,
        )?;
    }
    for i in 0..ring.n() {
        d.set_item(
            format!("derivative_{}", i),
            to_python(py, &p.derivative(i).to_expr().map_err(e_)?)?,
        )?;
    }
    if let Some(first) = members.first() {
        if !first.is_ground() {
            let jet = first.leader().map_err(e_)?;
            d.set_item(
                "pseudo_remainder",
                to_python(py, &p.pseudo_remainder(first, &jet).to_expr().map_err(e_)?)?,
            )?;
        }
    }
    if members.iter().all(|m| !m.is_ground()) && !members.is_empty() {
        d.set_item(
            "partial_remainder",
            to_python(py, &p.partial_remainder(&members).map_err(e_)?.to_expr().map_err(e_)?)?,
        )?;
        d.set_item(
            "remainder",
            to_python(py, &p.remainder(&members).map_err(e_)?.to_expr().map_err(e_)?)?,
        )?;
    }
    Ok(d)
}

/// The queries of `janet_basis(equations, functions, variables, ranking)`
/// as a dict: `equations`, `leaders`, `multiplicative_variables`,
/// `is_consistent`, and for a consistent basis `dimension`,
/// `hilbert_function` (orders up to `order`), `hilbert_series` (in `t`),
/// `hilbert_polynomial` (in `s`), `parametric_derivatives`, `reduce` and
/// `contains` of the `probes`, `series_solution` (absent when it needs the
/// hints of `expand` which are not ported).
#[pyfunction]
#[pyo3(signature = (equations, functions, t, s, probes, order, variables=None, ranking=None))]
#[allow(clippy::too_many_arguments)]
fn janet_basis_ops<'py>(
    py: Python<'py>,
    equations: &Bound<'py, PyAny>,
    functions: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    s: &Bound<'py, PyAny>,
    probes: &Bound<'py, PyAny>,
    order: u32,
    variables: Option<&Bound<'py, PyAny>>,
    ranking: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::polys::differential::janet::janet_basis;
    let e_ = crate::convert::err;
    let mut eqs: Vec<Basic> = Vec::new();
    for e in equations.try_iter()? {
        eqs.push(equation(&e?)?);
    }
    let variables: Option<Vec<Basic>> = variables.map(expressions).transpose()?;
    let ranking: Option<Vec<Vec<Basic>>> = match ranking {
        None => None,
        Some(r) => {
            let mut blocks: Vec<Vec<Basic>> = Vec::new();
            for block in r.try_iter()? {
                blocks.push(expressions(&block?)?);
            }
            Some(blocks)
        }
    };
    let basis = janet_basis(&eqs, &expressions(functions)?, variables.as_deref(), ranking.as_deref()).map_err(e_)?;
    let d: Bound<'py, PyDict> = PyDict::new(py);
    d.set_item("equations", expression_list(py, &basis.equations().map_err(e_)?)?)?;
    d.set_item("leaders", expression_list(py, &basis.leaders())?)?;
    let mv: Vec<Bound<'py, PyTuple>> = basis
        .multiplicative_variables()
        .iter()
        .map(|vs| PyTuple::new(py, vs.iter().map(|v| to_python(py, v)).collect::<PyResult<Vec<_>>>()?))
        .collect::<PyResult<_>>()?;
    d.set_item("multiplicative_variables", PyList::new(py, mv)?)?;
    d.set_item("is_consistent", basis.is_consistent())?;
    if basis.is_consistent() {
        d.set_item("dimension", to_python(py, &basis.dimension().map_err(e_)?)?)?;
        let mut hf: Vec<Bound<'py, PyAny>> = Vec::new();
        for q in 0..=order {
            hf.push(crate::convert::out_int(py, &basis.hilbert_function(q).map_err(e_)?)?);
        }
        d.set_item("hilbert_function", PyList::new(py, hf)?)?;
        d.set_item(
            "hilbert_series",
            to_python(py, &basis.hilbert_series(&from_python(t)?).map_err(e_)?)?,
        )?;
        d.set_item(
            "hilbert_polynomial",
            to_python(py, &basis.hilbert_polynomial(&from_python(s)?).map_err(e_)?)?,
        )?;
        d.set_item(
            "parametric_derivatives",
            expression_list(py, &basis.parametric_derivatives(order).map_err(e_)?)?,
        )?;
        let mut reduced: Vec<Basic> = Vec::new();
        let mut contained: Vec<bool> = Vec::new();
        for p in probes.try_iter()? {
            let p: Basic = equation(&p?)?;
            reduced.push(basis.reduce(&p).map_err(e_)?);
            contained.push(basis.contains(&p).map_err(e_)?);
        }
        d.set_item("reduce", expression_list(py, &reduced)?)?;
        d.set_item("contains", contained)?;
        match basis.series_solution(order, None, "C") {
            Ok(series) => {
                let out: Bound<'py, PyDict> = PyDict::new(py);
                for (f, e) in series {
                    out.set_item(to_python(py, &f)?, to_python(py, &e)?)?;
                }
                d.set_item("series_solution", out)?;
            }
            Err(sympy_extras_core::error::PolyError::NotImplemented(_)) => {}
            Err(sympy_extras_core::error::PolyError::Value(message)) => d.set_item("series_solution_error", message)?,
            Err(other) => return Err(e_(other)),
        }
    }
    Ok(d)
}

/// `functionfields.integral_basis(F, x, y)`.
#[pyfunction]
fn integral_basis<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    use sympy_extras_core::polys::functionfields::integral_basis as basis;
    let found = basis(&from_python(f)?, &from_python(x)?, &from_python(y)?).map_err(crate::convert::err)?;
    expression_list(py, &found)
}

/// The bases of `function_field(F, x, y, QQ)` as expressions:
/// `(integral, local at infinity, normal, pole orders of the normal one)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn function_field_bases<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>, Bound<'py, PyList>, Vec<i64>)> {
    use sympy_extras_core::polys::domains::rationalfield::QQ;
    use sympy_extras_core::polys::functionfields::function_field;
    let e_ = crate::convert::err;
    let field = function_field(&from_python(f)?, &from_python(x)?, &from_python(y)?, QQ).map_err(e_)?;
    let shown = |basis: &[sympy_extras_core::polys::functionfields::Element<_>]| -> PyResult<Vec<Basic>> {
        basis.iter().map(|w| field.as_expr(w).map_err(e_)).collect()
    };
    let integral = shown(&field.integral_basis().map_err(e_)?)?;
    let local = shown(&field.local_basis_at_infinity().map_err(e_)?)?;
    let normal_basis = field.normal_basis().map_err(e_)?;
    let normal = shown(&normal_basis)?;
    let orders = field.pole_orders_at_infinity(&normal_basis).map_err(e_)?;
    Ok((
        expression_list(py, &integral)?,
        expression_list(py, &local)?,
        expression_list(py, &normal)?,
        orders,
    ))
}

fn pisigma_report<'py, Cs: sympy_extras_core::concrete::pisigma::Constants>(
    py: Python<'py>,
    base: sympy_extras_core::concrete::pisigma::PiSigmaField<Cs>,
    extensions: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    fs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::concrete::pisigma::{Kind, PiSigmaElement};
    let e_ = crate::convert::err;
    let mut field = base;
    for item in extensions.try_iter()? {
        let item = item?;
        let kind: String = item.get_item(0)?.extract()?;
        let symbol: Basic = from_python(&item.get_item(1)?)?;
        let value: PiSigmaElement = field.from_expr(&from_python(&item.get_item(2)?)?).map_err(e_)?;
        // the sequence when the Rust core has its functions, else the generator itself
        let sequence: Basic = from_python(&item.get_item(3)?).unwrap_or_else(|_| symbol.clone());
        let kind = if kind == "pi" { Kind::Pi } else { Kind::Sigma };
        field = field
            .extend(kind, &value, &sequence, None, Some(&symbol))
            .map_err(e_)?
            .0;
    }
    let shown = |f: &PiSigmaElement| field.to_expr(f, false, false).map_err(e_);
    let a: PiSigmaElement = field.from_expr(&from_python(a)?).map_err(e_)?;
    let mut elements: Vec<PiSigmaElement> = Vec::new();
    for f in fs.try_iter()? {
        elements.push(field.from_expr(&from_python(&f?)?).map_err(e_)?);
    }
    let d: Bound<'py, PyDict> = PyDict::new(py);
    let mut shifted: Vec<Basic> = Vec::new();
    let mut levels: Vec<i64> = Vec::new();
    let mut telescoped: Vec<Option<Bound<'py, PyAny>>> = Vec::new();
    for f in &elements {
        shifted.push(shown(&field.sigma(f, 1).map_err(e_)?)?);
        shifted.push(shown(&field.sigma(f, -2).map_err(e_)?)?);
        levels.push(field.level_of(f));
        telescoped.push(match field.telescope(f).map_err(e_)? {
            Some(g) => Some(to_python(py, &shown(&g)?)?),
            None => None,
        });
    }
    d.set_item("sigma", expression_list(py, &shifted)?)?;
    d.set_item("level_of", levels)?;
    d.set_item("telescope", telescoped)?;
    // the nesting depths of sums, and (g, h) with f = sigma(g) - g + h by the reduction at the top
    d.set_item(
        "sum_depth",
        elements.iter().map(|f| field.sum_depth(f)).collect::<Vec<usize>>(),
    )?;
    let mut reduced: Vec<Option<Bound<'py, PyList>>> = Vec::new();
    for f in &elements {
        reduced.push(match field.reduce(f, None).map_err(e_)? {
            Some((g, h)) => Some(expression_list(py, &[shown(&g)?, shown(&h)?])?),
            None => None,
        });
    }
    d.set_item("reduce", reduced)?;
    match field.solve(&a, &elements, None).map_err(e_)? {
        None => d.set_item("solve", py.None())?,
        Some(sols) => {
            let mut out: Vec<Bound<'py, PyTuple>> = Vec::new();
            for (c, g) in sols {
                let mut constants: Vec<Basic> = Vec::new();
                for ci in &c {
                    constants.push(field.constant_to_expr(ci).map_err(e_)?);
                }
                out.push(PyTuple::new(
                    py,
                    [expression_list(py, &constants)?.into_any(), to_python(py, &shown(&g)?)?],
                )?);
            }
            d.set_item("solve", PyList::new(py, out)?)?;
        }
    }
    Ok(d)
}

/// The ΠΣ-field over `QQ(params)` (`QQ` without parameters) with the
/// `extensions` `(kind, symbol, value, sequence)` as built in Python, and
/// for the elements `fs`: their shifts by `1` and `-2`, levels, telescoped
/// sums, and the basis of `solve(a, fs)` (all with `substitute=False`).
#[pyfunction]
fn pisigma_report_ops<'py>(
    py: Python<'py>,
    k: &Bound<'py, PyAny>,
    params: &Bound<'py, PyAny>,
    extensions: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    fs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::concrete::pisigma::{parametric_pisigma_field, rational_pisigma_field};
    let e_ = crate::convert::err;
    let k: Basic = from_python(k)?;
    let params: Vec<Basic> = expressions(params)?;
    if params.is_empty() {
        pisigma_report(py, rational_pisigma_field(&k).map_err(e_)?, extensions, a, fs)
    } else {
        pisigma_report(
            py,
            parametric_pisigma_field(&k, &params).map_err(e_)?,
            extensions,
            a,
            fs,
        )
    }
}

/// `expand(e, deep, mul, multinomial, power_base, power_exp, log, force)`.
#[pyfunction]
#[pyo3(signature = (e, deep=true, mul=true, multinomial=true, power_base=true, power_exp=true, log=true, force=false, complex=false, trig=false, func=false))]
#[allow(clippy::too_many_arguments)]
fn expand<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    deep: bool,
    mul: bool,
    multinomial: bool,
    power_base: bool,
    power_exp: bool,
    log: bool,
    force: bool,
    complex: bool,
    trig: bool,
    func: bool,
) -> PyResult<Bound<'py, PyAny>> {
    use rust_core::function::{expand_with, Hints};
    let hints = Hints {
        mul,
        multinomial,
        power_base,
        power_exp,
        log,
        force,
        complex,
        trig,
        func,
    };
    with_floats(|| {
        to_python(
            py,
            &expand_with(&from_python(e)?, deep, hints).map_err(crate::convert::err)?,
        )
    })
}

/// The option `extension`: a `Tuple` of numbers, `true` for the numbers of the
/// coefficients, none otherwise.
fn extension_of(e: Option<&Basic>) -> sympy_extras_core::polys::polytools::Extension {
    use sympy_extras_core::polys::polytools::Extension;
    match e.map(|e| (e.head(), e)) {
        Some((Head::Tuple, e)) => Extension::Numbers(e.args().to_vec()),
        Some((Head::BooleanTrue, _)) => Extension::Automatic,
        _ => Extension::None,
    }
}

/// The operations of `Poly(e, *gens)` and `Poly(other, *gens)` as
/// strings (`str` of each result, or the error).
///
/// With `extension` (a `Tuple` of numbers or `true`) both polynomials are over the
/// number field.
#[pyfunction]
#[pyo3(signature = (e, other, gens, extension=None))]
fn poly_report<'py>(
    py: Python<'py>,
    e: &Bound<'py, PyAny>,
    other: &Bound<'py, PyAny>,
    gens: Vec<Bound<'py, PyAny>>,
    extension: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::polys::polytools::Poly;
    let extension = extension_of(extension.as_ref().map(from_python).transpose()?.as_ref());
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let (e, other) = (from_python(e)?, from_python(other)?);
    let out = PyDict::new(py);
    let shown = |r: Result<String, sympy_extras_core::error::PolyError>| -> String {
        match r {
            Ok(s) => s,
            Err(err) => format!(
                "ERROR {}",
                crate::convert::err(err)
                    .get_type(py)
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_default()
            ),
        }
    };
    let f = match Poly::with_extension(&e, &gens, &extension) {
        Ok(f) => f,
        Err(err) => {
            out.set_item("poly", shown(Err(err)))?;
            return Ok(out);
        }
    };
    out.set_item("poly", shown(f.to_str()))?;
    out.set_item("gens", f.gens.iter().map(|g| g.to_string()).collect::<Vec<_>>())?;
    out.set_item("as_expr", shown(f.as_expr().map(|x| x.to_string())))?;
    out.set_item(
        "degrees",
        (0..f.gens.len()).map(|i| f.degree(i).unwrap_or(-2)).collect::<Vec<_>>(),
    )?;
    out.set_item("total_degree", f.total_degree())?;
    out.set_item(
        "terms",
        shown(f.terms().map(|t| {
            format!(
                "{:?}",
                t.iter().map(|(m, c)| (m.clone(), c.to_string())).collect::<Vec<_>>()
            )
        })),
    )?;
    out.set_item("pow", shown(f.pow(2).to_str()))?;
    out.set_item("diff", shown(f.diff(0).to_str()))?;
    use sympy_extras_core::polys::polytools::PolyOrExpr;
    let either = |r: Result<PolyOrExpr, sympy_extras_core::error::PolyError>| match r {
        Ok(PolyOrExpr::Poly(p)) => p.to_str(),
        Ok(PolyOrExpr::Expr(x)) => Ok(x.to_string()),
        Err(e) => Err(e),
    };
    let listed = |r: Result<(Basic, Vec<(Poly, usize)>), sympy_extras_core::error::PolyError>| {
        r.and_then(|(c, fs)| {
            let mut parts: Vec<String> = vec![c.to_string()];
            for (g, k) in fs {
                parts.push(format!("({}, {})", g.to_str()?, k));
            }
            Ok(parts.join(" "))
        })
    };
    out.set_item("monic", shown(f.monic().and_then(|h| h.to_str())))?;
    out.set_item("content", shown(f.content().map(|c| c.to_string())))?;
    out.set_item(
        "primitive",
        shown(f.primitive().and_then(|(c, h)| Ok(format!("{} {}", c, h.to_str()?)))),
    )?;
    out.set_item("eval2", shown(either(f.eval(0, &Basic::int(2)))))?;
    out.set_item("discriminant", shown(either(f.discriminant())))?;
    out.set_item("sqf_list", shown(listed(f.sqf_list())))?;
    out.set_item("factor_list", shown(listed(f.factor_list())))?;
    let g = match Poly::with_extension(&other, &f.gens, &extension) {
        Ok(g) => g,
        Err(err) => {
            out.set_item("other", shown(Err(err)))?;
            return Ok(out);
        }
    };
    out.set_item("other", shown(g.to_str()))?;
    out.set_item("add", shown(f.add(&g).and_then(|h| h.to_str())))?;
    out.set_item("sub", shown(f.sub(&g).and_then(|h| h.to_str())))?;
    out.set_item("mul", shown(f.mul(&g).and_then(|h| h.to_str())))?;
    out.set_item("gcd", shown(f.gcd(&g).and_then(|h| h.to_str())))?;
    out.set_item("lcm", shown(f.lcm(&g).and_then(|h| h.to_str())))?;
    out.set_item(
        "cofactors",
        shown(
            f.cofactors(&g)
                .and_then(|(a, b, c)| Ok(format!("{} {} {}", a.to_str()?, b.to_str()?, c.to_str()?))),
        ),
    )?;
    out.set_item(
        "cancel",
        shown(
            f.cancel(&g)
                .and_then(|(c, p, q)| Ok(format!("{} {} {}", c, p.to_str()?, q.to_str()?))),
        ),
    )?;
    out.set_item(
        "div",
        shown(
            f.div(&g)
                .and_then(|(q, r)| Ok(format!("{} {}", q.to_str()?, r.to_str()?))),
        ),
    )?;
    out.set_item("resultant", shown(either(f.resultant(&g))))?;
    out.set_item("eval_other", shown(either(f.eval(0, &other))))?;
    out.set_item(
        "exquo",
        shown(f.mul(&g).and_then(|h| h.exquo(&g)).and_then(|h| h.to_str())),
    )?;
    Ok(out)
}

/// The functions of `polytools` on expressions and `signsimp`:
/// `polytools_call(name, args, gens)`. Floats pass only where the port
/// takes them as the Python does: `invert` (`_invert_numbers`), `cancel`
/// (`_cancel_gens_ex` with generators; `RR`, `CC` without) and `factor`
/// (`_real_factor_list`), `apart` (the rational numbers they store).
#[pyfunction]
fn polytools_call<'py>(
    py: Python<'py>,
    name: &str,
    args: Vec<Bound<'py, PyAny>>,
    gens: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if matches!(
        name,
        "invert" | "cancel" | "factor" | "apart" | "apart_ext" | "apart_cases"
    ) {
        return with_floats(|| polytools_call_inner(py, name, args, gens));
    }
    polytools_call_inner(py, name, args, gens)
}

fn polytools_call_inner<'py>(
    py: Python<'py>,
    name: &str,
    args: Vec<Bound<'py, PyAny>>,
    gens: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::polys::polytools as pt;
    let args: Vec<Basic> = args.iter().map(from_python).collect::<PyResult<_>>()?;
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let e = crate::convert::err;
    let one = |r: Result<Basic, sympy_extras_core::error::PolyError>| -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &r.map_err(e)?)
    };
    match name {
        "signsimp" => one(sympy_extras_core::simplify::signsimp::signsimp(&args[0], true)),
        "signsimp_unevaluated" => one(sympy_extras_core::simplify::signsimp::signsimp(&args[0], false)),
        "cancel" => one(pt::cancel(&args[0], &gens)),
        "invert" => one(pt::invert(&args[0], &args[1])),
        "gcd" => one(pt::gcd_expr(&args[0], &args[1], &gens)),
        "lcm" => one(pt::lcm_expr(&args[0], &args[1], &gens)),
        "gcd_list" => one(pt::gcd_list(&args, &gens)),
        "lcm_list" => one(pt::lcm_list(&args, &gens)),
        "resultant" => one(pt::resultant_expr(&args[0], &args[1], &gens)),
        "discriminant" => one(pt::discriminant_expr(&args[0], &gens)),
        "LC" => one(pt::LC(&args[0], &gens)),
        // the exact quotient of two polynomials in the generators, as its
        // representation (a symbol)
        "exquo" => one((|| {
            let quotient = pt::Poly::new(&args[0], &gens)?.exquo(&pt::Poly::new(&args[1], &gens)?)?;
            Ok(sympy_extras_core::core::Symbol::new(&quotient.to_str()?, &[]).0)
        })()),
        // (f, g, Tuple(gens of f), Tuple(gens of g), extension): an operation of two polynomials in generators
        // of their own, as its representation (a symbol)
        "poly_add" | "poly_mul" | "poly_gcd" | "poly_eq" => one((|| {
            let extension = extension_of(args.get(4));
            let f = pt::Poly::with_extension(&args[0], args[2].args(), &extension)?;
            let g = pt::Poly::with_extension(&args[1], args[3].args(), &extension)?;
            let text: String = match name {
                "poly_add" => f.add(&g)?.to_str()?,
                "poly_mul" => f.mul(&g)?.to_str()?,
                "poly_gcd" => f.gcd(&g)?.to_str()?,
                _ => (if f == g { "True" } else { "False" }).to_string(),
            };
            Ok(sympy_extras_core::core::Symbol::new(&text, &[]).0)
        })()),
        // (f, Tuple(gens), Tuple(other gens), extension): the polynomial in other generators
        "poly_with_gens" => one((|| {
            let f = pt::Poly::with_extension(&args[0], args[1].args(), &extension_of(args.get(3)))?;
            Ok(sympy_extras_core::core::Symbol::new(&f.with_gens(args[2].args())?.to_str()?, &[]).0)
        })()),
        // (f, number, Tuple(gens), extension): the sum with an expression
        "poly_add_expr" => one((|| {
            let f = pt::Poly::with_extension(&args[0], args[2].args(), &extension_of(args.get(3)))?;
            let sum = f.add(&f.poly_like(&args[1], &f.gens)?)?;
            Ok(sympy_extras_core::core::Symbol::new(&sum.to_str()?, &[]).0)
        })()),
        "degree" => {
            let d = if gens.is_empty() {
                pt::degree_index(&args[0], 0)
            } else {
                pt::degree(&args[0], &gens[0])
            };
            Ok(d.map_err(e)?.into_pyobject(py)?.into_any())
        }
        "cancel_fraction" => {
            let (p, q) = pt::cancel_fraction(&args[0], &args[1]).map_err(e)?;
            Ok(PyTuple::new(py, [to_python(py, &p)?, to_python(py, &q)?])?.into_any())
        }
        "solveset_rational" => {
            match sympy_extras_core::polys::rationalsolve::solveset_rational(&args[0], &gens[0]).map_err(e)? {
                None => Ok(py.None().into_bound(py)),
                Some((solutions, excluded)) => {
                    let a: Vec<Bound<'py, PyAny>> =
                        solutions.iter().map(|s| to_python(py, s)).collect::<PyResult<_>>()?;
                    let b: Vec<Bound<'py, PyAny>> =
                        excluded.iter().map(|s| to_python(py, s)).collect::<PyResult<_>>()?;
                    Ok(PyTuple::new(py, [PyList::new(py, a)?.into_any(), PyList::new(py, b)?.into_any()])?.into_any())
                }
            }
        }
        "factor" => one(pt::factor(&args[0], &gens, false, true)),
        "factor_deep" => one(pt::factor(&args[0], &gens, true, true)),
        "factor_nofraction" => one(pt::factor(&args[0], &gens, false, false)),
        "sqf" => one(pt::sqf(&args[0], &gens, true)),
        "minimal_polynomial" => one(sympy_extras_core::polys::numberfields::minpoly::minimal_polynomial(
            &args[0], &gens[0],
        )),
        "ratsimp" => one(sympy_extras_core::simplify::ratsimp::ratsimp(&args[0])),
        "apart" => one(sympy_extras_core::polys::partfrac::apart(&args[0], gens.first(), false)),
        // (f, full): the decomposition with the cases of the isolated values of the parameters
        "apart_cases" => one(sympy_extras_core::polys::partfrac::apart_cases(
            &args[0],
            gens.first(),
            args.get(1).is_some_and(|b| matches!(b.head(), Head::BooleanTrue)),
            &pt::Extension::None,
            false,
        )),
        "apart_full" => one(sympy_extras_core::polys::partfrac::apart(&args[0], gens.first(), true)),
        "factor_list" | "sqf_list" | "factor_list_fraction" | "sqf_list_fraction" => {
            let factors = |py: Python<'py>, fs: Vec<(Basic, Basic)>| -> PyResult<Bound<'py, PyAny>> {
                let mut items: Vec<Bound<'py, PyAny>> = Vec::new();
                for (g, k) in fs {
                    items.push(PyTuple::new(py, [to_python(py, &g)?, to_python(py, &k)?])?.into_any());
                }
                Ok(PyList::new(py, items)?.into_any())
            };
            let method = if name.starts_with("sqf") {
                pt::FactorMethod::Sqf
            } else {
                pt::FactorMethod::Factor
            };
            if name.ends_with("fraction") {
                let (c, fp, fq) = pt::factor_list_fraction(&args[0], &gens, method).map_err(e)?;
                return Ok(PyTuple::new(py, [to_python(py, &c)?, factors(py, fp)?, factors(py, fq)?])?.into_any());
            }
            let (c, fs) = if method == pt::FactorMethod::Sqf {
                pt::sqf_list(&args[0], &gens)
            } else {
                pt::factor_list(&args[0], &gens)
            }
            .map_err(e)?;
            Ok(PyTuple::new(py, [to_python(py, &c)?, factors(py, fs)?])?.into_any())
        }
        // the functions with the options `extension` (the last argument: a Tuple of numbers, `true` for
        // the numbers of the coefficients, `false` for none) and `gaussian`
        "gcd_ext"
        | "lcm_ext"
        | "cancel_ext"
        | "factor_ext"
        | "apart_ext"
        | "factor_list_ext"
        | "gcd_gaussian"
        | "lcm_gaussian"
        | "cancel_gaussian"
        | "factor_gaussian"
        | "apart_gaussian"
        | "factor_list_gaussian" => {
            let gaussian: bool = name.ends_with("_gaussian");
            let last: &Basic = args.last().ok_or_else(|| PyTypeError::new_err("no arguments"))?;
            let extension: pt::Extension = match last.head() {
                Head::Tuple if !gaussian => pt::Extension::Numbers(last.args().to_vec()),
                Head::BooleanTrue if !gaussian => pt::Extension::Automatic,
                _ => pt::Extension::None,
            };
            match name.rsplit_once('_').map(|(n, _)| n) {
                Some("gcd") => one(pt::gcd_expr_ext(&args[0], &args[1], &gens, &extension, gaussian)),
                Some("lcm") => one(pt::lcm_expr_ext(&args[0], &args[1], &gens, &extension, gaussian)),
                Some("cancel") => one(pt::cancel_ext(&args[0], &gens, &extension, gaussian)),
                Some("factor") => one(pt::factor_ext(&args[0], &gens, false, true, &extension, gaussian)),
                Some("apart") => one(sympy_extras_core::polys::partfrac::apart_ext(
                    &args[0],
                    gens.first(),
                    false,
                    &extension,
                    gaussian,
                )),
                _ => {
                    let (c, fs) = pt::factor_list_ext(&args[0], &gens, &extension, gaussian).map_err(e)?;
                    let pairs: Vec<Basic> = fs
                        .into_iter()
                        .map(|(g, k)| Basic::new(Head::Tuple, vec![g, k]))
                        .collect();
                    one(Ok(Basic::new(Head::Tuple, vec![c, Basic::new(Head::Tuple, pairs)])))
                }
            }
        }
        "extension_atoms" => one(sympy_extras_core::polys::numberfieldpolys::extension_atoms(
            &sympy_extras_core::polys::numberfieldpolys::Extension::Numbers(args.clone()),
        )
        .map(|atoms| Basic::new(Head::Tuple, atoms))),
        // the first shifts of polynomials with the degrees given: (count, degrees...)
        "norm_shifts" => {
            let numbers: Vec<i64> = args.iter().map(|d| d.to_string().parse().unwrap_or(0)).collect();
            let shifts = sympy_extras_core::polys::algebraicfactor::norm_shifts(&numbers[1..]);
            one(Ok(Basic::new(
                Head::Tuple,
                shifts
                    .take(numbers[0] as usize)
                    .map(|s| Basic::new(Head::Tuple, s.into_iter().map(Basic::int).collect()))
                    .collect(),
            )))
        }
        "algebraic_atoms" => one(Ok(Basic::new(
            Head::Tuple,
            sympy_extras_core::polys::numberfieldpolys::algebraic_atoms(&args[0]),
        ))),
        _ => Err(PyTypeError::new_err(format!("unknown polytools function {}", name))),
    }
}

/// `roots(f, *gens, cubics, quartics, multiple, filter)`: a dict of the
/// roots with their multiplicities, or the list with `multiple`.
#[pyfunction]
#[pyo3(signature = (f, gens, cubics=true, quartics=true, multiple=false, filter=None))]
fn roots<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    gens: Vec<Bound<'py, PyAny>>,
    cubics: bool,
    quartics: bool,
    multiple: bool,
    filter: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::polys::polyroots;
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let f: Basic = from_python(f)?;
    let e = crate::convert::err;
    if multiple {
        let listed = polyroots::roots_list(&f, &gens, cubics, quartics, filter).map_err(e)?;
        let items: Vec<Bound<'py, PyAny>> = listed.iter().map(|r| to_python(py, r)).collect::<PyResult<_>>()?;
        return Ok(PyList::new(py, items)?.into_any());
    }
    let found = polyroots::roots(&f, &gens, cubics, quartics, filter).map_err(e)?;
    let out = PyDict::new(py);
    for (r, m) in found.iter() {
        out.set_item(to_python(py, r)?, *m)?;
    }
    Ok(out.into_any())
}

/// The expressions sorted by the canonical key (`sort_key`).
#[pyfunction]
fn sorted_by_key<'py>(py: Python<'py>, items: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyList>> {
    let mut items: Vec<Basic> = items.iter().map(from_python).collect::<PyResult<_>>()?;
    items.sort_by_cached_key(rust_core::sorting::sort_key);
    let out: Vec<Bound<'py, PyAny>> = items.iter().map(|e| to_python(py, e)).collect::<PyResult<_>>()?;
    PyList::new(py, out)
}

/// The CAD projection factor sets of `polys` in `gens`, each `Poly`
/// printed; with `extra`, the augmented sets of those.
#[pyfunction]
#[pyo3(signature = (polys, gens, method="mccallum", equational=None, extra=None))]
fn cad_projection_sets<'py>(
    polys: Vec<Bound<'py, PyAny>>,
    gens: Vec<Bound<'py, PyAny>>,
    method: &str,
    equational: Option<Bound<'py, PyAny>>,
    extra: Option<Vec<Bound<'py, PyAny>>>,
) -> PyResult<Vec<Vec<String>>> {
    use sympy_extras_core::polys::cad::projection as pr;
    let e = crate::convert::err;
    let polys: Vec<Basic> = polys.iter().map(from_python).collect::<PyResult<_>>()?;
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let method: pr::Method = pr::Method::from_name(method).map_err(e)?;
    let equational: Option<Basic> = equational.as_ref().map(from_python).transpose()?;
    let mut sets = pr::projection_sets(&polys, &gens, method, equational.as_ref()).map_err(e)?;
    if let Some(extra) = extra {
        let extra: Vec<Basic> = extra.iter().map(from_python).collect::<PyResult<_>>()?;
        sets = pr::augmented_projection_sets(&sets, &gens, &extra, method).map_err(e)?;
    }
    sets.iter()
        .map(|level| level.iter().map(|p| p.to_str().map_err(e)).collect())
        .collect()
}

/// A report of a CAD sample point (`samplepoints`): the point built from
/// `coordinates` (each `(dense, index)`: the root of that index of the
/// polynomial with the rational coefficients `dense`, given as
/// `(numerator, denominator)` pairs), the signs of `signs` (in all the
/// generators) and the specializations of `lifts` (in one more), and the
/// standalone functions on the coordinates.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn samplepoint_report<'py>(
    py: Python<'py>,
    coordinates: Vec<(Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>, usize)>,
    signs: Vec<Bound<'py, PyAny>>,
    lifts: Vec<Bound<'py, PyAny>>,
    gens: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::polys::cad::samplepoints as sp;
    let e = crate::convert::err;
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let out = PyDict::new(py);
    let mut point = sp::SamplePoint::origin();
    let mut roots: Vec<sp::Real> = Vec::new();
    for (dense, index) in coordinates {
        let mut f: Vec<Rat> = Vec::new();
        for (p, q) in dense {
            f.push(rat_from_parts(extract_int(&p)?, extract_int(&q)?));
        }
        let found = sp::real_roots_of(&f).map_err(e)?;
        let reprs: Vec<String> = found.iter().map(|r| r.repr()).collect::<Result<_, _>>().map_err(e)?;
        out.set_item(format!("roots{}", roots.len()), reprs)?;
        let r = found[index % found.len().max(1)].clone();
        roots.push(r.clone());
        point = point.extend(&r).map_err(e)?;
    }
    out.set_item("point", point.repr().map_err(e)?)?;
    out.set_item("degree", point.degree())?;
    let n = point.len();
    let mut sign_values: Vec<String> = Vec::new();
    for f in &signs {
        sign_values.push(match point.sign(&from_python(f)?, &gens[..n]) {
            Ok(s) => s.to_string(),
            Err(err) => format!("ERROR {}", crate::convert::err(err).get_type(py).name()?),
        });
    }
    out.set_item("signs", sign_values)?;
    let mut lift_values: Vec<String> = Vec::new();
    for f in &lifts {
        lift_values.push(match point.specialization(&from_python(f)?, &gens[..n + 1]) {
            Ok(s) => {
                let mut parts: Vec<String> = Vec::new();
                for (r, m) in &s.roots {
                    parts.push(format!("({}, {})", r.repr().map_err(e)?, m));
                }
                let mut before: Vec<String> = Vec::new();
                for i in 0..=s.roots.len() {
                    before.push(s.sign_before(i).map_err(e)?.to_string());
                }
                format!(
                    "{} {} [{}] [{}]",
                    s.degree,
                    s.leading_sign,
                    parts.join(", "),
                    before.join(", ")
                )
            }
            Err(err) => format!("ERROR {}", crate::convert::err(err).get_type(py).name()?),
        });
    }
    out.set_item("lifts", lift_values)?;
    let fraction = |q: Rat| format!("{}", q);
    let mut functions: Vec<String> = Vec::new();
    for r in &roots {
        functions.push(format!(
            "{} {} {} {} {}",
            sp::floor_scaled(r, 0).map_err(e)?,
            sp::floor_scaled(r, 5).map_err(e)?,
            fraction(sp::rational_below(r).map_err(e)?),
            fraction(sp::rational_above(r).map_err(e)?),
            sp::compare_real(r, &roots[0]).map_err(e)?
        ));
    }
    for (a, b) in roots.iter().zip(roots.iter().skip(1)) {
        functions.push(match sp::compare_real(a, b).map_err(e)? {
            -1 => fraction(sp::rational_between(a, b).map_err(e)?),
            1 => fraction(sp::rational_between(b, a).map_err(e)?),
            _ => "equal".to_string(),
        });
    }
    out.set_item("functions", functions)?;
    Ok(out)
}

/// The functions of `polys.cad.cylindrical` (`cylindrical_formula`,
/// `cylindrical_set`, `cylindrical_cases`, `cylindrical_counts`; for the
/// cases and the counts `gens` are the parameters and `unknowns` the
/// unknowns).
#[pyfunction]
#[pyo3(signature = (name, formula, gens, quantifiers=Vec::new(), unknowns=Vec::new(), method=None, partial=true, radicals=false))]
#[allow(clippy::too_many_arguments)]
fn cylindrical_call<'py>(
    py: Python<'py>,
    name: &str,
    formula: Bound<'py, PyAny>,
    gens: Vec<Bound<'py, PyAny>>,
    quantifiers: Vec<(String, Bound<'py, PyAny>)>,
    unknowns: Vec<Bound<'py, PyAny>>,
    method: Option<&str>,
    partial: bool,
    radicals: bool,
) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::polys::cad::{cylindrical as cy, projection::Method, qe};
    let e = crate::convert::err;
    let method: Option<Method> = method.map(Method::from_name).transpose().map_err(e)?;
    let mut prefix: qe::QuantifierPrefix = Vec::new();
    for (kind, variables) in &quantifiers {
        let kind: qe::Quantifier = qe::Quantifier::from_name(kind).map_err(e)?;
        let class: String = variables.get_type().name()?.to_string();
        if class == "list" || class == "tuple" {
            for v in variables.try_iter()? {
                prefix.push((kind, from_python(&v?)?));
            }
        } else {
            prefix.push((kind, from_python(variables)?));
        }
    }
    let formula: Basic = from_python(&formula)?;
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let unknowns: Vec<Basic> = unknowns.iter().map(from_python).collect::<PyResult<_>>()?;
    Ok(match name {
        "cylindrical_formula" => to_python(
            py,
            &cy::cylindrical_formula_with(&formula, &gens, &prefix, method, partial, radicals).map_err(e)?,
        )?,
        "cylindrical_set" => to_python(
            py,
            &cy::cylindrical_set_with(&formula, &gens, method, partial, &prefix, radicals).map_err(e)?,
        )?,
        "cylindrical_cases" => {
            let cases = cy::cylindrical_cases_with(&formula, &gens, &unknowns, method, partial, &prefix, radicals)
                .map_err(e)?;
            let out = pyo3::types::PyList::empty(py);
            for (c, s) in cases {
                out.append(PyTuple::new(py, [to_python(py, &c)?, to_python(py, &s)?])?)?;
            }
            out.into_any()
        }
        "cylindrical_counts" => {
            let counts = cy::cylindrical_counts(&formula, &gens, &unknowns, method, partial, &prefix).map_err(e)?;
            let out = pyo3::types::PyList::empty(py);
            for (c, n) in counts {
                let n: Bound<'py, PyAny> = match n {
                    Some(n) => n.into_pyobject(py)?.into_any(),
                    None => py.None().into_bound(py),
                };
                out.append(PyTuple::new(py, [to_python(py, &c)?, n])?)?;
            }
            out.into_any()
        }
        _ => return Err(PyTypeError::new_err(format!("unknown cylindrical function {}", name))),
    })
}

/// The functions of `polys.cad.qe` (`quantifier_elimination`, `decide`,
/// `sample_points`, `solution_set`, `truth_tables`): `formula` is a list of
/// formulas for `truth_tables`, `free` the free variables (the generators
/// for `sample_points` and `truth_tables`, `[x]` for `solution_set`).
#[pyfunction]
#[pyo3(signature = (name, formula, quantifiers, free=None, method=None, partial=true))]
fn qe_call<'py>(
    py: Python<'py>,
    name: &str,
    formula: Bound<'py, PyAny>,
    quantifiers: Vec<(String, Bound<'py, PyAny>)>,
    free: Option<Vec<Bound<'py, PyAny>>>,
    method: Option<&str>,
    partial: bool,
) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::polys::cad::{projection::Method, qe};
    let e = crate::convert::err;
    let method: Option<Method> = method.map(Method::from_name).transpose().map_err(e)?;
    let mut prefix: qe::QuantifierPrefix = Vec::new();
    for (kind, variables) in &quantifiers {
        let kind: qe::Quantifier = qe::Quantifier::from_name(kind).map_err(e)?;
        let class: String = variables.get_type().name()?.to_string();
        if class == "list" || class == "tuple" {
            for v in variables.try_iter()? {
                prefix.push((kind, from_python(&v?)?));
            }
        } else {
            prefix.push((kind, from_python(variables)?));
        }
    }
    let free: Option<Vec<Basic>> = free
        .map(|f| f.iter().map(from_python).collect::<PyResult<_>>())
        .transpose()?;
    if name == "truth_tables" {
        let mut formulas: Vec<Basic> = Vec::new();
        for f in formula.try_iter()? {
            formulas.push(from_python(&f?)?);
        }
        let (cells, tables) = qe::truth_tables(&formulas, &free.unwrap_or_default(), method, partial).map_err(e)?;
        let shown: Vec<String> = cells.iter().map(|c| c.repr()).collect::<Result<_, _>>().map_err(e)?;
        return Ok(PyTuple::new(
            py,
            [
                shown.into_pyobject(py)?.into_any(),
                tables.into_pyobject(py)?.into_any(),
            ],
        )?
        .into_any());
    }
    let formula: Basic = from_python(&formula)?;
    Ok(match name {
        "quantifier_elimination" => to_python(
            py,
            &qe::quantifier_elimination(&formula, &prefix, free.as_deref(), method, partial).map_err(e)?,
        )?,
        "decide" => pyo3::types::PyBool::new(py, qe::decide(&formula, &prefix, method, partial).map_err(e)?)
            .to_owned()
            .into_any(),
        "solution_set" => {
            let x: Basic = free
                .and_then(|f| f.into_iter().next())
                .ok_or_else(|| PyTypeError::new_err("no variable"))?;
            to_python(
                py,
                &qe::solution_set(&formula, &x, &prefix, method, partial).map_err(e)?,
            )?
        }
        "sample_points" => {
            let points = qe::sample_points(&formula, &free.unwrap_or_default(), method, partial).map_err(e)?;
            let out = pyo3::types::PyList::empty(py);
            for point in points {
                let d = PyDict::new(py);
                for (v, c) in point {
                    d.set_item(to_python(py, &v)?, to_python(py, &c)?)?;
                }
                out.append(d)?;
            }
            out.into_any()
        }
        _ => return Err(PyTypeError::new_err(format!("unknown qe function {}", name))),
    })
}

/// The cylindrical algebraic decomposition of `polys`: its repr, the
/// method used, the projection sets and every top cell's repr and signs.
#[pyfunction]
#[pyo3(signature = (polys, gens, method=None))]
fn cad_report<'py>(
    py: Python<'py>,
    polys: Vec<Bound<'py, PyAny>>,
    gens: Vec<Bound<'py, PyAny>>,
    method: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    use sympy_extras_core::polys::cad::{lifting, projection::Method};
    let e = crate::convert::err;
    let polys: Vec<Basic> = polys.iter().map(from_python).collect::<PyResult<_>>()?;
    let gens: Vec<Basic> = gens.iter().map(from_python).collect::<PyResult<_>>()?;
    let method: Option<Method> = method.map(Method::from_name).transpose().map_err(e)?;
    let cad = lifting::cylindrical_algebraic_decomposition(&polys, &gens, method).map_err(e)?;
    let out = PyDict::new(py);
    out.set_item("repr", cad.repr())?;
    out.set_item(
        "method",
        if cad.method == Method::McCallum {
            "mccallum"
        } else {
            "hong"
        },
    )?;
    let projection: Vec<Vec<String>> = cad
        .projection
        .iter()
        .map(|l| l.iter().map(|p| p.to_str().map_err(e)).collect())
        .collect::<PyResult<_>>()?;
    out.set_item("projection", projection)?;
    let mut cells: Vec<String> = Vec::new();
    for cell in cad.cells() {
        let signs: Vec<String> = cell
            .signs
            .lock()
            .expect("signs")
            .iter()
            .map(|s| s.to_string())
            .collect();
        cells.push(format!("{} {}", cell.repr().map_err(e)?, signs.join(",")));
    }
    out.set_item("cells", cells)?;
    let sizes: Vec<usize> = cad.levels().iter().map(|l| l.len()).collect();
    out.set_item("sizes", sizes)?;
    Ok(out)
}

/// `indexed_root(f, t, k)` of `polys.cad.indexedroot`.
#[pyfunction]
fn indexed_root<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let value = sympy_extras_core::polys::cad::indexedroot::indexed_root(&from_python(f)?, &from_python(t)?, k);
    to_python(py, &value.map_err(crate::convert::err)?)
}

/// The functions of `core.logic` and `core.relational` by name. Floats
/// pass only into `nsimplify` (`simplify`, the op `nsimplify`), the
/// core's `limit` (`series`, the op `limit`, which makes them rational
/// by `nsimplify`), `evalf` and the reliable values (`reliable`), which take
/// them as the Python does.
#[pyfunction]
fn logic_call<'py>(py: Python<'py>, name: &str, args: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let op = |wanted: &str| {
        args.first()
            .and_then(|o| o.str().ok())
            .is_some_and(|s| s.to_str().is_ok_and(|v| v == wanted))
    };
    let floats: bool = (name == "simplify" && op("nsimplify"))
        || (name == "series" && op("limit"))
        || name == "evalf"
        || name == "reliable";
    if floats {
        return with_floats(|| logic_call_inner(py, name, args));
    }
    if name == "with_floats" {
        // the call named by the first argument, its arguments with floats
        let wanted: String = match args.first() {
            Some(op) => op.str()?.to_str()?.to_string(),
            None => return Err(pyo3::exceptions::PyValueError::new_err("the name of a call")),
        };
        return with_floats(|| logic_call_inner(py, &wanted, args[1..].to_vec()));
    }
    if name == "unevaluated" {
        // the call named by the first argument inside `with evaluate(False):`
        let wanted: String = match args.first() {
            Some(op) => op.str()?.to_str()?.to_string(),
            None => return Err(pyo3::exceptions::PyValueError::new_err("the name of a call")),
        };
        let _unevaluated = sympy_extras_core::core::parameters::evaluate_guard(false);
        return logic_call_inner(py, &wanted, args[1..].to_vec());
    }
    if ["assume_schanuel", "without_schanuel", "assume_gamma_catalan"].contains(&name) {
        // the call named by the first argument inside `with configure(assume_schanuel=True):`, `=False` or
        // `with configure(assume_gamma_catalan=True):`
        let wanted: String = match args.first() {
            Some(op) => op.str()?.to_str()?.to_string(),
            None => return Err(pyo3::exceptions::PyValueError::new_err("the name of a call")),
        };
        let _assumed = sympy_extras_core::settings::configure(&sympy_extras_core::settings::Changes {
            assume_schanuel: (name != "assume_gamma_catalan").then_some(name == "assume_schanuel"),
            assume_gamma_catalan: (name == "assume_gamma_catalan").then_some(true),
            ..Default::default()
        })
        .map_err(crate::convert::err)?;
        return logic_call_inner(py, &wanted, args[1..].to_vec());
    }
    if name == "floats" {
        // the call named by the first argument, on arguments with floats
        let wanted: String = match args.first() {
            Some(op) => op.str()?.to_str()?.to_string(),
            None => return Err(pyo3::exceptions::PyValueError::new_err("the name of a call")),
        };
        return with_floats(|| logic_call_inner(py, &wanted, args[1..].to_vec()));
    }
    logic_call_inner(py, name, args)
}

fn logic_call_inner<'py>(py: Python<'py>, name: &str, args: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    use sympy_extras_core::core::{logic as lg, relational as rl};
    use sympy_extras_core::sets::sets as st;
    let a: Vec<Basic> = args.iter().map(from_python).collect::<PyResult<_>>()?;
    let e = crate::convert::err;
    let value: Basic = match name {
        "and_" => lg::and_(&a),
        "or_" => lg::or_(&a),
        "not_" => lg::not_(&a[0]),
        "xor" => lg::xor(&a),
        "implies" => lg::implies(&a[0], &a[1]),
        "equivalent" => lg::equivalent(&a),
        "ite" => lg::ite(&a[0], &a[1], &a[2]),
        "Nand" => lg::nand(&a),
        "Nor" => lg::nor(&a),
        "Xnor" => lg::xnor(&a),
        "eq" => rl::eq(&a[0], &a[1]).map_err(e)?,
        "ne" => rl::ne(&a[0], &a[1]).map_err(e)?,
        "lt" => rl::lt(&a[0], &a[1]).map_err(e)?,
        "le" => rl::le(&a[0], &a[1]).map_err(e)?,
        "gt" => rl::gt(&a[0], &a[1]).map_err(e)?,
        "ge" => rl::ge(&a[0], &a[1]).map_err(e)?,
        "max_" => sympy_extras_core::functions::elementary::miscellaneous::max_(&a).map_err(e)?,
        "min_" => sympy_extras_core::functions::elementary::miscellaneous::min_(&a).map_err(e)?,
        "rem" => sympy_extras_core::functions::elementary::miscellaneous::rem(&a[0], &a[1]).map_err(e)?,
        "cbrt" => sympy_extras_core::functions::elementary::miscellaneous::cbrt(&a[0]).map_err(e)?,
        "root" => {
            let k: Basic = a.get(2).cloned().unwrap_or_else(Basic::zero);
            sympy_extras_core::functions::elementary::miscellaneous::root(&a[0], &a[1], &k).map_err(e)?
        }
        "real_root" => {
            sympy_extras_core::functions::elementary::miscellaneous::real_root(&a[0], a.get(1)).map_err(e)?
        }
        "transpose" => sympy_extras_core::functions::elementary::complexes::transpose(&a[0]).map_err(e)?,
        "adjoint" => sympy_extras_core::functions::elementary::complexes::adjoint(&a[0]).map_err(e)?,
        "interval" => {
            let flag = |b: &Basic| sympy_extras_core::core::logic::truth(b) == Some(true);
            st::interval(&a[0], &a[1], a.get(2).is_some_and(flag), a.get(3).is_some_and(flag)).map_err(e)?
        }
        "finite_set" => st::finite_of(&a).map_err(e)?,
        "condition_set" => sympy_extras_core::sets::conditionset::condition_set(&a[0], &a[1], &a[2]).map_err(e)?,
        "union" => st::union(&a).map_err(e)?,
        "intersection" => st::intersection(&a).map_err(e)?,
        "complement" => st::complement(&a[0], &a[1]).map_err(e)?,
        "contains" => st::contains(&a[1], &a[0]).map_err(e)?,
        "as_relational" => st::as_relational(&a[0], &a[1]).map_err(e)?,
        "inf" => st::inf(&a[0]).map_err(e)?,
        "sup" => st::sup(&a[0]).map_err(e)?,
        "measure" => st::measure(&a[0]).map_err(e)?,
        "leading_term" => {
            sympy_extras_core::core::series::as_leading_term(&a[0], &a[1..2], None, &Basic::zero()).map_err(e)?
        }
        "is_subset" | "is_proper_subset" | "is_empty" | "is_finite_set" => {
            let v: Option<bool> = match name {
                "is_subset" => st::is_subset(&a[0], &a[1]),
                "is_proper_subset" => st::is_proper_subset(&a[0], &a[1]),
                "is_empty" => st::is_empty(&a[0]),
                _ => st::is_finite_set(&a[0]),
            }
            .map_err(e)?;
            return Ok(match v {
                Some(b) => pyo3::types::PyBool::new(py, b).to_owned().into_any(),
                None => py.None().into_bound(py),
            });
        }
        "accum_bounds" => sympy_extras_core::core::accumbounds::accum_bounds(&a[0], &a[1]).map_err(e)?,
        "ab_abs" => {
            if sympy_extras_core::core::accumbounds::is_bounds(&a[0]) {
                sympy_extras_core::core::accumbounds::ab_abs(&a[0]).map_err(e)?
            } else {
                sympy_extras_core::functions::elementary::complexes::abs_(&a[0]).map_err(e)?
            }
        }
        "ab_union" | "ab_intersection" => {
            use sympy_extras_core::core::accumbounds as ab;
            let found = if name == "ab_union" {
                ab::union(&a[0], &a[1])
            } else {
                ab::intersection(&a[0], &a[1])
            };
            match found.map_err(e)? {
                Some(v) => v,
                None => return Ok(py.None().into_bound(py)),
            }
        }
        "ab_contains" => {
            let v: bool = sympy_extras_core::core::accumbounds::contains(&a[0], &a[1]).map_err(e)?;
            return Ok(pyo3::types::PyBool::new(py, v).to_owned().into_any());
        }
        "mod" => sympy_extras_core::core::modulo::modulo(&a[0], &a[1]).map_err(e)?,
        "beta" => sympy_extras_core::functions::special::beta_functions::beta(&a[0], a.get(1)).map_err(e)?,
        "expint" | "Ei" | "Si" | "Ci" | "Shi" | "Chi" | "li" | "Li" | "fresnels" | "fresnelc" => {
            use sympy_extras_core::core::basic::Function as F;
            let f: F = match name {
                "expint" => F::Expint,
                "Ei" => F::Ei,
                "Si" => F::Si,
                "Ci" => F::Ci,
                "Shi" => F::Shi,
                "Chi" => F::Chi,
                "li" => F::LogIntegral,
                "Li" => F::OffsetLogIntegral,
                "fresnels" => F::FresnelS,
                _ => F::FresnelC,
            };
            sympy_extras_core::functions::special::error_functions::integral_function(f, &a).map_err(e)?
        }
        "erf" | "erfc" | "erfi" | "erfinv" | "erfcinv" | "erf2" | "erf2inv" => {
            use sympy_extras_core::core::basic::Function as F;
            let f: F = match name {
                "erf" => F::Erf,
                "erfc" => F::Erfc,
                "erfi" => F::Erfi,
                "erfinv" => F::Erfinv,
                "erfcinv" => F::Erfcinv,
                "erf2" => F::Erf2,
                _ => F::Erf2inv,
            };
            sympy_extras_core::functions::special::error_functions::error_function(f, &a).map_err(e)?
        }
        "betainc" | "betainc_regularized" => {
            use sympy_extras_core::core::basic::Function as F;
            let f: F = if name == "betainc" {
                F::BetaInc
            } else {
                F::BetaIncRegularized
            };
            sympy_extras_core::functions::special::beta_functions::betainc(f, &a).map_err(e)?
        }
        n if [
            "totient",
            "reduced_totient",
            "divisor_sigma",
            "udivisor_sigma",
            "primenu",
            "primeomega",
            "mobius",
            "primepi",
            "legendre_symbol",
            "jacobi_symbol",
            "kronecker_symbol",
            "tribonacci",
            "motzkin",
            "andre",
        ]
        .contains(&n) =>
        {
            use sympy_extras_core::core::basic::Function as F;
            let f: F = match n {
                "totient" => F::Totient,
                "reduced_totient" => F::ReducedTotient,
                "divisor_sigma" => F::DivisorSigma,
                "udivisor_sigma" => F::UDivisorSigma,
                "primenu" => F::PrimeNu,
                "primeomega" => F::PrimeOmega,
                "mobius" => F::Mobius,
                "primepi" => F::PrimePi,
                "legendre_symbol" => F::LegendreSymbol,
                "jacobi_symbol" => F::JacobiSymbol,
                "kronecker_symbol" => F::KroneckerSymbol,
                "tribonacci" => F::Tribonacci,
                "motzkin" => F::Motzkin,
                _ => F::Andre,
            };
            sympy_extras_core::functions::combinatorial::numbertheory::number_theoretic(f, &a).map_err(e)?
        }
        "catalan" | "fibonacci" | "lucas" | "harmonic" | "bernoulli" | "euler" | "bell" | "genocchi" | "partition" => {
            use sympy_extras_core::functions::combinatorial::numbers as nb;
            match name {
                "catalan" => nb::catalan(&a[0]),
                "fibonacci" => nb::fibonacci(&a[0], a.get(1)),
                "lucas" => nb::lucas(&a[0]),
                "harmonic" => nb::harmonic(&a[0], a.get(1)),
                "bernoulli" => nb::bernoulli(&a[0], a.get(1)),
                "euler" => nb::euler(&a[0], a.get(1)),
                "bell" => nb::bell(&a[0], a.get(1)),
                "genocchi" => nb::genocchi(&a[0], a.get(1)),
                _ => nb::partition(&a[0]),
            }
            .map_err(e)?
        }
        "KroneckerDelta" => {
            sympy_extras_core::functions::special::tensor_functions::kronecker_delta(&a[0], &a[1]).map_err(e)?
        }
        "LeviCivita" => sympy_extras_core::functions::special::tensor_functions::levi_civita(&a).map_err(e)?,
        "zeta" | "dirichlet_eta" | "polylog" | "lerchphi" | "riemann_xi" | "stieltjes" => {
            use sympy_extras_core::functions::special::zeta_functions as zf;
            match name {
                "zeta" => zf::zeta(&a[0], a.get(1)),
                "dirichlet_eta" => zf::dirichlet_eta(&a[0], a.get(1)),
                "polylog" => zf::polylog(&a[0], &a[1]),
                "lerchphi" => zf::lerchphi(&a[0], &a[1], &a[2]),
                "riemann_xi" => zf::riemann_xi(&a[0]),
                _ => zf::stieltjes(&a[0], a.get(1)),
            }
            .map_err(e)?
        }
        "bspline_basis" | "bspline_basis_set" => {
            use sympy_extras_core::functions::special::bsplines as bs;
            let small = |b: &Basic| -> PyResult<i64> {
                b.as_rational()
                    .filter(|v| sympy_extras_core::numbers::denom(v) == sympy_extras_core::numbers::Int::ONE)
                    .and_then(|v| i64::try_from(&sympy_extras_core::numbers::numer(v)).ok())
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("an integer is expected"))
            };
            let d: i64 = small(&a[0])?;
            let knots: Vec<Basic> = a[1].args().to_vec();
            if name == "bspline_basis" {
                bs::bspline_basis(d, &knots, small(&a[2])?, &a[3]).map_err(e)?
            } else {
                Basic::new(Head::Tuple, bs::bspline_basis_set(d, &knots, &a[2]).map_err(e)?)
            }
        }
        "piecewise" => {
            sympy_extras_core::functions::elementary::piecewise::piecewise_of_pairs(a.to_vec()).map_err(e)?
        }
        "piecewise_simplify" => {
            sympy_extras_core::functions::elementary::piecewise::piecewise_simplify(&a[0], true).map_err(e)?
        }
        "piecewise_germs" => {
            // (near_zero, c, x), (germ, p, x) -> Tuple() for None; (equations, Tuple(pairs)) -> Tuple(pairs)
            use sympy_extras_core::functions::elementary::{piecewise as pw, piecewise_germs as pg};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "near_zero" => pg::condition_near_zero(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "germ" => pg::piecewise_germ(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "equations" => {
                    let pairs: Vec<(Basic, Basic)> = a[1]
                        .args()
                        .iter()
                        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                        .collect();
                    tuple(
                        pw::simplify_eq_and(pairs)
                            .map_err(e)?
                            .into_iter()
                            .map(|(x, c)| tuple(vec![x, c]))
                            .collect(),
                    )
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "xreplace_evaluated" => {
            // (e, Tuple(Tuple(old, new), ...)): the evaluating xreplace
            #[allow(clippy::mutable_key_type)]
            let rule: HashMap<Basic, Basic> = a[1]
                .args()
                .iter()
                .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
                .collect();
            sympy_extras_core::core::function::xreplace_evaluated(&a[0], &rule).map_err(e)?
        }
        "piecewise_fold" | "piecewise_fold_none" | "piecewise_fold_false" => {
            let evaluate: Option<bool> = match name {
                "piecewise_fold" => Some(true),
                "piecewise_fold_none" => None,
                _ => Some(false),
            };
            sympy_extras_core::functions::elementary::piecewise::piecewise_fold(&a[0], evaluate).map_err(e)?
        }
        "exp_polar"
        | "polar_lift"
        | "periodic_argument"
        | "principal_branch"
        | "unbranched_argument"
        | "unpolarify"
        | "polarify" => {
            // the polar numbers; unpolarify(e, exponents_only), polarify(e, subs, lift) -> Tuple(e, Tuple(pairs back))
            use sympy_extras_core::functions::elementary::polar as pl;
            let flag = |b: &Basic| b.to_string() == "True";
            match name {
                "exp_polar" => pl::exp_polar(&a[0]).map_err(e)?,
                "polar_lift" => pl::polar_lift(&a[0]).map_err(e)?,
                "periodic_argument" => pl::periodic_argument(&a[0], &a[1]).map_err(e)?,
                "principal_branch" => pl::principal_branch(&a[0], &a[1]).map_err(e)?,
                "unbranched_argument" => pl::unbranched_argument(&a[0]).map_err(e)?,
                "unpolarify" => pl::unpolarify(&a[0], a.len() > 1 && flag(&a[1])).map_err(e)?,
                _ => {
                    let (result, back) =
                        pl::polarify(&a[0], a.len() < 2 || flag(&a[1]), a.len() > 2 && flag(&a[2])).map_err(e)?;
                    let pairs: Vec<Basic> = back
                        .into_iter()
                        .map(|(d, s)| Basic::new(Head::Tuple, vec![d, s]))
                        .collect();
                    Basic::new(Head::Tuple, vec![result, Basic::new(Head::Tuple, pairs)])
                }
            }
        }
        "elliptic_k" | "elliptic_f" | "elliptic_e" | "elliptic_pi" => {
            use sympy_extras_core::core::basic::Function as F;
            use sympy_extras_core::functions::special::elliptic_integrals as ei;
            let f: F = match name {
                "elliptic_k" => F::EllipticK,
                "elliptic_f" => F::EllipticF,
                "elliptic_e" => F::EllipticE,
                _ => F::EllipticPi,
            };
            if !ei::arity_fits(f, a.len()) {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong number of arguments"));
            }
            ei::elliptic(f, &a).map_err(e)?
        }
        "hyper"
        | "meijerg"
        | "appellf1"
        | "hyper_radius"
        | "hyper_eta"
        | "hyper_convergence"
        | "meijerg_nu"
        | "meijerg_delta"
        | "meijerg_period"
        | "hyper_value_at_one"
        | "hyper_expansion_at_one"
        | "hyper_frobenius_at_one"
        | "hyper_excess_zero_constant"
        | "hyper_wave_at_minus_infinity"
        | "hyper_oscillation_at_minus_infinity"
        | "hyper_behaviour_at_minus_infinity" => {
            use sympy_extras_core::functions::special::hyper as hy;
            let wrong = || pyo3::exceptions::PyTypeError::new_err("wrong arguments");
            let tuple_of = |b: &Basic| -> PyResult<Vec<Basic>> {
                if matches!(b.head(), Head::Tuple) {
                    Ok(b.args().to_vec())
                } else {
                    Err(wrong())
                }
            };
            match (name, a.len()) {
                ("hyper", 3) => hy::hyper(&tuple_of(&a[0])?, &tuple_of(&a[1])?, &a[2]).map_err(e)?,
                ("meijerg", 5) => hy::meijerg(
                    &tuple_of(&a[0])?,
                    &tuple_of(&a[1])?,
                    &tuple_of(&a[2])?,
                    &tuple_of(&a[3])?,
                    &a[4],
                )
                .map_err(e)?,
                ("appellf1", 6) => hy::appellf1(&a).map_err(e)?,
                ("hyper_radius", 1) if matches!(a[0].head(), Head::Hyper) => {
                    hy::radius_of_convergence(&a[0]).map_err(e)?
                }
                ("hyper_eta", 1) if matches!(a[0].head(), Head::Hyper) => hy::hyper_eta(&a[0]).map_err(e)?,
                ("hyper_convergence", 1) if matches!(a[0].head(), Head::Hyper) => {
                    hy::convergence_statement(&a[0]).map_err(e)?
                }
                ("meijerg_nu", 1) if matches!(a[0].head(), Head::MeijerG) => hy::meijerg_nu(&a[0]).map_err(e)?,
                ("meijerg_delta", 1) if matches!(a[0].head(), Head::MeijerG) => hy::meijerg_delta(&a[0]).map_err(e)?,
                ("meijerg_period", 1) if matches!(a[0].head(), Head::MeijerG) => {
                    hy::meijerg_get_period(&a[0]).map_err(e)?
                }
                // the methods of Hyper which answer None: the symbol NONE then
                ("hyper_value_at_one", 1) if matches!(a[0].head(), Head::Hyper) => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    hy::value_at_one(&a[0]).map_err(e)?.unwrap_or_else(none)
                }
                ("hyper_expansion_at_one", 3) if matches!(a[0].head(), Head::Hyper) => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    let n = a[2].as_rational().cloned().ok_or_else(wrong)?;
                    hy::expansion_at_one(&a[0], &a[1], &n).map_err(e)?.unwrap_or_else(none)
                }
                ("hyper_excess_zero_constant", 2) => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    sympy_extras_core::functions::special::hyper_at_one::excess_zero_constant(
                        &tuple_of(&a[0])?,
                        &tuple_of(&a[1])?,
                    )
                    .map_err(e)?
                    .unwrap_or_else(none)
                }
                ("hyper_frobenius_at_one", 4) => {
                    // the terms, then whether the rest is logarithmic
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    let n = a[3].as_rational().cloned().ok_or_else(wrong)?;
                    match sympy_extras_core::functions::special::hyper_at_one::frobenius_at_one(
                        &tuple_of(&a[0])?,
                        &tuple_of(&a[1])?,
                        &a[2],
                        &n,
                    )
                    .map_err(e)?
                    {
                        None => none(),
                        Some(found) => Basic::new(
                            Head::Tuple,
                            vec![
                                found.terms,
                                Basic::atom(if found.logarithmic {
                                    Head::BooleanTrue
                                } else {
                                    Head::BooleanFalse
                                }),
                            ],
                        ),
                    }
                }
                ("hyper_wave_at_minus_infinity", 2) if matches!(a[0].head(), Head::Hyper) => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    hy::wave_at_minus_infinity(&a[0], &a[1])
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                ("hyper_oscillation_at_minus_infinity", 2) if matches!(a[0].head(), Head::Hyper) => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    hy::oscillation_at_minus_infinity(&a[0], &a[1])
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                ("hyper_behaviour_at_minus_infinity", 2) if matches!(a[0].head(), Head::Hyper) => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    hy::behaviour_at_minus_infinity(&a[0], &a[1])
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                _ => return Err(wrong()),
            }
        }
        "xor_evaluated"
        | "and_evaluated"
        | "is_anf"
        | "to_anf"
        | "distribute_xor_over_and"
        | "anf_coeffs"
        | "bool_monomial"
        | "ANFform" => {
            use sympy_extras_core::logic::anf;
            let wrong = || pyo3::exceptions::PyTypeError::new_err("wrong arguments");
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| sympy_extras_core::core::logic::truth(b) == Some(true);
            let digits = |b: &Basic| -> PyResult<Vec<u8>> {
                b.args()
                    .iter()
                    .map(|v| {
                        v.as_rational()
                            .and_then(|r| u8::try_from(r.numerator()).ok())
                            .ok_or_else(wrong)
                    })
                    .collect()
            };
            let small = |v: u8| Basic::integer((v as i64).into());
            match (name, a.len()) {
                ("xor_evaluated", n) if n >= 1 => anf::xor_evaluated(&a[1..], flag(&a[0])).map_err(e)?,
                ("and_evaluated", _) => anf::and_evaluated(&a).map_err(e)?,
                ("is_anf", 1) => sympy_extras_core::core::logic::boolean(anf::is_anf(&a[0])),
                ("to_anf", 2) => anf::to_anf(&a[0], flag(&a[1])).map_err(e)?,
                ("distribute_xor_over_and", 1) => anf::distribute_xor_over_and(&a[0]).map_err(e)?,
                ("anf_coeffs", 1) => tuple(
                    anf::anf_coeffs(&digits(&a[0])?)
                        .map_err(e)?
                        .into_iter()
                        .map(small)
                        .collect(),
                ),
                ("bool_monomial", 2) => {
                    if matches!(a[0].head(), Head::Tuple) {
                        anf::bool_monomial_digits(&digits(&a[0])?, a[1].args()).map_err(e)?
                    } else {
                        let k: i64 = a[0]
                            .as_rational()
                            .and_then(|v| i64::try_from(v.numerator()).ok())
                            .ok_or_else(wrong)?;
                        anf::bool_monomial(k, a[1].args()).map_err(e)?
                    }
                }
                ("ANFform", 2) => anf::anf_form(a[0].args(), &digits(&a[1])?).map_err(e)?,
                _ => return Err(wrong()),
            }
        }
        "multiquadratic" => {
            // [radicands Tuple, operation symbol, element, (element | index)];
            // an element over QQ: a Tuple of (mask, coefficient) pairs; a
            // radicand (d, n) is the root d**(1/n)
            use sympy_extras_core::polys::domains::multiquadratic::{MultiquadraticElement, MultiquadraticField};
            use sympy_extras_core::polys::domains::{Domain, QQ};
            let wrong = || pyo3::exceptions::PyTypeError::new_err("wrong arguments");
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            if a.len() < 3 {
                return Err(wrong());
            }
            let small = |b: &Basic| -> PyResult<i64> {
                b.as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .ok_or_else(wrong)
            };
            let mut radicands: Vec<i64> = Vec::new();
            let mut indices: Vec<u64> = Vec::new();
            for d in a[0].args() {
                if let [radicand, index] = d.args() {
                    radicands.push(small(radicand)?);
                    indices.push(u64::try_from(small(index)?).map_err(|_| wrong())?);
                } else {
                    radicands.push(small(d)?);
                    indices.push(2);
                }
            }
            let field = MultiquadraticField::with_indices(QQ, radicands, indices).map_err(e)?;
            let element = |b: &Basic| -> PyResult<MultiquadraticElement<sympy_extras_core::numbers::Rat>> {
                let mut m = std::collections::BTreeMap::new();
                for pair in b.args() {
                    let mask: u64 = small(&pair.args()[0])? as u64;
                    let c = pair.args()[1].as_rational().cloned().ok_or_else(wrong)?;
                    m.insert(mask, c);
                }
                Ok(m)
            };
            let encode = |m: &MultiquadraticElement<sympy_extras_core::numbers::Rat>| -> Basic {
                tuple(
                    m.iter()
                        .map(|(k, c)| {
                            tuple(vec![
                                Basic::integer((*k as i64).into()),
                                Basic::from_rational(c.clone()),
                            ])
                        })
                        .collect(),
                )
            };
            let x = element(&a[2])?;
            let label = |t: String| sympy_extras_core::core::Symbol::new(&t, &[]).0;
            match (a[1].to_string().as_str(), a.len()) {
                ("to_str", 3) => label(field.to_str(&x)),
                ("name", 3) => label(field.name()),
                ("size", 3) => Basic::integer((field.size(&x) as i64).into()),
                ("invert", 3) => encode(&field.invert(&x).map_err(e)?),
                ("neg", 3) => encode(&field.neg(&x)),
                ("add", 4) => encode(&field.add(&x, &element(&a[3])?)),
                ("sub", 4) => encode(&field.sub(&x, &element(&a[3])?)),
                ("mul", 4) => encode(&field.mul(&x, &element(&a[3])?)),
                ("exquo", 4) => encode(&field.exquo(&x, &element(&a[3])?).map_err(e)?),
                ("conjugate", 4) => encode(&field.conjugate(&x, small(&a[3])? as usize).map_err(e)?),
                _ => return Err(wrong()),
            }
        }
        "domain_matrix" => {
            // [domain symbol ZZ/QQ/GF(p), operation symbol, matrix rows, (second matrix | power | target domain of
            // convert_to)[, domain of the second matrix, of the same kind (GF(q))]]
            use sympy_extras_core::matrices::domainmatrix::DomainMatrix;
            use sympy_extras_core::polys::domains::{Domain, FiniteField, QQ, ZZ};
            let wrong = || pyo3::exceptions::PyTypeError::new_err("wrong arguments");
            if a.len() < 3 {
                return Err(wrong());
            }
            let op: String = a[1].to_string();
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let rats = |m: &Basic| -> PyResult<Vec<Vec<sympy_extras_core::numbers::Rat>>> {
                m.args()
                    .iter()
                    .map(|r| {
                        r.args()
                            .iter()
                            .map(|v| v.as_rational().cloned().ok_or_else(wrong))
                            .collect()
                    })
                    .collect()
            };
            let prime_field = |name: &str| -> PyResult<FiniteField> {
                let p: u64 = name
                    .strip_prefix("GF(")
                    .and_then(|s| s.strip_suffix(')'))
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(wrong)?;
                FiniteField::new(p).map_err(e)
            };
            if op == "convert_to" && a.len() == 4 {
                // the matrix over the domain named by the last argument, as Tuple(Symbol(repr), rows)
                fn shown<K: Domain>(m: &DomainMatrix<K>) -> sympy_extras_core::error::PolyResult<Basic> {
                    let rows: Vec<Basic> = m
                        .rows
                        .iter()
                        .map(|r| {
                            let entries: Vec<Basic> = r
                                .iter()
                                .map(|v| m.domain.to_expr(v))
                                .collect::<sympy_extras_core::error::PolyResult<_>>()?;
                            Ok(Basic::new(Head::Tuple, entries))
                        })
                        .collect::<sympy_extras_core::error::PolyResult<_>>()?;
                    Ok(Basic::new(
                        Head::Tuple,
                        vec![
                            sympy_extras_core::core::Symbol::new(&m.to_str(), &[]).0,
                            Basic::new(Head::Tuple, rows),
                        ],
                    ))
                }
                let rational = DomainMatrix::new(
                    rats(&a[2])?,
                    QQ,
                    Some(a[2].args().first().map_or(0, |r| r.args().len())),
                )
                .map_err(e)?;
                let target: String = a[3].to_string();
                let converted = match (a[0].to_string().as_str(), target.as_str()) {
                    ("ZZ", t) => {
                        let integral = rational.convert_to(&ZZ).map_err(e)?;
                        match t {
                            "ZZ" => shown(&integral.convert_to(&ZZ).map_err(e)?),
                            "QQ" => shown(&integral.convert_to(&QQ).map_err(e)?),
                            _ => shown(&integral.convert_to(&prime_field(t)?).map_err(e)?),
                        }
                    }
                    ("QQ", "ZZ") => shown(&rational.convert_to(&ZZ).map_err(e)?),
                    ("QQ", "QQ") => shown(&rational.convert_to(&QQ).map_err(e)?),
                    ("QQ", t) => shown(&rational.convert_to(&prime_field(t)?).map_err(e)?),
                    _ => return Err(wrong()),
                };
                return to_python(py, &converted.map_err(e)?);
            }
            macro_rules! run {
                ($k:expr, $second:expr, $to:expr, $from:expr) => {{
                    let k = $k;
                    let second = $second;
                    let to_elem = $to;
                    let from_elem = $from;
                    let build_over = |m: &Basic, k: &_| -> PyResult<DomainMatrix<_>> {
                        let rows = rats(m)?
                            .into_iter()
                            .map(|r| r.iter().map(&to_elem).collect::<PyResult<Vec<_>>>())
                            .collect::<PyResult<Vec<_>>>()?;
                        let width: Option<usize> = if rows.is_empty() { Some(0) } else { None };
                        DomainMatrix::new(rows, Clone::clone(k), width).map_err(e)
                    };
                    // (the second matrix, over its own domain)
                    let build = |m: &Basic| build_over(m, &second);
                    let encode = |m: &DomainMatrix<_>| -> Basic {
                        tuple(
                            m.rows
                                .iter()
                                .map(|r| tuple(r.iter().map(&from_elem).collect()))
                                .collect(),
                        )
                    };
                    let ints = |v: &[usize]| tuple(v.iter().map(|i| Basic::integer((*i as i64).into())).collect());
                    let m = build_over(&a[2], &k)?;
                    match op.as_str() {
                        "det" => from_elem(&m.det().map_err(e)?),
                        "rank" => Basic::integer((m.rank().map_err(e)? as i64).into()),
                        "rref_den" => {
                            let (r, d, p) = m.rref_den().map_err(e)?;
                            tuple(vec![encode(&r), from_elem(&d), ints(&p)])
                        }
                        "rref" => {
                            let (r, p) = m.rref().map_err(e)?;
                            tuple(vec![encode(&r), ints(&p)])
                        }
                        "nullspace" => tuple(
                            m.nullspace()
                                .map_err(e)?
                                .iter()
                                .map(|v| tuple(v.iter().map(&from_elem).collect()))
                                .collect(),
                        ),
                        "inv_den" => {
                            let (n, d) = m.inv_den().map_err(e)?;
                            tuple(vec![encode(&n), from_elem(&d)])
                        }
                        "inv" => encode(&m.inv().map_err(e)?),
                        "charpoly" => tuple(m.charpoly().map_err(e)?.iter().map(&from_elem).collect()),
                        "adjugate" => encode(&m.adjugate().map_err(e)?),
                        "transpose" => encode(&m.transpose()),
                        "repr" => sympy_extras_core::core::Symbol::new(&m.to_str(), &[]).0,
                        "solve_den" if a.len() >= 4 => match m.solve_den(&build(&a[3])?).map_err(e)? {
                            None => tuple(Vec::new()),
                            Some((x, d)) => tuple(vec![encode(&x), from_elem(&d)]),
                        },
                        "mul" if a.len() >= 4 => encode(&m.mul(&build(&a[3])?).map_err(e)?),
                        "add" if a.len() >= 4 => encode(&m.add(&build(&a[3])?).map_err(e)?),
                        "sub" if a.len() >= 4 => encode(&m.sub(&build(&a[3])?).map_err(e)?),
                        "hstack" if a.len() >= 4 => encode(&m.hstack(&build(&a[3])?).map_err(e)?),
                        "pow" if a.len() == 4 => {
                            let n: i64 = a[3]
                                .as_rational()
                                .and_then(|v| i64::try_from(v.numerator()).ok())
                                .ok_or_else(wrong)?;
                            encode(&m.pow(n).map_err(e)?)
                        }
                        _ => return Err(wrong()),
                    }
                }};
            }
            match a[0].to_string().as_str() {
                "ZZ" => run!(
                    ZZ,
                    ZZ,
                    |v: &sympy_extras_core::numbers::Rat| -> PyResult<sympy_extras_core::numbers::Int> {
                        if v.is_int() {
                            Ok(v.numerator().clone())
                        } else {
                            Err(wrong())
                        }
                    },
                    |v: &sympy_extras_core::numbers::Int| Basic::integer(v.clone())
                ),
                "QQ" => run!(
                    QQ,
                    QQ,
                    |v: &sympy_extras_core::numbers::Rat| -> PyResult<sympy_extras_core::numbers::Rat> {
                        Ok(v.clone())
                    },
                    |v: &sympy_extras_core::numbers::Rat| Basic::from_rational(v.clone())
                ),
                name => {
                    let k: FiniteField = prime_field(name)?;
                    let second: FiniteField = match a.get(4) {
                        Some(other) => prime_field(&other.to_string())?,
                        None => k,
                    };
                    run!(
                        k,
                        second,
                        // (the residues)
                        |v: &sympy_extras_core::numbers::Rat| -> PyResult<u64> {
                            u64::try_from(v.numerator()).map_err(|_| wrong())
                        },
                        |v: &u64| Basic::integer(sympy_extras_core::numbers::Int::from(*v))
                    )
                }
            }
        }
        "polynomial_abstraction" => {
            use sympy_extras_core::assumptions::bounds as bd;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            if a.len() != 3 || !matches!(a[1].head(), Head::Tuple) {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let max: usize = a[2]
                .as_rational()
                .and_then(|v| usize::try_from(v.numerator()).ok())
                .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("max_variables"))?;
            match bd::polynomial_abstraction(&a[0], a[1].args(), max).map_err(e)? {
                None => tuple(Vec::new()),
                // the variables first: the bridge creates the Python dummies in
                // the order it meets them, which keeps their relative order
                Some(ab) => tuple(vec![
                    tuple(ab.variables),
                    ab.formula,
                    tuple(ab.constraints),
                    tuple(ab.requirements),
                ]),
            }
        }
        "igcd" | "ilcm" | "igcdex" | "mod_inverse" | "integer_nthroot" | "integer_log" | "num_digits" | "trailing" => {
            use sympy_extras_core::core::intfunc as inf;
            let mut ints: Vec<sympy_extras_core::numbers::Int> = Vec::new();
            for x in &a {
                match x.as_rational() {
                    Some(v) if v.is_int() => ints.push(v.numerator().clone()),
                    _ => return Err(pyo3::exceptions::PyTypeError::new_err("integers are expected")),
                }
            }
            let num = |v: sympy_extras_core::numbers::Int| Basic::integer(v);
            let boolean = sympy_extras_core::core::logic::boolean;
            match name {
                "igcd" => num(inf::igcd(&ints)),
                "ilcm" => num(inf::ilcm(&ints)),
                "igcdex" => {
                    let (x, y, g) = inf::igcdex(&ints[0], &ints[1]);
                    Basic::new(Head::Tuple, vec![num(x), num(y), num(g)])
                }
                "mod_inverse" => num(inf::mod_inverse(&ints[0], &ints[1]).map_err(e)?),
                "integer_nthroot" | "integer_log" => {
                    let (r, exact) = if name == "integer_nthroot" {
                        inf::integer_nthroot(&ints[0], &ints[1]).map_err(e)?
                    } else {
                        inf::integer_log(&ints[0], &ints[1]).map_err(e)?
                    };
                    Basic::new(Head::Tuple, vec![num(r), boolean(exact)])
                }
                "num_digits" => num(inf::num_digits(&ints[0], &ints[1]).map_err(e)?),
                _ => num(inf::trailing(&ints[0])),
            }
        }
        "match" => {
            // expr, pattern, exact (0 or 1), the bindings as Tuple(wild, value); the
            // bindings found as Tuple(Tuple(wild, value), ...) or false
            if a.len() < 3 {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let start: Vec<(Basic, Basic)> = a[3..]
                .iter()
                .map(|t| (t.args()[0].clone(), t.args()[1].clone()))
                .collect();
            match sympy_extras_core::core::matching::match_pattern(&a[0], &a[1], &start, a[2] != Basic::zero())
                .map_err(e)?
            {
                Some(found) => Basic::new(
                    Head::Tuple,
                    found
                        .into_iter()
                        .map(|(w, v)| Basic::new(Head::Tuple, vec![w, v]))
                        .collect(),
                ),
                None => sympy_extras_core::core::logic::false_(),
            }
        }
        "apply_function" => {
            // Symbol(the name of SymPy), the arguments: the evaluating function at them, whatever their number
            let name: String = a.first().map(|n| n.to_string()).unwrap_or_default();
            let Some(f) = sympy_extras_core::core::parsing::function_named(&name) else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("no function {}", name)));
            };
            sympy_extras_core::functions::apply_function(f, &a[1..]).map_err(e)?
        }
        "is_meromorphic" => {
            // True, False or Integer(0) for None
            match sympy_extras_core::core::meromorphic::is_meromorphic(&a[0], &a[1], &a[2]).map_err(e)? {
                Some(v) => sympy_extras_core::core::logic::boolean(v),
                None => Basic::zero(),
            }
        }
        "facts" => {
            // op (facts, normalize, to_predicates, to_polynomial, element), arguments ->
            // facts: Tuple(assumptions), domain or Tuple(), Tuple(symbols) -> Tuple(formula,
            //   Tuple(conjuncts), predicates, Tuple(real), Tuple(integer), polynomial);
            // normalize, to_predicates: formula; to_polynomial: formula, Tuple(real);
            // element: x, domain. None as Tuple()
            use sympy_extras_core::assumptions::facts as fc;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || tuple(Vec::new());
            match a[0].to_string().as_str() {
                "facts" => {
                    let domain: Option<&Basic> = if matches!(a[2].head(), Head::Tuple) {
                        None
                    } else {
                        Some(&a[2])
                    };
                    let f = fc::Facts::new(a[1].args(), domain, a[3].args()).map_err(e)?;
                    tuple(vec![
                        f.formula.clone(),
                        tuple(f.conjuncts.clone()),
                        f.predicates.clone(),
                        tuple(f.real.clone()),
                        tuple(f.integer.clone()),
                        f.polynomial.clone(),
                    ])
                }
                "normalize" => fc::normalize(&a[1]).map_err(e)?,
                "to_predicates" => fc::to_predicates(&a[1]).map_err(e)?.unwrap_or_else(none),
                "to_polynomial" => fc::to_polynomial(&a[1], a[2].args()).map_err(e)?.unwrap_or_else(none),
                "element" => fc::element(&a[1], &a[2]).map_err(e)?,
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "solve" => {
            // op: equation(f, x), lambert(f, x) -> Tuple of solutions, or the symbol NONE for None;
            // invert(f, x) -> Tuple(r, g); system(Tuple(equations), Tuple(unknowns)) -> Tuple of
            // solutions, each a Tuple of Tuple(unknown, value), or NONE
            use sympy_extras_core::solvers::{bivariate, solvers as sv};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "equation" => sv::solve_equation(&a[1], &a[2])
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "candidates" => sv::solve_equation_cases(&a[1], &a[2], false)
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                // the generic roots alone: solve_equation(f, x, lead_cases=False)
                "generic" => sv::solve_equation_with(&a[1], &a[2], true, false)
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                // (f, x, cases): solve_equation(f, x, cases, every_branch=True)
                "every_branch" => {
                    let cases: bool = !matches!(a[3].head(), Head::BooleanFalse);
                    sv::solve_equation_branches(&a[1], &a[2], cases, true, true)
                        .map_err(e)?
                        .map(tuple)
                        .unwrap_or_else(none)
                }
                // (f, x, v, real): radical_condition(f, x, v, real) -> Boolean or NONE
                "radical_condition" => {
                    let real: bool = matches!(a.get(4).map(|b| b.head()), Some(Head::BooleanTrue));
                    sv::radical_condition(&a[1], &a[2], &a[3], real)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                // (f, x) -> Tuple of Tuple(parameter, value)
                "radical_degree_values" => tuple(
                    sv::radical_degree_values(&a[1], &a[2])
                        .map_err(e)?
                        .into_iter()
                        .map(|(p, value)| tuple(vec![p, value]))
                        .collect(),
                ),
                // (f, x, v): the tower of the radicals of f, its elimination and the values at v: Tuple(indices,
                // Tuple(eliminant), values, bases, principal, subresultants, poles), or NONE
                "radical_values" => {
                    use sympy_extras_core::solvers::radical_equations as re;
                    let elimination = match re::radical_tower(&a[1], &a[2]).map_err(e)? {
                        None => None,
                        Some(tower) => re::eliminate(&tower).map_err(e)?,
                    };
                    let found = match &elimination {
                        None => None,
                        Some(elimination) => re::radical_values(elimination, &a[3]).map_err(e)?,
                    };
                    match (elimination, found) {
                        (Some(elimination), Some(found)) => tuple(vec![
                            tuple(elimination.tower.indices.iter().map(|q| Basic::int(*q)).collect()),
                            tuple(vec![elimination.eliminant]),
                            tuple(found.values),
                            tuple(found.bases),
                            tuple(
                                found
                                    .principal
                                    .into_iter()
                                    .map(sympy_extras_core::core::logic::boolean)
                                    .collect(),
                            ),
                            tuple(found.subresultants),
                            tuple(found.poles),
                        ]),
                        _ => none(),
                    }
                }
                // (f, Tuple(unknowns)) -> f
                "poles_as_zeros" => sv::poles_as_zeros(&a[1], a[2].args()).map_err(e)?,
                // (Tuple(point), Tuple(family), Tuple(unknowns)) -> Boolean
                "contained_family" => sympy_extras_core::core::logic::boolean(
                    sv::contained_family(a[1].args(), a[2].args(), a[3].args()).map_err(e)?,
                ),
                // (slope, offset) -> Tuple of Tuple(step, start), or NONE
                "integer_lattice" => {
                    match sympy_extras_core::assumptions::solve::integer_lattice(&a[1], &a[2]).map_err(e)? {
                        None => none(),
                        Some(found) => tuple(
                            found
                                .into_iter()
                                .map(|(step, start)| tuple(vec![Basic::integer(step), Basic::integer(start)]))
                                .collect(),
                        ),
                    }
                }
                // (Tuple(equations), Tuple(Tuple(parameter, set), ...)) -> Tuple of Tuple(values, new
                // parameters), both Tuples of pairs, or NONE
                "integer_solutions" => {
                    let parameters: Vec<(Basic, Basic)> = a[2]
                        .args()
                        .iter()
                        .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
                        .collect();
                    let pairs = |v: Vec<(Basic, Basic)>| tuple(v.into_iter().map(|(k, w)| tuple(vec![k, w])).collect());
                    match sympy_extras_core::assumptions::solve::integer_solutions(a[1].args(), &parameters, 0)
                        .map_err(e)?
                    {
                        None => none(),
                        Some(found) => tuple(
                            found
                                .into_iter()
                                .map(|(values, fresh)| tuple(vec![pairs(values), pairs(fresh)]))
                                .collect(),
                        ),
                    }
                }
                "lambert" => bivariate::solve_lambert(&a[1], &a[2])
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "invert" => {
                    let (r, g) = sv::invert(&a[1], &a[2], &Basic::zero()).map_err(e)?;
                    tuple(vec![r, g])
                }
                // a fourth argument true: solve_system(equations, unknowns, principal=True)
                "system" => match sv::solve_system_with(
                    a[1].args(),
                    a[2].args(),
                    matches!(a.get(3).map(|b| b.head()), Some(Head::BooleanTrue)),
                )
                .map_err(e)?
                {
                    None => none(),
                    Some(solutions) => tuple(
                        solutions
                            .into_iter()
                            .map(|s| tuple(s.into_iter().map(|(k, v)| tuple(vec![k, v])).collect()))
                            .collect(),
                    ),
                },
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "lie" => {
            // op: symmetries(eqs, funcs, degree, basis, superposition) -> Tuple of Tuple(Tuple(xi),
            // Tuple(eta), Symbol(generator)); check(eqs, funcs, Tuple(xi + eta)) -> bool;
            // condition(eqs, funcs, Tuple(xi + eta)) -> Tuple; system(eqs, funcs) -> Tuple(Tuple(eqs),
            // Tuple(unknowns), Tuple(base)); janet(eqs, funcs) -> dimension; leading(eqs, funcs) ->
            // Tuple of Tuple(jet, value); characteristic/commutator/prolong on symmetries
            use sympy_extras_core::solvers::lie;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let small = |b: &Basic| -> PyResult<u32> {
                b.to_string()
                    .parse::<u32>()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a small integer"))
            };
            let funcs = a[2].args();
            match a[0].to_string().as_str() {
                "symmetries" => tuple(
                    lie::symmetries(
                        a[1].args(),
                        funcs,
                        small(&a[3])?,
                        a[4].args(),
                        a[5].to_string() == "True",
                    )
                    .map_err(e)?
                    .into_iter()
                    .map(|s| {
                        let g = sympy_extras_core::core::symbol::Symbol::new(&s.generator(), &[]).0;
                        tuple(vec![tuple(s.xi), tuple(s.eta), g])
                    })
                    .collect(),
                ),
                "check" => sympy_extras_core::core::logic::boolean(
                    lie::check_symmetry(a[1].args(), funcs, a[3].args()).map_err(e)?,
                ),
                "condition" => tuple(lie::infinitesimal_condition(a[1].args(), funcs, a[3].args()).map_err(e)?),
                // Tuple(e, f): back(forward(e)), and expand(forward(e) - forward(f))
                "partials" => {
                    let partials = sympy_extras_core::solvers::undefinedpartials::UndefinedPartials::new();
                    let first = partials.forward(&a[1].args()[0]).map_err(e)?;
                    let second = partials.forward(&a[1].args()[1]).map_err(e)?;
                    let difference = sympy_extras_core::core::add::sub(&first, &second).map_err(e)?;
                    tuple(vec![
                        partials.back(&first).map_err(e)?,
                        sympy_extras_core::core::function::expand_default(&difference).map_err(e)?,
                    ])
                }
                "system" => {
                    let (sys, unknowns, base) = lie::determining_system(a[1].args(), funcs).map_err(e)?;
                    tuple(vec![tuple(sys), tuple(unknowns), tuple(base)])
                }
                "janet" => lie::symmetry_janet_basis(a[1].args(), funcs)
                    .map_err(e)?
                    .dimension()
                    .map_err(e)?,
                "leading" => {
                    let jets = lie::JetSpace::new(funcs).map_err(e)?;
                    let eqs: Vec<Basic> = a[1]
                        .args()
                        .iter()
                        .map(|q| jets.to_jet(q))
                        .collect::<Result<_, _>>()
                        .map_err(e)?;
                    tuple(
                        lie::leading_derivatives(&jets, &eqs)
                            .map_err(e)?
                            .into_iter()
                            .map(|(k, v)| tuple(vec![k, v]))
                            .collect(),
                    )
                }
                "symmetry" => {
                    // symmetry(_, funcs, Tuple(xi + eta), what, [other / order / expr])
                    let jets = lie::JetSpace::new(funcs).map_err(e)?;
                    let p = jets.p();
                    let s =
                        lie::Symmetry::new(&jets, a[3].args()[..p].to_vec(), a[3].args()[p..].to_vec()).map_err(e)?;
                    match a[4].to_string().as_str() {
                        "characteristic" => tuple(s.characteristic().map_err(e)?),
                        "commutator" => {
                            let o = lie::Symmetry::new(&jets, a[5].args()[..p].to_vec(), a[5].args()[p..].to_vec())
                                .map_err(e)?;
                            let c = s.commutator(&o).map_err(e)?;
                            tuple(vec![tuple(c.xi), tuple(c.eta)])
                        }
                        "apply" => s.apply(&jets.to_jet(&a[5]).map_err(e)?).map_err(e)?,
                        "generator" => sympy_extras_core::core::symbol::Symbol::new(&s.generator(), &[]).0,
                        other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
                    }
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "series" => {
            // op: order(e, Tuple(Tuple(x, p), ...)); contains(o, e) -> bool or the empty Tuple;
            // leading(e, Tuple(symbols)); leadterm(e, x) -> Tuple(c, e); nseries(e, x, n);
            // series(e, x, x0, n, Symbol(dir)); getn(e) -> n or the empty Tuple;
            // extract(e, Tuple(symbols)) -> Tuple of Tuple(term, order); subs(e, old, new);
            // add(Tuple(terms)), mul(Tuple(factors)), pow(b, e) evaluated; dir(e, x, cdir);
            // diff(e, s), s a symbol or an applied undefined function
            use sympy_extras_core::core::{order as od, series as sr};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let small = |b: &Basic| -> PyResult<i64> {
                b.to_string()
                    .parse::<i64>()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a small integer"))
            };
            match a[0].to_string().as_str() {
                "order" => {
                    let limits: Vec<(Basic, Basic)> = a[2]
                        .args()
                        .iter()
                        .map(|t| (t.args()[0].clone(), t.args()[1].clone()))
                        .collect();
                    od::order(&a[1], &limits).map_err(e)?
                }
                "contains" => match od::contains(&a[1], &a[2]).map_err(e)? {
                    Some(v) => sympy_extras_core::core::logic::boolean(v),
                    None => tuple(vec![]),
                },
                // (leading_logx, e, x, logx)
                "leading_logx" => sr::as_leading_term(&a[1], &a[2..3], Some(&a[3]), &Basic::zero()).map_err(e)?,
                // (leading, e, Tuple(symbols)[, cdir[, logx]])
                "leading" => {
                    let cdir: Basic = a.get(3).cloned().unwrap_or_else(Basic::zero);
                    sr::as_leading_term(&a[1], a[2].args(), a.get(4), &cdir).map_err(e)?
                }
                // (eval_nseries, e, x, n, cdir[, logx]): `_eval_nseries`
                "eval_nseries" => sr::eval_nseries(&a[1], &a[2], small(&a[3])?, a.get(5), &a[4]).map_err(e)?,
                // (moving_side, d, t) -> -1 | 0 | 1, or Tuple() for None
                "moving_side" => {
                    match sympy_extras_core::core::series_inverse::moving_side(&a[1], &a[2]).map_err(e)? {
                        Some(side) => Basic::int(side),
                        None => tuple(vec![]),
                    }
                }
                "leadterm" => {
                    let (c, ex) = sr::leadterm(&a[1], &a[2], None, &Basic::zero()).map_err(e)?;
                    tuple(vec![c, ex])
                }
                "nseries" => sr::nseries(&a[1], &a[2], small(&a[3])?, None, &Basic::zero()).map_err(e)?,
                // (nseries_logx, e, x, n, logx)
                "nseries_logx" => sr::nseries(&a[1], &a[2], small(&a[3])?, Some(&a[4]), &Basic::zero()).map_err(e)?,
                "series" => sr::series(
                    &a[1],
                    Some(&a[2]),
                    &a[3],
                    small(&a[4])?,
                    &a[5].to_string(),
                    None,
                    &Basic::zero(),
                )
                .map_err(e)?,
                "solve_for" => od::solve_for(&a[1], &a[2]).map_err(e)?.unwrap_or_else(|| tuple(vec![])),
                "getn" => od::getn(&a[1]).map_err(e)?.unwrap_or_else(|| tuple(vec![])),
                "extract" => tuple(
                    od::extract_leading_order(&a[1], a[2].args(), None)
                        .map_err(e)?
                        .into_iter()
                        .map(|(t, o)| tuple(vec![t, o]))
                        .collect(),
                ),
                "subs" => sympy_extras_core::core::subs::subs(&a[1], &a[2], &a[3]).map_err(e)?,
                "add" => sympy_extras_core::core::add::add(a[1].args()).map_err(e)?,
                "mul" => sympy_extras_core::core::mul::mul(a[1].args()).map_err(e)?,
                "pow" => sympy_extras_core::core::power::pow(&a[1], &a[2]).map_err(e)?,
                "dir" => sr::dir(&a[1], &a[2], &a[3]).map_err(e)?,
                "diff" => sympy_extras_core::core::function::diff(&a[1], &[(a[2].clone(), 1)]).map_err(e)?,
                "aseries" => {
                    // aseries(e, x, n, bound, Symbol(hir))
                    let n: i64 = a[3].to_string().parse().unwrap_or(6);
                    let bound: i64 = a[4].to_string().parse().unwrap_or(0);
                    sr::aseries(&a[1], &a[2], n, bound, a[5].to_string() == "True").map_err(e)?
                }
                // (order_in, o, other) -> true | false: `other in o`
                "order_in" => sympy_extras_core::core::logic::boolean(od::is_in(&a[1], &a[2]).map_err(e)?),
                // (limit, e, z, z0, dir), (limit_with_cases, e, z, z0, dir): limit(e, z, z0, dir[, cases=True]),
                // dir a symbol named as the side or a number
                "limit" => {
                    sympy_extras_core::core::limits::limit_towards(&a[1], &a[2], &a[3], &a[4], false).map_err(e)?
                }
                "limit_with_cases" => {
                    sympy_extras_core::core::limits::limit_towards(&a[1], &a[2], &a[3], &a[4], true).map_err(e)?
                }
                // (vanishes_on_the_way, e, z, z0, dir) -> true | false
                "vanishes_on_the_way" => {
                    if sympy_extras_core::core::limits::vanishes_on_the_way(&a[1], &a[2], &a[3], &a[4].to_string())
                        .map_err(e)?
                    {
                        sympy_extras_core::core::logic::true_()
                    } else {
                        sympy_extras_core::core::logic::false_()
                    }
                }
                // (hidden_zero, c); (contradicted, e, found, z, z0, dir) -> true | false
                "hidden_zero" => {
                    let found: bool = sympy_extras_core::core::limits::hidden_zero(&a[1]).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(found)
                }
                "contradicted" => {
                    use sympy_extras_core::series::branchcuts::contradicted;
                    let found: bool = contradicted(&a[1], &a[2], &a[3], &a[4], &a[5].to_string()).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(found)
                }
                // (values_are_noise, e, z, z0, dir) -> true | false
                "values_are_noise" => {
                    use sympy_extras_core::core::limits::values_are_noise;
                    let found: bool = values_are_noise(&a[1], &a[2], &a[3], &a[4].to_string()).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(found)
                }
                // (undecided_cut, e, found, z, z0, dir) -> the expression or Tuple()
                "undecided_cut" => {
                    use sympy_extras_core::series::branchcuts::undecided_cut;
                    undecided_cut(&a[1], &a[2], &a[3], &a[4], &a[5].to_string())
                        .map_err(e)?
                        .unwrap_or_else(|| tuple(vec![]))
                }
                // (tractable_at_infinity, f(args)[, limitvar]), (rewrite_intractable, helper(args)) -> the
                // expression or Tuple(); (unbounded_order, e, x) -> true | false; (within_sector, point, p, q,
                // true | false); (infinite_direction, point) -> the number or Tuple()
                "tractable_at_infinity" => {
                    use sympy_extras_core::functions::special::tractable::tractable_at_infinity;
                    tractable_at_infinity(&a[1], a[1].args(), a.get(2))
                        .map_err(e)?
                        .unwrap_or_else(|| tuple(vec![]))
                }
                "rewrite_intractable" => match a[1].head() {
                    Head::Function(f) => {
                        sympy_extras_core::functions::special::tractable::rewrite_intractable(*f, a[1].args())
                            .map_err(e)?
                            .unwrap_or_else(|| tuple(vec![]))
                    }
                    _ => tuple(vec![]),
                },
                "unbounded_order" => {
                    use sympy_extras_core::functions::special::tractable::unbounded_order;
                    sympy_extras_core::core::logic::boolean(unbounded_order(&a[1], &a[2]).map_err(e)?)
                }
                "within_sector" => {
                    use sympy_extras_core::functions::special::gamma_functions::within_sector;
                    let closed: bool = a[4] == sympy_extras_core::core::logic::true_();
                    let inside: bool = within_sector(&a[1], (small(&a[2])?, small(&a[3])?), closed).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(inside)
                }
                "infinite_direction" => {
                    sympy_extras_core::functions::special::gamma_functions::infinite_direction(&a[1])
                        .map_err(e)?
                        .unwrap_or_else(|| tuple(vec![]))
                }
                // (reflected, e, z, z0, dir); (oscillation_limit, e, z, z0, dir, true | false);
                // (partial_fraction_sum, f, i, low, high) -> the expression or Tuple()
                "reflected" => sympy_extras_core::series::reflection::reflected(&a[1], &a[2], &a[3], &a[4].to_string())
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "oscillation_limit" => {
                    use sympy_extras_core::series::oscillation::oscillation_limit;
                    let exact: bool = a[5] == sympy_extras_core::core::logic::true_();
                    oscillation_limit(&a[1], &a[2], &a[3], &a[4].to_string(), exact)
                        .map_err(e)?
                        .unwrap_or_else(|| tuple(vec![]))
                }
                // (takes_both_signs, e, z, z0, dir[, true | false]) -> true | false
                "takes_both_signs" => {
                    use sympy_extras_core::series::oscillation::takes_both_signs;
                    let within: bool = a.get(5).map_or(true, |w| *w == sympy_extras_core::core::logic::true_());
                    let found: bool = takes_both_signs(&a[1], &a[2], &a[3], &a[4].to_string(), within).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(found)
                }
                // (bounds_are_values, e, found, z, z0, dir) -> true | false
                "bounds_are_values" => {
                    use sympy_extras_core::series::oscillation::bounds_are_values;
                    let found: bool = bounds_are_values(&a[1], &a[2], &a[3], &a[4], &a[5].to_string()).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(found)
                }
                // (enclosed_limit, e, x, x0), (limit_by_parts, e, x) -> the limit or Tuple();
                // (nested_gamma_functions, e, x) -> true | false
                "enclosed_limit" => sympy_extras_core::series::enclosures::enclosed_limit(&a[1], &a[2], &a[3])
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "limit_by_parts" => sympy_extras_core::series::enclosures::limit_by_parts(&a[1], &a[2], 0)
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "nested_gamma_functions" => sympy_extras_core::core::logic::boolean(
                    sympy_extras_core::series::enclosures::nested_gamma_functions(&a[1], &a[2]),
                ),
                "partial_fraction_sum" => {
                    sympy_extras_core::concrete::sum_checks::partial_fraction_sum(&a[1], &a[2], &a[3], &a[4])
                        .map_err(e)?
                        .unwrap_or_else(|| tuple(vec![]))
                }
                // (name, e, z, z0[, dir]) -> the expression or Tuple()
                "without_catalan" => {
                    sympy_extras_core::series::limitrules::without_catalan(&a[1], &a[2], &a[3]).map_err(e)?
                }
                "limit_by_gammas"
                | "with_cases_at_poles"
                | "modulus_limit"
                | "equivalent_limit"
                | "airy_ray_limit"
                | "sine_integrals_in_waves"
                | "bessel_in_waves"
                | "heuristics" => {
                    use sympy_extras_core::series::limitrules as lr;
                    let rule = match a[0].to_string().as_str() {
                        "limit_by_gammas" => lr::limit_by_gammas,
                        "with_cases_at_poles" => lr::with_cases_at_poles,
                        "modulus_limit" => lr::modulus_limit,
                        "airy_ray_limit" => lr::airy_ray_limit,
                        "sine_integrals_in_waves" => sympy_extras_core::series::oscillation::sine_integrals_in_waves,
                        "bessel_in_waves" => sympy_extras_core::series::oscillation::bessel_in_waves,
                        "heuristics" => sympy_extras_core::core::limits::heuristics,
                        _ => lr::equivalent_limit,
                    };
                    rule(&a[1], &a[2], &a[3], &a[4].to_string())
                        .map_err(e)?
                        .unwrap_or_else(|| tuple(vec![]))
                }
                // (with_rising_factorials | with_regular_gammas, closed, b);
                // (joined_cases, value, f, i, a, b)
                // (common_zeros, Tuple(conditions), Tuple(parameters)) -> Tuple of Tuple(condition, Tuple(p, v)...);
                // (sum_convergence_conditions, term, k, Tuple(parameters)) -> Tuple of them or NONE;
                // (infinite_rational_product, term, k, m) -> the product or NONE
                "common_zeros" => tuple(
                    sympy_extras_core::concrete::common_zeros::common_zeros(a[1].args(), a[2].args())
                        .map_err(e)?
                        .into_iter()
                        .map(|(condition, rule)| {
                            let mut parts: Vec<Basic> = vec![condition];
                            parts.extend(rule.into_iter().map(|(p, v)| tuple(vec![p, v])));
                            tuple(parts)
                        })
                        .collect(),
                ),
                "sum_convergence_conditions" => {
                    use sympy_extras_core::concrete::common_zeros::sum_convergence_conditions;
                    sum_convergence_conditions(&a[1], &a[2], a[3].args())
                        .map_err(e)?
                        .map(tuple)
                        .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0)
                }
                "infinite_rational_product" => {
                    sympy_extras_core::concrete::products::infinite_rational_product(&a[1], &a[2], &a[3])
                        .map_err(e)?
                        .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0)
                }
                "plain_factorials" => sympy_extras_core::concrete::products::plain_factorials(&a[1]).map_err(e)?,
                // (mahler_telescoper, R, u, q) -> Tuple(c, g) or NONE
                "mahler_telescoper" => {
                    let q: i64 = a[3]
                        .to_string()
                        .parse()
                        .map_err(|_| pyo3::exceptions::PyValueError::new_err("the power q"))?;
                    sympy_extras_core::concrete::products::mahler_telescoper(&a[1], &a[2], q)
                        .map_err(e)?
                        .map(|(c, g)| tuple(vec![c, g]))
                        .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0)
                }
                // (telescoping_product, term, k, a, n) -> an expression or NONE
                "telescoping_product" => {
                    let limits = (a[2].clone(), a[3].clone(), a[4].clone());
                    sympy_extras_core::concrete::products::telescoping_product(&a[1], &limits)
                        .map_err(e)?
                        .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0)
                }
                "with_rising_factorials" => {
                    sympy_extras_core::concrete::sum_checks::with_rising_factorials(&a[1], &a[2]).map_err(e)?
                }
                "with_regular_gammas" => {
                    sympy_extras_core::concrete::sum_checks::with_regular_gammas(&a[1], &a[2]).map_err(e)?
                }
                // (without_redundant_cases, value); (with_range_condition, value, f, i, a, b);
                // (divergent_series, e) -> true | false; (term_at, f, i, j)
                "without_redundant_cases" => {
                    sympy_extras_core::concrete::sum_checks::without_redundant_cases(&a[1]).map_err(e)?
                }
                "with_range_condition" => {
                    use sympy_extras_core::concrete::sum_checks::with_range_condition;
                    with_range_condition(&a[1], &a[2], &a[3], &a[4], &a[5], false).map_err(e)?
                }
                // (vanishing_below, f, i) -> an integer | NONE; (with_constant_below, value, f, i, a, b)
                "vanishing_below" => sympy_extras_core::concrete::sum_checks::vanishing_below(&a[1], &a[2])
                    .map_err(e)?
                    .map_or_else(
                        || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
                        Basic::int,
                    ),
                "with_constant_below" => {
                    use sympy_extras_core::concrete::sum_checks::with_constant_below;
                    with_constant_below(&a[1], &a[2], &a[3], &a[4], &a[5]).map_err(e)?
                }
                "divergent_series" => {
                    let found: bool = sympy_extras_core::simplify::hyperexpand::divergent_series(&a[1]).map_err(e)?;
                    sympy_extras_core::core::logic::boolean(found)
                }
                "term_at" => sympy_extras_core::concrete::sum_checks::term_at(&a[1], &a[2], &a[3]).map_err(e)?,
                "joined_cases" => {
                    sympy_extras_core::concrete::sum_checks::joined_cases(&a[1], &a[2], &a[3], &a[4], &a[5])
                        .map_err(e)?
                }
                // (polar_sheet, z) -> Tuple(re, im, n) of the value and the sheet, or Tuple()
                "polar_sheet" => match sympy_extras_core::functions::elementary::polar::polar_sheet(&a[1], 60) {
                    None => tuple(vec![]),
                    Some((w, n)) => {
                        let (re, im) = sympy_extras_core::core::evalf::parts(&w);
                        let near = |x: f64| Basic::int((x * 1e9).round() as i64);
                        tuple(vec![
                            near(re.to_f64().value()),
                            near(im.to_f64().value()),
                            Basic::int(n),
                        ])
                    }
                },
                // (lerch_expansion_at_one, s, a, w, terms) -> the expansion or Tuple()
                "lerch_expansion_at_one" => {
                    sympy_extras_core::functions::special::zeta_functions::lerch_expansion_at_one(
                        &a[1],
                        &a[2],
                        &a[3],
                        small(&a[4])?,
                    )
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![]))
                }
                // (open_interval, e) -> Tuple(low, high) or Tuple()
                "open_interval" => match sympy_extras_core::core::assumptions::open_interval(&a[1]) {
                    Some((low, high)) => tuple(vec![Basic::from_rational(low), Basic::from_rational(high)]),
                    None => tuple(vec![]),
                },
                "residue" => sympy_extras_core::series::residues::residue(&a[1], &a[2], &a[3]).map_err(e)?,
                "gruntz" => {
                    sympy_extras_core::core::limits::gruntz(&a[1], &a[2], &a[3], &a[4].to_string()).map_err(e)?
                }
                "lseries" => {
                    // lseries(e, x, x0, Symbol(dir), count): the first count terms
                    let mut it = sr::LSeries::new(&a[1], Some(&a[2]), &a[3], &a[4].to_string(), None, &Basic::zero())
                        .map_err(e)?;
                    let mut out: Vec<Basic> = Vec::new();
                    for _ in 0..small(&a[5])? {
                        match it.next_term().map_err(e)? {
                            Some(t) => out.push(t),
                            None => break,
                        }
                    }
                    tuple(out)
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "gosper" => {
            // op: term(f, n), sum(f, n), sum(f, Tuple(k, a, b)), normal(f, g, n) -> Tuple(Z*A, B, C)
            // in n, hypersimp(f, k), ratio(f, k); None is the symbol NONE
            use sympy_extras_core::concrete::gosper as gs;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "term" => gs::gosper_term(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "sum" => {
                    if matches!(a[2].head(), Head::Tuple) {
                        let t = a[2].args();
                        gs::gosper_sum(&a[1], &t[0], Some((&t[1], &t[2])))
                            .map_err(e)?
                            .unwrap_or_else(none)
                    } else {
                        gs::gosper_sum(&a[1], &a[2], None).map_err(e)?.unwrap_or_else(none)
                    }
                }
                "normal" => {
                    let (za, b, c) = gs::gosper_normal(&a[1], &a[2], &a[3]).map_err(e)?;
                    tuple(vec![
                        za.as_expr(&a[3]).map_err(e)?,
                        b.as_expr(&a[3]).map_err(e)?,
                        c.as_expr(&a[3]).map_err(e)?,
                    ])
                }
                // (dispersion, A, B, n) -> the Tuple of the shifts | NONE
                "dispersion" => {
                    let monic = |p: &Basic| gs::UPoly::of(p, &a[3]).and_then(|p| p.monic()).map_err(e);
                    match gs::dispersion_set(&monic(&a[1])?, &monic(&a[2])?, &a[3]).map_err(e)? {
                        Some(shifts) => tuple(shifts.into_iter().map(Basic::int).collect()),
                        None => none(),
                    }
                }
                "hypersimp" => gs::hypersimp(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "ratio" => gs::consecutive_ratio(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "intervals" => {
            // op: evaluate(expr, Tuple(Tuple(symbol, lo, hi), ...)) -> Tuple(a, b) (exact, oo) or NONE
            use sympy_extras_core::assumptions::intervals as iv;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let small_usize = |b: &Basic| -> PyResult<usize> {
                b.to_string()
                    .parse::<usize>()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a small integer"))
            };
            let signs_tuple = |s: Option<iv::Signs>| -> Basic {
                match s {
                    Some(v) => Basic::new(Head::Tuple, v.into_iter().map(|k| Basic::int(k as i64)).collect()),
                    None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
                }
            };
            let bx: iv::Box = a[2]
                .args()
                .iter()
                .map(|t| (t.args()[0].clone(), (t.args()[1].clone(), t.args()[2].clone())))
                .collect();
            match a[0].to_string().as_str() {
                "evaluate" => match iv::evaluate(&a[1], &bx) {
                    Some(v) => tuple(vec![iv::to_expr(&v.a), iv::to_expr(&v.b)]),
                    None => none(),
                },
                // signs_on_box(expr, box, max_boxes, weak), range_on_box(expr, box),
                // monotone_range / corner_signs(expr, box, Tuple(Tuple(symbol, left_open, right_open))),
                // corner_value(expr, box, Tuple(Tuple(symbol, value))), isolate_signs(f, Tuple(), x, piece,
                // max_boxes), certified_sign(value, Tuple()), certified_compare(a, Tuple(), b)
                "signs_on_box" => {
                    let weak = matches!(a[4].head(), Head::BooleanTrue);
                    signs_tuple(iv::signs_on_box(&a[1], &bx, small_usize(&a[3])?, weak).map_err(e)?)
                }
                "range_on_box" => iv::range_on_box(&a[1], &bx).map_err(e)?.unwrap_or_else(none),
                "monotone_range" | "corner_signs" => {
                    let openness: iv::Openness = a[3]
                        .args()
                        .iter()
                        .map(|t| {
                            (
                                t.args()[0].clone(),
                                (
                                    matches!(t.args()[1].head(), Head::BooleanTrue),
                                    matches!(t.args()[2].head(), Head::BooleanTrue),
                                ),
                            )
                        })
                        .collect();
                    if a[0].to_string() == "monotone_range" {
                        iv::monotone_range(&a[1], &bx, &openness, None, 40)
                            .map_err(e)?
                            .unwrap_or_else(none)
                    } else {
                        signs_tuple(iv::corner_signs(&a[1], &bx, &openness, None, 40).map_err(e)?)
                    }
                }
                "corner_value" => {
                    let corner: iv::Corner = a[3]
                        .args()
                        .iter()
                        .map(|t| (t.args()[0].clone(), t.args()[1].clone()))
                        .collect();
                    let bref: Option<&iv::Box> = if bx.is_empty() { None } else { Some(&bx) };
                    iv::corner_value(&a[1], &corner, bref).map_err(e)?.unwrap_or_else(none)
                }
                "isolate_signs" => signs_tuple(iv::isolate_signs(&a[1], &a[3], &a[4], small_usize(&a[5])?).map_err(e)?),
                "certified_sign" => match sympy_extras_core::assumptions::analysis::certified_sign(&a[1]).map_err(e)? {
                    Some(s) => Basic::int(s as i64),
                    None => none(),
                },
                "certified_compare" => {
                    match sympy_extras_core::assumptions::analysis::certified_compare(&a[1], &a[3]).map_err(e)? {
                        Some(s) => Basic::int(s as i64),
                        None => none(),
                    }
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "analysis" => {
            // op: domain_of(x, Tuple(assumptions)), between(p, q), sorted(Tuple(values)),
            // real_zeros_in(f, x, domain) -> Tuple(found, Tuple(zeros)); None is the symbol NONE
            use sympy_extras_core::assumptions::analysis as an;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let signs_out = |s: Option<sympy_extras_core::assumptions::intervals::Signs>| -> Basic {
                match s {
                    Some(v) => Basic::new(Head::Tuple, v.into_iter().map(|k| Basic::int(k as i64)).collect()),
                    None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
                }
            };
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "domain_of" => {
                    let facts = sympy_extras_core::assumptions::facts::Facts::new(a[2].args(), None, &[]).map_err(e)?;
                    an::domain_of(&a[1], &facts).map_err(e)?.unwrap_or_else(none)
                }
                "between" => an::between(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "sorted" => an::sorted_constants(a[1].args())
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "real_zeros_in" => {
                    let (found, zeros) = an::real_zeros_in(&a[1], &a[2], &a[3]).map_err(e)?;
                    tuple(vec![sympy_extras_core::core::logic::boolean(found), tuple(zeros)])
                }
                // sign_on(f, x, domain), continuous(f, x, domain), finite_zeros(f, x, domain),
                // decide(atom, Tuple(assumptions)), box_of(Tuple(symbols), Tuple(assumptions)) ->
                // Tuple(Tuple(Tuple(s, lo, hi)...), Tuple(Tuple(s, lo_open, hi_open)...)),
                // signs_multivariate(f, Tuple(symbols), Tuple(assumptions))
                "sign_on" => signs_out(an::sign_on(&a[1], &a[2], &a[3], 1).map_err(e)?),
                "continuous" => {
                    sympy_extras_core::core::logic::boolean(an::continuous_on(&a[1], &a[2], &a[3]).map_err(e)?)
                }
                "finite_zeros" => an::finite_zeros(&a[1], &a[2], &a[3])
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "decide" => {
                    let facts = sympy_extras_core::assumptions::facts::Facts::new(a[2].args(), None, &[]).map_err(e)?;
                    match an::decide_relational(&a[1], &facts).map_err(e)? {
                        Some(v) => sympy_extras_core::core::logic::boolean(v),
                        None => none(),
                    }
                }
                "box_of" => {
                    let facts = sympy_extras_core::assumptions::facts::Facts::new(a[2].args(), None, &[]).map_err(e)?;
                    match an::box_of(a[1].args(), &facts).map_err(e)? {
                        Some((bx, op)) => tuple(vec![
                            tuple(bx.into_iter().map(|(s, (l, h))| tuple(vec![s, l, h])).collect()),
                            tuple(
                                op.into_iter()
                                    .map(|(s, (l, h))| {
                                        tuple(vec![
                                            s,
                                            sympy_extras_core::core::logic::boolean(l),
                                            sympy_extras_core::core::logic::boolean(h),
                                        ])
                                    })
                                    .collect(),
                            ),
                        ]),
                        None => none(),
                    }
                }
                "signs_multivariate" => {
                    let facts = sympy_extras_core::assumptions::facts::Facts::new(a[3].args(), None, &[]).map_err(e)?;
                    signs_out(an::signs_multivariate(&a[1], a[2].args(), &facts).map_err(e)?)
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "transcendental" => {
            // op: solve(formula, x, lambert, domain_rule) -> set or NONE; polynomialize(formula, x) -> Tuple(formula,
            // variable, argument, Symbol(family), order, special) or NONE; linear(relation, x);
            // interval_cases(set) -> Tuple of Tuple(condition, set)
            use sympy_extras_core::solvers::transcendental as tr;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "solve" => {
                    let lambert = !matches!(a.get(3).map(|b| b.head()), Some(Head::BooleanFalse));
                    tr::solve_transcendental_by_rule(
                        &a[1],
                        &a[2],
                        None,
                        None,
                        lambert,
                        domain_rule(a.get(4)).map_err(e)?,
                    )
                    .map_err(e)?
                    .unwrap_or_else(none)
                }
                "polynomialize" => match tr::polynomialize(&a[1], &a[2]).map_err(e)? {
                    Some(r) => {
                        let family = match r.family {
                            tr::Family::Exp => "exp",
                            tr::Family::Trig => "trig",
                            tr::Family::Log => "log",
                            tr::Family::Root => "root",
                        };
                        tuple(vec![
                            r.formula.clone(),
                            r.variable.clone(),
                            r.argument.clone(),
                            sympy_extras_core::core::symbol::Symbol::new(family, &[]).0,
                            Basic::int(r.order),
                            r.special.clone(),
                        ])
                    }
                    None => none(),
                },
                "linear" => tr::linear_solution(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                // complex_exponential(f, x) -> set or NONE; merged_families(set) -> set;
                // family_without(family, removed), without(set, removed) -> set or NONE
                "complex_exponential" => tr::solve_complex_exponential(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "merged_families" => tr::merged_families(&a[1]).map_err(e)?,
                "family_without" => tr::family_without(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "without" => tr::without(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "interval_cases" => tuple(
                    tr::interval_cases(&a[1])
                        .map_err(e)?
                        .into_iter()
                        .map(|(condition, members)| tuple(vec![condition, members]))
                        .collect(),
                ),
                // (relation, x, domain[, generic])
                "solveset" => {
                    let generic = a.get(4).is_some_and(|g| g.to_string() == "yes");
                    sympy_extras_core::solvers::solveset::solveset_with(&a[1], &a[2], &a[3], generic).map_err(e)?
                }
                // tidy(condition) -> condition; alternatives(condition) -> Tuple of conditions;
                // truth_alone(condition) -> Tuple(solved, truth or NONE); restricted_to(set, Tuple(regions), x)
                // -> set or NONE; real_root_form(v) -> Tuple(on_ray, form) or NONE
                "tidy" => tr::tidy(&a[1]).map_err(e)?,
                // parameter_condition(condition) -> condition; root_equation(e) -> Boolean or NONE
                "parameter_condition" => tr::parameter_condition(&a[1]).map_err(e)?,
                "root_equation" => sympy_extras_core::solvers::solvers::root_equation(&a[1])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "alternatives" => tuple(tr::alternatives(&a[1])),
                "truth_alone" => {
                    let decided = tr::truth_alone(&a[1]).map_err(e)?;
                    let truth = |t: bool| sympy_extras_core::core::logic::boolean(t);
                    tuple(vec![
                        truth(decided.solved),
                        decided.truth.map(truth).unwrap_or_else(none),
                    ])
                }
                "restricted_to" => tr::restricted_to(&a[1], a[2].args(), &a[3], None, None)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "real_root_form" => match sympy_extras_core::solvers::solvers::real_root_form(&a[1]).map_err(e)? {
                    Some(found) => tuple(vec![found.on_ray, found.form]),
                    None => none(),
                },
                "inequality" => sympy_extras_core::solvers::inequalities::solve_inequality(&a[1], &a[2]).map_err(e)?,
                "sign_statement" => {
                    // sign_statement(e, Symbol(op)): op among >, >=, <, <=, real, nonzero
                    use sympy_extras_core::solvers::solvers::{sign_statement, SignOp};
                    let op: SignOp = match a[2].to_string().as_str() {
                        ">" => SignOp::Gt,
                        ">=" => SignOp::Ge,
                        "<" => SignOp::Lt,
                        "<=" => SignOp::Le,
                        "real" => SignOp::Real,
                        "nonzero" => SignOp::Nonzero,
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown sign {}",
                                other
                            )))
                        }
                    };
                    sign_statement(&a[1], op).map_err(e)?
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "assume_solve" => {
            // Tuple(items), Tuple(symbols) | NONE, Tuple(assumptions), domain | NONE, cases,
            // the domain rule (formula by default)
            let symbols: Option<&[Basic]> = if a[1].to_string() == "NONE" {
                None
            } else {
                Some(a[1].args())
            };
            let domain: Option<&Basic> = if a[3].to_string() == "NONE" { None } else { Some(&a[3]) };
            sympy_extras_core::assumptions::solve::solve_by_rule(
                a[0].args(),
                symbols,
                a[2].args(),
                domain,
                a[4].to_string() == "True",
                domain_rule(a.get(5)).map_err(e)?,
            )
            .map_err(e)?
        }
        "expand_all" => Basic::new(
            Head::Tuple,
            sympy_extras_core::core::function::expand_all(&a).map_err(e)?,
        ),
        "domainrule" => {
            // op: defined_where(e, Tuple(real)) and lost_conditions(relation, Tuple(real)) -> Tuple; pieces(formula, rule, Tuple(real)) -> Tuple or NONE
            use sympy_extras_core::solvers::domainrule as dr;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let real = |b: &Basic| b.args().iter().cloned().collect();
            match a[0].to_string().as_str() {
                "defined_where" => tuple(dr::defined_where(&a[1], &real(&a[2])).map_err(e)?),
                // lost_conditions(relation, Tuple(real)) -> Tuple
                "lost_conditions" => tuple(dr::lost_conditions(&a[1], &real(&a[2])).map_err(e)?),
                "pieces" => match dr::pieces_by_domain_rule(&a[1], domain_rule(Some(&a[2])).map_err(e)?, &real(&a[3]))
                    .map_err(e)?
                {
                    Some(pieces) => tuple(pieces),
                    None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
                },
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "calculus" => {
            // interpolation and optimization; points as Tuple(Tuple(x, y)...), booleans as the symbols True/False
            use sympy_extras_core::calculus::interpolation as ip;
            use sympy_extras_core::calculus::optimization as op;
            let sym = |n: &str| sympy_extras_core::core::symbol::Symbol::new(n, &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let is_none = |b: &Basic| b.to_string() == "NONE";
            let truth = |b: &Basic| -> Basic {
                match b.to_string().as_str() {
                    "True" if b.is_symbol() => sympy_extras_core::core::logic::boolean(true),
                    "False" if b.is_symbol() => sympy_extras_core::core::logic::boolean(false),
                    _ => b.clone(),
                }
            };
            let pairs = |b: &Basic| -> Vec<(Basic, Basic)> {
                b.args()
                    .iter()
                    .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                    .collect()
            };
            let optional = |i: usize| -> Option<Vec<Basic>> {
                if a.len() > i && !is_none(&a[i]) {
                    Some(a[i].args().to_vec())
                } else {
                    None
                }
            };
            let optimum = |o: op::Optimum| {
                tuple(vec![
                    o.value,
                    sym(if o.attained { "True" } else { "False" }),
                    tuple(
                        o.points
                            .into_iter()
                            .map(|p| tuple(p.into_iter().map(|(k, v)| tuple(vec![k, v])).collect()))
                            .collect(),
                    ),
                ])
            };
            match a[0].to_string().as_str() {
                "divided_differences" => tuple(ip::divided_differences(&pairs(&a[1])).map_err(e)?),
                "interpolating_polynomial" => ip::interpolating_polynomial(&pairs(&a[1]), &a[2]).map_err(e)?,
                "hermite_interpolation" => {
                    let data: Vec<(Basic, Vec<Basic>)> = a[1]
                        .args()
                        .iter()
                        .map(|d| (d.args()[0].clone(), d.args()[1].args().to_vec()))
                        .collect();
                    ip::hermite_interpolation(&data, &a[2]).map_err(e)?
                }
                "cubic_spline" => {
                    let slopes: Option<(Basic, Basic)> = if a.len() > 4 && !is_none(&a[4]) {
                        Some((a[4].args()[0].clone(), a[4].args()[1].clone()))
                    } else {
                        None
                    };
                    let name: String = if a.len() > 3 {
                        a[3].to_string()
                    } else {
                        "natural".to_string()
                    };
                    let boundary = match name.as_str() {
                        "natural" => ip::Boundary::Natural,
                        "clamped" => ip::Boundary::Clamped(slopes),
                        "not-a-knot" => ip::Boundary::NotAKnot,
                        "periodic" => ip::Boundary::Periodic,
                        other => ip::Boundary::Unknown(other.to_string()),
                    };
                    ip::cubic_spline(&pairs(&a[1]), &a[2], &boundary).map_err(e)?
                }
                "least_squares" => ip::least_squares(&pairs(&a[1]), &a[2], a[3].args()).map_err(e)?,
                "polynomial_fit" => {
                    let degree: i64 = a[3]
                        .to_string()
                        .parse::<i64>()
                        .map_err(|_| pyo3::exceptions::PyValueError::new_err("a degree"))?;
                    ip::polynomial_fit(&pairs(&a[1]), &a[2], degree).map_err(e)?
                }
                "quadric_matrices" => {
                    let (am, mm) =
                        sympy_extras_core::geometry::quadrics::quadric_matrices(&a[1], a[2].args()).map_err(e)?;
                    tuple(vec![am.as_tuple(), mm.as_tuple()])
                }
                "classify_conic" | "classify_quadric" => {
                    use sympy_extras_core::geometry::quadrics as qd;
                    let opt = |v: Option<Basic>| v.unwrap_or_else(|| sym("NONE"));
                    let center = |c: Option<Vec<Basic>>| c.map(tuple).unwrap_or_else(|| sym("NONE"));
                    if a[0].to_string() == "classify_conic" {
                        let c = qd::classify_conic(&a[1], &a[2], &a[3]).map_err(e)?;
                        tuple(vec![
                            sym(&c.kind),
                            center(c.center),
                            opt(c.semi_axes.map(|(p, q)| tuple(vec![p, q]))),
                            opt(c.eccentricity),
                            opt(c.parameter),
                            opt(c.canonical.map(|(p, q, r)| tuple(vec![p, q, r]))),
                        ])
                    } else {
                        let q = qd::classify_quadric(&a[1], &a[2], &a[3], &a[4]).map_err(e)?;
                        tuple(vec![sym(&q.kind), center(q.center)])
                    }
                }
                "taylor_coefficients"
                | "pade_from_coefficients"
                | "pade"
                | "rational_interpolate"
                | "revert_coefficients"
                | "corresponding_fraction"
                | "corresponding_fraction_coefficients"
                | "thiele_interpolate"
                | "series_reversion" => {
                    use sympy_extras_core::series::approximants as ap;
                    let int = |b: &Basic| {
                        b.to_string()
                            .parse::<i64>()
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err(format!("an integer, got {}", b)))
                    };
                    let flag_at = |i: usize| a.len() > i && a[i].to_string() == "True";
                    let zero = Basic::int(0);
                    let at = |i: usize| if a.len() > i { a[i].clone() } else { zero.clone() };
                    match a[0].to_string().as_str() {
                        "taylor_coefficients" => {
                            tuple(ap::taylor_coefficients(&a[1], &a[2], int(&a[3])?, &at(4)).map_err(e)?)
                        }
                        "pade_from_coefficients" => {
                            ap::pade_from_coefficients(a[1].args(), &a[2], int(&a[3])?, int(&a[4])?, flag_at(5))
                                .map_err(e)?
                        }
                        "pade" => ap::pade(&a[1], &a[2], int(&a[3])?, int(&a[4])?, &at(5), flag_at(6)).map_err(e)?,
                        "rational_interpolate" => {
                            match ap::rational_interpolate(&pairs(&a[1]), &a[2], int(&a[3])?).map_err(e)? {
                                Some(r) => r,
                                None => sym("NONE"),
                            }
                        }
                        "revert_coefficients" => tuple(ap::revert_coefficients(a[1].args()).map_err(e)?),
                        // (f, x, n, x0)
                        "corresponding_fraction" => {
                            ap::corresponding_fraction(&a[1], &a[2], int(&a[3])?, &at(4)).map_err(e)?
                        }
                        // (Tuple(coefficients)) -> Tuple(c0, Tuple(Tuple(a_i, k_i), ...))
                        "corresponding_fraction_coefficients" => {
                            let (c0, found) = ap::corresponding_fraction_coefficients(a[1].args()).map_err(e)?;
                            let parts: Vec<Basic> = found
                                .into_iter()
                                .map(|(c, k)| tuple(vec![c, Basic::int(k as i64)]))
                                .collect();
                            tuple(vec![c0, tuple(parts)])
                        }
                        "thiele_interpolate" => ap::thiele_interpolate(&pairs(&a[1]), &a[2])
                            .map_err(e)?
                            .unwrap_or_else(|| sym("NONE")),
                        _ => {
                            let n: i64 = if a.len() > 4 { int(&a[4])? } else { 6 };
                            ap::series_reversion(&a[1], &a[2], &a[3], n, &at(5)).map_err(e)?
                        }
                    }
                }
                "normal_form" => sympy_extras_core::simplify::normalform::normal_form(&a[1]).map_err(e)?,
                "markov" => {
                    // markov(method, P, args...): the chain built from P, the method applied
                    use sympy_extras_core::matrices::dense::ExprMatrix;
                    use sympy_extras_core::matrices::markov::{CommunicatingClass, MarkovChain};
                    let chain = MarkovChain::new(&ExprMatrix::from_tuple(&a[2]).map_err(e)?).map_err(e)?;
                    let n = |k: u64| Basic::int(k as i64);
                    let flag = |b: bool| sym(if b { "True" } else { "False" });
                    let class = |c: &CommunicatingClass| {
                        tuple(vec![
                            tuple(c.states.iter().map(|s| n(*s as u64)).collect()),
                            flag(c.recurrent),
                            n(c.period),
                        ])
                    };
                    let states = |v: Vec<usize>| tuple(v.into_iter().map(|s| n(s as u64)).collect());
                    let ints = |b: &Basic| -> Vec<i64> {
                        b.args()
                            .iter()
                            .map(|t| t.to_string().parse::<i64>().unwrap_or(-1))
                            .collect()
                    };
                    let int = |b: &Basic| b.to_string().parse::<i64>().unwrap_or(-1);
                    match a[1].to_string().as_str() {
                        "new" => chain.p.as_tuple(),
                        "classes" => tuple(chain.classes().iter().map(class).collect()),
                        "recurrent_classes" => tuple(chain.recurrent_classes().iter().map(class).collect()),
                        "transient_states" => states(chain.transient_states()),
                        "recurrent_states" => states(chain.recurrent_states()),
                        "is_irreducible" => flag(chain.is_irreducible()),
                        "is_absorbing" => flag(chain.is_absorbing()),
                        "is_aperiodic" => flag(chain.is_aperiodic()),
                        "is_ergodic" => flag(chain.is_ergodic()),
                        "period" => n(chain.period().map_err(e)?),
                        "stationary_distributions" => tuple(
                            chain
                                .stationary_distributions()
                                .map_err(e)?
                                .iter()
                                .map(|m| m.as_tuple())
                                .collect(),
                        ),
                        "stationary_distribution" => chain.stationary_distribution().map_err(e)?.as_tuple(),
                        "fundamental_matrix" => chain.fundamental_matrix().map_err(e)?.as_tuple(),
                        "expected_steps" => chain.expected_steps().map_err(e)?.as_tuple(),
                        "absorption_probabilities" => chain.absorption_probabilities().map_err(e)?.as_tuple(),
                        "hitting_probabilities" => chain.hitting_probabilities(&ints(&a[3])).map_err(e)?.as_tuple(),
                        "mean_hitting_times" => chain.mean_hitting_times(&ints(&a[3])).map_err(e)?.as_tuple(),
                        "mean_return_time" => chain.mean_return_time(int(&a[3])).map_err(e)?,
                        "limiting_matrix" => chain.limiting_matrix().map_err(e)?.as_tuple(),
                        "distribution_after" => {
                            chain.distribution_after(a[3].args(), int(&a[4])).map_err(e)?.as_tuple()
                        }
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown method {}",
                                other
                            )))
                        }
                    }
                }
                "z_transform" => {
                    sympy_extras_core::concrete::ztransform::z_transform(&a[1], &a[2], &a[3]).map_err(e)?
                }
                "inverse_z_transform" => {
                    sympy_extras_core::concrete::ztransform::inverse_z_transform(&a[1], &a[2], &a[3]).map_err(e)?
                }
                "jacobian" => sympy_extras_core::matrices::calculus::jacobian(a[1].args(), a[2].args())
                    .map_err(e)?
                    .as_tuple(),
                "gradient" => sympy_extras_core::matrices::calculus::gradient(&a[1], a[2].args())
                    .map_err(e)?
                    .as_tuple(),
                "hessian" => {
                    let constraints: Vec<Basic> = if a.len() > 3 { a[3].args().to_vec() } else { Vec::new() };
                    sympy_extras_core::matrices::calculus::hessian(&a[1], a[2].args(), &constraints)
                        .map_err(e)?
                        .as_tuple()
                }
                "wronskian" => sympy_extras_core::matrices::calculus::wronskian(a[1].args(), &a[2]).map_err(e)?,
                "classify_critical_point" => match sympy_extras_core::matrices::calculus::classify_critical_point(
                    &a[1],
                    a[2].args(),
                    a[3].args(),
                )
                .map_err(e)?
                {
                    Some(kind) => sym(kind),
                    None => sym("NONE"),
                },
                "orthogonal" => {
                    // orthogonal(method, coordinates, scale_factors, args...) or orthogonal("from_transformation", coordinates, cartesian)
                    use sympy_extras_core::vector::orthogonal::OrthogonalCoordinates;
                    let method = a[1].to_string();
                    if method == "from_transformation" {
                        let c =
                            OrthogonalCoordinates::from_transformation(a[2].args(), a[3].args(), None).map_err(e)?;
                        tuple(vec![tuple(c.coordinates), tuple(c.scale_factors)])
                    } else if method == "transformed_curl" {
                        // the orientation and the curl of the components a[4] in the coordinates of a transformation
                        let c =
                            OrthogonalCoordinates::from_transformation(a[2].args(), a[3].args(), None).map_err(e)?;
                        tuple(vec![c.orientation.clone(), tuple(c.curl(a[4].args()).map_err(e)?)])
                    } else {
                        let c = OrthogonalCoordinates::new(a[2].args(), a[3].args(), None).map_err(e)?;
                        match method.as_str() {
                            "new" => tuple(vec![tuple(c.coordinates.clone()), tuple(c.scale_factors.clone())]),
                            "volume_element" => c.volume_element().map_err(e)?,
                            "gradient" => tuple(c.gradient(&a[4]).map_err(e)?),
                            "divergence" => c.divergence(a[4].args()).map_err(e)?,
                            "curl" => tuple(c.curl(a[4].args()).map_err(e)?),
                            "laplacian" => c.laplacian(&a[4]).map_err(e)?,
                            "vector_laplacian" => tuple(c.vector_laplacian(a[4].args()).map_err(e)?),
                            other => {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "unknown method {}",
                                    other
                                )))
                            }
                        }
                    }
                }
                "eliminate" => {
                    tuple(sympy_extras_core::solvers::elimination::eliminate(a[1].args(), a[2].args()).map_err(e)?)
                }
                "implicitize" => tuple(
                    sympy_extras_core::solvers::elimination::implicitize(a[1].args(), a[2].args(), a[3].args())
                        .map_err(e)?,
                ),
                "fourier_coefficients" | "half_range_coefficients" => {
                    // (fourier_coefficients, f, x, interval, n | NONE, Tuple(assumptions));
                    // (half_range_coefficients, ..., the same, sine | cosine)
                    use sympy_extras_core::series::fouriercoefficients as fc;
                    let n_: Option<Basic> = if a.len() > 4 && a[4].to_string() != "NONE" {
                        Some(a[4].clone())
                    } else {
                        None
                    };
                    let assumptions: &[Basic] = if a.len() > 5 { a[5].args() } else { &[] };
                    let interval = (&a[3].args()[0], &a[3].args()[1]);
                    let c = if a[0].to_string() == "fourier_coefficients" {
                        fc::fourier_coefficients(&a[1], &a[2], interval, n_.as_ref(), assumptions)
                    } else {
                        let kind: String = a[6].to_string();
                        fc::half_range_coefficients(&a[1], &a[2], interval, &kind, n_.as_ref(), assumptions)
                    }
                    .map_err(e)?;
                    tuple(vec![c.a0, c.an, c.bn, c.n, c.omega])
                }
                "sequence" => {
                    // sequence(spec, action, args...): spec a nested Tuple (see seq_from)
                    use sympy_extras_core::series::sequences as sq;
                    let label = |t: String| sympy_extras_core::core::Symbol::new(&t, &[]).0;
                    let s: sq::Seq = seq_from(&a[1]).map_err(e)?;
                    let number = |b: &Basic| -> PyResult<i64> {
                        b.to_string()
                            .parse::<i64>()
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err("an integer"))
                    };
                    match a[2].to_string().as_str() {
                        "str" => label(s.to_string()),
                        "node" => s.as_basic(),
                        "subs" => s.subs(&a[3], &a[4]).map_err(e)?.as_basic(),
                        "free" => {
                            let mut free: Vec<Basic> = s.free_symbols().into_iter().collect();
                            free.sort_by_key(|x| x.to_string());
                            tuple(free)
                        }
                        "terms" => tuple(s.slice(Some(0), Some(number(&a[3])?), None).map_err(e)?),
                        "item" => s.get(number(&a[3])?).map_err(e)?,
                        "slice" => {
                            // (seq, spec, slice, start | NONE, stop | NONE, step | NONE)
                            let bound = |b: &Basic| -> PyResult<Option<i64>> {
                                if b.to_string() == "NONE" {
                                    return Ok(None);
                                }
                                number(b).map(Some)
                            };
                            tuple(s.slice(bound(&a[3])?, bound(&a[4])?, bound(&a[5])?).map_err(e)?)
                        }
                        "coeff" => s.coeff(&a[3]).map_err(e)?,
                        "length" => s.length().map_err(e)?,
                        "interval" => tuple(vec![s.start().map_err(e)?, s.stop().map_err(e)?]),
                        "recurrence" => {
                            let d: Option<usize> = if a[4].to_string() == "NONE" {
                                None
                            } else {
                                Some(number(&a[4])? as usize)
                            };
                            let g: Option<Basic> = if a[5].to_string() == "NONE" {
                                None
                            } else {
                                Some(a[5].clone())
                            };
                            let (c, gf) = s.find_linear_recurrence(number(&a[3])?, d, g.as_ref()).map_err(e)?;
                            tuple(vec![tuple(c), gf.unwrap_or_else(|| label("NONE".to_string()))])
                        }
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown action {}",
                                other
                            )))
                        }
                    }
                }
                "formal" => {
                    // (formal, op, args...): the functions of series/formal.rs
                    use sympy_extras_core::series::formal as fm;
                    let label = |t: &str| sympy_extras_core::core::Symbol::new(t, &[]).0;
                    let flag = |b: &Basic| b.to_string() == "True";
                    let none = || label("NONE");
                    let series_of = |f: &Basic| -> PyResult<fm::FormalPowerSeries> {
                        match fm::fps(f, None, &Basic::zero(), 1, true, 4, true, false).map_err(e)? {
                            fm::Fps::Series(s) => Ok(s),
                            fm::Fps::Expr(_) => Err(pyo3::exceptions::PyValueError::new_err("no series")),
                        }
                    };
                    let formula = |f: Option<fm::Formula>| match f {
                        None => none(),
                        Some((a, b, c)) => tuple(vec![a, b, c]),
                    };
                    // a series by its truncation at the order 6, (expr, v) for an expression
                    let shown = |r: fm::Fps| -> PyResult<Basic> {
                        Ok(match r {
                            fm::Fps::Series(r) => r.truncate(6).map_err(e)?,
                            fm::Fps::Expr(v) => tuple(vec![label("expr"), v]),
                        })
                    };
                    let k = || label("k");
                    let xs = || label("x");
                    use sympy_extras_core::series::series_class::SeriesBase;
                    match a[1].to_string().as_str() {
                        "rational_algorithm" => {
                            formula(fm::rational_algorithm(&a[2], &xs(), &k(), 4, flag(&a[3])).map_err(e)?)
                        }
                        "hyper_algorithm" => formula(fm::hyper_algorithm(&a[2], &xs(), &k(), 4).map_err(e)?),
                        "simpleDE" => tuple(
                            fm::simple_de(&a[2], &xs(), &fm::undefined("g"), 4)
                                .map_err(e)?
                                .into_iter()
                                .map(|(de, i)| tuple(vec![de, Basic::int(i as i64)]))
                                .collect(),
                        ),
                        "exp_re" => fm::exp_re(&a[2], &fm::undefined("r"), &k()).map_err(e)?,
                        "hyper_re" => fm::hyper_re(&a[2], &fm::undefined("r"), &k()).map_err(e)?,
                        "coeff_of" => fm::coeff_of(&a[2], &xs(), &a[3]).map_err(e)?,
                        "bell_incomplete" => {
                            let n: usize = a[2].to_string().parse().unwrap_or(0);
                            let j: usize = a[3].to_string().parse().unwrap_or(0);
                            fm::bell_incomplete(n, j, a[4].args()).map_err(e)?
                        }
                        "at" => {
                            // (formal, at, spec, action, n): spec a nested Tuple (see formal_from); action
                            // truncate | polynomial | item | function
                            let n: i64 = a[4]
                                .to_string()
                                .parse()
                                .map_err(|_| pyo3::exceptions::PyValueError::new_err("an integer"))?;
                            let order = usize::try_from(n)
                                .map_err(|_| pyo3::exceptions::PyValueError::new_err("a nonnegative order"));
                            match (formal_from(&a[2]).map_err(e)?, a[3].to_string().as_str()) {
                                (Formal::Expr(v), _) => tuple(vec![label("expr"), v]),
                                (Formal::Series(s), "node") => s.as_basic(),
                                (Formal::Finite(s), "node") => s.as_basic(),
                                (Formal::Finite(s), "infinite") => s.infinite().map_err(e)?,
                                (Formal::Finite(s), "coefficients") => {
                                    let (f, g) = s.both_coefficients().map_err(e)?;
                                    tuple(vec![f.as_basic(), g.as_basic()])
                                }
                                (Formal::Series(s), "truncate") => s.truncate(n).map_err(e)?,
                                (Formal::Series(s), "polynomial") => s.polynomial(n).map_err(e)?,
                                (Formal::Series(s), "item") => s.item(n).map_err(e)?,
                                (Formal::Series(s), "function") => s.function.clone(),
                                (Formal::Finite(s), "truncate") => s.truncate(order?).map_err(e)?,
                                (Formal::Finite(s), "polynomial") => s.polynomial(order?).map_err(e)?,
                                (_, other) => {
                                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                        "unknown action {}",
                                        other
                                    )))
                                }
                            }
                        }
                        op @ ("add" | "sub" | "product" | "compose") => {
                            let (s, t) = (series_of(&a[2])?, series_of(&a[3])?);
                            match op {
                                "add" | "sub" => shown(if op == "add" { s.plus(&t) } else { s.minus(&t) }.map_err(e)?)?,
                                "product" => s.product(&t).map_err(e)?.truncate(6).map_err(e)?,
                                _ => s.compose(&t).map_err(e)?.truncate(6).map_err(e)?,
                            }
                        }
                        op => {
                            // (formal, op, f, x | NONE, x0, dir, hyper, rational, full)
                            let x: Option<Basic> = if a[3].to_string() == "NONE" {
                                None
                            } else {
                                Some(a[3].clone())
                            };
                            let dir: i64 = a[5].to_string().parse().unwrap_or(1);
                            let found =
                                fm::fps(&a[2], x.as_ref(), &a[4], dir, flag(&a[6]), 4, flag(&a[7]), flag(&a[8]))
                                    .map_err(e)?;
                            let symbolic: bool = a[2].free_symbols().iter().any(|v| v.to_string() == "n");
                            match found {
                                fm::Fps::Expr(v) => tuple(vec![label("expr"), v]),
                                fm::Fps::Series(s) => match op {
                                    "truncate" => s.truncate(if symbolic { 8 } else { 6 }).map_err(e)?,
                                    "polynomial" => s.polynomial(5).map_err(e)?,
                                    "derivative" => shown(s.derivative(&s.x.clone()).map_err(e)?)?,
                                    "integrate" => shown(s.integrate(&s.x.clone()).map_err(e)?)?,
                                    "derivative_b" => shown(s.derivative(&label("b")).map_err(e)?)?,
                                    "integrate_b" => shown(s.integrate(&label("b")).map_err(e)?)?,
                                    "leading" => s.leading_term(&s.x.clone(), None, &Basic::zero()).map_err(e)?,
                                    "truncate1" => s.truncate(1).map_err(e)?,
                                    "truncate3" => s.truncate(3).map_err(e)?,
                                    "integrate01" => s
                                        .integrate_definite(&s.x.clone(), &Basic::zero(), &Basic::one())
                                        .map_err(e)?,
                                    "neg" => s.neg().map_err(e)?.truncate(6).map_err(e)?,
                                    "scale" => shown(s.scale(&label("c")).map_err(e)?)?,
                                    "plus_const" => shown(s.plus_expr(&label("c")).map_err(e)?)?,
                                    "inverse" => s.inverse().map_err(e)?.truncate(8).map_err(e)?,
                                    "terms" => tuple(s.first_terms(6).map_err(e)?),
                                    "infinite" => s.infinite().map_err(e)?,
                                    other => {
                                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                            "unknown formal call {}",
                                            other
                                        )))
                                    }
                                },
                            }
                        }
                    }
                }
                "regions" => {
                    // (regions, f, condition, Tuple(variables) | NONE, Tuple(assumptions),
                    //  measure, dimension | NONE, Tuple(parameters) | NONE)
                    let is_none = |b: &Basic| b.to_string() == "NONE";
                    let variables: Option<Vec<Basic>> = if is_none(&a[3]) {
                        None
                    } else {
                        Some(a[3].args().to_vec())
                    };
                    let parameters: Option<Vec<Basic>> = if is_none(&a[7]) {
                        None
                    } else {
                        Some(a[7].args().to_vec())
                    };
                    let dimension: Option<Basic> = if is_none(&a[6]) { None } else { Some(a[6].clone()) };
                    sympy_extras_core::integrals::regions::integrate_by_ranges_with(
                        &a[1],
                        &a[2],
                        variables.as_deref(),
                        a[4].args(),
                        None,
                        &a[5].to_string(),
                        dimension.as_ref(),
                        parameters.as_deref(),
                    )
                    .map_err(e)?
                }
                "qhyper" => {
                    // (qhyper, name, args...): the functions of concrete/qhyper.rs
                    use sympy_extras_core::concrete::{qhyper as qh, qsums as qs};
                    let label = |t: &str| sympy_extras_core::core::Symbol::new(t, &[]).0;
                    let flag = |b: &Basic| b.to_string() == "True";
                    let number = |b: &Basic| -> PyResult<usize> {
                        b.to_string()
                            .parse::<usize>()
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err("an order"))
                    };
                    let optional = |v: Option<Basic>| v.unwrap_or_else(|| label("NONE"));
                    match a[1].to_string().as_str() {
                        "qpochhammer" => qh::qpochhammer(&a[2], &a[3], &a[4]).map_err(e)?,
                        "qbinomial" => qh::qbinomial(&a[2], &a[3], &a[4]).map_err(e)?,
                        "q_ratio" => match qh::q_ratio(&a[2], &a[3], &a[4]).map_err(e)? {
                            None => label("NONE"),
                            Some((ratio, big_q)) => tuple(vec![ratio, big_q]),
                        },
                        "normal_in" => qh::normal_in(&a[2], &a[3], &a[4]).map_err(e)?,
                        // (q_shifts, a, b, q, Q, bound) -> the Tuple of the shifts | NONE
                        "q_shifts" => {
                            use sympy_extras_core::concrete::gosper::UPoly;
                            let poly = |p: &Basic| UPoly::of(p, &a[5]).map_err(e);
                            let bound: i64 = number(&a[6])? as i64;
                            match qh::q_shifts(&poly(&a[2])?, &poly(&a[3])?, &a[4], &a[5], bound).map_err(e)? {
                                Some(shifts) => tuple(shifts.into_iter().map(Basic::int).collect()),
                                None => label("NONE"),
                            }
                        }
                        "qgosper_term" => optional(qh::qgosper_term(&a[2], &a[3], &a[4], flag(&a[5])).map_err(e)?),
                        "qgosper_sum" => {
                            optional(qh::qgosper_sum(&a[2], (&a[3], &a[4], &a[5]), &a[6], flag(&a[7])).map_err(e)?)
                        }
                        "qzeilberger" => {
                            match qh::qzeilberger(&a[2], &a[3], &a[4], &a[5], number(&a[6])?).map_err(e)? {
                                None => label("NONE"),
                                Some(z) => tuple(vec![tuple(z.coefficients), z.certificate]),
                            }
                        }
                        // the functions of concrete/qsums.rs
                        "q_bases" => tuple(qs::q_bases(&a[2], &a[3]).map_err(e)?),
                        "q_normal" => qs::q_normal(&a[2], &a[3], &a[4..]).map_err(e)?,
                        "q_product" => {
                            let start: i64 = a[5]
                                .to_string()
                                .parse::<i64>()
                                .map_err(|_| pyo3::exceptions::PyValueError::new_err("a start"))?;
                            optional(qs::q_product(&a[2], &a[3], &a[4], start).map_err(e)?)
                        }
                        "qzeilberger_sum" => {
                            optional(qs::qzeilberger_sum(&a[2], (&a[3], &a[4], &a[5]), &a[6], None).map_err(e)?)
                        }
                        "q_infinite_sum" => {
                            optional(qs::q_infinite_sum(&a[2], (&a[3], &a[4], &a[5]), &a[6]).map_err(e)?)
                        }
                        "q_sum" => optional(qs::q_sum(&a[2], &a[3], &a[4], &a[5]).map_err(e)?),
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown qhyper call {}",
                                other
                            )))
                        }
                    }
                }
                "fourier_series" => {
                    // fourier_series(spec, query, args...): spec a nested Tuple (see fourier_from)
                    use sympy_extras_core::series::fourier::{Fourier, FourierBase};
                    use sympy_extras_core::series::series_class::SeriesBase;
                    let label = |t: &str| sympy_extras_core::core::Symbol::new(t, &[]).0;
                    let pairs = |v: &[(Basic, Basic)]| {
                        tuple(v.iter().map(|(k, x)| tuple(vec![k.clone(), x.clone()])).collect())
                    };
                    let count = |b: &Basic| -> PyResult<Option<usize>> {
                        if b.to_string() == "NONE" {
                            return Ok(None);
                        }
                        b.to_string()
                            .parse::<usize>()
                            .map(Some)
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err("a count"))
                    };
                    let index = |b: &Basic| -> PyResult<i64> {
                        b.to_string()
                            .parse::<i64>()
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err("an index"))
                    };
                    let f: Fourier = fourier_from(&a[1]).map_err(e)?;
                    let query: String = a[2].to_string();
                    match (&f, query.as_str()) {
                        (Fourier::Expr(x), _) => tuple(vec![label("expr"), x.clone()]),
                        (_, "node") => f.as_basic(),
                        (_, "kind") => label(if matches!(f, Fourier::Series(_)) {
                            "series"
                        } else {
                            "finite"
                        }),
                        (Fourier::Series(s), "truncate") => s.truncate(count(&a[3])?).map_err(e)?,
                        (Fourier::Finite(s), "truncate") => s.truncate(count(&a[3])?).map_err(e)?,
                        (Fourier::Series(s), "term") => s.term(&a[3]).map_err(e)?,
                        (Fourier::Finite(s), "term") => s.term(&a[3]).map_err(e)?,
                        (Fourier::Series(s), "function") => s.function.clone(),
                        (Fourier::Series(s), "sum_at") => s.sum_at(&a[3]).map_err(e)?,
                        (Fourier::Finite(s), "sum_at") => s.sum_at(&a[3]).map_err(e)?,
                        (Fourier::Series(s), "leading") => s.leading_term().map_err(e)?,
                        (Fourier::Finite(s), "leading") => s.leading_term().map_err(e)?,
                        (Fourier::Series(s), "sigma") => {
                            s.sigma_approximation(count(&a[3])?.unwrap_or(3)).map_err(e)?
                        }
                        (Fourier::Finite(s), "sigma") => {
                            s.sigma_approximation(count(&a[3])?.unwrap_or(3)).map_err(e)?
                        }
                        (Fourier::Series(s), "limits") => {
                            tuple(vec![s.limits.x.clone(), s.limits.start.clone(), s.limits.stop.clone()])
                        }
                        (Fourier::Finite(s), "limits") => {
                            tuple(vec![s.limits.x.clone(), s.limits.start.clone(), s.limits.stop.clone()])
                        }
                        (Fourier::Series(s), "item") => s.item(index(&a[3])?).map_err(e)?,
                        (Fourier::Finite(s), "item") => s.item(index(&a[3])?).map_err(e)?,
                        (Fourier::Series(s), "a0") => s.a0.clone(),
                        (Fourier::Finite(s), "a0") => s.a0.clone(),
                        (Fourier::Finite(s), "coefficients") => tuple(vec![pairs(&s.an), pairs(&s.bn)]),
                        (Fourier::Finite(s), "length") => s.length().map_err(e)?,
                        (Fourier::Series(s), "length") => s.length().map_err(e)?,
                        (_, other) => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown query {}",
                                other
                            )))
                        }
                    }
                }
                // (fourier_sum_at, f, x, interval, point, Tuple(assumptions))
                "fourier_sum_at" => sympy_extras_core::series::fouriercoefficients::fourier_sum_at(
                    &a[1],
                    &a[2],
                    (&a[3].args()[0], &a[3].args()[1]),
                    &a[4],
                    a[5].args(),
                )
                .map_err(e)?,
                "fourier_partial_sum" => {
                    let order: i64 = a[4]
                        .to_string()
                        .parse::<i64>()
                        .map_err(|_| pyo3::exceptions::PyValueError::new_err("an order"))?;
                    sympy_extras_core::series::fouriercoefficients::fourier_partial_sum(
                        &a[1],
                        &a[2],
                        (&a[3].args()[0], &a[3].args()[1]),
                        order,
                    )
                    .map_err(e)?
                }
                "curve" => {
                    // curve(method, components, parameter, args...)
                    use sympy_extras_core::diffgeom::classical::Curve;
                    let c = Curve::new(a[2].args(), &a[3]).map_err(e)?;
                    match a[1].to_string().as_str() {
                        "new" => tuple(c.components.clone()),
                        "derivative" => {
                            let order: usize = if a.len() > 4 {
                                a[4].to_string().parse::<usize>().unwrap_or(1)
                            } else {
                                1
                            };
                            tuple(c.derivative(order).map_err(e)?)
                        }
                        "speed" => c.speed().map_err(e)?,
                        "tangent" => tuple(c.tangent().map_err(e)?),
                        "curvature" => c.curvature().map_err(e)?,
                        "signed_curvature" => c.signed_curvature().map_err(e)?,
                        "torsion" => c.torsion().map_err(e)?,
                        "frenet_frame" => {
                            let (t, n_, b) = c.frenet_frame().map_err(e)?;
                            tuple(vec![tuple(t), tuple(n_), tuple(b)])
                        }
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown method {}",
                                other
                            )))
                        }
                    }
                }
                "surface" => {
                    use sympy_extras_core::diffgeom::classical::Surface;
                    let s_ = Surface::new(a[2].args(), &a[3], &a[4]).map_err(e)?;
                    let three = |t: (Basic, Basic, Basic)| tuple(vec![t.0, t.1, t.2]);
                    match a[1].to_string().as_str() {
                        "new" => tuple(s_.components.clone()),
                        "first_fundamental_form" => three(s_.first_fundamental_form().map_err(e)?),
                        "metric_determinant" => s_.metric_determinant().map_err(e)?,
                        "area_element" => s_.area_element().map_err(e)?,
                        "normal" => tuple(s_.normal().map_err(e)?),
                        "second_fundamental_form" => three(s_.second_fundamental_form().map_err(e)?),
                        "gaussian_curvature" => s_.gaussian_curvature().map_err(e)?,
                        "mean_curvature" => s_.mean_curvature().map_err(e)?,
                        "principal_curvatures" => {
                            let (p, q) = s_.principal_curvatures().map_err(e)?;
                            tuple(vec![p, q])
                        }
                        other => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown method {}",
                                other
                            )))
                        }
                    }
                }
                "metric" => {
                    // metric(method, g, coordinates, args...); metric("from_line_element", ds2, coordinates, differentials)
                    use sympy_extras_core::diffgeom::metric::Metric;
                    use sympy_extras_core::matrices::dense::ExprMatrix;
                    let method = a[1].to_string();
                    let idx = |b: &Basic| {
                        b.to_string()
                            .parse::<usize>()
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err("an index"))
                    };
                    if method == "from_line_element" {
                        Metric::from_line_element(&a[2], a[3].args(), a[4].args(), None)
                            .map_err(e)?
                            .g
                            .as_tuple()
                    } else {
                        let g = ExprMatrix::from_tuple(&a[2]).map_err(e)?;
                        let mt = Metric::new(&g, a[3].args(), None).map_err(e)?;
                        let n = |k: usize| Basic::int(k as i64);
                        match method.as_str() {
                            "new" => mt.g.as_tuple(),
                            "inverse" => mt.inverse().map_err(e)?.as_tuple(),
                            "determinant" => mt.determinant().map_err(e)?,
                            "lower" => tuple(mt.lower(a[4].args()).map_err(e)?),
                            "raise_index" => tuple(mt.raise_index(a[4].args()).map_err(e)?),
                            "christoffel" => mt.christoffel(idx(&a[4])?, idx(&a[5])?, idx(&a[6])?).map_err(e)?,
                            "christoffel_first_kind" => mt
                                .christoffel_first_kind(idx(&a[4])?, idx(&a[5])?, idx(&a[6])?)
                                .map_err(e)?,
                            "christoffel_symbols" => tuple(
                                mt.christoffel_symbols()
                                    .map_err(e)?
                                    .into_iter()
                                    .map(|((i, j, k), v)| tuple(vec![tuple(vec![n(i), n(j), n(k)]), v]))
                                    .collect(),
                            ),
                            "riemann" => mt
                                .riemann(idx(&a[4])?, idx(&a[5])?, idx(&a[6])?, idx(&a[7])?)
                                .map_err(e)?,
                            "riemann_lower" => mt
                                .riemann_lower(idx(&a[4])?, idx(&a[5])?, idx(&a[6])?, idx(&a[7])?)
                                .map_err(e)?,
                            "riemann_components" => tuple(
                                mt.riemann_components()
                                    .map_err(e)?
                                    .into_iter()
                                    .map(|((i, j, k, l), v)| tuple(vec![tuple(vec![n(i), n(j), n(k), n(l)]), v]))
                                    .collect(),
                            ),
                            "ricci" => mt.ricci().map_err(e)?.as_tuple(),
                            "ricci_scalar" => mt.ricci_scalar().map_err(e)?,
                            "einstein" => mt.einstein().map_err(e)?.as_tuple(),
                            "kretschmann" => mt.kretschmann().map_err(e)?,
                            "weyl" => mt.weyl(idx(&a[4])?, idx(&a[5])?, idx(&a[6])?, idx(&a[7])?).map_err(e)?,
                            "is_flat" => sym(if mt.is_flat().map_err(e)? { "True" } else { "False" }),
                            "geodesic_equations" => tuple(mt.geodesic_equations(&a[4]).map_err(e)?),
                            "covariant_derivative" => mt.covariant_derivative(a[4].args()).map_err(e)?.as_tuple(),
                            "divergence" => mt.divergence(a[4].args()).map_err(e)?,
                            "gradient" => tuple(mt.gradient(&a[4]).map_err(e)?),
                            "laplacian" => mt.laplacian(&a[4]).map_err(e)?,
                            "killing_equations" => mt.killing_equations(a[4].args()).map_err(e)?.as_tuple(),
                            "is_killing" => sym(if mt.is_killing(a[4].args()).map_err(e)? {
                                "True"
                            } else {
                                "False"
                            }),
                            other => {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "unknown method {}",
                                    other
                                )))
                            }
                        }
                    }
                }
                "tensor" => {
                    // tensor(method, g, coordinates, components, positions, args...); another tensor as Tuple(positions, components);
                    // tensor(constructor, g, coordinates) for metric_tensor, riemann_tensor, ricci_tensor, einstein_tensor
                    use std::rc::Rc;
                    use sympy_extras_core::diffgeom::metric::Metric;
                    use sympy_extras_core::diffgeom::tensors::{self as tn, Tensor};
                    use sympy_extras_core::matrices::dense::ExprMatrix;
                    let metric =
                        Rc::new(Metric::new(&ExprMatrix::from_tuple(&a[2]).map_err(e)?, a[3].args(), None).map_err(e)?);
                    let encode = |t: Tensor| tuple(vec![sym(&t.positions), tuple(t.components)]);
                    let method = a[1].to_string();
                    let built = match method.as_str() {
                        "metric_tensor" => Some(tn::metric_tensor(&metric)),
                        "riemann_tensor" => Some(tn::riemann_tensor(&metric)),
                        "ricci_tensor" => Some(tn::ricci_tensor(&metric)),
                        "einstein_tensor" => Some(tn::einstein_tensor(&metric)),
                        _ => None,
                    };
                    if let Some(t) = built {
                        encode(t.map_err(e)?)
                    } else {
                        let t = Tensor::new(&metric, a[4].args().to_vec(), &a[5].to_string()).map_err(e)?;
                        let idx = |b: &Basic| {
                            b.to_string()
                                .parse::<usize>()
                                .map_err(|_| pyo3::exceptions::PyIndexError::new_err("a negative index"))
                        };
                        let other =
                            |b: &Basic| Tensor::new(&metric, b.args()[1].args().to_vec(), &b.args()[0].to_string());
                        match method.as_str() {
                            "new" => encode(t),
                            "getitem" => t
                                .get(&a[6].args().iter().map(idx).collect::<PyResult<Vec<usize>>>()?)
                                .map_err(e)?,
                            "is_zero" => sym(if t.is_zero().map_err(e)? { "True" } else { "False" }),
                            "add" => encode(t.add(&other(&a[6]).map_err(e)?).map_err(e)?),
                            "sub" => encode(t.sub(&other(&a[6]).map_err(e)?).map_err(e)?),
                            "mul" => encode(t.mul(&other(&a[6]).map_err(e)?).map_err(e)?),
                            "neg" => encode(t.neg().map_err(e)?),
                            "scale" => encode(t.scale(&a[6]).map_err(e)?),
                            "transpose" => encode(t.transpose(idx(&a[6])?, idx(&a[7])?).map_err(e)?),
                            "symmetrize" => encode(t.symmetrize(idx(&a[6])?, idx(&a[7])?).map_err(e)?),
                            "antisymmetrize" => encode(t.antisymmetrize(idx(&a[6])?, idx(&a[7])?).map_err(e)?),
                            "raise_index" => encode(t.raise_index(idx(&a[6])?).map_err(e)?),
                            "lower_index" => encode(t.lower_index(idx(&a[6])?).map_err(e)?),
                            "with_positions" => encode(t.with_positions(&a[6].to_string()).map_err(e)?),
                            "contract" => encode(t.contract(idx(&a[6])?, idx(&a[7])?).map_err(e)?),
                            "trace" => t.trace().map_err(e)?,
                            "scalar" => t.scalar().map_err(e)?,
                            "covariant_derivative" => encode(t.covariant_derivative().map_err(e)?),
                            "divergence" => encode(t.divergence(if a.len() > 6 { idx(&a[6])? } else { 0 }).map_err(e)?),
                            other => {
                                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                    "unknown method {}",
                                    other
                                )))
                            }
                        }
                    }
                }
                "value_range" => op::value_range(&a[1], &truth(&a[2]), optional(3).as_deref()).map_err(e)?,
                "minimize" => optimum(op::minimize(&a[1], &truth(&a[2]), optional(3).as_deref()).map_err(e)?),
                "maximize" => optimum(op::maximize(&a[1], &truth(&a[2]), optional(3).as_deref()).map_err(e)?),
                "minimize_parametric" | "maximize_parametric" => {
                    let f = if a[0].to_string() == "minimize_parametric" {
                        op::minimize_parametric
                    } else {
                        op::maximize_parametric
                    };
                    let parameters: Vec<Basic> = if a.len() > 4 { a[4].args().to_vec() } else { Vec::new() };
                    tuple(
                        f(&a[1], &truth(&a[2]), optional(3).as_deref(), &parameters)
                            .map_err(e)?
                            .into_iter()
                            .map(|(c, v)| tuple(vec![c, v]))
                            .collect(),
                    )
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "eigen" | "decompositions" | "matfunctions" => {
            // op, matrices as Tuple(rows, cols, Tuple(entries)); booleans as the symbols True/False
            use sympy_extras_core::matrices::decompositions as dc;
            use sympy_extras_core::matrices::dense::ExprMatrix;
            use sympy_extras_core::matrices::eigen as eg;
            let sym = |n: &str| sympy_extras_core::core::symbol::Symbol::new(n, &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: bool| sym(if b { "True" } else { "False" });
            let n = |k: usize| Basic::int(k as i64);
            let m = |b: &Basic| ExprMatrix::from_tuple(b).map_err(e);
            let list = |v: &[ExprMatrix]| tuple(v.iter().map(|x| x.as_tuple()).collect());
            let pair = |p: (ExprMatrix, ExprMatrix)| tuple(vec![p.0.as_tuple(), p.1.as_tuple()]);
            match a[0].to_string().as_str() {
                "eigenspaces" => tuple(
                    eg::eigenspaces(&m(&a[1])?, &a[2])
                        .map_err(e)?
                        .iter()
                        .map(|s| {
                            tuple(vec![
                                s.factor.clone(),
                                s.symbol.clone(),
                                n(s.multiplicity),
                                list(&s.basis),
                            ])
                        })
                        .collect(),
                ),
                "jordan_chains" => tuple(
                    eg::jordan_chains(&m(&a[1])?, &a[2])
                        .map_err(e)?
                        .iter()
                        .map(|g| {
                            tuple(vec![
                                g.factor.clone(),
                                g.symbol.clone(),
                                n(g.multiplicity),
                                tuple(g.chains.iter().map(|c| list(c)).collect()),
                            ])
                        })
                        .collect(),
                ),
                "jordan_form" => pair(eg::jordan_form(&m(&a[1])?).map_err(e)?),
                "eigenvalues" => tuple(
                    eg::eigenvalues(&m(&a[1])?)
                        .map_err(e)?
                        .into_iter()
                        .map(|(v, k)| tuple(vec![v, n(k)]))
                        .collect(),
                ),
                "eigenvectors" => tuple(
                    eg::eigenvectors(&m(&a[1])?)
                        .map_err(e)?
                        .into_iter()
                        .map(|(v, k, vs)| tuple(vec![v, n(k), list(&vs)]))
                        .collect(),
                ),
                "repeated_eigenvalue_parts" => tuple(eg::repeated_eigenvalue_parts(&m(&a[1])?).map_err(e)?),
                "parametric_cases" => {
                    // operation, matrix, then B or x -> Tuple(Tuple(condition, answer), ...)
                    use sympy_extras_core::matrices::parametric::{self as pm, MatrixCases, MatrixOperation};
                    let operation = match a[1].to_string().as_str() {
                        "rank" => MatrixOperation::Rank,
                        "rref" => MatrixOperation::Rref,
                        "nullspace" => MatrixOperation::Nullspace,
                        "linear_solve" => MatrixOperation::LinearSolve(m(&a[3])?),
                        "lu" => MatrixOperation::Lu,
                        "ldl" => MatrixOperation::Ldl,
                        "qr" => MatrixOperation::Qr,
                        "eigenvalues" => MatrixOperation::Eigenvalues,
                        "eigenvectors" => MatrixOperation::Eigenvectors,
                        "jordan_form" => MatrixOperation::JordanForm,
                        "minimal_polynomial" => MatrixOperation::MinimalPolynomial(a[3].clone()),
                        "invariant_factors" => MatrixOperation::InvariantFactors(a[3].clone()),
                        "is_diagonalizable" => MatrixOperation::IsDiagonalizable,
                        "diagonalize" => MatrixOperation::Diagonalize,
                        "frobenius_form" => MatrixOperation::FrobeniusForm,
                        "smith_normal_form" => MatrixOperation::SmithNormalForm(a[3].clone()),
                        "hermite_normal_form" => MatrixOperation::HermiteNormalForm(a[3].clone()),
                        "popov_form" => MatrixOperation::PopovForm(a[3].clone()),
                        other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
                    };
                    let numbers = |v: &[usize]| tuple(v.iter().map(|k| n(*k)).collect());
                    fn rows<T>(cases: Vec<(Basic, T)>, f: impl Fn(T) -> Basic) -> Basic {
                        let made: Vec<Basic> = cases
                            .into_iter()
                            .map(|(c, answer)| Basic::new(Head::Tuple, vec![c, f(answer)]))
                            .collect();
                        Basic::new(Head::Tuple, made)
                    }
                    match pm::parametric_cases(&m(&a[2])?, &operation).map_err(e)? {
                        MatrixCases::Rank(c) => rows(c, n),
                        MatrixCases::Rref(c) => rows(c, |(r, p)| tuple(vec![r.as_tuple(), numbers(&p)])),
                        MatrixCases::Nullspace(c) => rows(c, |v| list(&v)),
                        MatrixCases::LinearSolve(c) => rows(c, |s| match s {
                            Some(s) => tuple(vec![s.particular.as_tuple(), list(&s.nullspace)]),
                            None => sym("NONE"),
                        }),
                        MatrixCases::Lu(c) => rows(c, |d| {
                            tuple(vec![d.l.as_tuple(), d.u.as_tuple(), numbers(&d.permutation), n(d.rank)])
                        }),
                        MatrixCases::OptionalPairs(c) => rows(c, |p| p.map(pair).unwrap_or_else(|| sym("NONE"))),
                        MatrixCases::Pairs(c) => rows(c, pair),
                        MatrixCases::Eigenvalues(c) => {
                            rows(c, |v| tuple(v.into_iter().map(|(w, k)| tuple(vec![w, n(k)])).collect()))
                        }
                        MatrixCases::Eigenvectors(c) => rows(c, |v| {
                            tuple(
                                v.into_iter()
                                    .map(|(w, k, vs)| tuple(vec![w, n(k), list(&vs)]))
                                    .collect(),
                            )
                        }),
                        MatrixCases::MinimalPolynomial(c) => rows(c, |p| p),
                        MatrixCases::InvariantFactors(c) => rows(c, tuple),
                        MatrixCases::IsDiagonalizable(c) => rows(c, flag),
                        MatrixCases::Smith(c) => {
                            rows(c, |d| tuple(vec![d.s.as_tuple(), d.u.as_tuple(), d.v.as_tuple()]))
                        }
                    }
                }
                "is_diagonalizable" => flag(eg::is_diagonalizable(&m(&a[1])?).map_err(e)?),
                "diagonalize" => match eg::diagonalize(&m(&a[1])?).map_err(e)? {
                    Some(p) => pair(p),
                    None => sym("NONE"),
                },
                "lu" => {
                    let d = dc::lu(&m(&a[1])?).map_err(e)?;
                    tuple(vec![
                        d.l.as_tuple(),
                        d.u.as_tuple(),
                        tuple(d.permutation.iter().map(|k| n(*k)).collect()),
                        n(d.rank),
                    ])
                }
                "is_hermitian" => flag(dc::is_hermitian(&m(&a[1])?).map_err(e)?),
                "ldl" => pair(dc::ldl(&m(&a[1])?).map_err(e)?),
                "pivoted_ldl" => {
                    let d = dc::pivoted_ldl(&m(&a[1])?).map_err(e)?;
                    tuple(vec![
                        d.l.as_tuple(),
                        d.d.as_tuple(),
                        tuple(d.permutation.iter().map(|k| n(*k)).collect()),
                        tuple(d.blocks.iter().map(|k| n(*k)).collect()),
                    ])
                }
                "cholesky" => dc::cholesky(&m(&a[1])?).map_err(e)?.as_tuple(),
                "gram_schmidt" => {
                    let vs: Vec<ExprMatrix> = a[1].args().iter().map(m).collect::<PyResult<_>>()?;
                    list(&dc::gram_schmidt(&vs, a.len() > 2 && a[2].to_string() == "True").map_err(e)?)
                }
                "qr" => pair(dc::qr(&m(&a[1])?).map_err(e)?),
                "rank_factorization" => pair(dc::rank_factorization(&m(&a[1])?).map_err(e)?),
                "congruence_diagonalize" => pair(dc::congruence_diagonalize(&m(&a[1])?).map_err(e)?),
                "inertia" => {
                    let (p, q, z) = dc::inertia(&m(&a[1])?).map_err(e)?;
                    tuple(vec![n(p), n(q), n(z)])
                }
                "is_positive_definite" => flag(dc::is_positive_definite(&m(&a[1])?).map_err(e)?),
                "is_positive_semidefinite" => flag(dc::is_positive_semidefinite(&m(&a[1])?).map_err(e)?),
                "leading_principal_minors" => tuple(dc::leading_principal_minors(&m(&a[1])?).map_err(e)?),
                "matrix_components" => tuple(
                    sympy_extras_core::matrices::functions::matrix_components(&m(&a[1])?, &a[2])
                        .map_err(e)?
                        .iter()
                        .map(|g| tuple(vec![g.factor.clone(), g.symbol.clone(), list(&g.components)]))
                        .collect(),
                ),
                "matrix_function" => sympy_extras_core::matrices::functions::matrix_function(&m(&a[1])?, &a[2], &a[3])
                    .map_err(e)?
                    .as_tuple(),
                "matrix_exp" => {
                    let t: Basic = if a.len() > 2 { a[2].clone() } else { Basic::int(1) };
                    sympy_extras_core::matrices::functions::matrix_exp(&m(&a[1])?, &t)
                        .map_err(e)?
                        .as_tuple()
                }
                "matrix_power" => sympy_extras_core::matrices::functions::matrix_power(&m(&a[1])?, &a[2])
                    .map_err(e)?
                    .as_tuple(),
                "float_guard_digits" => {
                    n(sympy_extras_core::matrices::functions::float_guard_digits(&m(&a[1])?).map_err(e)?)
                }
                "pencil_polynomial" => {
                    sympy_extras_core::matrices::pencils::pencil_polynomial(&m(&a[1])?, &m(&a[2])?, &a[3]).map_err(e)?
                }
                "generalized_eigenspaces" => tuple(
                    sympy_extras_core::matrices::pencils::generalized_eigenspaces(&m(&a[1])?, &m(&a[2])?, &a[3])
                        .map_err(e)?
                        .iter()
                        .map(|s| {
                            tuple(vec![
                                s.factor.clone(),
                                s.symbol.clone(),
                                n(s.multiplicity),
                                list(&s.basis),
                            ])
                        })
                        .collect(),
                ),
                "generalized_eigenvalues" => tuple(
                    sympy_extras_core::matrices::pencils::generalized_eigenvalues(&m(&a[1])?, &m(&a[2])?)
                        .map_err(e)?
                        .into_iter()
                        .map(|(v, k)| tuple(vec![v, n(k)]))
                        .collect(),
                ),
                "generalized_eigenvectors" => tuple(
                    sympy_extras_core::matrices::pencils::generalized_eigenvectors(&m(&a[1])?, &m(&a[2])?)
                        .map_err(e)?
                        .into_iter()
                        .map(|(v, k, vs)| tuple(vec![v, n(k), list(&vs)]))
                        .collect(),
                ),
                "kronecker_product" => {
                    sympy_extras_core::matrices::equations::kronecker_product(&m(&a[1])?, &m(&a[2])?)
                        .map_err(e)?
                        .as_tuple()
                }
                "vec" => sympy_extras_core::matrices::equations::vec(&m(&a[1])?).as_tuple(),
                "unvec" => {
                    let size = |b: &Basic| {
                        b.to_string()
                            .parse::<usize>()
                            .map_err(|_| pyo3::exceptions::PyValueError::new_err("a size"))
                    };
                    sympy_extras_core::matrices::equations::unvec(&m(&a[1])?, size(&a[2])?, size(&a[3])?)
                        .map_err(e)?
                        .as_tuple()
                }
                "adjoint" => sympy_extras_core::matrices::equations::adjoint(&m(&a[1])?)
                    .map_err(e)?
                    .as_tuple(),
                "linear_matrix_equation" | "sylvester_solve" | "lyapunov_solve" | "discrete_lyapunov_solve" => {
                    use sympy_extras_core::matrices::equations as eq;
                    let found = match a[0].to_string().as_str() {
                        "linear_matrix_equation" => {
                            let terms: Vec<(ExprMatrix, ExprMatrix)> = a[1]
                                .args()
                                .iter()
                                .map(|t| Ok((m(&t.args()[0])?, m(&t.args()[1])?)))
                                .collect::<PyResult<_>>()?;
                            eq::linear_matrix_equation(&terms, &m(&a[2])?)
                        }
                        "sylvester_solve" => eq::sylvester_solve(&m(&a[1])?, &m(&a[2])?, &m(&a[3])?),
                        "lyapunov_solve" => eq::lyapunov_solve(&m(&a[1])?, &m(&a[2])?),
                        _ => eq::discrete_lyapunov_solve(&m(&a[1])?, &m(&a[2])?),
                    }
                    .map_err(e)?;
                    match found {
                        Some(sol) => tuple(vec![sol.particular.as_tuple(), list(&sol.homogeneous)]),
                        None => sym("NONE"),
                    }
                }
                "commuting_matrices" => {
                    list(&sympy_extras_core::matrices::equations::commuting_matrices(&m(&a[1])?).map_err(e)?)
                }
                "controllability_matrix" => {
                    sympy_extras_core::matrices::statespace::controllability_matrix(&m(&a[1])?, &m(&a[2])?)
                        .map_err(e)?
                        .as_tuple()
                }
                "observability_matrix" => {
                    sympy_extras_core::matrices::statespace::observability_matrix(&m(&a[1])?, &m(&a[2])?)
                        .map_err(e)?
                        .as_tuple()
                }
                "is_controllable" => {
                    flag(sympy_extras_core::matrices::statespace::is_controllable(&m(&a[1])?, &m(&a[2])?).map_err(e)?)
                }
                "is_observable" => {
                    flag(sympy_extras_core::matrices::statespace::is_observable(&m(&a[1])?, &m(&a[2])?).map_err(e)?)
                }
                "transfer_function" => {
                    let d: Option<ExprMatrix> = if a.len() > 5 && a[5].to_string() != "NONE" {
                        Some(m(&a[5])?)
                    } else {
                        None
                    };
                    sympy_extras_core::matrices::statespace::transfer_function(
                        &m(&a[1])?,
                        &m(&a[2])?,
                        &m(&a[3])?,
                        &a[4],
                        d.as_ref(),
                    )
                    .map_err(e)?
                    .as_tuple()
                }
                "pole_placement" => {
                    use sympy_extras_core::matrices::statespace::Target;
                    let target = if matches!(a[3].head(), Head::Tuple) {
                        Target::Poles(a[3].args().to_vec())
                    } else {
                        Target::Polynomial(
                            a[3].clone(),
                            if a.len() > 4 && a[4].to_string() != "NONE" {
                                Some(a[4].clone())
                            } else {
                                None
                            },
                        )
                    };
                    sympy_extras_core::matrices::statespace::pole_placement(&m(&a[1])?, &m(&a[2])?, &target)
                        .map_err(e)?
                        .as_tuple()
                }
                "realization" => {
                    let (p, q, r, d) = sympy_extras_core::matrices::statespace::realization(&a[1], &a[2]).map_err(e)?;
                    tuple(vec![p.as_tuple(), q.as_tuple(), r.as_tuple(), d.as_tuple()])
                }
                "controllable_decomposition" | "observable_decomposition" => {
                    use sympy_extras_core::matrices::statespace as st;
                    let (t, p, q, r) = if a[0].to_string() == "controllable_decomposition" {
                        st::controllable_decomposition(&m(&a[1])?, &m(&a[2])?)
                    } else {
                        st::observable_decomposition(&m(&a[1])?, &m(&a[2])?)
                    }
                    .map_err(e)?;
                    tuple(vec![t.as_tuple(), p.as_tuple(), q.as_tuple(), n(r)])
                }
                "minimal_realization" => {
                    let (p, q, r) = sympy_extras_core::matrices::statespace::minimal_realization(
                        &m(&a[1])?,
                        &m(&a[2])?,
                        &m(&a[3])?,
                    )
                    .map_err(e)?;
                    tuple(vec![p.as_tuple(), q.as_tuple(), r.as_tuple()])
                }
                "hurwitz_matrix" => sympy_extras_core::solvers::stability::hurwitz_matrix(&a[1], &a[2])
                    .map_err(e)?
                    .as_tuple(),
                "hurwitz_determinants" => {
                    tuple(sympy_extras_core::solvers::stability::hurwitz_determinants(&a[1], &a[2]).map_err(e)?)
                }
                "routh_array" => tuple(
                    sympy_extras_core::solvers::stability::routh_array(&a[1], &a[2])
                        .map_err(e)?
                        .into_iter()
                        .map(tuple)
                        .collect(),
                ),
                "stability_conditions" | "is_stable" => {
                    use sympy_extras_core::solvers::stability as sb;
                    let subject = if matches!(a[1].head(), Head::Tuple) {
                        sb::Subject::Matrix(m(&a[1])?)
                    } else {
                        sb::Subject::Polynomial(a[1].clone())
                    };
                    let x: Option<Basic> = if a.len() > 2 && a[2].to_string() != "NONE" {
                        Some(a[2].clone())
                    } else {
                        None
                    };
                    let discrete: bool = a.len() > 3 && a[3].to_string() == "True";
                    if a[0].to_string() == "is_stable" {
                        flag(sb::is_stable(&subject, x.as_ref(), discrete).map_err(e)?)
                    } else {
                        let simplify: bool = !(a.len() > 4 && a[4].to_string() == "False");
                        sb::stability_conditions(&subject, x.as_ref(), discrete, simplify).map_err(e)?
                    }
                }
                "discrimination_sequence" => tuple(
                    sympy_extras_core::solvers::rootclassification::discrimination_sequence(&a[1], &a[2]).map_err(e)?,
                ),
                "signature_from_signs" => {
                    let signs: Vec<i64> = a[1]
                        .args()
                        .iter()
                        .map(|s| s.to_string().parse::<i64>().unwrap_or(0))
                        .collect();
                    Basic::int(sympy_extras_core::solvers::rootclassification::signature_from_signs(
                        &signs,
                    ))
                }
                "real_root_classification" => {
                    let max_degree: usize = if a.len() > 3 {
                        a[3].to_string().parse::<usize>().unwrap_or(6)
                    } else {
                        6
                    };
                    tuple(
                        sympy_extras_core::solvers::rootclassification::real_root_classification(
                            &a[1], &a[2], max_degree,
                        )
                        .map_err(e)?
                        .into_iter()
                        .map(|(f, k)| tuple(vec![f, k.map(Basic::int).unwrap_or_else(|| sym("NONE"))]))
                        .collect(),
                    )
                }
                "real_solution_classification" => {
                    // Tuple(system), Tuple(unknowns)[, Tuple(parameters)]
                    let counts = sympy_extras_core::solvers::rootclassification::real_solution_classification(
                        a[1].args(),
                        a[2].args(),
                        a.get(3).map(|p| p.args()),
                    )
                    .map_err(e)?;
                    tuple(
                        counts
                            .into_iter()
                            .map(|(c, k)| tuple(vec![c, k.map_or_else(|| sym("NONE"), |k| Basic::int(k as i64))]))
                            .collect(),
                    )
                }
                "echelon_steps" | "rref_steps" | "inverse_steps" | "solve_steps" | "determinant_steps"
                | "format_steps" => {
                    use sympy_extras_core::matrices::steps as sp;
                    let encode = |found: &[sp::Step]| -> PyResult<Basic> {
                        Ok(tuple(
                            found
                                .iter()
                                .map(|s| Ok(tuple(vec![sym(&s.operation.repr().map_err(e)?), s.matrix.as_tuple()])))
                                .collect::<PyResult<_>>()?,
                        ))
                    };
                    match a[0].to_string().as_str() {
                        "echelon_steps" => encode(&sp::echelon_steps(&m(&a[1])?).map_err(e)?)?,
                        "rref_steps" => encode(&sp::rref_steps(&m(&a[1])?).map_err(e)?)?,
                        "inverse_steps" => encode(&sp::inverse_steps(&m(&a[1])?).map_err(e)?)?,
                        "solve_steps" => encode(&sp::solve_steps(&m(&a[1])?, &m(&a[2])?).map_err(e)?)?,
                        "determinant_steps" => {
                            let d = sp::determinant_steps(&m(&a[1])?).map_err(e)?;
                            tuple(vec![
                                encode(&d.steps)?,
                                n(d.exchanges),
                                tuple(d.diagonal.clone()),
                                d.value.clone(),
                            ])
                        }
                        _ => {
                            // format_steps(M, steps) with the steps of rref_steps(M) recomputed: the operations cannot cross
                            let matrix = m(&a[1])?;
                            let which = a[2].to_string();
                            let found = match which.as_str() {
                                "echelon" => sp::echelon_steps(&matrix),
                                "inverse" => sp::inverse_steps(&matrix),
                                _ => sp::rref_steps(&matrix),
                            }
                            .map_err(e)?;
                            sym(&sp::format_steps(&matrix, &found).map_err(e)?)
                        }
                    }
                }
                "riccati_solutions"
                | "care_solve"
                | "lqr"
                | "closed_loop_is_stable"
                | "discrete_riccati_solutions"
                | "dare_solve"
                | "dlqr" => {
                    use sympy_extras_core::matrices::riccati as rk;
                    let (p1, p2, p3) = (m(&a[1])?, m(&a[2])?, m(&a[3])?);
                    let optional = |o: Option<ExprMatrix>| o.map(|x| x.as_tuple()).unwrap_or_else(|| sym("NONE"));
                    match a[0].to_string().as_str() {
                        "closed_loop_is_stable" => flag(rk::closed_loop_is_stable(&p1, &p2, &p3).map_err(e)?),
                        name => {
                            let p4 = m(&a[4])?;
                            match name {
                                "riccati_solutions" => list(&rk::riccati_solutions(&p1, &p2, &p3, &p4).map_err(e)?),
                                "care_solve" => optional(rk::care_solve(&p1, &p2, &p3, &p4).map_err(e)?),
                                "lqr" => pair(rk::lqr(&p1, &p2, &p3, &p4).map_err(e)?),
                                "discrete_riccati_solutions" => {
                                    list(&rk::discrete_riccati_solutions(&p1, &p2, &p3, &p4).map_err(e)?)
                                }
                                "dare_solve" => optional(rk::dare_solve(&p1, &p2, &p3, &p4).map_err(e)?),
                                _ => pair(rk::dlqr(&p1, &p2, &p3, &p4).map_err(e)?),
                            }
                        }
                    }
                }
                "smith_normal_form"
                | "hermite_normal_form"
                | "popov_form"
                | "polynomial_matrix_rank"
                | "is_unimodular"
                | "invariant_factors"
                | "matrix_minimal_polynomial"
                | "companion_matrix"
                | "frobenius_form"
                | "elementary_divisors"
                | "is_similar" => {
                    // (without x: the forms over the integers or the Gaussian integers)
                    use sympy_extras_core::matrices::normalforms as nf;
                    match a[0].to_string().as_str() {
                        "smith_normal_form" => {
                            let d = nf::smith_normal_form(&m(&a[1])?, a.get(2)).map_err(e)?;
                            tuple(vec![d.s.as_tuple(), d.u.as_tuple(), d.v.as_tuple()])
                        }
                        "hermite_normal_form" => pair(nf::hermite_normal_form(&m(&a[1])?, a.get(2)).map_err(e)?),
                        "popov_form" => pair(nf::popov_form(&m(&a[1])?, &a[2]).map_err(e)?),
                        "polynomial_matrix_rank" => n(nf::polynomial_matrix_rank(&m(&a[1])?, &a[2]).map_err(e)?),
                        "is_unimodular" => flag(nf::is_unimodular(&m(&a[1])?, a.get(2)).map_err(e)?),
                        "invariant_factors" => tuple(nf::invariant_factors(&m(&a[1])?, &a[2]).map_err(e)?),
                        "matrix_minimal_polynomial" => nf::matrix_minimal_polynomial(&m(&a[1])?, &a[2]).map_err(e)?,
                        "companion_matrix" => nf::companion_matrix(&a[1], &a[2]).map_err(e)?.as_tuple(),
                        "frobenius_form" => pair(nf::frobenius_form(&m(&a[1])?).map_err(e)?),
                        "elementary_divisors" => tuple(
                            nf::elementary_divisors(&m(&a[1])?, &a[2])
                                .map_err(e)?
                                .into_iter()
                                .map(|(f, k)| tuple(vec![f, n(k)]))
                                .collect(),
                        ),
                        _ => flag(nf::is_similar(&m(&a[1])?, &m(&a[2])?).map_err(e)?),
                    }
                }
                "norm" => {
                    // norm, M, the order: an expression, the empty Tuple (the
                    // default) or Tuple(a symbol) for a name
                    use sympy_extras_core::matrices::norms::NormOrder;
                    let order: NormOrder = match a[2].head() {
                        Head::Tuple => match a[2].args().first() {
                            None => NormOrder::Default,
                            Some(name) => NormOrder::Name(name.to_string()),
                        },
                        _ => NormOrder::Order(a[2].clone()),
                    };
                    m(&a[1])?.norm(&order).map_err(e)?
                }
                "condition_number" => m(&a[1])?.condition_number().map_err(e)?,
                "singular_values" => tuple(sympy_extras_core::matrices::svd::singular_values(&m(&a[1])?).map_err(e)?),
                "svd" => {
                    // svd, M -> Tuple(U, S, V); svd, M, true: ordered=True
                    let ordered: bool = a.get(2).is_some_and(|b| matches!(b.head(), Head::BooleanTrue));
                    let (u, s_, v) = sympy_extras_core::matrices::svd::svd(&m(&a[1])?, ordered).map_err(e)?;
                    tuple(vec![u.as_tuple(), s_.as_tuple(), v.as_tuple()])
                }
                "number_field_matrix" => {
                    // -> NONE, or Tuple(matrix, generator, coefficients, value, expressions of the basis)
                    match sympy_extras_core::matrices::svd_numberfield::number_field_matrix(&m(&a[1])?).map_err(e)? {
                        None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
                        Some((written, field)) => {
                            let embedding = &field.embeddings[0];
                            tuple(vec![
                                written.as_tuple(),
                                field.generator.clone(),
                                tuple(field.polynomial.iter().cloned().map(Basic::from_rational).collect()),
                                embedding.value.clone(),
                                tuple(embedding.basis.as_ref().map_or(Vec::new(), |b| b.expressions.clone())),
                            ])
                        }
                    }
                }
                "real_field_svd" => {
                    // matrix, polynomial, its variable, the size when it is given: at every real root
                    use sympy_extras_core::matrices::svd_numberfield as nf;
                    let size: Option<usize> =
                        match a.get(4) {
                            Some(k) => Some(k.to_string().parse().map_err(|_| {
                                pyo3::exceptions::PyValueError::new_err("the size is a number of columns")
                            })?),
                            None => None,
                        };
                    let field = nf::real_embeddings(&a[2], &a[3]).map_err(e)?;
                    tuple(
                        nf::real_field_svd(&m(&a[1])?, &field, size)
                            .map_err(e)?
                            .iter()
                            .map(|(u, s_, v)| tuple(vec![u.as_tuple(), s_.as_tuple(), v.as_tuple()]))
                            .collect(),
                    )
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "linalg" => {
            // op, matrices as Tuple(rows, cols, Tuple(entries)); results the same
            use sympy_extras_core::matrices::dense::ExprMatrix;
            use sympy_extras_core::matrices::linalg as la;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let m = |b: &Basic| ExprMatrix::from_tuple(b).map_err(e);
            let list = |v: Vec<ExprMatrix>| tuple(v.iter().map(|x| x.as_tuple()).collect());
            match a[0].to_string().as_str() {
                "normal" => la::normal(&a[1]).map_err(e)?,
                "det" => la::det(&m(&a[1])?).map_err(e)?,
                "charpoly_coefficients" => tuple(la::charpoly_coefficients(&m(&a[1])?).map_err(e)?),
                "charpoly" => la::charpoly(&m(&a[1])?, &a[2]).map_err(e)?,
                "adjugate" => la::adjugate(&m(&a[1])?).map_err(e)?.as_tuple(),
                "inverse" => la::inverse(&m(&a[1])?).map_err(e)?.as_tuple(),
                "rank" => Basic::int(la::rank(&m(&a[1])?).map_err(e)? as i64),
                "rref" => {
                    let (r, p) = la::rref(&m(&a[1])?).map_err(e)?;
                    tuple(vec![
                        r.as_tuple(),
                        tuple(p.iter().map(|k| Basic::int(*k as i64)).collect()),
                    ])
                }
                "nullspace" => list(la::nullspace(&m(&a[1])?).map_err(e)?),
                "linear_solve" => match la::linear_solve(&m(&a[1])?, &m(&a[2])?).map_err(e)? {
                    Some(s) => tuple(vec![s.particular.as_tuple(), list(s.nullspace)]),
                    None => none(),
                },
                "elimination_pivots" => match la::elimination_pivots(&m(&a[1])?).map_err(e)? {
                    Some(found) => tuple(found),
                    None => none(),
                },
                "pseudoinverse" => la::pseudoinverse(&m(&a[1])?).map_err(e)?.as_tuple(),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "dirichlet" => {
            match sympy_extras_core::integrals::dirichlet::dirichlet_integral(&a[0], &a[1], &a[2], &a[3], a[4].args())
                .map_err(e)?
            {
                Some(v) => Basic::new(Head::Tuple, vec![v.value, v.condition]),
                None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
            }
        }
        "mellin" => {
            // transform(f, x, s) -> Tuple(F, lower, upper, condition) | NONE;
            // decompose(f, x, cutoff|NONE) -> Tuple(constant, alpha, log_power, one_minus, Tuple(Tuple(name, beta, gamma, constant)...)) | NONE
            use sympy_extras_core::integrals::mellin as ml;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "transform" => match ml::mellin_transform(&a[1], &a[2], &a[3]).map_err(e)? {
                    Some(t) => tuple(vec![t.transform, t.strip.0, t.strip.1, t.condition]),
                    None => none(),
                },
                "decompose" => {
                    let cutoff: Option<String> = if a[3].to_string() == "NONE" {
                        None
                    } else {
                        Some(a[3].to_string())
                    };
                    match ml::decompose_integrand(&a[1], &a[2], cutoff.as_deref()).map_err(e)? {
                        Some(p) => tuple(vec![
                            p.constant,
                            p.alpha,
                            Basic::int(p.log_power),
                            Basic::int(p.one_minus_power),
                            tuple(
                                p.matches
                                    .iter()
                                    .map(|m| {
                                        tuple(vec![
                                            sympy_extras_core::core::symbol::Symbol::new(&m.kernel.name, &[]).0,
                                            m.beta.clone(),
                                            m.gamma.clone(),
                                            m.constant.clone(),
                                        ])
                                    })
                                    .collect(),
                            ),
                        ]),
                        None => none(),
                    }
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        // (f, x) -> trigonometric_antiderivative; (f, x, symbolic) -> symbolic_sin_cos_antiderivative; F or NONE
        "trigonometric" => match a.get(2) {
            None => sympy_extras_core::integrals::trigonometric::trigonometric_antiderivative(&a[0], &a[1]),
            Some(_) => sympy_extras_core::integrals::trigonometric::symbolic_sin_cos_antiderivative(&a[0], &a[1]),
        }
        .map_err(e)?
        .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0),
        "exponential" => {
            // route, f, x, Tuple(assumptions) -> F or NONE
            use sympy_extras_core::integrals::exponential as ex;
            let route: fn(&Basic, &Basic, &[Basic]) -> sympy_extras_core::error::PolyResult<Option<Basic>> =
                match a[0].to_string().as_str() {
                    "exponential_antiderivative" => ex::exponential_antiderivative,
                    "power_exponential" => ex::power_exponential,
                    "exponential_rational" => ex::exponential_rational,
                    "nested_power_exponential" => ex::nested_power_exponential,
                    "rational_exponential" => ex::rational_exponential,
                    "composite_gaussian" => ex::composite_gaussian,
                    "reciprocal_square_exponential" => ex::reciprocal_square_exponential,
                    "half_power_exponential" => |f, x, _| ex::half_power_exponential(f, x),
                    other => {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "unknown route {}",
                            other
                        )))
                    }
                };
            route(&a[1], &a[2], a[3].args())
                .map_err(e)?
                .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0)
        }
        "radicals" => {
            // quadratic(f, x, Tuple(assumptions), euler[, jump_free]) | euler(f, x, Tuple(assumptions)[, jump_free])
            // -> F or NONE (jump_free True unless given)
            use sympy_extras_core::integrals::radicals as rd;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let jump_free = |i: usize| a.get(i).map_or(true, |b| b.to_string() == "True");
            let found = match a[0].to_string().as_str() {
                "quadratic" => rd::quadratic_radical_antiderivative(
                    &a[1],
                    &a[2],
                    a[3].args(),
                    a[4].to_string() == "True",
                    jump_free(5),
                )
                .map_err(e)?,
                "euler" => rd::euler_substitution_antiderivative(&a[1], &a[2], a[3].args(), jump_free(4)).map_err(e)?,
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            };
            found.unwrap_or_else(none)
        }
        "tables" => {
            // entry(i) -> Tuple(pattern, lower, upper, value, condition); size;
            // integral(f, x, a, b, Tuple(assumptions)) -> Tuple(value, condition) or NONE
            use sympy_extras_core::integrals::tables as tb;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "size" => Basic::int(tb::table().len() as i64),
                "entry" => {
                    let i: usize = a[1]
                        .to_string()
                        .parse()
                        .map_err(|_| pyo3::exceptions::PyValueError::new_err("an index"))?;
                    let t = &tb::table()[i];
                    Basic::new(
                        Head::Tuple,
                        vec![
                            t.pattern.clone(),
                            t.lower.clone(),
                            t.upper.clone(),
                            t.value.clone(),
                            t.condition.clone(),
                        ],
                    )
                }
                "integral" => match tb::table_integral(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                    Some(v) => Basic::new(Head::Tuple, vec![v.value, v.condition]),
                    None => none(),
                },
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "structure" => {
            // op, expression(s), Tuple(assumptions): canonical(e, A); is_zero(e, A); equal(a, b, A)
            use sympy_extras_core::simplify::structure as sr;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let truth = |v: Option<bool>| match v {
                Some(b) => sympy_extras_core::core::logic::boolean(b),
                None => none(),
            };
            match a[0].to_string().as_str() {
                "canonical" => sr::canonical_form(&a[1], a[2].args()).map_err(e)?,
                "is_zero" => truth(sr::is_zero(&a[1], a[2].args()).map_err(e)?),
                "equal" => truth(sr::equal(&a[1], &a[2], a[3].args()).map_err(e)?),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "conditions" => {
            // op, ...: sample_values(Tuple(symbols), Tuple(assumptions), Symbol(seed));
            // verdict(a, b, Tuple(assumptions), condition, samples); equal(a, b, Tuple(assumptions), samples);
            // decide(condition, Tuple(assumptions)); canonical(c); real_form(c, Tuple); positive(e, Tuple)
            use sympy_extras_core::integrals::conditions as cd;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let truth = |v: Option<bool>| match v {
                Some(b) => sympy_extras_core::core::logic::boolean(b),
                None => none(),
            };
            let small = |b: &Basic| -> PyResult<usize> {
                b.to_string()
                    .parse::<usize>()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a small integer"))
            };
            match a[0].to_string().as_str() {
                "sample_values" => {
                    let seed: String = match a[3].head() {
                        Head::Symbol(d) => d.name.clone(),
                        _ => a[3].to_string(),
                    };
                    let mut rng = sympy_extras_core::random::PyRandom::from_string(&seed);
                    match cd::sample_values(a[1].args(), a[2].args(), &mut rng).map_err(e)? {
                        Some(v) => Basic::new(
                            Head::Tuple,
                            v.into_iter()
                                .map(|(s, x)| Basic::new(Head::Tuple, vec![s, x]))
                                .collect(),
                        ),
                        None => none(),
                    }
                }
                "satisfiable_region" => truth(cd::satisfiable_region(a[1].args(), a[2].args()).map_err(e)?),
                "verdict" => truth(cd::numerical_verdict(&a[1], &a[2], a[3].args(), &a[4], small(&a[5])?).map_err(e)?),
                "equal" => truth(Some(
                    cd::numerically_equal(&a[1], &a[2], a[3].args(), small(&a[4])?).map_err(e)?,
                )),
                "decide" => cd::decide(&a[1], a[2].args()).map_err(e)?.unwrap_or_else(none),
                // without_reciprocals(value, Tuple(assumptions))
                "without_reciprocals" => cd::without_reciprocals(&a[1], a[2].args()).map_err(e)?,
                "canonical" => cd::canonical(&a[1]).map_err(e)?,
                // lower_parameters_defined(value) -> Tuple of the statements
                "lower_parameters_defined" => Basic::new(Head::Tuple, cd::lower_parameters_defined(&a[1]).map_err(e)?),
                "real_form" => cd::real_form(&a[1], a[2].args()).map_err(e)?,
                "positive" => truth(Some(cd::positive(&a[1], a[2].args()).map_err(e)?)),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "sat" => {
            // op, formula, Tuple(assumptions), domain|NONE [, Tuple(variables), count]
            use sympy_extras_core::assumptions::sat as st;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let domain: Option<&Basic> = if a[3].to_string() == "NONE" { None } else { Some(&a[3]) };
            let pair = |k: &Basic, v: Basic| Basic::new(Head::Tuple, vec![k.clone(), v]);
            let model = |m: st::Model| {
                Basic::new(
                    Head::Tuple,
                    m.into_iter()
                        .map(|(k, v)| {
                            pair(
                                &k,
                                match v {
                                    st::Value::Bool(b) => sympy_extras_core::core::logic::boolean(b),
                                    st::Value::Expr(x) => x,
                                },
                            )
                        })
                        .collect(),
                )
            };
            let witness = |w: st::Witness| Basic::new(Head::Tuple, w.into_iter().map(|(k, v)| pair(&k, v)).collect());
            match a[0].to_string().as_str() {
                "satisfiable" => match st::satisfiable(&a[1], a[2].args(), domain).map_err(e)? {
                    // (True, not an empty model, which is falsy)
                    st::Sat::Model(m) if m.is_empty() => sympy_extras_core::core::logic::boolean(true),
                    st::Sat::Model(m) => model(m),
                    st::Sat::Unsatisfiable => sympy_extras_core::core::logic::boolean(false),
                    st::Sat::Unknown => none(),
                },
                "all_models" => match st::all_models(&a[1], a[2].args(), domain).map_err(e)? {
                    Some(ms) => Basic::new(Head::Tuple, ms.into_iter().map(model).collect()),
                    None => none(),
                },
                "tautology" => match st::tautology(&a[1], a[2].args(), domain).map_err(e)? {
                    Some(v) => sympy_extras_core::core::logic::boolean(v),
                    None => none(),
                },
                "find_instance" => {
                    let count: usize = a[5].to_string().parse().unwrap_or(1);
                    match st::find_instance(&a[1], a[4].args(), domain, a[2].args(), count).map_err(e)? {
                        Some(ws) => Basic::new(Head::Tuple, ws.into_iter().map(witness).collect()),
                        None => none(),
                    }
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "simplify_boolean" => sympy_extras_core::logic::boolsimp::simplify_boolean_default(&a[0], 1.7).map_err(e)?,
        "simplify_relational" => {
            sympy_extras_core::assumptions::refine::simplify_relational(&a[0], 1.7, false, true).map_err(e)?
        }
        "simplify_univariate" => {
            // formula, [whether the intervals are SymPy's]
            let sympy_intervals: bool = a.get(1).and_then(sympy_extras_core::core::logic::truth) == Some(true);
            sympy_extras_core::logic::boolsimp::simplify_univariate(&a[0], sympy_intervals).map_err(e)?
        }
        "assume_simplify" => {
            let domain: Option<&Basic> = if a[2].to_string() == "NONE" { None } else { Some(&a[2]) };
            sympy_extras_core::assumptions::refine::simplify(&a[0], a[1].args(), domain, 1.7, false, true).map_err(e)?
        }
        "assume_refine" | "assume_resolve" => {
            // expr, Tuple(assumptions), domain or NONE
            let domain: Option<&Basic> = if a[2].to_string() == "NONE" { None } else { Some(&a[2]) };
            if name == "assume_refine" {
                sympy_extras_core::assumptions::refine::refine(&a[0], a[1].args(), domain).map_err(e)?
            } else {
                sympy_extras_core::assumptions::resolve::resolve(&a[0], domain, a[1].args(), None).map_err(e)?
            }
        }
        "assume_ask" => {
            // query, Tuple(assumptions), domain or NONE -> true / false / NONE
            let domain: Option<&Basic> = if a[2].to_string() == "NONE" { None } else { Some(&a[2]) };
            match sympy_extras_core::assumptions::ask::ask(&a[0], a[1].args(), domain).map_err(e)? {
                Some(v) => sympy_extras_core::core::logic::boolean(v),
                None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
            }
        }
        "isolation" => {
            // op: isolate(f, x, domain, depth) -> Tuple of roots or NONE; refined(root, steps);
            // approximation(root, prec) -> Rational; compare(u, v) -> sign or NONE; between(p, q)
            use sympy_extras_core::solvers::isolation as iso;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let small = |b: &Basic| -> PyResult<usize> {
                b.to_string()
                    .parse::<usize>()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a small integer"))
            };
            match a[0].to_string().as_str() {
                "isolate" => iso::isolate_real_roots(&a[1], &a[2], &a[3], small(&a[4])?)
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "refined" => iso::refined(&a[1], small(&a[2])?).map_err(e)?,
                "approximation" => Basic::from_rational(iso::approximation(&a[1], small(&a[2])?).map_err(e)?),
                "compare" => match iso::compare_points(&a[1], &a[2]).map_err(e)? {
                    Some(s) => Basic::int(s as i64),
                    None => none(),
                },
                "between" => iso::point_between(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "is" => {
            // e, Symbol(predicate name) -> true, false or the empty Tuple for None (`e.is_<name>`)
            let Some(p) = sympy_extras_core::core::assumptions::Predicate::from_name(&a[1].to_string()) else {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown predicate {}",
                    a[1]
                )));
            };
            match sympy_extras_core::core::expr::is(&a[0], p) {
                Some(v) => sympy_extras_core::core::logic::boolean(v),
                None => Basic::new(Head::Tuple, vec![]),
            }
        }
        "ratint" => {
            // op: ratint(f, x, symbol, real), ratint_pair(p, q, x, symbol, real) (real: true, false or
            // the symbol None), ratpart(f, g, x), polynomial_part(f, g, x), logpart(f, g, x, t),
            // log_to_atan(f, g, x), log_to_real(h, q, x, t, complex_only), real_parts_form(h, q, x, t) -> empty
            // Tuple for None
            use sympy_extras_core::integrals::risch::rationaltools as rt;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let real = |b: &Basic| match b.head() {
                Head::BooleanTrue => Some(true),
                Head::BooleanFalse => Some(false),
                _ => None,
            };
            match a[0].to_string().as_str() {
                "ratint" => rt::ratint(&rt::Integrand::of(&a[1]).map_err(e)?, &a[2], &a[3], real(&a[4])).map_err(e)?,
                "ratint_pair" => {
                    rt::ratint(&rt::Integrand::pair(&a[1], &a[2]), &a[3], &a[4], real(&a[5])).map_err(e)?
                }
                "ratpart" => {
                    let (x, y) = rt::ratint_ratpart(&a[1], &a[2], &a[3]).map_err(e)?;
                    tuple(vec![x, y])
                }
                "polynomial_part" => {
                    let (x, y) = rt::polynomial_part(&a[1], &a[2], &a[3]).map_err(e)?;
                    tuple(vec![x, y])
                }
                "logpart" => {
                    let pairs = rt::ratint_logpart(&a[1], &a[2], &a[3], Some(&a[4])).map_err(e)?;
                    tuple(pairs.into_iter().map(|(x, y)| tuple(vec![x, y])).collect())
                }
                "log_to_atan" => rt::log_to_atan(&a[1], &a[2], &a[3]).map_err(e)?,
                "log_to_real" => rt::log_to_real(&a[1], &a[2], &a[3], &a[4], matches!(a[5].head(), Head::BooleanTrue))
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "real_parts_form" => rt::real_parts_form(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "root_sum" => {
            // op: root_sum(f, var, body (or empty Tuples for the identity), t (or empty Tuple), auto,
            // quadratic), doit(node), diff(node, s), value(node, digits) -> Tuple(re, im) as rationals
            use sympy_extras_core::polys::rootoftools as rs;
            let given = |b: &Basic| !matches!(b.head(), Head::Tuple);
            let flag = |b: Option<&Basic>, d: bool| match b.map(|x| x.head()) {
                Some(Head::BooleanTrue) => true,
                Some(Head::BooleanFalse) => false,
                _ => d,
            };
            match a[0].to_string().as_str() {
                "root_sum" => {
                    let fun = if given(&a[2]) { Some((&a[2], &a[3])) } else { None };
                    let t = if given(&a[4]) { Some(&a[4]) } else { None };
                    rs::root_sum(&a[1], fun, t, flag(a.get(5), true), flag(a.get(6), false)).map_err(e)?
                }
                "doit" => sympy_extras_core::core::function::doit(&a[1]).map_err(e)?,
                "diff" => sympy_extras_core::core::function::derivative(&a[1], &a[2]).map_err(e)?,
                "is_number" => {
                    sympy_extras_core::core::logic::boolean(sympy_extras_core::core::assumptions::is_number(&a[1]))
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "periodicity" => {
            // op: periodicity(f, symbol, check) -> period or empty Tuple; lcim(*numbers) -> lcm or empty Tuple
            use sympy_extras_core::calculus::util as cu;
            let none = || Basic::new(Head::Tuple, vec![]);
            match a[0].to_string().as_str() {
                "periodicity" => cu::periodicity(
                    &a[1],
                    &a[2],
                    matches!(a.get(3).map(|b| b.head()), Some(Head::BooleanTrue)),
                )
                .map_err(e)?
                .unwrap_or_else(none),
                "lcim" => cu::lcim(&a[1..]).map_err(e)?.unwrap_or_else(none),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "simplify" => {
            // op (simplify, collect_abs, inversecombine, kroneckersimp), e; simplify: ratio (a rational or
            // the symbol oo), inverse, doit
            use sympy_extras_core::simplify::simplify as sm;
            match a[0].to_string().as_str() {
                "simplify" => {
                    let ratio: f64 = match a.get(2) {
                        Some(r) if matches!(r.head(), Head::Infinity) => f64::INFINITY,
                        Some(r) => r
                            .as_rational()
                            .map(|v| sympy_extras_core::core::evalf::real_rat(v, 64).to_f64().value())
                            .unwrap_or(1.7),
                        None => 1.7,
                    };
                    let flag = |i: usize, default: bool| match a.get(i).map(|b| b.head()) {
                        Some(Head::BooleanTrue) => true,
                        Some(Head::BooleanFalse) => false,
                        _ => default,
                    };
                    let o = sm::Options {
                        ratio,
                        inverse: flag(3, false),
                        doit: flag(4, true),
                        // (NONE for the default of the Python, None)
                        rational: match a.get(5).map(|b| b.to_string()).as_deref() {
                            Some("True") => Some(true),
                            Some("NONE") => None,
                            _ => sm::Options::default().rational,
                        },
                        ..sm::Options::default()
                    };
                    sm::simplify(&a[1], &o).map_err(e)?
                }
                "node" => sm::simplify_basic(&a[1]).map_err(e)?,
                "nc_simplify" => {
                    let deep: bool = !matches!(a.get(2).map(|b| b.head()), Some(Head::BooleanFalse));
                    sm::nc_simplify(&a[1], deep).map_err(e)?
                }
                "factor_nc" => sympy_extras_core::core::exprtools::factor_nc(&a[1]).map_err(e)?,
                "nfloat" => {
                    let digits: usize = a[2]
                        .to_string()
                        .parse::<usize>()
                        .map_err(|_| pyo3::exceptions::PyValueError::new_err("the digits"))?;
                    let exponent: bool = matches!(a.get(3).map(|b| b.head()), Some(Head::BooleanTrue));
                    sympy_extras_core::core::function::nfloat(&a[1], digits, exponent).map_err(e)?
                }
                "collect_abs" => sm::collect_abs(&a[1]).map_err(e)?,
                "besselsimp" => sm::besselsimp(&a[1]).map_err(e)?,
                "inversecombine" => sm::inversecombine(&a[1]).map_err(e)?,
                "dotprodsimp" => sympy_extras_core::solvers::ode_cases::dotprodsimp(&a[1]).map_err(e)?,
                "kroneckersimp" => sm::kroneckersimp(&a[1]).map_err(e)?,
                "equals" => match sympy_extras_core::core::expr::equals_opt(&a[1], &a[2]).map_err(e)? {
                    Some(v) => sympy_extras_core::core::logic::boolean(v),
                    None => sympy_extras_core::core::function::tuple(vec![]),
                },
                "simplest_root" => sympy_extras_core::integrals::definite::simplest_root(&a[1]).map_err(e)?,
                "nsimplify" => {
                    // e, constants, tolerance (0 for none), full, rational (left out for None)
                    let constants: Vec<Basic> = a[2].args().to_vec();
                    let tolerance: Option<f64> = match a[3].head() {
                        Head::Float { value, .. } => {
                            Some(sympy_extras_core::core::evalf::real_rat(value, 64).to_f64().value())
                        }
                        _ => a[3]
                            .as_rational()
                            .map(|v| sympy_extras_core::core::evalf::real_rat(v, 64).to_f64().value()),
                    };
                    let full: bool = matches!(a[4].head(), Head::BooleanTrue);
                    let rational: Option<bool> = a.get(5).map(|b| matches!(b.head(), Head::BooleanTrue));
                    sympy_extras_core::simplify::nsimplify::nsimplify(
                        &a[1], &constants, tolerance, full, rational, "base10",
                    )
                    .map_err(e)?
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "settings" => {
            // no argument: the current settings; with the changes (numerical_checks, precision, timeout,
            // no_timeout, groebner_algorithm, time_scale[, assume_schanuel, assume_gamma_catalan]; an empty Tuple for None): the
            // settings inside configure and after it
            use sympy_extras_core::settings as st;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let shown = |s: &st::Settings| {
                tuple(vec![
                    sympy_extras_core::core::logic::boolean(s.numerical_checks),
                    Basic::int(s.precision as i64),
                    match s.timeout {
                        Some(t) => sympy_extras_core::core::symbol::Symbol::new(&format!("{}", t), &[]).0,
                        None => tuple(vec![]),
                    },
                    sympy_extras_core::core::symbol::Symbol::new(&format!("{}", s.time_scale), &[]).0,
                    sympy_extras_core::core::logic::boolean(s.modular_groebner),
                    sympy_extras_core::core::symbol::Symbol::new(&format!("{}", s.groebner_direct_time), &[]).0,
                    sympy_extras_core::core::symbol::Symbol::new(s.groebner_algorithm.name(), &[]).0,
                    sympy_extras_core::core::logic::boolean(s.assume_schanuel),
                    sympy_extras_core::core::logic::boolean(s.assume_gamma_catalan),
                ])
            };
            if a.is_empty() {
                shown(&st::settings())
            } else {
                let given = |i: usize| -> Option<&Basic> { a.get(i).filter(|b| !matches!(b.head(), Head::Tuple)) };
                let float = |b: &Basic| b.to_string().parse::<f64>().unwrap_or(f64::NAN);
                let changes = st::Changes {
                    numerical_checks: given(0).map(|b| matches!(b.head(), Head::BooleanTrue)),
                    precision: given(1).map(|b| b.to_string().parse::<usize>().unwrap_or(30)),
                    timeout: given(2).map(float),
                    no_timeout: matches!(a[3].head(), Head::BooleanTrue),
                    groebner_algorithm: given(4).map(|b| b.to_string()),
                    time_scale: given(5).map(float),
                    assume_schanuel: given(6).map(|b| matches!(b.head(), Head::BooleanTrue)),
                    assume_gamma_catalan: given(7).map(|b| matches!(b.head(), Head::BooleanTrue)),
                    ..st::Changes::default()
                };
                let inside = match st::configure(&changes) {
                    Ok(_guard) => shown(&st::settings()),
                    Err(err) => tuple(vec![
                        sympy_extras_core::core::symbol::Symbol::new(&format!("ERROR {}", err), &[]).0,
                    ]),
                };
                tuple(vec![inside, shown(&st::settings())])
            }
        }
        "trigsimp" => {
            // op: futrig(e, hyper), trigsimp(e, method name), exptrigsimp(e)
            use sympy_extras_core::simplify::trigsimp as t;
            match a[0].to_string().as_str() {
                "futrig" => {
                    t::futrig(&a[1], !matches!(a.get(2).map(|b| b.head()), Some(Head::BooleanFalse))).map_err(e)?
                }
                "trigsimp" => {
                    let method = match a[2].to_string().as_str() {
                        "matching" => t::Method::Matching,
                        "fu" => t::Method::Fu,
                        "groebner" => t::Method::Groebner,
                        "combined" => t::Method::Combined,
                        _ => t::Method::Old,
                    };
                    t::trigsimp(&a[1], method).map_err(e)?
                }
                "exptrigsimp" => t::exptrigsimp(&a[1]).map_err(e)?,
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "fu" => {
            // op (a TR rule, fu, L, sincos_to_sum, trig_split, as_f_sign_1, hyper_as_trig) and its arguments
            use sympy_extras_core::simplify::fu as f;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || tuple(vec![]);
            let x = &a[1];
            match a[0].to_string().as_str() {
                "TR0" => f::tr0(x).map_err(e)?,
                "TR1" => f::tr1(x).map_err(e)?,
                "TR2" => f::tr2(x).map_err(e)?,
                "TR2i" => f::tr2i(x, false).map_err(e)?,
                "TR2i_half" => f::tr2i(x, true).map_err(e)?,
                "TR3" => f::tr3(x).map_err(e)?,
                "TR4" => f::tr4(x).map_err(e)?,
                "TR5" => f::tr5(x, 4, false).map_err(e)?,
                "TR5_pow" => f::tr5(x, 40, true).map_err(e)?,
                "TR6" => f::tr6(x, 4, false).map_err(e)?,
                "TR6_pow" => f::tr6(x, 6, true).map_err(e)?,
                "TR7" => f::tr7(x).map_err(e)?,
                "TR8" => f::tr8(x, true).map_err(e)?,
                "TR9" => f::tr9(x).map_err(e)?,
                "TR10" => f::tr10(x, true).map_err(e)?,
                "TR10i" => f::tr10i(x).map_err(e)?,
                "TR11" => f::tr11(x, None).map_err(e)?,
                "TR11_base" => f::tr11(x, Some(&a[2])).map_err(e)?,
                "_TR11" => f::tr11_half(x).map_err(e)?,
                "TR12" => f::tr12(x, true).map_err(e)?,
                "TR12i" => f::tr12i(x).map_err(e)?,
                "TR13" => f::tr13(x).map_err(e)?,
                "TR14" => f::tr14(x, true).map_err(e)?,
                "TR15" => f::tr15(x, 4, false).map_err(e)?,
                "TR16" => f::tr16(x, 4, false).map_err(e)?,
                "TR111" => f::tr111(x).map_err(e)?,
                "TR22" => f::tr22(x, 4, false).map_err(e)?,
                "TRmorrie" => f::tr_morrie(x).map_err(e)?,
                "TRpower" => f::tr_power(x).map_err(e)?,
                "L" => Basic::int(f::l_count(x)),
                "sincos_to_sum" => f::sincos_to_sum(x).map_err(e)?,
                "fu" => f::fu(x, f::fu_measure).map_err(e)?,
                "trig_split" => match f::trig_split(x, &a[2], matches!(a[3].head(), Head::BooleanTrue)).map_err(e)? {
                    None => none(),
                    Some((g, n1, n2, p, q, c)) => tuple(vec![
                        g,
                        Basic::int(n1),
                        Basic::int(n2),
                        p,
                        q,
                        sympy_extras_core::core::logic::boolean(c),
                    ]),
                },
                "as_f_sign_1" => match f::as_f_sign_1(x).map_err(e)? {
                    None => none(),
                    Some((g, p, s)) => tuple(vec![g, p, s]),
                },
                "hyper_as_trig" => {
                    let h = f::hyper_as_trig(x).map_err(e)?;
                    let back = h.inverse(&h.expr).map_err(e)?;
                    tuple(vec![h.expr.clone(), back])
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "collect" => {
            // op (collect, collect_dict, rcollect), e, Tuple(syms), exact (true, false or the symbol None)
            // [, distribute_order_term (true by default)]
            use sympy_extras_core::simplify::radsimp as rs;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let exact = match a.get(3).map(|b| b.head()) {
                Some(Head::BooleanTrue) => Some(true),
                Some(Head::BooleanFalse) => Some(false),
                _ => None,
            };
            let distribute: bool = !matches!(a.get(4).map(|b| b.head()), Some(Head::BooleanFalse));
            match a[0].to_string().as_str() {
                "collect" => rs::collect_with(&a[1], a[2].args(), None, exact, distribute).map_err(e)?,
                "collect_dict" => {
                    let d = rs::collect_dict_with(&a[1], a[2].args(), None, exact, distribute).map_err(e)?;
                    tuple(d.into_iter().map(|(k, v)| tuple(vec![k, v])).collect())
                }
                "rcollect" => rs::rcollect(&a[1], a[2].args()).map_err(e)?,
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "rc_solutions" => {
            // Tuple(polys), Tuple(variables), real -> Tuple of points, a point a Tuple of Tuple(v, value)
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let points = sympy_extras_core::polys::regularchains::solutions::exact_solutions(
                a[0].args(),
                a[1].args(),
                matches!(a[2].head(), Head::BooleanTrue),
                None,
            )
            .map_err(e)?;
            tuple(
                points
                    .into_iter()
                    .map(|p| tuple(p.into_iter().map(|(k, v)| tuple(vec![k, v])).collect()))
                    .collect(),
            )
        }
        "ex_domain" => {
            // op, rationalized flag, arguments: add, sub, mul, neg, exquo, invert, pow(a, n), lcm,
            // gcdex -> Tuple, is_zero, is_negative, normal, from_expr, canonical_unit
            use sympy_extras_core::polys::domains::{Domain, ExpressionDomain};
            let k = ExpressionDomain {
                rationalized: matches!(a[1].head(), Head::BooleanTrue),
            };
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let b = |v: bool| sympy_extras_core::core::logic::boolean(v);
            match a[0].to_string().as_str() {
                "add" => k.add(&a[2], &a[3]),
                "sub" => k.sub(&a[2], &a[3]),
                "mul" => k.mul(&a[2], &a[3]),
                "neg" => k.neg(&a[2]),
                "exquo" => k.exquo(&a[2], &a[3]).map_err(e)?,
                "invert" => k.invert(&a[2]).map_err(e)?,
                "pow" => k.pow(
                    &a[2],
                    a[3].as_rational()
                        .and_then(|v| u64::try_from(v.numerator()).ok())
                        .unwrap_or(0),
                ),
                "lcm" => k.lcm(&a[2], &a[3]),
                "gcdex" => {
                    let (s1, t1, g) = k.gcdex(&a[2], &a[3]).map_err(e)?;
                    tuple(vec![s1, t1, g])
                }
                "is_zero" => b(k.is_zero(&a[2])),
                "is_negative" => b(k.is_negative(&a[2])),
                "normal" => k.normal(&a[2]).map_err(e)?,
                "from_expr" => k.from_expr(&a[2]).map_err(e)?,
                "canonical_unit" => k.canonical_unit(&a[2]),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "radsimp" => {
            // op: radsimp(e, symbolic, max_terms[, generic]), sqrtdenest(e, max_iter), split_surds(e),
            // rad_rationalize(num, den), unevaluated_mul(*args), sqrt_depth(e), is_algebraic(e)
            use sympy_extras_core::simplify::{radsimp as rs, sqrtdenest as sd};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| matches!(b.head(), Head::BooleanTrue);
            let small = |b: &Basic| {
                b.as_rational()
                    .and_then(|v| usize::try_from(v.numerator()).ok())
                    .unwrap_or(4)
            };
            match a[0].to_string().as_str() {
                "radsimp" => {
                    let generic: bool = a.get(4).is_some_and(flag);
                    rs::radsimp_with(&a[1], flag(&a[2]), small(&a[3]), generic).map_err(e)?
                }
                "sqrtdenest" => sd::sqrtdenest(&a[1], small(&a[2])).map_err(e)?,
                "split_surds" => {
                    let (g, x, y) = rs::split_surds(&a[1]).map_err(e)?;
                    tuple(vec![g, x, y])
                }
                "rad_rationalize" => {
                    let (n, d) = rs::rad_rationalize(&a[1], &a[2]).map_err(e)?;
                    tuple(vec![n, d])
                }
                "unevaluated_mul" => rs::unevaluated_mul(&a[1..]).map_err(e)?,
                "sqrt_depth" => Basic::int(sd::sqrt_depth(&a[1]) as i64),
                "is_algebraic" => sympy_extras_core::core::logic::boolean(sd::is_algebraic(&a[1])),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "powsimp" => {
            // op: powsimp(e, deep, combine, force), powdenest(e, force, polar), logcombine(e, force),
            // posify(e) -> Tuple(e', Tuple(Tuple(dummy, symbol), ...)), multiplicity(p, n)
            use sympy_extras_core::simplify::powsimp as ps;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| matches!(b.head(), Head::BooleanTrue);
            match a[0].to_string().as_str() {
                "powsimp" => {
                    let combine = match a[3].to_string().as_str() {
                        "exp" => ps::Combine::Exp,
                        "base" => ps::Combine::Base,
                        _ => ps::Combine::All,
                    };
                    let count = |x: &Basic| sympy_extras_core::core::function::count_ops(x);
                    ps::powsimp(&a[1], flag(&a[2]), combine, flag(&a[4]), &count).map_err(e)?
                }
                "powdenest" => ps::powdenest(&a[1], flag(&a[2]), flag(&a[3])).map_err(e)?,
                "logcombine" => sympy_extras_core::simplify::simplify::logcombine(&a[1], flag(&a[2])).map_err(e)?,
                "posify" => {
                    let (replaced, back) = sympy_extras_core::simplify::simplify::posify(&a[1]).map_err(e)?;
                    let mut pairs: Vec<Basic> = back.into_iter().map(|(d, s)| tuple(vec![d, s])).collect();
                    pairs.sort_by_key(|p| p.args()[1].to_string());
                    tuple(vec![replaced, tuple(pairs)])
                }
                "multiplicity" => {
                    let (Some(p), Some(n)) = (a[1].as_rational(), a[2].as_rational()) else {
                        return Err(pyo3::exceptions::PyTypeError::new_err("rationals expected"));
                    };
                    Basic::int(ps::multiplicity(p, n).map_err(e)?)
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "int_linear" => {
            // op (hnf, diophantine, hilbert, minimal, cooper, presburger, is_presburger) and its
            // arguments; matrices as tuples of rows; None as an empty Tuple
            use sympy_extras_core::assumptions::quantifiers::QuantifierKind;
            use sympy_extras_core::solvers::integers as zi;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let int_of = |b: &Basic| b.as_rational().map(|v| v.numerator().clone()).unwrap_or_default();
            let vector_of = |b: &Basic| -> zi::IntVector { b.args().iter().map(int_of).collect() };
            let matrix_of = |b: &Basic| -> zi::IntMatrix { b.args().iter().map(vector_of).collect() };
            let shown_vector = |v: &zi::IntVector| tuple(v.iter().map(|c| Basic::integer(c.clone())).collect());
            let shown_matrix = |m: &zi::IntMatrix| tuple(m.iter().map(shown_vector).collect());
            match a[0].to_string().as_str() {
                "hnf" => {
                    let (h, u) = zi::hermite_normal_form_with_transform(&matrix_of(&a[1]));
                    tuple(vec![shown_matrix(&h), shown_matrix(&u)])
                }
                "diophantine" => match zi::linear_diophantine_system(a[1].args(), a[2].args()).map_err(e)? {
                    None => tuple(vec![]),
                    Some((values, parameters)) => tuple(vec![tuple(values), tuple(parameters)]),
                },
                "hilbert" => {
                    // the completion beyond its limit is Python's RuntimeError
                    let basis = zi::hilbert_basis(&matrix_of(&a[1]), int_of(&a[2]).try_into().unwrap_or(10000))
                        .map_err(|err| match err {
                            sympy_extras_core::error::PolyError::Arithmetic(m) => {
                                pyo3::exceptions::PyRuntimeError::new_err(m)
                            }
                            other => e(other),
                        })?;
                    shown_matrix(&basis)
                }
                "minimal" => {
                    let (p, h) =
                        zi::minimal_nonnegative_solutions(&matrix_of(&a[1]), &vector_of(&a[2]), 10000).map_err(e)?;
                    tuple(vec![shown_matrix(&p), shown_matrix(&h)])
                }
                "cooper" => zi::cooper(&a[1], &a[2]).map_err(e)?,
                "presburger" => {
                    let prefix: Vec<(QuantifierKind, Basic)> = a[2]
                        .args()
                        .iter()
                        .map(|q| {
                            let k = if q.args()[0].to_string() == "exists" {
                                QuantifierKind::Exists
                            } else {
                                QuantifierKind::ForAll
                            };
                            (k, q.args()[1].clone())
                        })
                        .collect();
                    zi::presburger_quantifier_elimination(&a[1], &prefix).map_err(e)?
                }
                "is_presburger" => {
                    sympy_extras_core::core::logic::boolean(zi::is_presburger(&a[1], a[2].args()).map_err(e)?)
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "virtual_sub" => {
            // op (linear, quadratic, nnf, with_sides, linear_qe, qe), formula, [x | Tuple of
            // Tuple(exists/forall, variable)] -> formula, or Tuple(formula, Tuple(remaining prefix))
            use sympy_extras_core::assumptions::quantifiers::QuantifierKind;
            use sympy_extras_core::polys::virtual_substitution as vs;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let prefix_of = |b: &Basic| -> Vec<(QuantifierKind, Basic)> {
                b.args()
                    .iter()
                    .map(|q| {
                        let k = if q.args()[0].to_string() == "exists" {
                            QuantifierKind::Exists
                        } else {
                            QuantifierKind::ForAll
                        };
                        (k, q.args()[1].clone())
                    })
                    .collect()
            };
            let shown = |p: &[(QuantifierKind, Basic)]| -> Basic {
                tuple(
                    p.iter()
                        .map(|(k, v)| {
                            let name = if *k == QuantifierKind::Exists {
                                "exists"
                            } else {
                                "forall"
                            };
                            tuple(vec![
                                sympy_extras_core::core::symbol::Symbol::new(name, &[]).0,
                                v.clone(),
                            ])
                        })
                        .collect(),
                )
            };
            match a[0].to_string().as_str() {
                "linear" => vs::eliminate_linear(&a[1], &a[2]).map_err(e)?,
                "quadratic" => vs::eliminate_quadratic(&a[1], &a[2]).map_err(e)?,
                "nnf" => vs::to_nnf(&a[1]),
                "with_sides" => vs::with_sides(&a[1]).map_err(e)?,
                "linear_qe" => {
                    let (f, rest) = vs::linear_quantifier_elimination(&a[1], &prefix_of(&a[2])).map_err(e)?;
                    tuple(vec![f, shown(&rest)])
                }
                "qe" => {
                    let (f, rest) = vs::virtual_substitution_elimination(&a[1], &prefix_of(&a[2]), 12, 2).map_err(e)?;
                    tuple(vec![f, shown(&rest)])
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "refine" => sympy_extras_core::core::refine::refine(&a[0], &a[1]).map_err(e)?,
        "satask" => sympy_extras_core::core::logic::boolean(
            sympy_extras_core::assumptions::satask::predicates_consistent(&a[0]).map_err(e)?,
        ),
        "ask" => {
            // proposition, assumptions, [Tuple(context)] -> True, False, or Tuple() for None
            let context: Option<Vec<Basic>> = a.get(2).map(|c| c.args().to_vec());
            match sympy_extras_core::core::ask::ask(&a[0], &a[1], context.as_deref()).map_err(e)? {
                Some(v) => sympy_extras_core::core::logic::boolean(v),
                None => Basic::new(Head::Tuple, Vec::new()),
            }
        }
        "evalf" => {
            // (e, digits, Tuple of Tuple(symbol, value)): e.evalf(digits, subs=values)
            let digits: usize = a[1]
                .to_string()
                .parse()
                .map_err(|_| pyo3::exceptions::PyValueError::new_err("a number of digits"))?;
            let values: Vec<(Basic, Basic)> = a[2]
                .args()
                .iter()
                .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                .collect();
            sympy_extras_core::core::evalf::evalf(&a[0], digits, &values).map_err(e)?
        }
        "expr_methods" => {
            // extract_multiplicatively(e, c); is_constant(e, Tuple(symbols)); is_polynomial,
            // is_rational_function, is_algebraic_expr (e, Tuple(symbols)); ordered(Tuple(items)); the empty
            // Tuple for None
            use sympy_extras_core::core::expr::{self as ex, PolynomialKind};
            use sympy_extras_core::core::logic::boolean;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            if a.len() < 2 || (a.len() < 3 && a[0].to_string() != "ordered") {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let truth = |v: Option<bool>| v.map(boolean).unwrap_or_else(|| tuple(vec![]));
            match a[0].to_string().as_str() {
                "extract_multiplicatively" => ex::extract_multiplicatively(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(|| tuple(vec![])),
                "is_constant" => truth(ex::is_constant(&a[1], a[2].args()).map_err(e)?),
                "is_polynomial" => truth(ex::polynomial_like(&a[1], a[2].args(), PolynomialKind::Polynomial)),
                "is_rational_function" => truth(ex::polynomial_like(&a[1], a[2].args(), PolynomialKind::Rational)),
                "is_algebraic_expr" => truth(ex::polynomial_like(&a[1], a[2].args(), PolynomialKind::Algebraic)),
                "ordered" => tuple(sympy_extras_core::core::sorting::ordered(a[1].args().to_vec())),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "may_lose_bits" => {
            sympy_extras_core::core::logic::boolean(sympy_extras_core::core::evalf::may_lose_bits(&a[0]))
        }
        "reliable" => {
            // op (form, value, complex, proved_zero, vanishes, substituted), e, digits, Tuple of Tuple(symbol, value) ->
            // form: the expression or Tuple() for None; value: Tuple(re, im) as exact rationals of the
            // binary floats or Tuple(); complex: Tuple(re, im) of the f64 as rationals or Tuple();
            // proved_zero: a boolean
            use sympy_extras_core::numeric as nm;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let digits: usize = a.get(2).map(|d| d.to_string().parse().unwrap_or(20)).unwrap_or(20);
            let values: Vec<(Basic, Basic)> = a
                .get(3)
                .map(|t| {
                    t.args()
                        .iter()
                        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                        .collect()
                })
                .unwrap_or_default();
            let exact = |x: &sympy_extras_core::core::evalf::Real| -> Basic {
                let r = x.repr();
                let significand: sympy_extras_core::numbers::Int = r.significand().clone();
                let exponent: isize = r.exponent();
                let value: sympy_extras_core::numbers::Rat = if exponent >= 0 {
                    sympy_extras_core::numbers::Rat::from(significand << exponent as usize)
                } else {
                    sympy_extras_core::numbers::rat_from_parts(
                        significand,
                        sympy_extras_core::numbers::Int::ONE << (-exponent) as usize,
                    )
                };
                Basic::from_rational(value)
            };
            match a[0].to_string().as_str() {
                "form" => nm::reliable_form(&a[1], digits).unwrap_or_else(|| tuple(Vec::new())),
                "value" => match nm::reliable_value(&a[1], digits, &values) {
                    Some(z) => {
                        let (re, im) = sympy_extras_core::core::evalf::parts(&z);
                        tuple(vec![exact(&re), exact(&im)])
                    }
                    None => tuple(Vec::new()),
                },
                "complex" => match nm::reliable_complex(&a[1], digits, &values) {
                    Some((x, y)) => {
                        let f = |v: f64| -> Basic {
                            exact(&sympy_extras_core::core::evalf::Real::try_from(v).expect("a finite float"))
                        };
                        tuple(vec![f(x), f(y)])
                    }
                    None => tuple(Vec::new()),
                },
                "proved_zero" => sympy_extras_core::core::logic::boolean(nm::proved_zero(&a[1])),
                // (vanishes, e) -> a boolean, or Tuple() for None
                "vanishes" => nm::vanishes(&a[1])
                    .map_err(e)?
                    .map(sympy_extras_core::core::logic::boolean)
                    .unwrap_or_else(|| tuple(Vec::new())),
                "substituted" => {
                    // (substituted, e, digits, pairs) -> _substituted(e, rule, {}) (the digits ignored)
                    #[allow(clippy::mutable_key_type)]
                    let rule: std::collections::HashMap<Basic, Basic> = values.iter().cloned().collect();
                    nm::substituted(&a[1], &rule, &mut std::collections::HashMap::new()).map_err(e)?
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "kind" => Basic::new(
            Head::Symbol(std::sync::Arc::new(sympy_extras_core::core::symbol::SymbolData::new(
                &sympy_extras_core::core::kind::kind_of(&a[0]).to_string(),
                &[],
            ))),
            vec![],
        ),
        "polyroots" => {
            // (op, f, Tuple(gens)): generic_roots -> Tuple of Tuple(root, multiplicity);
            // formula_degeneracies -> Tuple; roots_cases -> Tuple of Tuple(condition, the roots,
            // Tuple(p, v) or NONE); (formula_degeneracies_in, e) -> Tuple of Tuple(condition, kind)
            use sympy_extras_core::polys::polyroots as pr;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let sym = |s: &str| sympy_extras_core::core::symbol::Symbol::new(s, &[]).0;
            let listed = |found: &pr::RootsResult| {
                tuple(
                    found
                        .iter()
                        .map(|(r, m)| tuple(vec![r.clone(), Basic::int(*m as i64)]))
                        .collect(),
                )
            };
            match a[0].to_string().as_str() {
                "generic_roots" => listed(&pr::generic_roots(&a[1], a[2].args(), true, true).map_err(e)?),
                "formula_degeneracies" => tuple(pr::formula_degeneracies(&a[1], a[2].args(), true, true).map_err(e)?),
                "roots_cases" => tuple(
                    pr::roots_cases(&a[1], a[2].args(), true, true)
                        .map_err(e)?
                        .into_iter()
                        .map(|case| {
                            let roots: Basic = listed(&case.roots);
                            let point: Basic = case.point.map_or_else(|| sym("NONE"), |(p, v)| tuple(vec![p, v]));
                            tuple(vec![case.condition, roots, point])
                        })
                        .collect(),
                ),
                "formula_degeneracies_in" => tuple(
                    pr::formula_degeneracies_in(&a[1])
                        .map_err(e)?
                        .into_iter()
                        .map(|(p, kind)| tuple(vec![p, sym(kind.name())]))
                        .collect(),
                ),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "parse" | "parse_boolean" => {
            // the text as the name of a symbol, evaluate (a boolean) -> the expression (the formula)
            let text: String = match a[0].head() {
                Head::Symbol(d) => d.name.clone(),
                _ => a[0].to_string(),
            };
            let evaluate: bool = a
                .get(1)
                .map_or(true, |b| sympy_extras_core::core::logic::truth(b) == Some(true));
            if name == "parse_boolean" {
                sympy_extras_core::core::parsing::parse_boolean(&text, evaluate).map_err(e)?
            } else {
                sympy_extras_core::core::parsing::parse(&text, evaluate).map_err(e)?
            }
        }
        "rosenfeld" => {
            // Tuple(equations), Tuple(functions), Tuple(variables) (empty: the default),
            // Tuple(blocks) (empty: orderly), Tuple(inequations), Tuple(probes) ->
            // Tuple(Tuple of Tuple(equations, inequations, leaders, saturation), Tuple(contains of
            // each probe), Tuple(remainder of each probe by each component))
            use sympy_extras_core::polys::differential::rosenfeld_groebner::rosenfeld_groebner;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let variables: Option<&[Basic]> = if a[2].args().is_empty() {
                None
            } else {
                Some(a[2].args())
            };
            let blocks: Vec<Vec<Basic>> = a[3].args().iter().map(|b| b.args().to_vec()).collect();
            let ranking: Option<&[Vec<Basic>]> = if blocks.is_empty() { None } else { Some(&blocks) };
            let ideal = rosenfeld_groebner(a[0].args(), a[1].args(), variables, ranking, a[4].args()).map_err(e)?;
            let mut components: Vec<Basic> = Vec::new();
            for c in &ideal.components {
                components.push(tuple(vec![
                    tuple(c.equations().map_err(e)?),
                    tuple(c.inequations().map_err(e)?),
                    tuple(c.leaders().map_err(e)?),
                    tuple(c.saturation().map_err(e)?),
                ]));
            }
            let mut contains: Vec<Basic> = Vec::new();
            let mut remainders: Vec<Basic> = Vec::new();
            for probe in a[5].args() {
                contains.push(sympy_extras_core::core::logic::boolean(
                    ideal.contains(probe).map_err(e)?,
                ));
                let mut row: Vec<Basic> = Vec::new();
                for c in &ideal.components {
                    row.push(c.remainder(probe).map_err(e)?);
                }
                remainders.push(tuple(row));
            }
            tuple(vec![tuple(components), tuple(contains), tuple(remainders)])
        }
        "complex_reduction" => {
            // cgs: op, Tuple(polys), Tuple(variables), Tuple(parameters) -> Tuple of
            //   Tuple(Tuple(equations), Tuple(nonzero), Tuple(basis));
            // exists: op, Tuple(equations), Tuple(inequations), Tuple(variables) -> formula;
            // qe: op, formula, Tuple of Tuple(exists/forall, variable) -> formula;
            // reduce: op, formula -> formula
            use sympy_extras_core::polys::comprehensive as cp;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "cgs" => {
                    let branches =
                        cp::comprehensive_groebner_system(a[1].args(), a[2].args(), a[3].args()).map_err(e)?;
                    tuple(
                        branches
                            .into_iter()
                            .map(|b| tuple(vec![tuple(b.equations), tuple(b.nonzero), tuple(b.basis)]))
                            .collect(),
                    )
                }
                "exists" => cp::exists_complex(a[1].args(), a[2].args(), a[3].args()).map_err(e)?,
                "qe" => {
                    let prefix: Vec<(cp::Quantifier, Basic)> = a[2]
                        .args()
                        .iter()
                        .map(|q| {
                            let kind = if q.args()[0].to_string() == "exists" {
                                cp::Quantifier::Exists
                            } else {
                                cp::Quantifier::Forall
                            };
                            (kind, q.args()[1].clone())
                        })
                        .collect();
                    cp::complex_quantifier_elimination(&a[1], &prefix).map_err(e)?
                }
                "reduce" => cp::reduce_complex(&a[1]).map_err(e)?,
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "rur" => {
            // Tuple(polys), Tuple(gens), t -> Tuple(form, polynomial, characteristic, denominator,
            // Tuple(numerators), Tuple(polynomials), Tuple(solutions), Tuple(real solutions)), each
            // solution a Tuple of the values of the variables
            use sympy_extras_core::polys::hermite::System;
            use sympy_extras_core::polys::rur::{rur, to_expr};
            let r = rur(&System::Polys(a[0].args(), a[1].args()), a.get(2)).map_err(e)?;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let polys = |v: &[sympy_extras_core::polys::rur::QPoly]| -> PyResult<Basic> {
                Ok(tuple(v.iter().map(to_expr).collect::<Result<_, _>>().map_err(e)?))
            };
            let points = |real: bool| -> PyResult<Basic> {
                let found = r.solutions(real).map_err(e)?;
                Ok(tuple(
                    found
                        .into_iter()
                        .map(|p| tuple(p.into_iter().map(|(_, v)| v).collect()))
                        .collect(),
                ))
            };
            tuple(vec![
                r.form.clone(),
                to_expr(&r.polynomial).map_err(e)?,
                to_expr(&r.characteristic).map_err(e)?,
                to_expr(&r.denominator).map_err(e)?,
                polys(&r.numerators)?,
                polys(&r.polynomials().map_err(e)?)?,
                points(false)?,
                points(true)?,
            ])
        }
        "hermite_form" => {
            // op (a symbol), Tuple(polys), Tuple(gens), extra... ; decide: the formula as the
            // extra argument, None as an empty Tuple
            use sympy_extras_core::polys::hermite as hm;
            use sympy_extras_core::polys::ideals::PolyLike;
            let op: String = a[0].to_string();
            let (polys, gens) = (a[1].args(), a[2].args());
            let system = hm::System::Polys(polys, gens);
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let rational = |r: &sympy_extras_core::numbers::Rat| Basic::from_rational(r.clone());
            match op.as_str() {
                "count_real" => Basic::int(hm::count_real_solutions(&system).map_err(e)?),
                "count_complex" => Basic::int(hm::count_complex_solutions(&system).map_err(e)?),
                "tarski" => Basic::int(hm::tarski_query(&system, Some(&PolyLike::Expr(&a[3]))).map_err(e)?),
                "sign_counts" => {
                    let c = hm::real_sign_counts(&system, &PolyLike::Expr(&a[3])).map_err(e)?;
                    tuple(vec![Basic::int(c.zero), Basic::int(c.positive), Basic::int(c.negative)])
                }
                "sign_determination" => {
                    let likes: Vec<PolyLike<_>> = a[3].args().iter().map(PolyLike::Expr).collect();
                    let counts = hm::sign_determination(&system, &likes).map_err(e)?;
                    tuple(
                        counts
                            .into_iter()
                            .map(|(s, c)| {
                                tuple(vec![
                                    tuple(s.into_iter().map(|v| Basic::int(v as i64)).collect()),
                                    Basic::int(c),
                                ])
                            })
                            .collect(),
                    )
                }
                "matrix" => {
                    let g = a.get(3).map(PolyLike::Expr);
                    let rows = hm::hermite_matrix(&system, g.as_ref()).map_err(e)?;
                    tuple(rows.iter().map(|r| tuple(r.iter().map(rational).collect())).collect())
                }
                "decide" => match hm::decide_zero_dimensional(&a[3], gens, 64).map_err(e)? {
                    Some(v) => sympy_extras_core::core::logic::boolean(v),
                    None => tuple(Vec::new()),
                },
                _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", op))),
            }
        }
        "ideal" => {
            // op (a symbol), Tuple(gens), Tuple(symbols), order (a symbol), modulus (0 for QQ),
            // extra arguments... -> the result of ideal_operation
            use sympy_extras_core::polys::ideals::ideal_operation;
            use sympy_extras_core::polys::rings::MonomialOrder;
            let op: String = a[0].to_string();
            let order: MonomialOrder = MonomialOrder::named(&a[3].to_string()).map_err(e)?;
            let modulus: u64 = a[4]
                .to_string()
                .parse()
                .map_err(|_| pyo3::exceptions::PyValueError::new_err("a modulus"))?;
            let (gens, symbols, extra) = (a[1].args(), a[2].args(), &a[5..]);
            if modulus == 0 {
                ideal_operation(&op, gens, symbols, sympy_extras_core::polys::domains::QQ, order, extra).map_err(e)?
            } else {
                let k = sympy_extras_core::polys::domains::GF(modulus).map_err(e)?;
                ideal_operation(&op, gens, symbols, k, order, extra).map_err(e)?
            }
        }
        "diophantine_systems" => {
            // op, then: system | points (Tuple(statements), Tuple(symbols) | NONE), unsupported(e,
            // Tuple(symbols)) -> Tuple(tuples) | NONE, cases(Tuple(equations), Tuple(symbols),
            // Tuple(integers)) -> Tuple(Tuple(condition, Tuple(families))), set | condition
            // (Tuple(statements), Tuple(symbols)), as_set(Tuple(families), Tuple(symbols), condition),
            // exponential(e, Tuple(symbols)) -> Tuple(tuples), has_exponential(e, Tuple(symbols));
            // a family: Tuple(Tuple(values), Tuple(parameters), exact)
            use sympy_extras_core::core::logic::boolean;
            use sympy_extras_core::solvers::diophantine_exponential as de;
            use sympy_extras_core::solvers::diophantine_systems as ds;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let families = |v: &[ds::IntegerFamily]| -> Basic {
                tuple(
                    v.iter()
                        .map(|f| {
                            tuple(vec![
                                tuple(f.values.clone()),
                                tuple(f.parameters.clone()),
                                boolean(f.exact),
                            ])
                        })
                        .collect(),
                )
            };
            let (statements, symbols) = (a[1].args(), a[2].args());
            let given: Option<&[Basic]> = if a[2].to_string() == "NONE" {
                None
            } else {
                Some(symbols)
            };
            match a[0].to_string().as_str() {
                "system" => families(&ds::diophantine_system(statements, given).map_err(e)?),
                "points" => tuple(
                    ds::integer_points(statements, given)
                        .map_err(e)?
                        .into_iter()
                        .map(|p| tuple(p.into_iter().map(Basic::integer).collect()))
                        .collect(),
                ),
                "unsupported" => match ds::solve_unsupported_equation(&a[1], symbols).map_err(e)? {
                    Some(found) => tuple(found.into_iter().map(tuple).collect()),
                    None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
                },
                "cases" => tuple(
                    ds::linear_system_cases(statements, symbols, a[3].args())
                        .map_err(e)?
                        .into_iter()
                        .map(|(condition, found)| tuple(vec![condition, families(&found)]))
                        .collect(),
                ),
                "set" => ds::integer_solution_set(statements, symbols).map_err(e)?,
                "condition" => ds::statements_condition(statements, symbols).map_err(e)?,
                "as_set" => {
                    let given: Vec<ds::IntegerFamily> = statements
                        .iter()
                        .map(|f| {
                            let parts = f.args();
                            ds::IntegerFamily::new(
                                parts[0].args().to_vec(),
                                parts[1].args().to_vec(),
                                matches!(parts[2].head(), Head::BooleanTrue),
                            )
                        })
                        .collect();
                    ds::families_as_set(&given, symbols, &a[3]).map_err(e)?
                }
                "exponential" => tuple(
                    de::diop_exponential(&a[1], symbols)
                        .map_err(e)?
                        .into_iter()
                        .map(tuple)
                        .collect(),
                ),
                "has_exponential" => boolean(de::has_exponential(&a[1], symbols)),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        // the name of a function (a symbol) and its arguments
        "diophantine" => crate::diophantine::call(&a)?,
        "thue" | "thue_units" | "thue_norm" | "thue_short" => {
            // thue: F, m, x, y -> Tuple of (x, y); thue_units: Tuple(g) -> Tuple(Tuple(units),
            // Tuple(torsion)); thue_norm: Tuple(g), norm, Tuple(units) -> Tuple(elements);
            // thue_short: Tuple(rows), radius (a rational) -> Tuple(combinations)
            use sympy_extras_core::numbers::Int;
            use sympy_extras_core::solvers::thue_equation as th;
            let int = |b: &Basic| -> PyResult<Int> {
                match b.as_rational() {
                    Some(v) if v.is_int() => Ok(v.numerator().clone()),
                    _ => Err(pyo3::exceptions::PyValueError::new_err("an integer")),
                }
            };
            let ints = |b: &Basic| -> PyResult<Vec<Int>> { b.args().iter().map(int).collect() };
            let elements = |v: &[Vec<Int>]| -> Basic {
                Basic::new(
                    Head::Tuple,
                    v.iter()
                        .map(|e| Basic::new(Head::Tuple, e.iter().map(|c| Basic::integer(c.clone())).collect()))
                        .collect(),
                )
            };
            match name {
                "thue" => {
                    let found = th::thue(&a[0], &int(&a[1])?, &a[2], &a[3], 64).map_err(e)?;
                    elements(&found.into_iter().map(|(x, y)| vec![x, y]).collect::<Vec<_>>())
                }
                "thue_units" => {
                    let (units, torsion) = th::units_of_order(&ints(&a[0])?, 64).map_err(e)?;
                    Basic::new(Head::Tuple, vec![elements(&units), elements(&torsion)])
                }
                "thue_norm" => {
                    let units: Vec<Vec<Int>> = a[2].args().iter().map(ints).collect::<PyResult<_>>()?;
                    elements(&th::elements_of_norm(&ints(&a[0])?, &int(&a[1])?, &units, 100000).map_err(e)?)
                }
                _ => {
                    let rows: Vec<Vec<Int>> = a[0].args().iter().map(ints).collect::<PyResult<_>>()?;
                    let radius: f64 = a[1].to_string().parse::<f64>().unwrap_or_else(|_| {
                        let v = a[1].as_rational().cloned().unwrap_or_default();
                        sympy_extras_core::numbers::numer(&v).to_f64().value()
                            / sympy_extras_core::numbers::denom(&v).to_f64().value()
                    });
                    let found = th::short_vectors(&rows, radius, 0).map_err(e)?;
                    elements(
                        &found
                            .into_iter()
                            .map(|v| v.into_iter().map(Int::from).collect())
                            .collect::<Vec<_>>(),
                    )
                }
            }
        }
        "field_matrix" => {
            // op (a symbol), rows, cols, entries..., [rows2, cols2, entries2...] -> a Tuple of
            // Tuple(rows, cols, Tuple(entries)) (rref: the pivots last, rank: an Integer)
            use sympy_extras_core::integrals::risch::polymatrix::FieldMatrix as M;
            use sympy_extras_core::integrals::risch::tower::RationalFunction as R;
            let op: String = a[0].to_string();
            let size = |b: &Basic| -> PyResult<usize> {
                b.to_string()
                    .parse()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a size"))
            };
            let read = |start: usize| -> PyResult<(M, usize)> {
                let (m, n) = (size(&a[start])?, size(&a[start + 1])?);
                let entries: Vec<R> = a[start + 2..start + 2 + m * n]
                    .iter()
                    .map(R::from_expr)
                    .collect::<Result<_, _>>()
                    .map_err(e)?;
                Ok((M::new(m, n, entries).map_err(e)?, start + 2 + m * n))
            };
            let shown = |m: &M| -> PyResult<Basic> {
                let entries: Vec<Basic> = m
                    .flat()
                    .iter()
                    .map(|r| r.as_expr())
                    .collect::<Result<_, _>>()
                    .map_err(e)?;
                Ok(Basic::new(
                    Head::Tuple,
                    vec![
                        Basic::int(m.rows as i64),
                        Basic::int(m.cols as i64),
                        Basic::new(Head::Tuple, entries),
                    ],
                ))
            };
            let (first, next) = read(1)?;
            let second = || read(next).map(|(m, _)| m);
            let out: Vec<Basic> = match op.as_str() {
                "rref" => {
                    let (r, pivots) = first.rref().map_err(e)?;
                    vec![
                        shown(&r)?,
                        Basic::new(Head::Tuple, pivots.iter().map(|p| Basic::int(*p as i64)).collect()),
                    ]
                }
                "nullspace" => first
                    .nullspace()
                    .map_err(e)?
                    .iter()
                    .map(shown)
                    .collect::<PyResult<_>>()?,
                "rank" => vec![Basic::int(first.rank().map_err(e)? as i64)],
                "transpose" => vec![shown(&first.transpose())?],
                "mul" => vec![shown(&first.mul(&second()?).map_err(e)?)?],
                "add" => vec![shown(&first.add(&second()?).map_err(e)?)?],
                "sub" => vec![shown(&first.sub(&second()?).map_err(e)?)?],
                "row_join" => vec![shown(&first.row_join(&second()?).map_err(e)?)?],
                "col_join" => vec![shown(&first.col_join(&second()?).map_err(e)?)?],
                _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", op))),
            };
            Basic::new(Head::Tuple, out)
        }
        "tower_rf" => {
            // op (a symbol), elements... -> Tuple(expr, Tuple(gens))
            use sympy_extras_core::integrals::risch::tower::RationalFunction as R;
            let op: String = a[0].to_string();
            let x = |i: usize| R::from_expr(&a[i]);
            let r: R = match op.as_str() {
                "from_expr" => x(1).map_err(e)?,
                "add" => x(1).and_then(|p| p.add(&x(2)?)).map_err(e)?,
                "sub" => x(1).and_then(|p| p.sub(&x(2)?)).map_err(e)?,
                "mul" => x(1).and_then(|p| p.mul(&x(2)?)).map_err(e)?,
                "div" => x(1).and_then(|p| p.div(&x(2)?)).map_err(e)?,
                "pow" => {
                    let n: i64 = a[2]
                        .to_string()
                        .parse()
                        .map_err(|_| pyo3::exceptions::PyValueError::new_err("an integer"))?;
                    x(1).and_then(|p| p.pow(n)).map_err(e)?
                }
                "diff" => x(1).and_then(|p| p.diff(&a[2])).map_err(e)?,
                "subs" => x(1).and_then(|p| p.subs(&a[2], &x(3)?)).map_err(e)?,
                "conjugate_i" => x(1).and_then(|p| p.conjugate_i()).map_err(e)?,
                "numerator" => x(1).and_then(|p| p.numerator()).map_err(e)?,
                "denominator" => x(1).and_then(|p| p.denominator()).map_err(e)?,
                _ => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", op))),
            };
            Basic::new(
                Head::Tuple,
                vec![r.as_expr().map_err(e)?, Basic::new(Head::Tuple, r.gens.clone())],
            )
        }
        "tower_poly" => {
            // op (a symbol), polynomial expressions..., the generator last (subs, as_poly and
            // compose_shift: further arguments after it) -> a Tuple of results
            use sympy_extras_core::integrals::risch::tower::{RationalFunction as R, TowerPoly as T};
            let op: String = a[0].to_string();
            let t: Basic = a[match op.as_str() {
                "from_expr" | "monic" | "sqf_list_include" | "diff" | "subs" | "as_poly" | "compose_shift"
                | "degree" | "as_element" => 2,
                _ => 3,
            }]
            .clone();
            let p = |i: usize| T::from_expr(&a[i], &t);
            let px = |q: &T| q.as_expr();
            let tup = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let out: Vec<Basic> = (|| -> sympy_extras_core::error::PolyResult<Vec<Basic>> {
                Ok(match op.as_str() {
                    "from_expr" => vec![px(&p(1)?)?],
                    "monic" => vec![px(&p(1)?.monic()?)?],
                    "degree" => vec![Basic::int(p(1)?.degree(a.get(3)))],
                    "as_element" => vec![p(1)?.as_element()?.as_expr()?],
                    "diff" => vec![px(&p(1)?.diff(a.get(3))?)?],
                    "subs" => vec![px(&p(1)?.subs(&a[3], &R::from_expr(&a[4])?)?)?],
                    "as_poly" => match p(1)?.as_poly(&a[3])? {
                        Some(q) => vec![px(&q)?, q.gen.clone()],
                        None => vec![],
                    },
                    "compose_shift" => vec![px(&p(1)?.compose_shift(&R::from_expr(&a[3])?))?],
                    "sqf_list_include" => p(1)?
                        .sqf_list_include()
                        .iter()
                        .map(|(f, k)| Ok(tup(vec![px(f)?, Basic::int(*k as i64)])))
                        .collect::<sympy_extras_core::error::PolyResult<_>>()?,
                    "gcd" => vec![px(&p(1)?.gcd(&p(2)?)?)?],
                    "lcm" => vec![px(&p(1)?.lcm(&p(2)?)?)?],
                    "exquo" => vec![px(&p(1)?.exquo(&p(2)?)?)?],
                    "invert" => vec![px(&p(1)?.invert(&p(2)?)?)?],
                    "div" => {
                        let (q, r) = p(1)?.div(&p(2)?)?;
                        vec![px(&q)?, px(&r)?]
                    }
                    "cancel" => {
                        let (q, r) = p(1)?.cancel(&p(2)?)?;
                        vec![px(&q)?, px(&r)?]
                    }
                    "half_gcdex" => {
                        let (s, h) = p(1)?.half_gcdex(&p(2)?)?;
                        vec![px(&s)?, px(&h)?]
                    }
                    "gcdex" => {
                        let (s, u, h) = p(1)?.gcdex(&p(2)?)?;
                        vec![px(&s)?, px(&u)?, px(&h)?]
                    }
                    "resultant" => vec![p(1)?.resultant(&p(2)?)?.as_expr()?],
                    "resultant_prs" => {
                        let (res, prs) = p(1)?.resultant_prs(&p(2)?)?;
                        let mut v: Vec<Basic> = vec![res.as_expr()?];
                        for q in &prs {
                            v.push(px(q)?);
                        }
                        v
                    }
                    _ => return Err(sympy_extras_core::error::value_error(format!("unknown op {}", op))),
                })
            })()
            .map_err(e)?;
            tup(out)
        }
        "curve_integrate" => {
            // f, x[, rootsum: True / False / NONE] -> Tuple(elementary part, remainder, verdict: True / False /
            // Integer(0) for None, degree of the field of the residues, summed)
            use sympy_extras_core::integrals::curves::{integrate_on_curve, AlgebraicIntegrand};
            use sympy_extras_core::integrals::logsums::rootsum_form;
            let _form = rootsum_form(a.get(2).and_then(sympy_extras_core::core::logic::truth));
            let integrand = AlgebraicIntegrand::new(&a[0], &a[1]).map_err(e)?;
            let result = integrate_on_curve(&integrand, true).map_err(e)?;
            let verdict = match result.nonelementary {
                Some(v) => sympy_extras_core::core::logic::boolean(v),
                None => Basic::zero(),
            };
            Basic::new(
                Head::Tuple,
                vec![
                    result.elementary_part(None).map_err(e)?,
                    result.remainder_expr(None).map_err(e)?,
                    verdict,
                    Basic::int(result.residue_field.degree as i64),
                    sympy_extras_core::core::logic::boolean(result.summed(None)),
                ],
            )
        }
        "curves" => {
            // (reduce | antiderivative | nonelementary, f, x, rootsum: True / False / NONE) -> Tuple(F, h) | F |
            // True / False, or NONE; (parametric, f, x) -> Tuple(elementary part, remainder, verdict or NONE,
            // reason, curve, y, Tuple(parameters)); (parametric_hermite, f, x) -> Tuple(Hermite part, remainder);
            // (logarithmic_part, f, x) -> Tuple(verdict or NONE, reason, degree of the field of the residues or
            // NONE, number of logarithms); (splitting_field, Tuple(coefficients), Tuple(parameters)) ->
            // Tuple(degree, Tuple(roots, NONE without an expression)); (combined_logarithms, e)
            use sympy_extras_core::integrals::{
                curves as cu, curves_logarithms as cl, curves_parametric as cp, curves_parametric_logs as cl_p,
            };
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let verdict = |v: Option<bool>| v.map(sympy_extras_core::core::logic::boolean).unwrap_or_else(none);
            let rootsum: Option<bool> = a.get(3).and_then(sympy_extras_core::core::logic::truth);
            match a[0].to_string().as_str() {
                "reduce" => cu::curve_reduce_rootsum(&a[1], &a[2], rootsum)
                    .map_err(e)?
                    .map(|(f, h)| tuple(vec![f, h]))
                    .unwrap_or_else(none),
                "antiderivative" => cu::curve_antiderivative_rootsum(&a[1], &a[2], rootsum)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "nonelementary" => verdict(cu::is_nonelementary_on_curve(&a[1], &a[2]).map_err(e)?),
                "combined_logarithms" => cl::combined_logarithms(&a[1]).map_err(e)?,
                "logarithmic_part" => {
                    let integrand = cp::ParametricIntegrand::new(&a[1], &a[2]).map_err(e)?;
                    let part = cp::logarithmic_part_alone(&integrand).map_err(e)?;
                    tuple(vec![
                        verdict(part.nonelementary),
                        sympy_extras_core::core::Symbol::new(part.reason.name(), &[]).0,
                        part.field.map(|k| Basic::int(k.degree as i64)).unwrap_or_else(none),
                        Basic::int(part.terms.len() as i64),
                    ])
                }
                "splitting_field" => {
                    use sympy_extras_core::polys::domains::{Domain, SparseFractionField, SparsePolynomialRing, QQ};
                    let names: Vec<String> = a[2].args().iter().map(|p| p.to_string()).collect();
                    let c = SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names));
                    let coefficients = a[1]
                        .args()
                        .iter()
                        .map(|q| c.from_expr(q).map_err(e))
                        .collect::<PyResult<Vec<_>>>()?;
                    let (field, roots) = cl_p::splitting_field(&coefficients, &c).map_err(e)?;
                    let mut shown: Vec<Basic> = Vec::new();
                    for root in &roots {
                        shown.push(field.expression(root).map_err(e)?.unwrap_or_else(none));
                    }
                    tuple(vec![Basic::int(field.degree as i64), tuple(shown)])
                }
                "parametric_hermite" => {
                    let integrand = cp::ParametricIntegrand::new(&a[1], &a[2]).map_err(e)?;
                    let result = cp::integrate_on_parametric_curve(&integrand).map_err(e)?;
                    tuple(vec![
                        result.hermite_part().map_err(e)?,
                        result.hermite_remainder_expr().map_err(e)?,
                    ])
                }
                _ => {
                    let integrand = cp::ParametricIntegrand::new(&a[1], &a[2]).map_err(e)?;
                    let result = cp::integrate_on_parametric_curve(&integrand).map_err(e)?;
                    tuple(vec![
                        result.elementary_part().map_err(e)?,
                        result.remainder_expr().map_err(e)?,
                        verdict(result.nonelementary),
                        sympy_extras_core::core::Symbol::new(result.reason.name(), &[]).0,
                        integrand.curve.clone(),
                        integrand.y.clone(),
                        tuple(integrand.parameters.clone()),
                    ])
                }
            }
        }
        "curves_torsion" => {
            // a curve is the Tuple of its coefficients in y, Tuples of rationals, highest degree first:
            // (class_number, curve, p, genus[, f]) | (l_polynomial, curve, p) | (rational_places, curve, p, k) |
            // (reduce_curve, curve, p) -> Tuple(N, genus, identity, equation at N) |
            // (torsion_bound, curve, genus, minimal polynomial or NONE) | (combined_bound, Tuple(Tuple(p, h), ...)) |
            // (genus_of_orders, Tuple) | (multiples, bound or NONE) | (logarithms, p, k, a, b) -> Tuple(q, a + b,
            // a - b, a*b, -a) | (jacobian_order, Tuple(L-polynomial), f) | (residue_degree, minimal polynomial or
            // NONE, p) | (square_root_torsion_bound, radicand, minimal polynomial or NONE) | (torsion_divisors, n) |
            // (isolated_root, polynomial, Tuple(polynomials)) | (normal_basis, curve, p or 0 for QQ) ->
            // Tuple(Tuple(elements: Tuples of the coefficients Tuple(numerator, denominator)), Tuple(pole
            // orders)); NONE for None
            use sympy_extras_core::integrals::{curves as cu, curves_torsion as ct};
            use sympy_extras_core::polys::domains::Domain;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let is_none = |b: &Basic| b.to_string() == "NONE";
            let small = |b: &Basic| -> i64 { b.to_string().parse().unwrap_or(0) };
            let list = |b: &Basic| -> Vec<Rat> { b.args().iter().filter_map(|c| c.as_rational().cloned()).collect() };
            let curve = |b: &Basic| -> Vec<Vec<Rat>> { b.args().iter().map(list).collect() };
            let words = |v: &[u64]| tuple(v.iter().map(|c| Basic::integer((*c).into())).collect());
            let integer = |n: Option<Int>| n.map(Basic::integer).unwrap_or_else(none);
            match a[0].to_string().as_str() {
                "class_number" => {
                    let f: usize = a.get(4).map_or(1, |f| small(f) as usize);
                    integer(ct::class_number(&curve(&a[1]), small(&a[2]) as u64, small(&a[3]), f).map_err(e)?)
                }
                "jacobian_order" => {
                    let l: Vec<Int> = list(&a[1]).iter().map(|c| c.numerator().clone()).collect();
                    Basic::integer(ct::jacobian_order(&l, small(&a[2]) as usize).map_err(e)?)
                }
                "residue_degree" => {
                    let minpoly: Option<Vec<Rat>> = if is_none(&a[1]) { None } else { Some(list(&a[1])) };
                    ct::residue_degree(minpoly.as_deref(), small(&a[2]) as u64)
                        .map_err(e)?
                        .map(|d| Basic::int(d as i64))
                        .unwrap_or_else(none)
                }
                "square_root_torsion_bound" => {
                    let minpoly: Option<Vec<Rat>> = if is_none(&a[2]) { None } else { Some(list(&a[2])) };
                    integer(ct::square_root_torsion_bound(&list(&a[1]), minpoly.as_deref()).map_err(e)?)
                }
                "torsion_divisors" => tuple(
                    ct::torsion_divisors(&Int::from(small(&a[1])))
                        .into_iter()
                        .map(Basic::integer)
                        .collect(),
                ),
                "isolated_root" => {
                    sympy_extras_core::core::logic::boolean(ct::isolated_root(&list(&a[1]), &curve(&a[2])).map_err(e)?)
                }
                "normal_basis" => {
                    use sympy_extras_core::polys::domains::{FiniteField, QQ};
                    use sympy_extras_core::polys::functionfields::FunctionField;
                    let symbol = |s: &str| sympy_extras_core::core::Symbol::new(s, &[]).0;
                    let (x, y) = (symbol("x"), symbol("y"));
                    let coefficients = curve(&a[1]);
                    let p = small(&a[2]) as u64;
                    let numbers = |v: &[Rat]| tuple(v.iter().map(|c| Basic::from_rational(c.clone())).collect());
                    let (basis, orders): (Vec<Basic>, Vec<i64>) = if p == 0 {
                        let field = FunctionField::new(&coefficients, &x, &y, QQ).map_err(e)?;
                        let (basis, orders) = ct::normal_basis_of(&field).map_err(e)?;
                        let shown = basis.iter().map(|w| {
                            let parts = w.coefficients.iter();
                            tuple(
                                parts
                                    .map(|c| tuple(vec![numbers(&c.numer), numbers(&c.denom)]))
                                    .collect(),
                            )
                        });
                        (shown.collect(), orders)
                    } else {
                        let k = FiniteField::new(p).map_err(e)?;
                        let reduced: Vec<Vec<u64>> = coefficients
                            .iter()
                            .map(|q| q.iter().map(|c| k.from_integer(c.numerator())).collect())
                            .collect();
                        let field = FunctionField::new(&reduced, &x, &y, k).map_err(e)?;
                        let (basis, orders) = ct::normal_basis_of(&field).map_err(e)?;
                        let shown = basis.iter().map(|w| {
                            let parts = w.coefficients.iter();
                            tuple(parts.map(|c| tuple(vec![words(&c.numer), words(&c.denom)])).collect())
                        });
                        (shown.collect(), orders)
                    };
                    tuple(vec![tuple(basis), tuple(orders.into_iter().map(Basic::int).collect())])
                }
                "torsion_bound" => {
                    let minpoly: Option<Vec<Rat>> = if is_none(&a[3]) { None } else { Some(list(&a[3])) };
                    integer(ct::torsion_bound(&curve(&a[1]), small(&a[2]), minpoly.as_deref()).map_err(e)?)
                }
                "combined_bound" => {
                    let mut orders: Vec<(u64, Int)> = Vec::new();
                    for pair in a[1].args() {
                        let h: Int = pair.args()[1]
                            .as_rational()
                            .map(|v| v.numerator().clone())
                            .unwrap_or(Int::ZERO);
                        orders.push((small(&pair.args()[0]) as u64, h));
                    }
                    Basic::integer(ct::combined_bound(&orders).map_err(e)?)
                }
                "genus_of_orders" => {
                    let orders: Vec<i64> = a[1].args().iter().map(small).collect();
                    ct::genus_of_orders(&orders).map(Basic::int).unwrap_or_else(none)
                }
                "multiples" => {
                    let bound: Option<Int> = a[1].as_rational().map(|v| v.numerator().clone());
                    let multiples: Vec<i64> = cu::multiples_after_one(bound.as_ref()).map_err(e)?;
                    tuple(multiples.into_iter().map(Basic::int).collect())
                }
                "logarithms" => {
                    let field = ct::LogarithmField::new(small(&a[1]) as u64, small(&a[2]) as usize).map_err(e)?;
                    let (u, v) = (small(&a[3]) as u64, small(&a[4]) as u64);
                    words(&[
                        field.q,
                        field.add(&u, &v),
                        field.sub(&u, &v),
                        field.mul(&u, &v),
                        field.neg(&u),
                    ])
                }
                op => match ct::reduce_curve(&curve(&a[1]), small(&a[2]) as u64).map_err(e)? {
                    None => none(),
                    Some(reduced) => match op {
                        "l_polynomial" => tuple(
                            ct::l_polynomial(&reduced)
                                .map_err(e)?
                                .into_iter()
                                .map(Basic::integer)
                                .collect(),
                        ),
                        "rational_places" => {
                            let field = ct::LogarithmField::new(reduced.p, small(&a[3]) as usize).map_err(e)?;
                            Basic::integer(ct::rational_places(&reduced, &field).map_err(e)?.into())
                        }
                        _ => tuple(vec![
                            Basic::integer(reduced.n.into()),
                            Basic::int(reduced.genus),
                            words(&reduced.identity),
                            words(&reduced.at_n),
                        ]),
                    },
                },
            }
        }
        "logsums" => {
            // the elements of QQ(t) are Tuples of rationals, the polynomials in x Tuples of elements, highest
            // degree first: (explicit, T, True / False / NONE) | (logarithm_sum, T, t, scale, argument) |
            // (trace, T, t, A, B, x) -> Tuple(numerator, denominator) | (scaling, T, t, Tuple(polynomials), x) ->
            // Tuple(expressions) | (normal_radicals, e) | (real_logarithm, c, U, V, x, X, Tuple(Tuple(W, base, q,
            // original), ...)) -> the real part or NONE
            use sympy_extras_core::integrals::logsums as ls;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let list = |b: &Basic| -> Vec<Rat> { b.args().iter().filter_map(|c| c.as_rational().cloned()).collect() };
            let coefficients: Vec<Rat> = list(&a[1]);
            match a[0].to_string().as_str() {
                "normal_radicals" => ls::normal_radicals(&a[1]).map_err(e)?,
                "real_logarithm" => {
                    let mut radicals: Vec<ls::RealRadical> = Vec::new();
                    for row in a[6].args() {
                        radicals.push(ls::RealRadical {
                            symbol: row.args()[0].clone(),
                            base: row.args()[1].clone(),
                            q: row.args()[2].to_string().parse().unwrap_or(2),
                            original: row.args()[3].clone(),
                        });
                    }
                    let real = ls::RealRadicals::new(a[4].clone(), a[5].clone(), radicals);
                    ls::real_logarithm(&a[1], &a[2], &a[3], &real)
                        .map_err(e)?
                        .unwrap_or_else(|| sympy_extras_core::core::Symbol::new("NONE", &[]).0)
                }
                "explicit" => sympy_extras_core::core::logic::boolean(ls::written_explicitly(
                    &coefficients,
                    sympy_extras_core::core::logic::truth(&a[2]),
                )),
                "logarithm_sum" => {
                    let scale: Rat = a[3]
                        .as_rational()
                        .cloned()
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a rational scale"))?;
                    ls::logarithm_sum(&coefficients, &a[2], &scale, &a[4]).map_err(e)?
                }
                op => {
                    let field = ls::root_field(&coefficients, &a[2]).map_err(e)?;
                    let x = sympy_extras_core::core::Symbol(a[a.len() - 1].clone());
                    let poly = |b: &Basic| {
                        let elements: Vec<Vec<Rat>> = b.args().iter().map(list).collect();
                        ls::poly_over(&elements, &field, &x)
                    };
                    if op == "trace" {
                        let (n, d) = ls::trace_of_fraction(&poly(&a[3]), &poly(&a[4]), &field).map_err(e)?;
                        tuple(vec![n.to_expr().map_err(e)?, d.to_expr().map_err(e)?])
                    } else {
                        let polys = a[3].args().iter().map(poly).collect();
                        let scaled = ls::smallest_scaling(polys, &field).map_err(e)?;
                        tuple(
                            scaled
                                .iter()
                                .map(|q| ls::poly_expr(q, &a[2]).map_err(e))
                                .collect::<PyResult<_>>()?,
                        )
                    }
                }
            }
        }
        "curve_hermite" => {
            // f, x -> Tuple(N, elementary part, remainder, verdict: True / False / Integer(0) for None)
            use sympy_extras_core::integrals::curves::{hermite_part, AlgebraicIntegrand};
            let integrand = AlgebraicIntegrand::new(&a[0], &a[1]).map_err(e)?;
            let part = hermite_part(&integrand).map_err(e)?;
            let verdict = match part.nonelementary {
                Some(v) => sympy_extras_core::core::logic::boolean(v),
                None => Basic::zero(),
            };
            Basic::new(
                Head::Tuple,
                vec![
                    Basic::integer(part.transformed.n.into()),
                    part.elementary_part().map_err(e)?,
                    part.remainder_expr().map_err(e)?,
                    verdict,
                ],
            )
        }
        "curve_integrand" | "curve_transformed" => {
            // curve_integrand: f, x -> Tuple(curve, element_expr, polynomial_to_expr(element_expr), theta,
            //   Tuple(weights), y); curve_transformed: f, x, N -> Tuple(curve in z and y,
            //   to_x_expr of the transformed integrand, z, y)
            use sympy_extras_core::integrals::curves::{AlgebraicIntegrand, Transformed};
            let t = |items: Vec<Basic>| Basic::new(Head::Tuple, items);
            let integrand = AlgebraicIntegrand::new(&a[0], &a[1]).map_err(e)?;
            if name == "curve_integrand" {
                let element = integrand.element_expr().map_err(e)?;
                let radicals = integrand.polynomial_to_expr(&element).map_err(e)?;
                t(vec![
                    integrand.curve.clone(),
                    element,
                    radicals,
                    integrand.theta.clone(),
                    t(integrand.weights.iter().map(|w| Basic::integer((*w).into())).collect()),
                    integrand.y.clone(),
                ])
            } else {
                let n: i64 = a[2]
                    .as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .unwrap_or(0);
                let transformed = Transformed::new(&integrand, n).map_err(e)?;
                let back = transformed
                    .to_x_expr(&transformed.field, &transformed.integrand_element, &Basic::zero())
                    .map_err(e)?;
                t(vec![
                    transformed.field.original().map_err(e)?,
                    back,
                    transformed.z.clone(),
                    integrand.y.clone(),
                ])
            }
        }
        "pyrandom_randint" => {
            // seed (an Integer, or a Symbol whose name is the string seed), a, b, count
            use sympy_extras_core::random::PyRandom;
            let mut rng: PyRandom = match a[0].as_rational() {
                Some(v) => PyRandom::from_int(v.numerator()),
                None => PyRandom::from_string(&a[0].to_string()),
            };
            let int = |b: &Basic| {
                b.as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .unwrap_or(0)
            };
            let (lo, hi, count) = (int(&a[1]), int(&a[2]), int(&a[3]));
            Basic::new(
                Head::Tuple,
                (0..count).map(|_| Basic::integer(rng.randint(lo, hi).into())).collect(),
            )
        }
        "pyrandom_sequences" => {
            // seed, n, k -> Tuple(shuffle(0..n), sample(0..n, k), choice(0..n), uniform(-1, 3))
            use sympy_extras_core::random::PyRandom;
            let seed = a[0]
                .as_rational()
                .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a seed"))?;
            let mut rng: PyRandom = PyRandom::from_int(seed.numerator());
            let size = |b: &Basic| {
                b.as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .unwrap_or(0)
            };
            let list = |v: &[i64]| Basic::new(Head::Tuple, v.iter().map(|i| Basic::int(*i)).collect());
            let mut items: Vec<i64> = (0..size(&a[1])).collect();
            rng.shuffle(&mut items);
            let sampled: Vec<i64> = rng.sample(&items, size(&a[2]) as usize).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("Sample larger than population or is negative")
            })?;
            let chosen: i64 = *rng
                .choice(&items)
                .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("Cannot choose from an empty sequence"))?;
            let u: f64 = rng.uniform(-1.0, 3.0);
            let exact = sympy_extras_core::numbers::Rat::try_from(u)
                .map_err(|_| pyo3::exceptions::PyValueError::new_err("a finite float"))?;
            Basic::new(
                Head::Tuple,
                vec![
                    list(&items),
                    list(&sampled),
                    Basic::int(chosen),
                    Basic::from_rational(exact),
                ],
            )
        }
        "puiseux_expansions" => {
            // F, x, y, point, order, Tuple(domain minpoly), domain alpha -> Tuple(Tuple(ramification,
            // conjugates, series as expr, Tuple(field minpoly), field alpha, order or false, Tuple(scale)))
            use sympy_extras_core::numbers::Rat;
            use sympy_extras_core::polys::domains::AlgebraicField;
            use sympy_extras_core::polys::puiseux as px;
            if a.len() != 7 {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let t = |items: Vec<Basic>| Basic::new(Head::Tuple, items);
            let minpoly: Vec<Rat> = a[5]
                .args()
                .iter()
                .map(|c| {
                    c.as_rational()
                        .cloned()
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("rationals"))
                })
                .collect::<PyResult<_>>()?;
            let domain: AlgebraicField = if minpoly.len() <= 2 {
                px::rationals()
            } else {
                AlgebraicField::new(minpoly, a[6].clone()).map_err(e)?
            };
            let order: i64 = a[4]
                .as_rational()
                .and_then(|v| i64::try_from(v.numerator()).ok())
                .unwrap_or(4);
            let found = px::puiseux_expansions(&a[0], &a[1], &a[2], &a[3], order, &domain).map_err(e)?;
            let number = |v: &[Rat]| t(v.iter().map(|q| Basic::from_rational(q.clone())).collect());
            let mut out: Vec<Basic> = Vec::new();
            for b in found {
                out.push(t(vec![
                    Basic::integer(b.ramification.into()),
                    Basic::integer((b.conjugates as i64).into()),
                    b.as_expr(None).map_err(e)?,
                    number(&b.field.minpoly),
                    b.field.alpha_expr.clone(),
                    b.order()
                        .map_or_else(sympy_extras_core::core::logic::false_, |o| Basic::integer(o.into())),
                    number(&b.scale),
                ]));
            }
            t(out)
        }
        "puiseux_field_from_polynomial"
        | "puiseux_field_of"
        | "puiseux_adjoin_root"
        | "puiseux_factor_over"
        | "algebraic_convert" => {
            // a field travels as (Tuple(minpoly), alpha), a number as Tuple(coordinates)
            use sympy_extras_core::numbers::Rat;
            use sympy_extras_core::polys::domains::AlgebraicField;
            use sympy_extras_core::polys::puiseux as px;
            let t = |items: Vec<Basic>| Basic::new(Head::Tuple, items);
            let rats = |b: &Basic| -> PyResult<Vec<Rat>> {
                b.args()
                    .iter()
                    .map(|c| {
                        c.as_rational()
                            .cloned()
                            .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("rationals"))
                    })
                    .collect()
            };
            let number = |v: &[Rat]| t(v.iter().map(|q| Basic::from_rational(q.clone())).collect());
            let field = |k: &AlgebraicField| t(vec![number(&k.minpoly), k.alpha_expr.clone()]);
            let field_from = |m: &Basic, alpha: &Basic| -> PyResult<AlgebraicField> {
                let minpoly = rats(m)?;
                if minpoly.len() <= 2 {
                    return Ok(px::rationals());
                }
                AlgebraicField::new(minpoly, alpha.clone()).map_err(e)
            };
            match name {
                "puiseux_field_from_polynomial" => field(&px::field_from_polynomial(&rats(&a[0])?).map_err(e)?),
                // (field, field k0, number of k0): the image (`AlgebraicField.convert`)
                "algebraic_convert" => {
                    use sympy_extras_core::polys::domains::ConvertFrom;
                    let k = field_from(&a[0], &a[1])?;
                    let k0 = field_from(&a[2], &a[3])?;
                    number(&k.convert(&rats(&a[4])?, &k0).map_err(e)?)
                }
                "puiseux_field_of" => {
                    let (k, c) = px::field_of(&a[0]).map_err(e)?;
                    t(vec![field(&k), number(&c)])
                }
                "puiseux_adjoin_root" => {
                    let k = field_from(&a[0], &a[1])?;
                    let psi: Vec<Vec<Rat>> = a[2].args().iter().map(&rats).collect::<PyResult<_>>()?;
                    let (l, into, u) = px::adjoin_root(&k, &psi).map_err(e)?;
                    let image = into
                        .image
                        .as_ref()
                        .map_or_else(sympy_extras_core::core::logic::false_, |v| number(v));
                    let back = px::in_subfield(&into.apply(&px::generator(&k)), &l, &into)
                        .map_or_else(sympy_extras_core::core::logic::false_, |v| number(&v));
                    t(vec![
                        field(&l),
                        image,
                        number(&u),
                        number(&px::minimal_polynomial_of(&u, &l)),
                        back,
                    ])
                }
                _ => {
                    let k = field_from(&a[0], &a[1])?;
                    let f: Vec<Vec<Rat>> = a[2].args().iter().map(&rats).collect::<PyResult<_>>()?;
                    let factors = px::factor_over(&k, &f).map_err(e)?;
                    t(factors
                        .into_iter()
                        .map(|(g, m)| {
                            t(vec![
                                t(g.iter().map(|c| number(c)).collect()),
                                Basic::integer((m as i64).into()),
                            ])
                        })
                        .collect())
                }
            }
        }
        "pi_groups" | "pi_exponents" | "solve_for" | "dimension_matrix" | "dimension_of" => {
            // the quantities: Tuple(Tuple(Symbol(name), Tuple(Tuple(Symbol(base), exponent), ...)), ...)
            use sympy_extras_core::numbers::Rat;
            use sympy_extras_core::physics::dimensional as dm;
            let t = |items: Vec<Basic>| Basic::new(Head::Tuple, items);
            let sym = |n: &str| sympy_extras_core::core::Symbol::new(n, &[]).0;
            let pairs = |b: &Basic| -> PyResult<Vec<(String, Rat)>> {
                b.args()
                    .iter()
                    .map(|p| {
                        let value = p.args()[1]
                            .as_rational()
                            .cloned()
                            .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a rational exponent"))?;
                        Ok((p.args()[0].to_string(), value))
                    })
                    .collect()
            };
            let quantities_of = |b: &Basic| -> PyResult<dm::Quantities> {
                b.args()
                    .iter()
                    .map(|q| Ok((q.args()[0].to_string(), pairs(&q.args()[1])?)))
                    .collect()
            };
            let ints = |v: &[sympy_extras_core::numbers::Int]| t(v.iter().map(|x| Basic::integer(x.clone())).collect());
            match name {
                "pi_groups" => t(dm::pi_groups(&quantities_of(&a[0])?).map_err(e)?),
                "pi_exponents" => t(dm::pi_exponents(&quantities_of(&a[0])?)
                    .map_err(e)?
                    .iter()
                    .map(|v| ints(v))
                    .collect()),
                "solve_for" => dm::solve_for(&a[0].to_string(), &quantities_of(&a[1])?).map_err(e)?,
                "dimension_matrix" => {
                    let (bases, rows) = dm::dimension_matrix(&quantities_of(&a[0])?);
                    t(vec![
                        t(bases.iter().map(|b| sym(b)).collect()),
                        t(rows.iter().map(|r| ints(r)).collect()),
                    ])
                }
                _ => {
                    let result = dm::dimension_of(&pairs(&a[0])?, &quantities_of(&a[1])?).map_err(e)?;
                    t(result
                        .into_iter()
                        .map(|(b, x)| t(vec![sym(&b), Basic::from_rational(x)]))
                        .collect())
                }
            }
        }
        "cyclotomic_minimal_polynomial" => {
            // e -> Tuple of the coefficients, the empty Tuple for None
            let found =
                sympy_extras_core::polys::numberfields::cyclotomic::cyclotomic_minimal_polynomial(&a[0]).map_err(e)?;
            let coefficients: Vec<Basic> = found.unwrap_or_default().into_iter().map(Basic::integer).collect();
            Basic::new(Head::Tuple, coefficients)
        }
        "poly_over" => {
            // expression, Tuple(gens), the name of a domain (a symbol) -> str(Poly(..., domain=...)) (a symbol)
            let domain: String = match a[2].head() {
                Head::Symbol(d) => d.name.clone(),
                _ => a[2].to_string(),
            };
            let f = sympy_extras_core::polys::polytools::Poly::with_domain(&a[0], a[1].args(), &domain).map_err(e)?;
            sympy_extras_core::core::Symbol::new(&f.to_str().map_err(e)?, &[]).0
        }
        "rur_points" => {
            // Tuple(polys), Tuple(gens), t, a root or digits, "coordinates" or "numerical" ->
            // Tuple(coordinates) or the numerical solutions, a Tuple of Tuples of values
            use sympy_extras_core::polys::hermite::System;
            let r =
                sympy_extras_core::polys::rur::rur(&System::Polys(a[0].args(), a[1].args()), a.get(2)).map_err(e)?;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            if a[4].to_string() == "coordinates" {
                tuple(r.coordinates(&a[3]).map_err(e)?)
            } else {
                let digits: usize = a[3].to_string().parse().unwrap_or(15);
                tuple(
                    r.numerical_solutions(digits)
                        .map_err(e)?
                        .into_iter()
                        .map(|p| tuple(p.into_iter().map(|(_, v)| v).collect()))
                        .collect(),
                )
            }
        }
        "chain_numerical" => {
            // Tuple(polys of a chain), Tuple(symbols), digits -> Tuple of Tuple(Tuple(variable, value))
            let chain =
                sympy_extras_core::polys::regularchains::regularchain::RegularChain::new(a[0].args(), a[1].args())
                    .map_err(e)?;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let digits: usize = a[2].to_string().parse().unwrap_or(15);
            tuple(
                chain
                    .numerical_solutions(digits)
                    .map_err(e)?
                    .into_iter()
                    .map(|p| tuple(p.into_iter().map(|(s, v)| tuple(vec![s, v])).collect()))
                    .collect(),
            )
        }
        "chain_regular_gcd" => {
            // p, q, x, Tuple(polys of a chain), Tuple(symbols) -> Tuple of Tuple(gcd, Tuple(polys))
            use sympy_extras_core::polys::regularchains::regularchain as rgc;
            let chain = rgc::RegularChain::new(a[3].args(), a[4].args()).map_err(e)?;
            let mut out: Vec<Basic> = Vec::new();
            for (g, part) in rgc::regular_gcd(&a[0], &a[1], &a[2], &chain).map_err(e)? {
                let polys: Basic = Basic::new(Head::Tuple, part.polys().map_err(e)?);
                out.push(Basic::new(Head::Tuple, vec![g, polys]));
            }
            Basic::new(Head::Tuple, out)
        }
        "conversions" => {
            // the conversions of the domains and the accessors of Poly:
            // ("galois", p, n, Tuple(coefficients)) -> the expression of the element;
            // ("galois_from", p, n, e) -> the error of from_expr;
            // ("dense", e, gen, ZZ|QQ) -> Tuple(degree, the expression of the polynomial);
            // ("to_ring", e, Tuple(gens), ZZ|QQ) -> the expression of the element of the ring;
            // ("scaled", Tuple(coefficients), k, c) -> Tuple(minimal polynomial, the bounds);
            // ("accessors", f, g, Tuple(gens)) -> Tuple
            use sympy_extras_core::polys::domains::domain::Domain;
            use sympy_extras_core::polys::domains::sparsefractionfield::SparseFractionField;
            use sympy_extras_core::polys::domains::sparsepolynomialring::{SparseGround, SparsePolynomialRing};
            use sympy_extras_core::polys::domains::{galoisfield::GaloisField, QQ, ZZ};
            use sympy_extras_core::polys::polyclasses::DensePoly;
            use sympy_extras_core::polys::polytools::Poly;
            use sympy_extras_core::{error::PolyResult, numbers::Int};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let small = |b: &Basic| -> PyResult<u64> {
                b.to_string()
                    .parse::<u64>()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("a natural number"))
            };
            fn dense<K: Domain>(expr: &Basic, gen: &Basic, domain: K) -> PolyResult<Basic> {
                let symbol = sympy_extras_core::core::symbol::Symbol(gen.clone());
                let f = DensePoly::from_expr(expr, symbol, domain)?;
                Ok(Basic::new(
                    Head::Tuple,
                    vec![Basic::int(f.rep.len() as i64 - 1), f.to_expr()?],
                ))
            }
            fn ring_element<K: SparseGround>(expr: &Basic, names: Vec<String>, domain: K) -> PolyResult<Basic> {
                let field = SparseFractionField::new(SparsePolynomialRing::sympy(domain, names));
                field.ring.to_expr(&field.to_ring(&field.from_expr(expr)?)?)
            }
            let over_integers: bool = a.last().is_some_and(|d| d.to_string() == "ZZ");
            match a[0].to_string().as_str() {
                "galois" => {
                    let k = GaloisField::new(small(&a[1])?, small(&a[2])? as usize, None).map_err(e)?;
                    let element: Vec<u64> = a[3].args().iter().map(small).collect::<PyResult<_>>()?;
                    k.to_expr(&element).map_err(e)?
                }
                "galois_from" => {
                    let k = GaloisField::new(small(&a[1])?, small(&a[2])? as usize, None).map_err(e)?;
                    let element = k.from_expr(&a[3]).map_err(e)?;
                    k.to_expr(&element).map_err(e)?
                }
                "dense" if over_integers => dense(&a[1], &a[2], ZZ).map_err(e)?,
                "dense" => dense(&a[1], &a[2], QQ).map_err(e)?,
                "to_ring" => {
                    let names: Vec<String> = a[2].args().iter().map(|g| g.to_string()).collect();
                    if over_integers {
                        ring_element(&a[1], names, ZZ).map_err(e)?
                    } else {
                        ring_element(&a[1], names, QQ).map_err(e)?
                    }
                }
                "scaled" => {
                    use sympy_extras_core::polys::cad::samplepoints as sp;
                    let rational = |b: &Basic| -> PyResult<Rat> {
                        b.as_rational()
                            .cloned()
                            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("a rational number"))
                    };
                    let coefficients: Vec<Rat> = a[1].args().iter().map(rational).collect::<PyResult<_>>()?;
                    let roots = sp::real_roots_of(&coefficients).map_err(e)?;
                    let Some(root) = roots.get(small(&a[2])? as usize) else {
                        return Err(pyo3::exceptions::PyIndexError::new_err("no such root"));
                    };
                    let scaled = sp::scaled_real(root, &rational(&a[3])?).map_err(e)?;
                    let (lo, hi) = scaled.real_interval().map_err(e)?;
                    let minimal: Vec<Int> = scaled.minpoly();
                    tuple(vec![
                        tuple(minimal.into_iter().map(Basic::integer).collect()),
                        Basic::from_rational(lo),
                        Basic::from_rational(hi),
                    ])
                }
                "accessors" => {
                    let (f, g) = (
                        Poly::new(&a[1], a[3].args()).map_err(e)?,
                        Poly::new(&a[2], a[3].args()).map_err(e)?,
                    );
                    let monomial = |m: &[u32]| tuple(m.iter().map(|k| Basic::int(*k as i64)).collect());
                    let flag =
                        |b: bool| sympy_extras_core::core::symbol::Symbol::new(if b { "True" } else { "False" }, &[]).0;
                    let (leading, coefficient) = f.LT().map_err(e)?;
                    tuple(vec![
                        monomial(&f.LM().map_err(e)?),
                        monomial(&leading),
                        coefficient,
                        f.TC().map_err(e)?,
                        tuple(f.degree_list().map_err(e)?.into_iter().map(Basic::int).collect()),
                        flag(f.is_zero()),
                        flag(f.is_one()),
                        flag(f.is_ground()),
                        flag(f.is_monic().map_err(e)?),
                        flag(f.is_linear()),
                        flag(f.is_quadratic()),
                        flag(f.is_univariate()),
                        flag(f.is_multivariate()),
                        f.quo(&g).map_err(e)?.as_expr().map_err(e)?,
                        f.rem(&g).map_err(e)?.as_expr().map_err(e)?,
                    ])
                }
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "groebner_settings" => {
            // Tuple(polys), Tuple(gens), modular_groebner, the direct time (a symbol) -> Tuple(basis for lex)
            use sympy_extras_core::polys::ideals as id;
            use sympy_extras_core::settings as st;
            let changes = st::Changes {
                modular_groebner: Some(matches!(a[2].head(), Head::BooleanTrue)),
                groebner_direct_time: a[3].to_string().parse().ok(),
                ..st::Changes::default()
            };
            let _guard = st::configure(&changes).map_err(e)?;
            let ring = sympy_extras_core::polys::rings::PolyRing::new(
                sympy_extras_core::polys::domains::QQ,
                a[1].args().iter().map(|g| g.to_string()).collect(),
                sympy_extras_core::polys::rings::MonomialOrder::Lex,
            )
            .map_err(e)?;
            let names: Vec<String> = a[1].args().iter().map(|g| g.to_string()).collect();
            let mut polys = Vec::new();
            for p in a[0].args() {
                polys.push(
                    ring.from_dict(
                        sympy_extras_core::polys::polyutils::dict_from_expr(
                            p,
                            &names,
                            &sympy_extras_core::polys::domains::QQ,
                        )
                        .map_err(e)?,
                    ),
                );
            }
            let basis = id::groebner(&polys, &ring).map_err(e)?;
            Basic::new(
                Head::Tuple,
                basis
                    .iter()
                    .map(|g| sympy_extras_core::core::Symbol::new(&g.to_string(), &[]).0)
                    .collect(),
            )
        }
        "roots_predicate" => {
            // f, x, the name of an assumption -> Tuple of Tuple(root, multiplicity)
            use sympy_extras_core::core::assumptions::Predicate;
            let Some(p) = Predicate::from_name(&a[2].to_string()) else {
                return Err(pyo3::exceptions::PyValueError::new_err("not an assumption"));
            };
            let kept = |r: &Basic| -> Result<bool, sympy_extras_core::error::PolyError> {
                Ok(sympy_extras_core::core::expr::is(r, p) == Some(true))
            };
            let found = sympy_extras_core::polys::polyroots::roots_with(
                &a[0],
                std::slice::from_ref(&a[1]),
                true,
                true,
                None,
                Some(&kept),
            )
            .map_err(e)?;
            Basic::new(
                Head::Tuple,
                found
                    .iter()
                    .map(|(r, m)| Basic::new(Head::Tuple, vec![r.clone(), Basic::int(*m as i64)]))
                    .collect(),
            )
        }
        "triangularize" | "parametric_cases" => {
            // triangularize: Tuple(equations), Tuple(symbols), Tuple(inequations), kalkbrener (0/1)
            //   -> Tuple(Tuple(Tuple(polys), Tuple(main variables), Tuple(initials)), ...)
            // parametric_cases: Tuple(equations), Tuple(unknowns), Tuple(parameters) or false,
            //   Tuple(inequations)[, radicals (0/1, 1 by default)]
            //   -> Tuple(Tuple(condition, solutions or false, Tuple(equations), Tuple(Tuple(system), ...)), ...)
            if a.len() != 4 && !(name == "parametric_cases" && a.len() == 5) {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let t = |items: Vec<Basic>| Basic::new(Head::Tuple, items);
            if name == "triangularize" {
                let chains = sympy_extras_core::polys::regularchains::regularchain::triangularize(
                    a[0].args(),
                    a[1].args(),
                    a[2].args(),
                    a[3] != Basic::zero(),
                )
                .map_err(e)?;
                let mut out: Vec<Basic> = Vec::new();
                for c in chains {
                    out.push(t(vec![
                        t(c.polys().map_err(e)?),
                        t(c.main_variables()),
                        t(c.initials().map_err(e)?),
                    ]));
                }
                t(out)
            } else {
                let parameters: Option<&[Basic]> = if matches!(a[2].head(), Head::Tuple) {
                    Some(a[2].args())
                } else {
                    None
                };
                let cases = sympy_extras_core::solvers::parametric::parametric_cases_with(
                    a[0].args(),
                    a[1].args(),
                    parameters,
                    a[3].args(),
                    a.get(4).map_or(true, |r| *r != Basic::zero()),
                )
                .map_err(e)?;
                let mut out: Vec<Basic> = Vec::new();
                for c in cases {
                    out.push(t(vec![
                        c.condition,
                        c.solutions.unwrap_or_else(sympy_extras_core::core::logic::false_),
                        t(c.equations),
                        t(c.systems.into_iter().map(t).collect()),
                    ]));
                }
                t(out)
            }
        }
        "derivative_steps" => {
            // f, x, branch (0 or 1), depth (-1 for all), minor (0 or 1): the formatted
            // tree, the result and the number of steps
            use sympy_extras_core::steps::core::{count_steps, format_steps};
            if a.len() != 5 {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let step =
                sympy_extras_core::steps::derivatives::derivative_steps(&a[0], &a[1], a[2] != Basic::zero(), Some(100));
            let depth: Option<usize> = a[3].as_rational().and_then(|v| usize::try_from(v.numerator()).ok());
            let text: String = format_steps(&step, depth, a[4] != Basic::zero(), "  ");
            let label = sympy_extras_core::core::Symbol::new(&text, &[]).0;
            let count = Basic::integer((count_steps(&step) as i64).into());
            Basic::new(Head::Tuple, vec![label, step.result().map_err(e)?, count])
        }
        "equation_steps" => {
            // lhs, rhs, x, domain (0 Complexes, 1 Reals), branch, depth (-1 for all), minor, max_depth (-1 for none):
            // the formatted tree, the solutions (the symbol ? when not solved) and the number of steps
            use sympy_extras_core::steps::core::{count_steps, format_steps, Step};
            use sympy_extras_core::steps::equations::{solve_steps, Domain};
            let flag = |b: &Basic| *b != Basic::zero();
            let count_of = |b: &Basic| b.as_rational().and_then(|v| usize::try_from(v.numerator()).ok());
            let domain = if flag(&a[3]) { Domain::Reals } else { Domain::Complexes };
            let step = solve_steps(&a[0], &a[1], &a[2], domain, flag(&a[4]), count_of(&a[7]), true);
            let text: String = format_steps(&step, count_of(&a[5]), flag(&a[6]), "  ");
            let label = sympy_extras_core::core::Symbol::new(&text, &[]).0;
            let solutions: Basic = if step.contains_dont_know() {
                sympy_extras_core::core::Symbol::new("?", &[]).0
            } else {
                step.solutions().map_err(e)?
            };
            let count = Basic::integer((count_steps(&step) as i64).into());
            Basic::new(Head::Tuple, vec![label, solutions, count])
        }
        "system_steps" => {
            // equations (pairs), variables, domain (0 Complexes, 1 Reals), branch, depth (-1 for all), minor, max_depth (-1 for none):
            // the formatted tree, the solutions (a tuple of tuples, the symbol ? when not solved) and the number of steps
            use sympy_extras_core::steps::core::{count_steps, format_steps, Step};
            use sympy_extras_core::steps::equations::Domain;
            use sympy_extras_core::steps::systems::system_steps;
            let flag = |b: &Basic| *b != Basic::zero();
            let count_of = |b: &Basic| b.as_rational().and_then(|v| usize::try_from(v.numerator()).ok());
            let equations: Vec<(Basic, Basic)> = a[0]
                .args()
                .iter()
                .map(|q| (q.args()[0].clone(), q.args()[1].clone()))
                .collect();
            let domain = if flag(&a[2]) { Domain::Reals } else { Domain::Complexes };
            let step = system_steps(&equations, a[1].args(), domain, flag(&a[3]), count_of(&a[6])).map_err(e)?;
            let text: String = format_steps(&step, count_of(&a[4]), flag(&a[5]), "  ");
            let label = sympy_extras_core::core::Symbol::new(&text, &[]).0;
            let solutions: Basic = if step.contains_dont_know() {
                sympy_extras_core::core::Symbol::new("?", &[]).0
            } else {
                Basic::new(
                    Head::Tuple,
                    step.solutions()
                        .map_err(e)?
                        .into_iter()
                        .map(|v| Basic::new(Head::Tuple, v))
                        .collect(),
                )
            };
            let count = Basic::integer((count_steps(&step) as i64).into());
            Basic::new(Head::Tuple, vec![label, solutions, count])
        }
        "inequality_steps" => {
            // inequality, x, branch, depth (-1 for all), minor, max_depth (-1 for none):
            // the formatted tree, the solutions (the symbol ? when not solved) and the number of steps
            use sympy_extras_core::steps::core::{count_steps, format_steps, Step};
            use sympy_extras_core::steps::inequalities::inequality_steps;
            let flag = |b: &Basic| *b != Basic::zero();
            let count_of = |b: &Basic| b.as_rational().and_then(|v| usize::try_from(v.numerator()).ok());
            let step = inequality_steps(&a[0], &a[1], flag(&a[2]), count_of(&a[5])).map_err(e)?;
            let text: String = format_steps(&step, count_of(&a[3]), flag(&a[4]), "  ");
            let label = sympy_extras_core::core::Symbol::new(&text, &[]).0;
            let solutions: Basic = if step.contains_dont_know() {
                sympy_extras_core::core::Symbol::new("?", &[]).0
            } else {
                step.solutions().map_err(e)?
            };
            let count = Basic::integer((count_steps(&step) as i64).into());
            Basic::new(Head::Tuple, vec![label, solutions, count])
        }
        "marichev" => {
            // integrate(f, x, Tuple(facts), cutoff | NONE, regularize) -> Tuple(value, condition) | NONE;
            // tidy(value, Tuple(facts), condition[, seconds, cases]), checked_tidy(...) -> expr (with whole seconds and
            // cases a SharedTime(seconds, cases) on its first case); takes_time(value), legendre_reduction(value) ->
            // bool; principal_polylogarithms(value) -> expr
            use sympy_extras_core::integrals::marichev as mr;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let shared = || -> Option<mr::SharedTime> {
                if a.len() < 6 {
                    return None;
                }
                // (whole seconds)
                let seconds: f64 = a[4].as_rational().and_then(|v| i64::try_from(v.numerator()).ok())? as f64;
                let cases: usize = a[5].as_rational().and_then(|v| usize::try_from(v.numerator()).ok())?;
                let mut time = mr::SharedTime::new(seconds, cases);
                time.next_case();
                Some(time)
            };
            match a[0].to_string().as_str() {
                "integrate" => {
                    let cutoff: Option<String> = if a[4].to_string() == "NONE" {
                        None
                    } else {
                        Some(a[4].to_string())
                    };
                    match mr::mellin_integrate(&a[1], &a[2], a[3].args(), cutoff.as_deref(), a[5].to_string() == "True")
                        .map_err(e)?
                    {
                        Some(v) => Basic::new(Head::Tuple, vec![v.value, v.condition]),
                        None => none(),
                    }
                }
                "tidy" => mr::tidy(&a[1], a[2].args(), &a[3], shared().as_ref()).map_err(e)?,
                "collected_radicals" => sympy_extras_core::core::logic::boolean(mr::collected_radicals(&a[1])),
                "factored_arguments" => mr::with_factored_arguments(&a[1]).map_err(e)?,
                "takes_time" => sympy_extras_core::core::logic::boolean(mr::takes_time(&a[1])),
                "legendre_reduction" => sympy_extras_core::core::logic::boolean(mr::legendre_reduction(&a[1])),
                "combined_hypergeometric" => mr::combined_hypergeometric(&a[1]).map_err(e)?,
                "principal_polylogarithms" => mr::principal_polylogarithms(&a[1]).map_err(e)?,
                _ => mr::checked_tidy(&a[1], a[2].args(), &a[3], shared().as_ref()).map_err(e)?,
            }
        }
        "slater" => {
            // expansion(g, Tuple(facts)) -> expr; expand(prefactor, an, ap, bm, bq, z, Tuple(facts)) -> Tuple(value, cond) | NONE;
            // line(prefactor, an, ap, bm, bq, z, lower, upper) -> cond | NONE;
            // mellin_barnes(constant, Tuple(bases), Tuple(numerator), Tuple(denominator), extra) -> Tuple(prefactor, an, ap, bm, bq, z) | NONE
            use sympy_extras_core::integrals::slater as sl;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let g_of = |b: &[Basic]| sl::MeijerG {
                prefactor: b[0].clone(),
                an: b[1].args().to_vec(),
                ap: b[2].args().to_vec(),
                bm: b[3].args().to_vec(),
                bq: b[4].args().to_vec(),
                z: b[5].clone(),
            };
            let pairs = |b: &Basic| {
                b.args()
                    .iter()
                    .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                    .collect::<Vec<_>>()
            };
            match a[0].to_string().as_str() {
                "expansion" => sl::slater_expansion(&a[1], a[2].args()).map_err(e)?,
                "expand" => match sl::expand_meijerg(&g_of(&a[1..7]), a[7].args()).map_err(e)? {
                    Some(v) => tuple(vec![v.value, v.condition]),
                    None => none(),
                },
                "line" => sl::line_conditions(&g_of(&a[1..7]), &a[7], &a[8])
                    .map_err(e)?
                    .unwrap_or_else(none),
                _ => {
                    let one = Basic::int(1);
                    let quotient = sympy_extras_core::integrals::mellin::GammaQuotient {
                        constant: a[1].clone(),
                        bases: pairs(&a[2]),
                        numerator: pairs(&a[3]),
                        denominator: pairs(&a[4]),
                        lower: one.clone(),
                        upper: one.clone(),
                        condition: sympy_extras_core::core::logic::true_(),
                        extra: a[5].clone(),
                    };
                    match sl::mellin_barnes(&quotient).map_err(e)? {
                        Some(g) => tuple(vec![
                            g.prefactor,
                            tuple(g.an),
                            tuple(g.ap),
                            tuple(g.bm),
                            tuple(g.bq),
                            g.z,
                        ]),
                        None => none(),
                    }
                }
            }
        }
        "sum_" | "product_" => {
            // the function and the Tuple(i, a, b) limits
            use sympy_extras_core::concrete::expr_with_limits as ew;
            if name == "sum_" {
                ew::sum_(&a[0], &a[1..]).map_err(e)?
            } else {
                ew::product_(&a[0], &a[1..]).map_err(e)?
            }
        }
        "summation" | "product" | "eval_sum" | "eval_product" | "deltasummation" | "deltaproduct" | "telescopic" => {
            // (f, Tuple(i, a, b)) for summation | product | eval_* | delta*, (L, R, Tuple) for telescopic;
            // None when an eval_* or telescopic gives up; Tuple(i, Interval) for the integers in it
            use sympy_extras_core::concrete::{delta, expr_with_limits, products, summations};
            let lim = |t: &Basic| expr_with_limits::check_limit(t).map_err(e);
            let opt =
                |o: Option<Basic>| o.unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0);
            match name {
                "summation" => {
                    // (the third argument nospecial: special_values=False)
                    let special: bool = !a.get(2).is_some_and(|v| v.to_string() == "nospecial");
                    summations::summation_with(&a[0], &lim(&a[1])?, special).map_err(e)?
                }
                "product" => {
                    let special: bool = !a.get(2).is_some_and(|v| v.to_string() == "nospecial");
                    products::product_with(&a[0], &lim(&a[1])?, special).map_err(e)?
                }
                "eval_sum" => opt(summations::eval_sum(&a[0], &lim(&a[1])?, true).map_err(e)?),
                "eval_product" => opt(products::eval_product(&a[0], &lim(&a[1])?).map_err(e)?),
                "deltasummation" => delta::deltasummation(&a[0], &lim(&a[1])?, false).map_err(e)?,
                "deltaproduct" => {
                    // (the third argument forward: reversed_ranges=False)
                    let reversed: bool = !a.get(2).is_some_and(|v| v.to_string() == "forward");
                    delta::deltaproduct_with(&a[0], &lim(&a[1])?, reversed).map_err(e)?
                }
                _ => opt(summations::telescopic(&a[0], &a[1], &lim(&a[2])?).map_err(e)?),
            }
        }
        "combinatorial_form" => sympy_extras_core::concrete::presentation::combinatorial_form(&a[0]).map_err(e)?,
        "expand_func" => sympy_extras_core::functions::expand_func::expand_func(&a[0], true).map_err(e)?,
        "integral" => {
            // (op, Integral, ...): free (the free symbols as a Tuple), diff (s), subs (old, new),
            // number (is_number), node (the node rebuilt by the core's constructor)
            use sympy_extras_core::integrals::integral as ig;
            let node: &Basic = &a[1];
            match a[0].to_string().as_str() {
                "free" => Basic::new(
                    Head::Tuple,
                    sympy_extras_core::core::sorting::ordered(ig::free_symbols(node).into_iter().collect()),
                ),
                "diff" => sympy_extras_core::core::function::derivative(node, &a[2]).map_err(e)?,
                // (jump_part, f, x, s), NONE for an unknown one
                "jump_part" => ig::jump_part(node, &a[2], &a[3])
                    .map_err(e)?
                    .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0),
                "subs" => sympy_extras_core::core::subs::subs(node, &a[2], &a[3]).map_err(e)?,
                "number" => {
                    sympy_extras_core::core::logic::boolean(sympy_extras_core::core::assumptions::is_number(node))
                }
                _ => {
                    let (f, v, bounds) = ig::parts(node);
                    ig::integral(f, v, bounds).map_err(e)?
                }
            }
        }
        "solution_checks" => {
            // (op, ...): the checks of solutions of differential equations of
            // solvers/_special_values and solvers/abel; booleans as true/false,
            // None as NONE; a point is a Tuple of Tuple(symbol, value)
            use sympy_extras_core::solvers::{abel as ab, ode_cases as oc};
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let boolean = |b: bool| sympy_extras_core::core::logic::boolean(b);
            let point = |t: &Basic| -> Vec<(Basic, Basic)> {
                t.args()
                    .iter()
                    .map(|kv| (kv.args()[0].clone(), kv.args()[1].clone()))
                    .collect()
            };
            match a[0].to_string().as_str() {
                "contiguous_bessel" => oc::contiguous_bessel(&a[1]).map_err(e)?,
                "proved_identically_zero" => boolean(oc::proved_identically_zero(&a[1], 10.0).map_err(e)?),
                "zero_at_samples" => match oc::zero_at_samples(&a[1], &a[2]).map_err(e)? {
                    Some(b) => boolean(b),
                    None => none(),
                },
                "vanishes_numerically" => boolean(oc::vanishes_numerically(&a[1], &a[2]).map_err(e)?),
                "solves" => boolean(oc::solves(&a[1], &a[2], &a[3]).map_err(e)?),
                "defines_solution" => {
                    let c = a[2].args();
                    let coefficients: ab::Coefficients = (c[0].clone(), c[1].clone(), c[2].clone(), c[3].clone());
                    boolean(ab::defines_solution(&a[1], &coefficients, &a[3], &a[4], &a[5]).map_err(e)?)
                }
                "defines_exactly" => boolean(ab::defines_exactly(&a[1], &a[2], &a[3], &a[4], &a[5]).map_err(e)?),
                "defines_numerically" => {
                    boolean(ab::defines_numerically(&a[1], &a[2], &a[3], &a[4], &a[5]).map_err(e)?)
                }
                "isolated_constant" => ab::isolated_constant(&a[1], &a[2], &a[3])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "radical_as_variable" => ab::radical_as_variable(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "level_curves_agree" => boolean(ab::level_curves_agree(&a[1], &a[2], &a[3], &a[4]).map_err(e)?),
                "agree_at" => match ab::agree_at(&a[1], &a[2], &point(&a[3])) {
                    Some(b) => boolean(b),
                    None => none(),
                },
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "special_values" => {
            // (op, ...): points (value, Tuple(params), Tuple(assumptions)) -> Tuple of points;
            // condition (c) -> point or NONE; equality (value, Tuple(params)); undefined (e, point);
            // assumptions (point, Tuple(assumptions)) -> Tuple or NONE; defined (f, Tuple(vars));
            // with (value, Tuple(params), Tuple(assumptions), alt, sympy_style, keep_unevaluated):
            // compute substitutes the point into alt. A point is a Tuple of Tuple(p, v);
            // up_to (value, Tuple(params), alt, max_points); degenerate (value, Tuple(params), alt, part), with
            // the zeros of part as further candidates; inner_sums (value, Tuple(params)) -> points;
            // factor_zeros (g, Tuple(params)) -> points.
            use sympy_extras_core::special_values as sv;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let pt = |p: &sv::Point| tuple(p.iter().map(|(k, v)| tuple(vec![k.clone(), v.clone()])).collect());
            let from_pt = |t: &Basic| -> sv::Point {
                t.args()
                    .iter()
                    .map(|kv| (kv.args()[0].clone(), kv.args()[1].clone()))
                    .collect()
            };
            let flag = |b: &Basic| b.to_string() == "True";
            match a[0].to_string().as_str() {
                "points" => tuple(
                    sv::special_points(&a[1], a[2].args(), a[3].args(), None)
                        .map_err(e)?
                        .iter()
                        .map(pt)
                        .collect(),
                ),
                "factor_zeros" => tuple(
                    sv::zeros_of_factor(&a[1], a[2].args())
                        .map_err(e)?
                        .iter()
                        .map(pt)
                        .collect(),
                ),
                // (Tuple(conditions), Tuple(params)) -> Tuple of Tuple(p, Symbol(low), Symbol(high))
                "windows" => tuple(
                    sv::windows_of(a[1].args(), a[2].args())
                        .map_err(e)?
                        .into_iter()
                        .map(|(p, (low, high))| {
                            let end = |v: f64| sympy_extras_core::core::symbol::Symbol::new(&v.to_string(), &[]).0;
                            tuple(vec![p, end(low), end(high)])
                        })
                        .collect(),
                ),
                "condition" => sv::condition_point(&a[1])
                    .map_err(e)?
                    .map(|p| pt(&p))
                    .unwrap_or_else(none),
                "inner_sums" => tuple(
                    sv::points_of_inner_sums(&a[1], a[2].args(), None)
                        .map_err(e)?
                        .iter()
                        .map(pt)
                        .collect(),
                ),
                "degenerate" => {
                    let compute = |p: &sv::Point, _: &[Basic]| sv::replaced(&a[3], p).map(Some);
                    let degenerate = |_: &Basic| Ok(vec![a[4].clone()]);
                    sv::with_special_values(
                        &a[1],
                        a[2].args(),
                        &[],
                        &compute,
                        None,
                        false,
                        None,
                        true,
                        Some(&degenerate),
                        false,
                        &[],
                    )
                    .map_err(e)?
                }
                // (algebraic, value, Tuple(params), alt): with_special_values(..., algebraic_points=True);
                // (replaced, e, point): replaced_at_point; (algebraic_value, v)
                "algebraic" => {
                    let compute = |p: &sv::Point, _: &[Basic]| sv::replaced(&a[3], p).map(Some);
                    sv::with_special_values_and_algebraic_points(
                        &a[1],
                        a[2].args(),
                        &[],
                        &compute,
                        None,
                        false,
                        None,
                        true,
                        None,
                        false,
                        &[],
                        4,
                        true,
                    )
                    .map_err(e)?
                }
                "replaced" => sv::replaced(&a[1], &from_pt(&a[2])).map_err(e)?,
                "algebraic_value" => sympy_extras_core::core::logic::boolean(sv::algebraic_value(&a[1])),
                "up_to" => {
                    let alt: Basic = a[3].clone();
                    let compute = move |p: &sv::Point, _: &[Basic]| sv::replaced(&alt, p).map(Some);
                    let count: usize = a[4].to_string().parse().unwrap_or(4);
                    sv::with_special_values_up_to(
                        &a[1],
                        a[2].args(),
                        &[],
                        &compute,
                        None,
                        false,
                        None,
                        true,
                        None,
                        false,
                        &[],
                        count,
                    )
                    .map_err(e)?
                }
                // (complete, value, Tuple(params), alt, budget): complete=True, NONE for CasesIncomplete
                "complete" => {
                    let compute = |p: &sv::Point, _: &[Basic]| sv::replaced(&a[3], p).map(Some);
                    let budget: Option<f64> = a[4].to_string().parse().ok();
                    sv::with_complete_special_values(
                        &a[1],
                        a[2].args(),
                        &[],
                        &compute,
                        None,
                        false,
                        budget,
                        true,
                        None,
                        true,
                        &[],
                        4,
                        false,
                        true,
                    )
                    .map_err(e)?
                    .unwrap_or_else(none)
                }
                "equality" => tuple(
                    sv::equality_points(&a[1], a[2].args())
                        .map_err(e)?
                        .iter()
                        .map(pt)
                        .collect(),
                ),
                "undefined" => {
                    sympy_extras_core::core::logic::boolean(sv::undefined_at(&a[1], &from_pt(&a[2])).map_err(e)?)
                }
                "assumptions" => sv::point_assumptions(&from_pt(&a[1]), a[2].args())
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "defined" => sympy_extras_core::core::logic::boolean(sv::defined_problem(&a[1], a[2].args())),
                // (kernels, value, Tuple(problem), Tuple(params), alt): with_kernel_values, compute gives alt
                "kernels" => {
                    let compute = |_: &[Basic], _: &[Basic]| Ok(Some(a[4].clone()));
                    let defined = |_: &[Basic]| true;
                    sv::with_kernel_values(
                        &a[1],
                        a[2].args(),
                        a[3].args(),
                        &[],
                        &compute,
                        &defined,
                        false,
                        None,
                        true,
                    )
                    .map_err(e)?
                }
                _ => {
                    let alt: Basic = a[4].clone();
                    let compute = move |p: &sv::Point, _: &[Basic]| sv::replaced(&alt, p).map(Some);
                    sv::with_special_values(
                        &a[1],
                        a[2].args(),
                        a[3].args(),
                        &compute,
                        None,
                        flag(&a[5]),
                        None,
                        flag(&a[6]),
                        None,
                        a.get(7).is_some_and(flag),
                        a.get(8).map_or(&[], |settled| settled.args()),
                    )
                    .map_err(e)?
                }
            }
        }
        "limit_seq" => {
            // (expr, n | NONE, trials) -> the limit or NONE; (difference, expr, n, step); (dominant, expr, n)
            use sympy_extras_core::series::limitseq as ls;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "difference" => ls::difference_delta(&a[1], &a[2], &a[3]).map_err(e)?,
                "dominant" => ls::dominant(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                // (sum_expansion, f, k, a, N, order, constant | NONE) -> Tuple(the expansion, its constant, exact 0 | 1,
                // convergent 0 | 1) or NONE; (product_expansion, f, k, a, N, order) -> the expansion or NONE
                "sum_expansion" => {
                    let constant: Option<&Basic> = Some(&a[6]).filter(|c| **c != none());
                    let order: i64 = a[5].to_string().parse().unwrap_or(3);
                    sympy_extras_core::series::eulermaclaurin::sum_expansion(
                        &a[1], &a[2], &a[3], &a[4], order, constant,
                    )
                    .and_then(|found| {
                        found.map_or_else(
                            || Ok(none()),
                            |s| {
                                let flags = [Basic::int(i64::from(s.exact)), Basic::int(i64::from(s.convergent))];
                                let mut items: Vec<Basic> = vec![s.as_expr()?, s.constant.clone()];
                                items.extend(flags);
                                Ok(Basic::new(Head::Tuple, items))
                            },
                        )
                    })
                    .map_err(e)?
                }
                "product_expansion" => {
                    let order: i64 = a[5].to_string().parse().unwrap_or(3);
                    sympy_extras_core::series::eulermaclaurin::product_expansion(&a[1], &a[2], &a[3], &a[4], order)
                        .and_then(|found| found.map_or_else(|| Ok(none()), |s| s.as_expr()))
                        .map_err(e)?
                }
                // (coefficient_asymptotic, f, x, n, order), (discrete_asymptotic, expr, n, order) -> the expansion or
                // NONE (that of a recurrence: logic_call("holonomic", (discrete_asymptotic, s, n, order)))
                "coefficient_asymptotic" => {
                    let order: i64 = a[4].to_string().parse().unwrap_or(3);
                    sympy_extras_core::series::singularityanalysis::coefficient_asymptotic(&a[1], &a[2], &a[3], order)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "discrete_asymptotic" => {
                    use sympy_extras_core::series::discreteasymptotic as da;
                    let order: i64 = a[3].to_string().parse().unwrap_or(3);
                    da::discrete_asymptotic(&da::Sequence::Expression(&a[1]), &a[2], order)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "collected_by_constants" => ls::collected_by_constants(&a[1], &a[2]).map_err(e)?,
                "angle_sums_expanded" => ls::angle_sums_expanded(&a[1], &a[2]).map_err(e)?,
                // (class_forms, expr, n) -> Tuple(Tuple(node, period, Tuple(the forms at the residues)), ...)
                "class_forms" => {
                    let mut found: Vec<Basic> = Vec::new();
                    let forms =
                        sympy_extras_core::series::sequenceclasses::class_forms(&a[1], &a[2], &Default::default())
                            .map_err(e)?;
                    for form in forms {
                        let mut values: Vec<Basic> = Vec::new();
                        for j in 0..i64::try_from(&form.period()).unwrap_or(0) {
                            values.push(form.at(j).map_err(e)?);
                        }
                        found.push(Basic::new(
                            Head::Tuple,
                            vec![
                                form.node().clone(),
                                Basic::integer(form.period()),
                                Basic::new(Head::Tuple, values),
                            ],
                        ));
                    }
                    Basic::new(Head::Tuple, found)
                }
                "dense_oscillations" => sympy_extras_core::core::logic::boolean(
                    sympy_extras_core::series::sequenceclasses::dense_oscillations(&a[1], &a[2]).map_err(e)?,
                ),
                "exact_number_forms" => {
                    sympy_extras_core::series::sequencenumbers::exact_number_forms(&a[1], &a[2]).map_err(e)?
                }
                "number_equivalents" => sympy_extras_core::series::sequencenumbers::number_equivalents(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "bell_shifts" => sympy_extras_core::series::sequencenumbers::bell_shifts(&a[1], &a[2]).map_err(e)?,
                // (gamma_quotient_sum, f, n, start, prec) -> the real part as a rational number, or NONE
                "gamma_quotient_sum" => {
                    let start: i64 = a[3].to_string().parse().unwrap_or(1);
                    let prec: usize = a[4].to_string().parse().unwrap_or(53);
                    sympy_extras_core::concrete::evalf::gamma_quotient_sum(&a[1], &a[2], start, prec)
                        .map(|z| Basic::from_rational(sympy_extras_core::integrals::evalf::exact(&parts(&z).0)))
                        .unwrap_or_else(none)
                }
                _ => {
                    let n: Option<&Basic> = if a[2].to_string() == "NONE" { None } else { Some(&a[2]) };
                    let trials: usize = a[3].to_string().parse().unwrap_or(5);
                    ls::limit_seq(&a[1], n, trials).map_err(e)?.unwrap_or_else(none)
                }
            }
        }
        "assumption_limits" => {
            // (limit, expr, x, x0, dir, Tuple(assumptions)); (limit_seq, expr, n, Tuple(assumptions));
            // (series, expr, x, x0, n, Tuple(assumptions))
            use sympy_extras_core::assumptions::limits as al;
            match a[0].to_string().as_str() {
                "limit" => al::limit(&a[1], &a[2], &a[3], &a[4].to_string(), a[5].args(), None).map_err(e)?,
                "limit_with_cases" => {
                    al::limit_with_cases(&a[1], &a[2], &a[3], &a[4].to_string(), a[5].args(), None).map_err(e)?
                }
                "limit_seq" => al::limit_seq(&a[1], &a[2], a[3].args(), None).map_err(e)?,
                // (strict_bounds, a, Tuple(assumptions)) -> Tuple(low | NONE, high | NONE); (decide_sign |
                // bounded_sign, e, Tuple(assumptions)) -> the sign or NONE
                "strict_bounds" | "decide_sign" | "bounded_sign" => {
                    let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
                    let found: (Option<Basic>, Option<Basic>) =
                        al::sign_probe(&a[0].to_string(), &a[1], a[2].args()).map_err(e)?;
                    match a[0].to_string().as_str() {
                        "strict_bounds" => Basic::new(
                            Head::Tuple,
                            vec![found.0.unwrap_or_else(none), found.1.unwrap_or_else(none)],
                        ),
                        _ => found.0.unwrap_or_else(none),
                    }
                }
                _ => {
                    let n: i64 = a[4].to_string().parse().unwrap_or(6);
                    al::series(&a[1], &a[2], &a[3], n, a[5].args(), None).map_err(e)?
                }
            }
        }
        "algebraic" => {
            // (euler, f, x, Tuple(assumptions)) | (moebius, f, x) -> Tuple of Tuple(t, x_of_t, t_of_x,
            // Tuple(Tuple(atom, value)...)); (binomial, f, x) -> Tuple(C, m, a, b, n, p); (exponents, f, x)
            // -> Tuple(m, a, b, n, p); (hyper, f, x) -> the antiderivative; NONE when not found
            use sympy_extras_core::integrals::algebraic as al;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let rat = |r: &sympy_extras_core::numbers::Rat| Basic::from_rational(r.clone());
            let of = |s: &al::Rationalisation| {
                let radicals: Vec<Basic> = s
                    .radicals
                    .iter()
                    .map(|(a, v)| tuple(vec![a.clone(), v.clone()]))
                    .collect();
                tuple(vec![s.t.clone(), s.x_of_t.clone(), s.t_of_x.clone(), tuple(radicals)])
            };
            match a[0].to_string().as_str() {
                "euler" => tuple(
                    al::euler_substitutions(&a[1], &a[2], a[3].args())
                        .map_err(e)?
                        .iter()
                        .map(of)
                        .collect(),
                ),
                "moebius" => al::moebius_root(&a[1], &a[2])
                    .map_err(e)?
                    .map(|s| tuple(vec![of(&s)]))
                    .unwrap_or_else(none),
                "binomial" => al::binomial_differential(&a[1], &a[2])
                    .map_err(e)?
                    .map(|v| tuple(v.to_vec()))
                    .unwrap_or_else(none),
                "exponents" => al::binomial_exponents(&a[1], &a[2])
                    .map_err(e)?
                    .map(|b| tuple(vec![rat(&b.m), b.a.clone(), b.b.clone(), rat(&b.n), rat(&b.p)]))
                    .unwrap_or_else(none),
                _ => al::binomial_hypergeometric_antiderivative(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
            }
        }
        "rewriting" => {
            // (forms, f, x, Tuple(assumptions)) -> Tuple; (subs, f, x) -> Tuple of
            // Tuple(integrand, variable, back, forward, Tuple(facts)); (implied, f, x, Tuple(assumptions))
            use sympy_extras_core::integrals::rewriting as rw;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "forms" => tuple(rw::rewritten_forms(&a[1], &a[2], a[3].args()).map_err(e)?),
                "implied" => tuple(rw::implied_assumptions(&a[1], &a[2], a[3].args()).map_err(e)?),
                _ => tuple(
                    rw::power_substitutions(&a[1], &a[2])
                        .map_err(e)?
                        .into_iter()
                        .map(|s| tuple(vec![s.integrand, s.variable, s.back, s.forward, tuple(s.facts)]))
                        .collect(),
                ),
            }
        }
        "risch_integrate" => {
            // (f, x) | (f, x, handle_first, rewrite_complex (True | False | NONE), conds) ->
            // risch_integrate(f, x, ...)
            let option = |k: usize, default: &str| a.get(k).map_or_else(|| default.to_string(), |v| v.to_string());
            sympy_extras_core::integrals::risch::risch::risch_integrate(
                &a[0],
                &a[1],
                None,
                &option(2, "log"),
                a.get(3).and_then(crate::risch_calls::rewrite_complex),
                &option(4, "piecewise"),
            )
            .map_err(e)?
        }
        "risch_tower" => crate::risch_calls::risch_tower(&a).map_err(e)?,
        "division" => crate::division_calls::call(&a).map_err(e)?,
        "risch_forms" => crate::risch_calls::risch_forms(&a).map_err(e)?,
        "risch_rational" => {
            // over QQ(x) with D = d/dx: (weak_normalizer, a, d, x) -> Tuple(q, numerator, denominator);
            // (rde, fa, fd, ga, gd, x) -> Tuple(numerator, denominator) of the solution of Dy + f*y = g
            use sympy_extras_core::integrals::risch::{rde, risch, tower::TowerPoly};
            let x: &Basic = &a[a.len() - 1];
            let mut de = risch::DifferentialExtension::new(x, x, "log", false, None).map_err(e)?;
            let p = |c: &Basic| TowerPoly::from_expr(c, x).map_err(e);
            let found: Vec<TowerPoly> = if a[0].to_string() == "weak_normalizer" {
                let (q, (n, d)) = rde::weak_normalizer(&p(&a[1])?, &p(&a[2])?, &de).map_err(e)?;
                vec![q, n, d]
            } else {
                let (n, d) = rde::risch_de(&p(&a[1])?, &p(&a[2])?, &p(&a[3])?, &p(&a[4])?, &mut de).map_err(e)?;
                vec![n, d]
            };
            Basic::new(
                Head::Tuple,
                found
                    .iter()
                    .map(|v| v.as_expr().map_err(e))
                    .collect::<PyResult<Vec<Basic>>>()?,
            )
        }
        "trager" => {
            // (antiderivative|reduce|hermite|rootsum|nonelementary, f, x[, rootsum]): the antiderivative, Tuple(F, h),
            // Tuple(g, h), True/False; NONE when not found or undecided; rootsum True/False is the form of the
            // logarithmic part of the first two
            use sympy_extras_core::integrals::trager as tg;
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let pair = |p: Option<(Basic, Basic)>| p.map(|(a, b)| tuple(vec![a, b])).unwrap_or_else(none);
            let rootsum: Option<bool> = a.get(3).and_then(|v| match v.to_string().as_str() {
                "True" => Some(true),
                "False" => Some(false),
                _ => None,
            });
            match a[0].to_string().as_str() {
                "antiderivative" => tg::trager_antiderivative_rootsum(&a[1], &a[2], rootsum)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "reduce" => pair(tg::trager_reduce_rootsum(&a[1], &a[2], rootsum).map_err(e)?),
                "hermite" => pair(tg::hermite_reduce_algebraic(&a[1], &a[2]).map_err(e)?),
                "rootsum" => tg::rootsum_antiderivative(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                _ => match tg::is_nonelementary_algebraic(&a[1], &a[2]).map_err(e)? {
                    Some(true) => sympy_extras_core::core::logic::true_(),
                    Some(false) => sympy_extras_core::core::logic::false_(),
                    None => none(),
                },
            }
        }
        "superelliptic" => crate::core_extra::superelliptic(&a)?,
        "realparts" => crate::realparts_calls::realparts(&a)?,
        "gaussian_laurent" => crate::realparts_calls::gaussian_laurent(&a)?,
        "manualintegrate" => {
            // (integrate, f, x) -> the antiderivative; (steps, f, x) -> the tree of the rule names
            use sympy_extras_core::integrals::manualintegrate as mi;
            match a[0].to_string().as_str() {
                "integrate" => mi::manualintegrate(&a[1], &a[2]).map_err(e)?,
                _ => {
                    let steps = mi::integral_steps(&a[1], &a[2]).map_err(e)?;
                    sympy_extras_core::core::symbol::Symbol::new(&mi::rule_names(&steps), &[]).0
                }
            }
        }
        "recognize" => {
            // (constant, e, digits) | (integral, f, x, a, b, digits) -> the closed form or NONE (DEFAULT_CONSTANTS)
            use sympy_extras_core::integrals::recognize as rg;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let constants: Vec<Basic> = rg::default_constants().map_err(e)?;
            let n = |b: &Basic| -> usize { b.to_string().parse().unwrap_or(30) };
            let found = match a[0].to_string().as_str() {
                "constant" => rg::recognize_constant(&a[1], &constants, n(&a[2])).map_err(e)?,
                _ => rg::recognize_integral(&a[1], &a[2], &a[3], &a[4], &constants, n(&a[5])).map_err(e)?,
            };
            found.unwrap_or_else(none)
        }
        "fourier_series_sum" => {
            // (term, k, lower) -> an expression or NONE
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            sympy_extras_core::concrete::fouriersums::fourier_series_sum(&a[0], &a[1], &a[2])
                .map_err(e)?
                .unwrap_or_else(none)
        }
        "eulersums" => {
            // (euler_sum, p, q) | (polygamma_series, term, n, lower) |
            // (polygamma_integral_representation, term, n) | (zeta_ones | alternating_euler_sum, p, q) |
            // (quadratic_euler_sum, q) | (harmonic_series | zeta_value_series, term, k, lower) |
            // (euler_series_method, term, k, a, b) -> an expression or NONE
            use sympy_extras_core::concrete::eulersums as eu;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let small = |b: &Basic| -> i64 { b.to_string().parse().unwrap_or(0) };
            let found = match a[0].to_string().as_str() {
                "euler_sum" => eu::euler_sum(small(&a[1]), small(&a[2])),
                "polygamma_series" => eu::polygamma_series(&a[1], &a[2], &a[3]),
                "zeta_ones" => eu::zeta_ones(small(&a[1]), small(&a[2])).map(Some),
                "alternating_euler_sum" => eu::alternating_euler_sum(small(&a[1]), small(&a[2])),
                "quadratic_euler_sum" => eu::quadratic_euler_sum(small(&a[1])),
                "harmonic_series" => eu::harmonic_series(&a[1], &a[2], &a[3]),
                "euler_series_method" => eu::euler_series_method(&a[1], &a[2], &a[3], &a[4]),
                "zeta_value_series" => sympy_extras_core::concrete::zetasums::zeta_value_series(&a[1], &a[2], &a[3]),
                _ => eu::polygamma_integral_representation(&a[1], &a[2]),
            }
            .map_err(e)?;
            found.unwrap_or_else(none)
        }
        "convergence" => {
            // (sum_convergence | product_convergence | is_convergent, term, n, Tuple(assumptions), lower)
            // -> a Boolean (True / False for is_convergent) or NONE
            use sympy_extras_core::concrete::convergence as cv;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let (term, n, assumptions, lower) = (&a[1], &a[2], a[3].args(), &a[4]);
            match a[0].to_string().as_str() {
                "is_convergent" => match cv::is_convergent(term, n, assumptions, lower).map_err(e)? {
                    None => none(),
                    Some(b) => sympy_extras_core::core::logic::boolean(b),
                },
                "product_convergence" => cv::product_convergence(term, n, assumptions, lower)
                    .map_err(e)?
                    .unwrap_or_else(none),
                _ => cv::sum_convergence(term, n, assumptions, lower)
                    .map_err(e)?
                    .unwrap_or_else(none),
            }
        }
        "karr" => {
            // (karr_sum | karr_term | summation, f, k, a | NONE, b | NONE, auto | noauto,
            // special | nospecial[, newsums]) -> an expression or NONE;
            // (difference_field_sum | cfinite_sum | cfinite_sum_method, f, k, a, b) likewise
            use sympy_extras_core::concrete::karr as kr;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let (f, k) = (&a[1], &a[2]);
            let method: Option<sympy_extras_core::concrete::sum_methods::SumMethod> = match a[0].to_string().as_str() {
                "difference_field_sum" => Some(kr::difference_field_sum),
                "cfinite_sum" => Some(sympy_extras_core::concrete::cfinite::cfinite_sum),
                "cfinite_sum_method" => Some(sympy_extras_core::concrete::cfinite::cfinite_sum_method),
                _ => None,
            };
            if let Some(method) = method {
                return to_python(py, &method(f, k, &a[3], &a[4]).map_err(e)?.unwrap_or_else(none));
            }
            let bounds: Option<(&Basic, &Basic)> = if a[3] == none() { None } else { Some((&a[3], &a[4])) };
            let auto: bool = a[5].to_string() == "auto";
            let special: bool = a[6].to_string() == "special";
            match a[0].to_string().as_str() {
                "summation" => {
                    let (lo, hi) = bounds.expect("summation takes bounds");
                    kr::summation(f, &[(k.clone(), lo.clone(), hi.clone())], &[], auto, special).map_err(e)?
                }
                "karr_term" => kr::karr_term(f, k, &[], auto, special).map_err(e)?.unwrap_or_else(none),
                _ => kr::karr_sum_with(f, k, bounds, &[], auto, special, a.get(7).is_some())
                    .map_err(e)?
                    .unwrap_or_else(none),
            }
        }
        "build_pisigma_field" => {
            // f, k, extensions... -> Tuple(element, Tuple(kind, sequence, value), ...), the generators
            // written as their sequences
            use sympy_extras_core::concrete::karr::{build_pisigma_field, BuiltField};
            use sympy_extras_core::concrete::pisigma::{Extension, Kind};
            let (shown, extensions): (Basic, Vec<Extension>) =
                match build_pisigma_field(&a[0], &a[1], &a[2..]).map_err(e)? {
                    BuiltField::Rational(field, g) => (field.to_expr(&g, true, false).map_err(e)?, field.extensions),
                    BuiltField::Parametric(field, g) => (field.to_expr(&g, true, false).map_err(e)?, field.extensions),
                };
            #[allow(clippy::mutable_key_type)]
            let rules: std::collections::HashMap<Basic, Basic> =
                extensions.iter().map(|x| (x.symbol.clone(), x.expr.clone())).collect();
            let mut out: Vec<Basic> = vec![shown];
            for x in &extensions {
                let kind: &str = match x.kind {
                    Kind::Pi => "pi",
                    Kind::Sigma => "sigma",
                };
                out.push(Basic::new(
                    Head::Tuple,
                    vec![
                        sympy_extras_core::core::Symbol::new(kind, &[]).0,
                        x.expr.clone(),
                        x.value.xreplace(&rules),
                    ],
                ));
            }
            Basic::new(Head::Tuple, out)
        }
        "rational" => {
            // (abramov_decomposition, f, k) -> Tuple(g, h); (rational_sum, f, k, a, b, special | nospecial);
            // (dirichlet_series, term, n, lower, special | nospecial) -> Tuple(value, condition) or NONE
            use sympy_extras_core::concrete::{dirichlet as dl, rational as ra};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "abramov_decomposition" => {
                    // (.., f, k[, sign])
                    let sign: i64 = a.get(3).and_then(|b| b.to_string().parse().ok()).unwrap_or(1);
                    let d = ra::abramov_decomposition(&a[1], &a[2], sign).map_err(e)?;
                    tuple(vec![d.g, d.h])
                }
                // (polygamma_sum | residue_sum, f, k, a, b) -> expr | NONE
                "polygamma_sum" => ra::polygamma_sum(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "residue_sum" => ra::residue_sum(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .unwrap_or_else(none),
                // (confirmed, value, f, k, a, b) -> True | False
                "confirmed" => sympy_extras_core::core::logic::boolean(
                    ra::confirmed(&a[1], &a[2], &a[3], &a[4], &a[5]).map_err(e)?,
                ),
                "rational_sum" => {
                    ra::rational_sum(&a[1], &a[2], &a[3], &a[4], a[5].to_string() == "special").map_err(e)?
                }
                _ => match dl::dirichlet_series(&a[1], &a[2], &a[3], a[4].to_string() == "special").map_err(e)? {
                    None => none(),
                    Some((value, condition)) => tuple(vec![value, condition]),
                },
            }
        }
        "recurr" => {
            // (name, coefficients | equation | r, n | y, solution | init | NONE, rhs, start, count):
            // rsolve_polynomial, rsolve_hypergeometric, rsolve_dalembertian, rsolve_liouvillian -> Tuple;
            // gosper_form -> Tuple(z, a, b, c) as expressions; rsolve_linear -> an
            // expression or NONE; is_recurrence_solution -> True | False
            use sympy_extras_core::solvers::recurr as rr;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let small = |b: &Basic| -> i64 { b.to_string().parse().unwrap_or(0) };
            match a[0].to_string().as_str() {
                "rsolve_polynomial" => tuple(rr::rsolve_polynomial(a[1].args(), &a[2]).map_err(e)?),
                "rsolve_hypergeometric" => tuple(rr::rsolve_hypergeometric(a[1].args(), &a[2]).map_err(e)?),
                "rsolve_dalembertian" => tuple(rr::rsolve_dalembertian(a[1].args(), &a[2]).map_err(e)?),
                "rsolve_liouvillian" => tuple(rr::rsolve_liouvillian(a[1].args(), &a[2]).map_err(e)?),
                "gosper_form" => {
                    let (z, pa, pb, pc) = rr::gosper_form(&a[1], &a[2]).map_err(e)?;
                    tuple(vec![
                        z,
                        pa.as_expr().map_err(e)?,
                        pb.as_expr().map_err(e)?,
                        pc.as_expr().map_err(e)?,
                    ])
                }
                "is_recurrence_solution" => {
                    let holds =
                        rr::is_recurrence_solution(a[1].args(), &a[2], &a[3], &a[4], small(&a[5]), small(&a[6]))
                            .map_err(e)?;
                    if holds {
                        sympy_extras_core::core::logic::true_()
                    } else {
                        sympy_extras_core::core::logic::false_()
                    }
                }
                _ => {
                    let init: Option<Vec<(Basic, Basic)>> = if a[3] == none() {
                        None
                    } else {
                        Some(
                            a[3].args()
                                .iter()
                                .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                                .collect(),
                        )
                    };
                    rr::rsolve_linear(&a[1], &a[2], init.as_deref())
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
            }
        }
        "qrecurr" => {
            // (name, Tuple(coefficients), n, rhs | NONE): rsolve_q_rational -> Tuple(particular | NONE,
            // Tuple(basis)) | NONE; rsolve_q_hypergeometric, rsolve_q_dalembertian -> Tuple
            use sympy_extras_core::solvers::qrecurr as qr;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "rsolve_q_rational" => {
                    let rhs: Basic = if a[3] == none() { Basic::int(0) } else { a[3].clone() };
                    match qr::rsolve_q_rational(a[1].args(), &a[2], &rhs).map_err(e)? {
                        Some((particular, basis)) => tuple(vec![particular.unwrap_or_else(none), tuple(basis)]),
                        None => none(),
                    }
                }
                "rsolve_q_hypergeometric" => tuple(qr::rsolve_q_hypergeometric(a[1].args(), &a[2]).map_err(e)?),
                _ => tuple(qr::rsolve_q_dalembertian(a[1].args(), &a[2]).map_err(e)?),
            }
        }
        "rsolve" => {
            // (rsolve | rsolve_nonlinear | rsolve_periodic | rsolve_multiplicative | rsolve_riccati | rsolve_map |
            // rsolve_bivariate, equation, y, Tuple(Tuple(key, value)...)) -> expr | NONE; (iterate_map, f, x,
            // Tuple(Tuple(start, n))) -> expr | NONE; (rsolve_system, Tuple(equations),
            // Tuple(functions), Tuple(Tuple(key, value)...)) -> Tuple | NONE
            use sympy_extras_core::solvers::{nonlinear_recurrences as nr, recurrence_systems as rs, rsolve as rv};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let init: Vec<(Basic, Basic)> = a[3]
                .args()
                .iter()
                .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                .collect();
            match a[0].to_string().as_str() {
                "rsolve_system" => match rv::rsolve_system(a[1].args(), a[2].args(), &init).map_err(e)? {
                    Some(solution) => Basic::new(Head::Tuple, solution),
                    None => none(),
                },
                "iterate_map" => nr::iterate_map(&a[1], &a[2], &init[0].0, &init[0].1)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "rsolve_nonlinear" => nr::rsolve_nonlinear(&a[1], &a[2], &init)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "rsolve_periodic" => nr::rsolve_periodic(&a[1], &a[2], &init)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "rsolve_map" => nr::rsolve_map(&a[1], &a[2], &init).map_err(e)?.unwrap_or_else(none),
                "rsolve_multiplicative" => rv::rsolve_multiplicative(&a[1], &a[2], &init)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "rsolve_riccati" => rv::rsolve_riccati(&a[1], &a[2], &init).map_err(e)?.unwrap_or_else(none),
                "rsolve_bivariate" => rs::rsolve_bivariate(&a[1], &a[2], &init)
                    .map_err(e)?
                    .unwrap_or_else(none),
                _ => rv::rsolve(&a[1], &a[2], &init).map_err(e)?.unwrap_or_else(none),
            }
        }
        "holonomic" => holonomic_call(&a).map_err(e)?,
        "zeilberger" => {
            // (zeilberger, term, n, k, NONE, max_order, min_order) -> Tuple(Tuple(a_j), R) | NONE;
            // (wz_certificate, term, closed, n, k, _, _) -> R | NONE;
            // (wz_prove, term, closed, n, k, n0, _) -> True | False | NONE;
            // (zeilberger_sum, term, Tuple(k, lo, hi), n | NONE, NONE, max_order, special) -> expr | NONE;
            // (fibonacci_solution, Tuple(a_j), Tuple(S(n0), S(n0 + 1)), n, n0) -> expr | NONE;
            // (creative_telescoping_sum, f, i, a, b) -> expr | NONE
            use sympy_extras_core::concrete::zeilberger as zb;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let small = |b: &Basic| -> i64 { b.to_string().parse().unwrap_or(0) };
            match a[0].to_string().as_str() {
                "zeilberger" => match zb::zeilberger(&a[1], &a[2], &a[3], small(&a[5]) as usize, small(&a[6]) as usize)
                    .map_err(e)?
                {
                    Some(t) => tuple(vec![tuple(t.coefficients), t.certificate]),
                    None => none(),
                },
                "wz_certificate" => zb::wz_certificate(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "wz_prove" => match zb::wz_prove(&a[1], &a[2], &a[3], &a[4], small(&a[5])).map_err(e)? {
                    Some(true) => sympy_extras_core::core::logic::true_(),
                    Some(false) => sympy_extras_core::core::logic::false_(),
                    None => none(),
                },
                "fibonacci_solution" => {
                    let values = a[2].args();
                    zb::fibonacci_solution(a[1].args(), [&values[0], &values[1]], &a[3], small(&a[4]))
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "creative_telescoping_sum" => zb::creative_telescoping_sum(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .unwrap_or_else(none),
                _ => {
                    let n: Option<&Basic> = if a[3] == none() { None } else { Some(&a[3]) };
                    zb::zeilberger_sum(&a[1], a[2].args(), n, small(&a[5]) as usize, small(&a[6]) != 0)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
            }
        }
        "series_integral" => {
            // (name, f, x, a, b, Tuple(assumptions), extra): sum_series (f = term, x = index, a = start)
            // -> expr | NONE; fourier_expansion (extra compute | nocompute) -> Tuple(coefficient,
            // basis, start, constant, condition) | NONE; fourier_integral, series_integral (extra
            // the factor to expand | NONE) -> Tuple(value, condition) | NONE
            use sympy_extras_core::integrals::series as se;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let assumptions: Vec<Basic> = a[5].args().to_vec();
            let cv = |found: Option<sympy_extras_core::integrals::conditions::ConditionalValue>| match found {
                Some(c) => tuple(vec![c.value, c.condition]),
                None => none(),
            };
            let expand: Option<&Basic> = if a[6] == none() { None } else { Some(&a[6]) };
            match a[0].to_string().as_str() {
                "sum_series" => {
                    let start: i64 = a[3].to_string().parse().unwrap_or(0);
                    se::sum_series(&a[1], &a[2], start, &assumptions)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "fourier_expansion" => {
                    let compute: bool = a[6].to_string() == "compute";
                    match se::fourier_expansion(&a[1], &a[2], &a[3], &a[4], &assumptions, compute).map_err(e)? {
                        Some(x) => tuple(vec![
                            x.coefficient,
                            x.basis,
                            Basic::int(x.start),
                            x.constant,
                            x.condition,
                        ]),
                        None => none(),
                    }
                }
                "fourier_integral" => {
                    cv(se::fourier_integral(&a[1], &a[2], &a[3], &a[4], &assumptions, expand).map_err(e)?)
                }
                "direct_sum" => {
                    // (direct_sum, f, i, start, prec, Tuple(), NONE) -> Tuple(real, imaginary) (exact) | NONE
                    let small = |b: &Basic| -> i64 { b.to_string().parse().unwrap_or(0) };
                    match sympy_extras_core::concrete::evalf::direct_sum(
                        &a[1],
                        &a[2],
                        small(&a[3]),
                        small(&a[4]) as usize,
                    )
                    .map_err(e)?
                    {
                        Some(z) => {
                            let (x, y) = parts(&z);
                            let exact =
                                |v| sympy_extras_core::core::evalf::real_to_fraction(v).map(Basic::from_rational);
                            tuple(vec![exact(&x).map_err(e)?, exact(&y).map_err(e)?])
                        }
                        None => none(),
                    }
                }
                name @ ("series_value" | "exponential_log_series" | "exponential_polynomial_series") => {
                    use sympy_extras_core::integrals::series_values as sv;
                    let by = match name {
                        "series_value" => sv::series_value,
                        "exponential_log_series" => sv::exponential_log_series,
                        _ => sv::exponential_polynomial_series,
                    };
                    cv(by(&a[1], &a[2], &a[3], &a[4], &assumptions).map_err(e)?)
                }
                _ => cv(se::series_integral(&a[1], &a[2], &a[3], &a[4], &assumptions, expand).map_err(e)?),
            }
        }
        "multisums" => {
            // (piecewise_sum | on_range, f, i, a, b) -> expr | NONE; (exchanged_limits, Tuple(j, c, d),
            // Tuple(k, a, b)) -> Tuple(limit, limit) | NONE; (double_sum | multiple_sum, sum) -> expr |
            // NONE
            use sympy_extras_core::concrete::multisums as ms;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let limit = |l: &Basic| (l.args()[0].clone(), l.args()[1].clone(), l.args()[2].clone());
            match a[0].to_string().as_str() {
                "piecewise_sum" => ms::piecewise_sum(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "on_range" => ms::on_range(&a[1], &a[2], &a[3], &a[4]).map_err(e)?,
                "exchanged_limits" => match ms::exchanged_limits(&limit(&a[1]), &limit(&a[2])).map_err(e)? {
                    Some((inner, outer)) => tuple(vec![
                        tuple(vec![inner.0, inner.1, inner.2]),
                        tuple(vec![outer.0, outer.1, outer.2]),
                    ]),
                    None => none(),
                },
                "double_sum" => ms::double_sum(&a[1], true).map_err(e)?.unwrap_or_else(none),
                _ => ms::multiple_sum(&a[1], true).map_err(e)?.unwrap_or_else(none),
            }
        }
        "creative" => {
            // (creative_telescoping, f, k, n, order, Tuple(extensions), _) -> Tuple(Tuple(c_i), g) | NONE;
            // (definite_sum, f, Tuple(k, a, b), n | NONE, order, Tuple(extensions), special | nospecial)
            // -> expr | NONE; (sum_recurrence, f, Tuple(k, a, b), n | NONE, order, name of the
            // sequence, homogeneous | inhomogeneous) -> Tuple(Eq, Tuple(Tuple(S(v), value)...)) | NONE
            use sympy_extras_core::concrete::creative as ct;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let order: usize = a[4].to_string().parse().unwrap_or(4);
            let extensions: Vec<Basic> = a[5].args().to_vec();
            match a[0].to_string().as_str() {
                "creative_telescoping" => {
                    match ct::creative_telescoping(&a[1], &a[2], &a[3], order, &extensions).map_err(e)? {
                        Some(z) => tuple(vec![tuple(z.coefficients.clone()), z.certificate.clone()]),
                        None => none(),
                    }
                }
                "sum_recurrence" => {
                    let n: Option<&Basic> = if a[3] == none() { None } else { Some(&a[3]) };
                    let homogeneous: bool = a[6].to_string() == "homogeneous";
                    match ct::sum_recurrence(&a[1], a[2].args(), n, order, &a[5].to_string(), homogeneous).map_err(e)? {
                        Some((recurrence, initial)) => {
                            let values: Vec<Basic> = initial.into_iter().map(|(s, v)| tuple(vec![s, v])).collect();
                            tuple(vec![recurrence, tuple(values)])
                        }
                        None => none(),
                    }
                }
                _ => {
                    let n: Option<&Basic> = if a[3] == none() { None } else { Some(&a[3]) };
                    ct::definite_sum(&a[1], a[2].args(), n, order, &extensions, a[6].to_string() == "special")
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
            }
        }
        "ode" => {
            // (dsolve_linear, equation, f, kovacic, dsolve, special) -> Tuple of solutions;
            // (dsolve_kovacic, equation, f, _, _, special) -> Tuple | NONE;
            // (liouvillian_solution, r, x) -> Tuple(case, omega | NONE, polynomial, solution) | NONE;
            // the special functions and the series: see linear_calls.rs
            use sympy_extras_core::solvers::{kovacic as kv, linear_ode as lo};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| b.to_string() == "yes";
            match a[0].to_string().as_str() {
                "dsolve_linear" => {
                    tuple(lo::dsolve_linear(&a[1], &a[2], flag(&a[3]), flag(&a[4]), flag(&a[5])).map_err(e)?)
                }
                "dsolve_kovacic" => match kv::dsolve_kovacic(&a[1], &a[2], flag(&a[5])).map_err(e)? {
                    Some(v) => tuple(v),
                    None => none(),
                },
                "liouvillian_solution" => match kv::liouvillian_solution(&a[1], &a[2]).map_err(e)? {
                    Some(s) => tuple(vec![
                        Basic::int(s.case as i64),
                        s.omega.unwrap_or_else(none),
                        s.omega_polynomial,
                        s.solution,
                    ]),
                    None => none(),
                },
                _ => crate::linear_calls::call(&a).map_err(e)?,
            }
        }
        "telescoping" => {
            // (almkvist_zeilberger | reduction_telescoper | chyzak, f, x, t, NONE, NONE, o1, o2) ->
            // Tuple(Tuple(a_j), certificate) | NONE; (annihilators, f, x, t, ...) -> Tuple(Tuple(L_x),
            // Tuple(L_t)) | NONE; (hermite_reduce, p, q, x, t | NONE, ...) -> Tuple(g, r);
            // (holonomic_ode | reduction_ode | dfinite_ode | holonomic_integral | reduction_integral |
            // dfinite_integral | shift_integral, f, x, a, b, t,
            // Tuple(assumptions), _) -> Eq | Tuple(value, condition) | NONE;
            // (shift_telescoper, f, x, t, max_order) -> Tuple(Tuple(a_j), certificate) | NONE;
            // (closure, f, x, t, rational 0 | 1) -> Tuple(coefficient, Tuple(Tuple(factor, order), ...)) | NONE;
            // (substitutions, f, x, a, b) -> Tuple(Tuple(G, u, c, d), ...); the functions of
            // integrals/holonomic_constants: see holonomic_constants_call
            use sympy_extras_core::integrals::{dfinite as df, reduction as rd, telescoping as ts};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let small = |b: &Basic| -> usize { b.to_string().parse().unwrap_or(0) };
            let cv = |found: Option<sympy_extras_core::integrals::conditions::ConditionalValue>| match found {
                Some(c) => tuple(vec![c.value, c.condition]),
                None => none(),
            };
            let differential = |found: Option<ts::DifferentialTelescoper>| match found {
                Some(t) => tuple(vec![tuple(t.coefficients), t.certificate]),
                None => none(),
            };
            match a[0].to_string().as_str() {
                "almkvist_zeilberger" => {
                    differential(ts::almkvist_zeilberger(&a[1], &a[2], &a[3], small(&a[6]), small(&a[7])).map_err(e)?)
                }
                "reduction_telescoper" => {
                    differential(rd::reduction_telescoper(&a[1], &a[2], &a[3], small(&a[6])).map_err(e)?)
                }
                "chyzak" => match df::chyzak(&a[1], &a[2], &a[3], small(&a[6]), small(&a[7])).map_err(e)? {
                    Some(t) => tuple(vec![
                        tuple(t.coefficients),
                        tuple(t.certificate.into_iter().map(|(b, g)| tuple(vec![b, g])).collect()),
                    ]),
                    None => none(),
                },
                "annihilators" => match df::annihilators(&a[1], &a[2], &a[3]).map_err(e)? {
                    Some((lx, lt)) => tuple(vec![tuple(lx.coefficients), tuple(lt.coefficients)]),
                    None => none(),
                },
                "hermite_reduce" => {
                    let t: Option<&Basic> = if a[4] == none() { None } else { Some(&a[4]) };
                    let (g, r) = rd::hermite_reduce(&a[1], &a[2], &a[3], t).map_err(e)?;
                    tuple(vec![g, r])
                }
                "shift_telescoper" => match ts::shift_telescoper(&a[1], &a[2], &a[3], small(&a[4])).map_err(e)? {
                    Some(t) => tuple(vec![tuple(t.coefficients), t.certificate]),
                    None => none(),
                },
                "closure" => match df::closure(&a[1], &a[2], &a[3], small(&a[4]) != 0).map_err(e)? {
                    Some((coefficient, factors)) => {
                        let mut shown: Vec<Basic> = Vec::new();
                        for factor in &factors {
                            let order: Basic = Basic::int(factor.order() as i64);
                            shown.push(tuple(vec![factor.derivative(0).map_err(e)?, order]));
                        }
                        tuple(vec![coefficient, tuple(shown)])
                    }
                    None => none(),
                },
                "substitutions" => tuple(
                    df::substitutions(&a[1], &a[2], &a[3], &a[4])
                        .map_err(e)?
                        .into_iter()
                        .map(|s| tuple(vec![s.integrand, s.variable, s.lower, s.upper]))
                        .collect(),
                ),
                "interval"
                | "intervals"
                | "parameter_domain"
                | "singular_points"
                | "asymptotic_behaviour"
                | "end_behaviour"
                | "end_conditions"
                | "fixed_constants" => holonomic_constants_call(&a).map_err(e)?.unwrap_or_else(none),
                name => {
                    let assumptions: Vec<Basic> = a[6].args().to_vec();
                    let (f, x, lo, hi, t) = (&a[1], &a[2], &a[3], &a[4], &a[5]);
                    match name {
                        "shift_integral" => cv(ts::shift_integral(f, x, lo, hi, t, &assumptions).map_err(e)?),
                        "holonomic_ode" => ts::holonomic_ode(f, x, lo, hi, t, &assumptions, "I")
                            .map_err(e)?
                            .unwrap_or_else(none),
                        "reduction_ode" => rd::reduction_ode(f, x, lo, hi, t, &assumptions, "I")
                            .map_err(e)?
                            .unwrap_or_else(none),
                        "dfinite_ode" => df::dfinite_ode(f, x, lo, hi, t, &assumptions, "I")
                            .map_err(e)?
                            .unwrap_or_else(none),
                        "holonomic_integral" => cv(ts::holonomic_integral(f, x, lo, hi, t, &assumptions).map_err(e)?),
                        "reduction_integral" => cv(rd::reduction_integral(f, x, lo, hi, t, &assumptions).map_err(e)?),
                        _ => cv(df::dfinite_integral(f, x, lo, hi, t, &assumptions).map_err(e)?),
                    }
                }
            }
        }
        "first_order" => {
            // (name, args...): the functions of solvers/first_order, abel,
            // second_order, ode and darboux; results as Tuples of their
            // fields, NONE for None, True/False for booleans; flags yes/no
            use sympy_extras_core::solvers::{
                abel as ab, darboux as db, first_order as fo, implicit_forms as im, ivp as iv, nonlinear_ode as nl,
                ode as od, second_order as so,
            };
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| b.to_string() == "yes";
            let opt = |v: Option<Basic>| v.unwrap_or_else(none);
            let boolean = |b: bool| {
                if b {
                    sympy_extras_core::core::logic::true_()
                } else {
                    sympy_extras_core::core::logic::false_()
                }
            };
            let number = |b: &Basic| -> i64 { b.to_string().parse::<i64>().unwrap_or(0) };
            let coefficients = |b: &Basic| -> ab::Coefficients {
                let c = b.args();
                (c[0].clone(), c[1].clone(), c[2].clone(), c[3].clone())
            };
            let extension = |b: &Basic| if b.to_string() == "NONE" { None } else { Some(b.clone()) };
            // the initial conditions as Tuple(Tuple(key, value), ...)
            let conditions = |b: &Basic| -> Vec<(Basic, Basic)> {
                b.args()
                    .iter()
                    .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                    .collect()
            };
            let shown_condition = |c: &iv::Condition| {
                tuple(vec![
                    c.point.clone(),
                    Basic::int(c.order as i64),
                    c.value.clone(),
                    boolean(c.side == iv::Side::Right),
                ])
            };
            let timeout = od::default_timeout();
            match a[0].to_string().as_str() {
                // rational_riccati(r, x) -> Tuple of solutions; hyperexponential_search(equation, f) ->
                // Tuple(Tuple of solutions, whether the search was exhaustive)
                "rational_riccati" => {
                    tuple(sympy_extras_core::solvers::kovacic::rational_riccati(&a[1], &a[2]).map_err(e)?)
                }
                "hyperexponential_search" => {
                    use sympy_extras_core::solvers::linear_ode as lo;
                    let operator = lo::LinearOperator::from_equation(&a[1], &a[2]).map_err(e)?;
                    let (found, complete) = lo::hyperexponential_search(&operator, 200).map_err(e)?;
                    tuple(vec![tuple(found), boolean(complete)])
                }
                // (equation, y, special_values[, the time limit in seconds, an integer])
                "riccati_ode" => {
                    let changes = sympy_extras_core::settings::Changes {
                        timeout: a.get(4).map(|b| number(b) as f64),
                        ..Default::default()
                    };
                    let _guard = sympy_extras_core::settings::configure(&changes).map_err(e)?;
                    opt(fo::riccati_ode(&a[1], &a[2], flag(&a[3])).map_err(e)?)
                }
                "dsolve_first_order" => opt(fo::dsolve_first_order(&a[1], &a[2], flag(&a[3])).map_err(e)?),
                "bernoulli_relation" => opt(fo::bernoulli_relation(&a[1], &a[2]).map_err(e)?),
                "riccati_by_substitution" => opt(fo::riccati_by_substitution(&a[1], &a[2]).map_err(e)?),
                "clairaut_ode"
                | "dalembert_ode"
                | "solvable_for_y_ode"
                | "solvable_for_x_ode"
                | "higher_degree_ode"
                | "first_order_solutions" => {
                    let solver = match a[0].to_string().as_str() {
                        "clairaut_ode" => fo::clairaut_ode,
                        "dalembert_ode" => fo::dalembert_ode,
                        "solvable_for_y_ode" => fo::solvable_for_y_ode,
                        "solvable_for_x_ode" => fo::solvable_for_x_ode,
                        "higher_degree_ode" => fo::higher_degree_ode,
                        _ => fo::first_order_solutions,
                    };
                    solver(&a[1], &a[2]).map_err(e)?.map(tuple).unwrap_or_else(none)
                }
                // (equation, f, Tuple(general solutions))
                "singular_solutions" => tuple(fo::singular_solutions(&a[1], &a[2], a[3].args()).map_err(e)?),
                // (equation, Tuple(solutions), f, explicit)
                "completed_solutions" => {
                    tuple(fo::completed_solutions(&a[1], a[2].args(), &a[3], flag(&a[4])).map_err(e)?)
                }
                "explicit_forms" => tuple(im::explicit_forms(&a[1], a[2].args(), &a[3]).map_err(e)?),
                // (relation, equation, f, the sample points of the lower branch of LambertW)
                "explicit_branches" => {
                    let samples: usize = a.get(4).map_or(im::LOWER_SAMPLES, |n| number(n) as usize);
                    im::explicit_branches(&a[1], &a[2], &a[3], samples)
                        .map_err(e)?
                        .map(tuple)
                        .unwrap_or_else(none)
                }
                "holds_wherever_real" => boolean(im::holds_wherever_real(&a[1], &a[2], &a[3]).map_err(e)?),
                "real_verdict" => im::real_verdict(&a[1], &a[2], &a[3], im::SAMPLES)
                    .map_err(e)?
                    .map(boolean)
                    .unwrap_or_else(none),
                "total_antiderivative" => opt(nl::total_antiderivative(&a[1], &a[2], None).map_err(e)?),
                // Tuple(kind, weight)
                "scaling_symmetry" => match nl::scaling_symmetry(&a[1], &a[2]).map_err(e)? {
                    Some(found) => tuple(vec![
                        sympy_extras_core::core::Symbol::new(found.kind.name(), &[]).0,
                        Basic::rational(
                            sympy_extras_core::numbers::numer(&found.weight),
                            sympy_extras_core::numbers::denom(&found.weight),
                        )
                        .map_err(e)?,
                    ]),
                    None => none(),
                },
                "dsolve_nonlinear" => {
                    tuple(nl::dsolve_nonlinear(&a[1], &a[2], flag(&a[3]), timeout, flag(&a[4])).map_err(e)?)
                }
                "dsolve" => tuple(sympy_extras_core::solvers::dsolve::dsolve(&a[1], &a[2]).map_err(e)?),
                // solvers/distributional: step_form(e, x) -> Tuple(points, pieces, Tuple of (point, order, weight))
                "step_form" => sympy_extras_core::solvers::distributional::step_form(&a[1], &a[2])
                    .map_err(e)?
                    .map(|form| {
                        let masses: Vec<Basic> = form
                            .masses
                            .into_iter()
                            .map(|m| tuple(vec![m.point, Basic::integer(m.order.into()), m.weight]))
                            .collect();
                        tuple(vec![tuple(form.points), tuple(form.pieces), tuple(masses)])
                    })
                    .unwrap_or_else(none),
                "step_antiderivative" => {
                    opt(sympy_extras_core::solvers::distributional::step_antiderivative(&a[1], &a[2]).map_err(e)?)
                }
                "in_family" => {
                    opt(sympy_extras_core::solvers::distributional::in_family(&a[1], &a[2], &a[3]).map_err(e)?)
                }
                // (equation, solution, f, after or NONE)
                "distributional_check" => sympy_extras_core::solvers::distributional::distributional_check(
                    &a[1],
                    &a[2],
                    &a[3],
                    extension(&a[4]).as_ref(),
                )
                .map_err(e)?
                .map(boolean)
                .unwrap_or_else(none),
                // solvers/laplace_ode: the transforms as Tuple(shift, rational function)
                "laplace_transform_steps" => {
                    sympy_extras_core::solvers::laplace_ode::laplace_transform_steps(&a[1], &a[2], &a[3])
                        .map_err(e)?
                        .map(|terms| tuple(terms.into_iter().map(|(p, r)| tuple(vec![p, r])).collect()))
                        .unwrap_or_else(none)
                }
                "inverse_laplace_rational" => opt(sympy_extras_core::solvers::laplace_ode::inverse_laplace_rational(
                    &a[1], &a[2], &a[3],
                )
                .map_err(e)?),
                // (equation, f, ics) and (Tuple(equations), Tuple(functions), ics), ics a Tuple of Tuple(key, value)
                "dsolve_laplace" | "dsolve_laplace_system" => {
                    use sympy_extras_core::solvers::laplace_ode as lo;
                    let ics: Vec<(Basic, Basic)> = a[3]
                        .args()
                        .iter()
                        .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                        .collect();
                    if a[0].to_string() == "dsolve_laplace" {
                        opt(lo::dsolve_laplace(&a[1], &a[2], &ics).map_err(e)?)
                    } else {
                        lo::dsolve_laplace_system(a[1].args(), a[2].args(), &ics)
                            .map_err(e)?
                            .map(tuple)
                            .unwrap_or_else(none)
                    }
                }
                // (Tuple(solutions), equation, f, Tuple(solutions at every point))
                "solution_cases" => {
                    let at_points: Vec<Basic> = a[4].args().to_vec();
                    let solve = |_: &Basic| Ok(at_points.clone());
                    sympy_extras_core::solvers::ode_cases::solution_cases(a[1].args(), &a[2], &a[3], &solve)
                        .map_err(e)?
                        .map(tuple)
                        .unwrap_or_else(none)
                }
                "chini_ode" => opt(fo::chini_ode(&a[1], &a[2]).map_err(e)?),
                "abel_ode" => opt(fo::abel_ode(&a[1], &a[2]).map_err(e)?),
                "lagrange_ode" => fo::lagrange_ode(&a[1], &a[2])
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "abel_by_invariants" => opt(ab::abel_by_invariants(&a[1], &a[2]).map_err(e)?),
                "abel_invariants" => {
                    let i = ab::abel_invariants(&coefficients(&a[1]), &a[2]).map_err(e)?;
                    tuple(vec![i.s3, i.s5, i.i1, i.i2])
                }
                "constant_invariant" => ab::constant_invariant(&coefficients(&a[1]), &a[2])
                    .map_err(e)?
                    .map(boolean)
                    .unwrap_or_else(none),
                "particular_solution" => {
                    opt(ab::particular_solution(&coefficients(&a[1]), &a[2], number(&a[3]) as usize).map_err(e)?)
                }
                "abel_equivalence" => ab::abel_equivalence(&coefficients(&a[1]), &a[2], &coefficients(&a[3]), &a[4])
                    .map_err(e)?
                    .map(|t| tuple(vec![t.xi, t.p, t.q]))
                    .unwrap_or_else(none),
                "air_solution" => opt(ab::air_solution(&coefficients(&a[1]), &a[2], &a[3], None).map_err(e)?),
                "second_order_rhs" => {
                    let (phi, x, y, p) = so::second_order_rhs(&a[1], &a[2]).map_err(e)?;
                    tuple(vec![phi, x, y, p])
                }
                "integrating_factor_xy" | "integrating_factor_p" => {
                    let found = if a[0].to_string() == "integrating_factor_xy" {
                        so::integrating_factor_xy(&a[1], &a[2], &a[3], &a[4])
                    } else {
                        so::integrating_factor_p(&a[1], &a[2], &a[3], &a[4])
                    };
                    found
                        .map_err(e)?
                        .map(|f| tuple(vec![f.factor, f.integral]))
                        .unwrap_or_else(none)
                }
                "is_linearizable" => boolean(so::is_linearizable(&a[1], &a[2], &a[3], &a[4]).map_err(e)?),
                "linearize" => so::linearize(&a[1], &a[2], &a[3], &a[4])
                    .map_err(e)?
                    .map(|l| tuple(vec![l.t, l.u, l.rhs]))
                    .unwrap_or_else(none),
                "transformed_rhs" => {
                    opt(so::transformed_rhs(&a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7]).map_err(e)?)
                }
                "ode_symmetries" => tuple(
                    so::ode_symmetries(&a[1], &a[2], number(&a[3]) as u32, &[])
                        .map_err(e)?
                        .into_iter()
                        .map(|s| tuple(vec![tuple(s.xi.clone()), tuple(s.eta.clone())]))
                        .collect(),
                ),
                "dsolve_second_order" => so::dsolve_second_order(&a[1], &a[2], number(&a[3]) as u32, flag(&a[4]))
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                // (equation, solution, y, solve_for_func[, numerical_checks])
                "check_ode_solution" => {
                    let changes = sympy_extras_core::settings::Changes {
                        numerical_checks: a.get(5).map(flag),
                        ..Default::default()
                    };
                    let _guard = sympy_extras_core::settings::configure(&changes).map_err(e)?;
                    od::check_ode_solution(&a[1], &a[2], &a[3], timeout, flag(&a[4]))
                        .map_err(e)?
                        .map(boolean)
                        .unwrap_or_else(none)
                }
                "dsolve_lie" => tuple(
                    od::dsolve_lie(
                        &a[1],
                        &a[2],
                        number(&a[3]) as u32,
                        &[],
                        None,
                        flag(&a[4]),
                        timeout,
                        flag(&a[5]),
                    )
                    .map_err(e)?,
                ),
                // (equation, y, degree, check, special_values[, Tuple(Tuple(key, value), ...) | NONE[, explicit]])
                "solve_ode" => {
                    let ics: Option<Vec<(Basic, Basic)>> = a.get(6).filter(|b| b.to_string() != "NONE").map(conditions);
                    tuple(
                        od::solve_ode(
                            &a[1],
                            &a[2],
                            number(&a[3]) as u32,
                            flag(&a[4]),
                            timeout,
                            flag(&a[5]),
                            ics.as_deref(),
                            a.get(7).map_or(true, flag),
                        )
                        .map_err(e)?,
                    )
                }
                "at_other_arguments" => boolean(od::at_other_arguments(&a[1], &a[2])),
                // (ics, y): Tuple(Tuple(point, order, value, right), ...)
                "initial_conditions" => tuple(
                    iv::initial_conditions(&conditions(&a[1]), &a[2])
                        .map_err(e)?
                        .iter()
                        .map(shown_condition)
                        .collect(),
                ),
                // (ics, Tuple(functions)): Tuple(Tuple(index, condition), ...)
                "system_conditions" => tuple(
                    iv::system_conditions(&conditions(&a[1]), a[2].args())
                        .map_err(e)?
                        .iter()
                        .map(|(i, c)| tuple(vec![Basic::int(*i as i64), shown_condition(c)]))
                        .collect(),
                ),
                // (Tuple(solutions), equation, y, ics, cases)
                "apply_conditions" => tuple(
                    iv::apply_conditions(a[1].args(), &a[2], &a[3], &conditions(&a[4]), timeout, flag(&a[5]))
                        .map_err(e)?,
                ),
                // (Tuple(Tuple(family), ...), Tuple(equations), Tuple(functions), ics, cases)
                "apply_system_conditions" => {
                    let families: Vec<Vec<Basic>> = a[1].args().iter().map(|f| f.args().to_vec()).collect();
                    let ics: Vec<(Basic, Basic)> = conditions(&a[4]);
                    tuple(
                        iv::apply_system_conditions(&families, a[2].args(), a[3].args(), &ics, timeout, flag(&a[5]))
                            .map_err(e)?
                            .into_iter()
                            .map(tuple)
                            .collect(),
                    )
                }
                "prelle_singer" => {
                    opt(db::prelle_singer(&a[1], &a[2], number(&a[3]), extension(&a[4]).as_ref()).map_err(e)?)
                }
                "vector_field" => db::vector_field(&a[1], &a[2])
                    .map_err(e)?
                    .map(|(p, q, x, y)| tuple(vec![p, q, x, y]))
                    .unwrap_or_else(none),
                "darboux_polynomials" => tuple(
                    db::darboux_polynomials(&a[1], &a[2], &a[3], &a[4], number(&a[5]), extension(&a[6]).as_ref())
                        .map_err(e)?
                        .into_iter()
                        .map(|d| tuple(vec![d.polynomial, d.cofactor]))
                        .collect(),
                ),
                "exponential_factors" => tuple(
                    db::exponential_factors(&a[1], &a[2], &a[3], &a[4], number(&a[5]), extension(&a[6]).as_ref())
                        .map_err(e)?
                        .into_iter()
                        .map(|f| tuple(vec![f.numerator, f.denominator, f.cofactor]))
                        .collect(),
                ),
                "darboux_integrating_factor" => opt(db::darboux_integrating_factor(
                    &a[1],
                    &a[2],
                    &a[3],
                    &a[4],
                    number(&a[5]),
                    extension(&a[6]).as_ref(),
                )
                .map_err(e)?),
                _ => opt(db::darboux_first_integral(
                    &a[1],
                    &a[2],
                    &a[3],
                    &a[4],
                    number(&a[5]),
                    extension(&a[6]).as_ref(),
                )
                .map_err(e)?),
            }
        }
        "systems" => {
            // (name, args...): solvers/charpit, dae, pde, linear_systems; matrices
            // as Tuple(rows, cols, Tuple(entries)), NONE for None, flags yes/no;
            // and ode_systems, whose families are Tuples of equations
            use sympy_extras_core::matrices::dense::ExprMatrix;
            use sympy_extras_core::solvers::{charpit as ch, dae, linear_systems as ls, ode_systems as os, pde};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let boolean = |b: bool| {
                if b {
                    sympy_extras_core::core::logic::true_()
                } else {
                    sympy_extras_core::core::logic::false_()
                }
            };
            let is_none = |b: &Basic| b.to_string() == "NONE";
            let matrix = |b: &Basic| ExprMatrix::from_tuple(b).map_err(e);
            let optional_matrix = |b: &Basic| -> PyResult<Option<ExprMatrix>> {
                if is_none(b) {
                    Ok(None)
                } else {
                    Ok(Some(ExprMatrix::from_tuple(b).map_err(e)?))
                }
            };
            let timeout = pde::default_timeout();
            match a[0].to_string().as_str() {
                "complete_integral" => ch::complete_integral(&a[1], &a[2], None)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "check_complete_integral" => boolean(ch::check_complete_integral(&a[1], &a[2], &a[3]).map_err(e)?),
                "dsolve_dae" => {
                    let f = optional_matrix(&a[3])?;
                    let s = dae::dsolve_dae(&matrix(&a[1])?, &matrix(&a[2])?, f.as_ref(), &a[4]).map_err(e)?;
                    tuple(vec![
                        s.solution.as_tuple(),
                        tuple(s.constants),
                        Basic::int(s.index as i64),
                    ])
                }
                "dae_index" => Basic::int(dae::dae_index(&matrix(&a[1])?, &matrix(&a[2])?).map_err(e)? as i64),
                "dae_matrices" => {
                    let (am, bm, f, x) = dae::dae_matrices(a[1].args(), a[2].args()).map_err(e)?;
                    tuple(vec![am.as_tuple(), bm.as_tuple(), f.as_tuple(), x])
                }
                "check_dae" => {
                    let f = optional_matrix(&a[3])?;
                    boolean(
                        dae::check_dae(&matrix(&a[1])?, &matrix(&a[2])?, f.as_ref(), &matrix(&a[4])?, &a[5])
                            .map_err(e)?,
                    )
                }
                "matrix_exponential" => dae::matrix_exponential(&matrix(&a[1])?, &a[2]).map_err(e)?.as_tuple(),
                "core_nilpotent_decomposition" => {
                    let (t, c, n, k) = dae::core_nilpotent_decomposition(&matrix(&a[1])?).map_err(e)?;
                    tuple(vec![t.as_tuple(), c.as_tuple(), n.as_tuple(), Basic::int(k as i64)])
                }
                "pde_symmetries" => tuple(
                    pde::pde_symmetries(
                        &a[1],
                        &a[2],
                        a[3].to_string().parse().unwrap_or(2),
                        &[],
                        a[4].to_string() == "yes",
                    )
                    .map_err(e)?
                    .into_iter()
                    .map(|s| tuple(vec![tuple(s.xi.clone()), tuple(s.eta.clone())]))
                    .collect(),
                ),
                "pdsolve_lie" => tuple(
                    pde::pdsolve_lie(
                        &a[1],
                        &a[2],
                        None,
                        a[3].to_string().parse().unwrap_or(2),
                        a[4].to_string() == "yes",
                        timeout,
                    )
                    .map_err(e)?,
                ),
                "check_pde_solution" => boolean(pde::check_pde_solution(&a[1], &a[2], &a[3], timeout).map_err(e)?),
                "dsolve_system" => {
                    let b = optional_matrix(&a[3])?;
                    let s = ls::dsolve_system(&matrix(&a[1])?, &a[2], b.as_ref()).map_err(e)?;
                    tuple(vec![
                        s.fundamental.as_tuple(),
                        s.particular.map(|p| p.as_tuple()).unwrap_or_else(none),
                        s.complete.map(boolean).unwrap_or_else(none),
                        // whether it has a cyclic vector reduction
                        boolean(s.reduction.is_some()),
                    ])
                }
                // (Tuple(equations), Tuple(functions)|NONE, special_values, Tuple(Tuple(key, value), ...)|NONE)
                "solve_ode_system" => {
                    let functions = (!is_none(&a[2])).then(|| a[2].args());
                    let conditions: Option<Vec<(Basic, Basic)>> = (!is_none(&a[4])).then(|| {
                        a[4].args()
                            .iter()
                            .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
                            .collect()
                    });
                    let special: bool = a[3].to_string() == "yes";
                    tuple(
                        os::solve_ode_system(a[1].args(), functions, timeout, special, conditions.as_deref())
                            .map_err(e)?
                            .into_iter()
                            .map(tuple)
                            .collect(),
                    )
                }
                // (Tuple(equations), Tuple(family), Tuple(functions)|NONE)
                "check_ode_system" => {
                    let functions = (!is_none(&a[3])).then(|| a[3].args());
                    os::check_ode_system(a[1].args(), a[2].args(), functions)
                        .map_err(e)?
                        .map(boolean)
                        .unwrap_or_else(none)
                }
                // (Tuple(field), Tuple(variables), degree)
                "polynomial_first_integrals" => tuple(
                    os::polynomial_first_integrals(a[1].args(), a[2].args(), a[3].to_string().parse().unwrap_or(2))
                        .map_err(e)?,
                ),
                "dsolve_linear_system" => tuple(
                    ls::dsolve_linear_system(&matrix(&a[1])?, &a[2])
                        .map_err(e)?
                        .iter()
                        .map(|m| m.as_tuple())
                        .collect(),
                ),
                "rational_system_solutions" => tuple(
                    ls::rational_system_solutions(&matrix(&a[1])?, &a[2])
                        .map_err(e)?
                        .iter()
                        .map(|m| m.as_tuple())
                        .collect(),
                ),
                "hyperexponential_system_solutions" => tuple(
                    ls::hyperexponential_system_solutions(&matrix(&a[1])?, &a[2])
                        .map_err(e)?
                        .iter()
                        .map(|m| m.as_tuple())
                        .collect(),
                ),
                "system_to_scalar" => {
                    let (l, m) = ls::system_to_scalar(&matrix(&a[1])?, &a[2]).map_err(e)?;
                    tuple(vec![tuple(l.coefficients.clone()), m.as_tuple()])
                }
                "cyclic_vector" => {
                    let (v, l) = ls::cyclic_vector(&matrix(&a[1])?, &a[2]).map_err(e)?;
                    tuple(vec![v.as_tuple(), tuple(l.coefficients.clone())])
                }
                name if crate::pde_calls::NAMES.contains(&name) => crate::pde_calls::call(&a).map_err(e)?,
                _ => ls::rational_integral(&a[1], &a[2]).map_err(e)?,
            }
        }
        "residues" => {
            // (name, f, x, a, b, Tuple(assumptions), half|full) -> Tuple(value, condition) or NONE;
            // the functions of integrals/residues, integrals/contours and integrals/periodic
            // and of integrals/laplace and integrals/summability (the last argument the method)
            // (to_laurent and laurent_coefficient give an expression or NONE, `a` being the
            // symbol z or the power m)
            use sympy_extras_core::integrals::{
                contours as ct, laplace as lp, periodic as pd, principalvalues as pv, residues as rs, summability as sm,
            };
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let assumptions: &[Basic] = a[5].args();
            let half: bool = a[6].to_string() == "half";
            let value = |r: Option<sympy_extras_core::integrals::conditions::ConditionalValue>| match r {
                None => none(),
                Some(c) => Basic::new(Head::Tuple, vec![c.value, c.condition]),
            };
            match a[0].to_string().as_str() {
                "odd_rational" => {
                    use sympy_extras_core::integrals::oddintegrands as odd;
                    value(odd::odd_rational_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "laplace_rules" => value(lp::laplace_rules(&a[1], &a[2], &a[3], assumptions).map_err(e)?),
                "laplace_integral" => value(lp::laplace_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?),
                "real_arguments" => lp::real_arguments(&a[1], assumptions).map_err(e)?,
                "summable_integral" => {
                    value(sm::summable_integral(&a[1], &a[2], &a[3], &a[4], &a[6].to_string(), assumptions).map_err(e)?)
                }
                "oscillatory_tail" => {
                    value(sm::oscillatory_tail(&a[1], &a[2], &a[3], &a[6].to_string(), assumptions).map_err(e)?)
                }
                // (near_the_point, condition, regulator, point, _, _, _) -> condition | NONE
                "near_the_point" => sm::near_the_point(&a[1], &a[2], &a[3]).map_err(e)?.unwrap_or_else(none),
                name @ ("integral_divergence" | "divergences" | "divergence_condition" | "local_divergence") => {
                    // (name, f, x, a, b, Tuple(assumptions), _) -> Tuple(point, side, kind, condition, reason) |
                    // NONE, a Tuple of them, or the condition; local_divergence: (name, f, x, point, direction,
                    // Tuple(assumptions), side)
                    use sympy_extras_core::integrals::divergence as dv;
                    let text = |s: &str| sympy_extras_core::core::Symbol::new(s, &[]).0;
                    let shown = |d: dv::Divergence| {
                        let (side, kind, reason) = (text(&d.side), text(&d.kind), text(&d.reason));
                        Basic::new(Head::Tuple, vec![d.point, side, kind, d.condition, reason])
                    };
                    match name {
                        "integral_divergence" => dv::integral_divergence(&a[1], &a[2], &a[3], &a[4], assumptions)
                            .map_err(e)?
                            .map_or_else(none, shown),
                        "local_divergence" => {
                            dv::local_divergence(&a[1], &a[2], &a[3], &a[6].to_string(), assumptions, &a[4])
                                .map_err(e)?
                                .map_or_else(none, shown)
                        }
                        "divergences" => {
                            let found = dv::divergences(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?;
                            Basic::new(Head::Tuple, found.into_iter().map(shown).collect())
                        }
                        _ => dv::divergence_condition(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?,
                    }
                }
                "to_laurent" => pd::to_laurent(&a[1], &a[2], &a[3]).map_err(e)?.unwrap_or_else(none),
                "laurent_coefficient" => pd::laurent_coefficient(&a[1], &a[2], &a[3])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "mean_value_integral" => value(pd::mean_value_integral(&a[1], &a[2], &a[3], &a[4]).map_err(e)?),
                "rectangular_integral" => value(ct::rectangular_integral(&a[1], &a[2], assumptions).map_err(e)?),
                "sector_integral" => value(ct::sector_integral(&a[1], &a[2]).map_err(e)?),
                "indented_integral" => {
                    value(ct::indented_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "contour_integral" => value(ct::contour_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?),
                "real_line_integral" => value(rs::real_line_integral(&a[1], &a[2], assumptions).map_err(e)?),
                "fourier_integral" => value(rs::fourier_integral(&a[1], &a[2], assumptions, half).map_err(e)?),
                "finite_rational_integral" => {
                    value(rs::finite_rational_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "poles" | "algebraic_poles" => {
                    // the poles of f by the general way or by the norm -> Tuple of Tuple(point, multiplicity)
                    let fraction = rs::rational_function(&a[1], &a[2]).map_err(e)?;
                    let by = if a[0].to_string() == "poles" {
                        rs::poles
                    } else {
                        rs::algebraic_poles
                    };
                    match fraction.map(|f| by(&f.denominator)).transpose().map_err(e)?.flatten() {
                        None => none(),
                        Some(found) => Basic::new(
                            Head::Tuple,
                            found
                                .into_iter()
                                .map(|p| Basic::new(Head::Tuple, vec![p.point, Basic::int(p.multiplicity as i64)]))
                                .collect(),
                        ),
                    }
                }
                "keyhole_integral" => value(rs::keyhole_integral(&a[1], &a[2], assumptions).map_err(e)?),
                "oscillatory_integral" => {
                    value(rs::oscillatory_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "crossing_poles_integral" => {
                    value(rs::crossing_poles_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "crossing_oscillatory_integral" => {
                    value(rs::crossing_oscillatory_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "keyhole_principal_value" => value(pv::keyhole_principal_value(&a[1], &a[2], assumptions).map_err(e)?),
                "cauchy_principal_value" => {
                    value(pv::cauchy_principal_value(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "rational_principal_value" => {
                    value(pv::rational_principal_value(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "fourier_principal_value" => {
                    value(pv::fourier_principal_value(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                "symmetric_principal_value" => {
                    value(pv::symmetric_principal_value(&a[1], &a[2], assumptions).map_err(e)?)
                }
                "subtracted_principal_value" => {
                    value(pv::subtracted_principal_value(&a[1], &a[2], &a[3], &a[4], assumptions, None).map_err(e)?)
                }
                "period_integral" => value(rs::period_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?),
                "partial_period_integral" => {
                    value(rs::partial_period_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?)
                }
                _ => value(rs::residue_integral(&a[1], &a[2], &a[3], &a[4], assumptions).map_err(e)?),
            }
        }
        "logarithmic" => {
            // (by_parts, f, x, Tuple(sample)) | (rational, f, x, logarithms, Tuple(sample)) | (infinity, F, x,
            // Tuple(sample)) | (point, F, x, point, direction, Tuple(sample)) | (power, f, x) | (over_poles, f, x,
            // lower, upper, Tuple(sample)) | (quadratic_radical, ...) -> the expression or NONE; a sample is a Tuple of Tuple(symbol, value) pairs, NONE for none
            use sympy_extras_core::integrals::logarithmic as lg;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let is_none = |b: &Basic| b.to_string() == "NONE";
            let sample = |b: &Basic| -> Option<Vec<(Basic, Basic)>> {
                if is_none(b) {
                    return None;
                }
                Some(
                    b.args()
                        .iter()
                        .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
                        .collect(),
                )
            };
            let found = match a[0].to_string().as_str() {
                "by_parts" => {
                    let s = sample(&a[3]);
                    lg::logarithm_times_rational(&a[1], &a[2], s.as_deref()).map_err(e)?
                }
                "rational" => {
                    let s = sample(&a[4]);
                    let logarithms: bool = matches!(a[3].head(), Head::BooleanTrue);
                    lg::rational_antiderivative(&a[1], &a[2], logarithms, s.as_deref()).map_err(e)?
                }
                "power" => lg::logarithm_power_times_rational(&a[1], &a[2]).map_err(e)?,
                "over_poles" | "quadratic_radical" => {
                    let s = sample(&a[5]);
                    let integral = if a[0].to_string() == "over_poles" {
                        sympy_extras_core::integrals::dilogarithms::logarithm_over_poles
                    } else {
                        sympy_extras_core::integrals::quadraticradicals::quadratic_radical_integral
                    };
                    integral(&a[1], &a[2], &a[3], &a[4], s.as_deref()).map_err(e)?
                }
                "infinity" => {
                    let s = sample(&a[3]);
                    lg::limit_at_infinity(&a[1], &a[2], s.as_deref()).map_err(e)?
                }
                "point" => {
                    let s = sample(&a[5]);
                    lg::limit_at_point(&a[1], &a[2], &a[3], &a[4].to_string(), s.as_deref()).map_err(e)?
                }
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "unknown logarithmic op {}",
                        other
                    )))
                }
            };
            found.unwrap_or_else(none)
        }
        "parameterspace" => {
            // (pole_pairs, f, x, Tuple(gens)) -> Tuple of Tuple(imaginary, real); (exponential_end, end) -> bool;
            // (cuts, f, x, a, b, p) -> Tuple of the cuts of the line, or NONE; (space, f, x, a, b, Tuple(parameters),
            // Tuple(statements)) -> Tuple(Tuple(factors), Tuple of Tuple(Tuple(signs), Tuple(samples), cells)), a
            // sample being the values in the order of the names of the parameters, or NONE
            use sympy_extras_core::integrals::{parameterline as pl, parameterspace as ps};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "pole_pairs" => tuple(
                    pl::pole_pair_polynomials(&a[1], &a[2], a[3].args())
                        .map_err(e)?
                        .into_iter()
                        .map(|(imaginary, real)| tuple(vec![imaginary, real]))
                        .collect(),
                ),
                "exponential_end" => sympy_extras_core::core::logic::boolean(pl::exponential_end(&a[1])),
                "cuts" => match pl::parameter_line(&a[1], &a[2], &a[3], &a[4], &a[5], &[]).map_err(e)? {
                    None => none(),
                    Some(line) => tuple(line.cuts),
                },
                _ => {
                    match ps::parameter_space(&a[1], &a[2], &a[3], &a[4], a[5].args(), a[6].args(), false).map_err(e)? {
                        None => none(),
                        Some(space) => {
                            let mut regions: Vec<Basic> = Vec::new();
                            for region in &space.regions {
                                regions.push(tuple(vec![
                                    tuple(region.signs.iter().map(|sign| Basic::int(i64::from(*sign))).collect()),
                                    tuple(
                                        region
                                            .samples
                                            .iter()
                                            .map(|at| tuple(at.iter().map(|(_, v)| v.clone()).collect()))
                                            .collect(),
                                    ),
                                    Basic::int(region.cells as i64),
                                ]));
                            }
                            tuple(vec![tuple(space.factors.clone()), tuple(regions)])
                        }
                    }
                }
            }
        }
        "elliptickernels" => {
            // (antiderivative, f, x) | (integral, f, x, a, b) | (beta, f, x, a, b) -> the expression or NONE
            use sympy_extras_core::integrals::elliptickernels as ek;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let found = match a[0].to_string().as_str() {
                "antiderivative" => ek::kernel_antiderivative(&a[1], &a[2]).map_err(e)?,
                "integral" => ek::kernel_integral(&a[1], &a[2], &a[3], &a[4]).map_err(e)?,
                "beta" => ek::beta_weight_integral(&a[1], &a[2], &a[3], &a[4]).map_err(e)?,
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "unknown elliptickernels op {}",
                        other
                    )))
                }
            };
            found.unwrap_or_else(none)
        }
        "definite" => {
            // (verify, value, f, x, a, b, Tuple(assumptions), samples, Tuple(inside)) -> True | False | NONE;
            // (quadrature, f, x, a, b, Tuple(inside)) -> Tuple(re, im) as rationals of the floats, or NONE;
            // (converges, f, x, a, b, Tuple(assumptions)) -> bool; (crossings, g, t) -> Tuple;
            // (regions, value, Tuple(parameters)) -> Tuple
            use sympy_extras_core::integrals::definite as df;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let truth = |b: bool| {
                if b {
                    Basic::atom(Head::BooleanTrue)
                } else {
                    Basic::atom(Head::BooleanFalse)
                }
            };
            let truth_of = |b: &Basic| matches!(b.head(), Head::BooleanTrue);
            let float = |v: f64| -> Basic {
                match sympy_extras_core::numbers::Rat::try_from(v) {
                    Ok(r) => Basic::from_rational(r),
                    Err(_) => sympy_extras_core::core::Symbol::new("NONE", &[]).0,
                }
            };
            match a[0].to_string().as_str() {
                "verify" => {
                    let samples: usize = a[7].to_string().parse().unwrap_or(2);
                    match df::verify_numerically(&a[1], &a[2], &a[3], &a[4], &a[5], a[6].args(), samples, a[8].args())
                        .map_err(e)?
                    {
                        None => none(),
                        Some(v) => truth(v),
                    }
                }
                "quadrature" => match df::quadrature(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                    None => none(),
                    Some((re, im)) => tuple(vec![float(re), float(im)]),
                },
                "converges" => truth(df::quadrature_converges(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)?),
                // (kinks, f, x, lo, hi) -> Tuple of the points found
                "kinks" => {
                    use sympy_extras_core::core::evalf::{numeric_value, parts};
                    let end = |e: &Basic| {
                        numeric_value(e, 103)
                            .map(|v| parts(&v).0)
                            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("a number is expected"))
                    };
                    let kinks = df::numeric_kinks(&a[1], &a[2], &end(&a[3])?, &end(&a[4])?).map_err(e)?;
                    tuple(kinks.iter().map(|k| float(k.to_f64().value())).collect())
                }
                "crossings" => tuple(df::axis_crossings(&a[1], &a[2]).map_err(e)?),
                // (entire_in, e, x); (pole_of_an_entire_quotient, f, x, Tuple(points), simple) -> True | False
                "entire_in" => truth(df::entire_in(&a[1], &a[2])),
                "pole_of_an_entire_quotient" => {
                    truth(df::pole_of_an_entire_quotient(&a[1], &a[2], a[3].args(), truth_of(&a[4])).map_err(e)?)
                }
                // (frequency, argument, x) -> the frequency at infinity as a rational of the float, or NONE
                "frequency" => match df::asymptotic_frequency(&a[1], &a[2]).map_err(e)? {
                    None => none(),
                    Some(k) => float(k.to_f64().value()),
                },
                "integral" => {
                    // (integral, f, x, a, b, Tuple(assumptions), Tuple(options as symbols)):
                    // options among piecewise|none, recognize, principal_value, finite_part,
                    // regularize, no_special_values, series
                    let flags: Vec<String> = a[6].args().iter().map(|s| s.to_string()).collect();
                    let has = |name: &str| flags.iter().any(|f| f == name);
                    let options = df::Options {
                        piecewise: !has("none"),
                        recognize: has("recognize"),
                        principal_value: has("principal_value"),
                        finite_part: has("finite_part"),
                        regularize: has("regularize"),
                        special_values: !has("no_special_values"),
                        series: has("series"),
                        numeric: has("numeric"),
                        summability: a[6]
                            .args()
                            .iter()
                            .find_map(|s| s.to_string().strip_prefix("summability=").map(|m| m.to_string())),
                        ..df::Options::default()
                    };
                    df::definite_integral(&a[1], &a[2], &a[3], &a[4], a[5].args(), &options).map_err(e)?
                }
                // (plain, name, args...): plain parameters and ends (integrals/plainparameters, integrals/segments)
                "plain" => crate::core_extra::plain_integrals(&a[1..])?,
                // (set_integral, f, x, domain, Tuple(assumptions)) -> the integral over a set of real numbers
                "set_integral" => df::set_integral(&a[1], &a[2], &a[3], a[4].args()).map_err(e)?,
                // (absolute_value_orders, f, x, a, b, Tuple(assumptions)) -> Tuple(value, condition) or NONE
                "absolute_value_orders" => {
                    match df::absolute_value_orders(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                        None => none(),
                        Some(c) => tuple(vec![c.value, c.condition]),
                    }
                }
                "conditional" => {
                    // (conditional, f, x, a, b, Tuple(assumptions)) -> Tuple(value, condition) or NONE
                    match df::conditional_integral(&a[1], &a[2], &a[3], &a[4], a[5].args(), false, false, false)
                        .map_err(e)?
                    {
                        None => none(),
                        Some(c) => tuple(vec![c.value, c.condition]),
                    }
                }
                "helper" => {
                    // (helper, name, args...): the module-level helpers of the integrator
                    let b: &[Basic] = &a[2..];
                    let opt = |r: Option<Basic>| r.unwrap_or_else(none);
                    let ints = |v: Vec<(Basic, i32)>| {
                        tuple(
                            v.into_iter()
                                .map(|(c, p)| tuple(vec![c, Basic::int(p as i64)]))
                                .collect(),
                        )
                    };
                    let n = |x: &Basic| -> i64 { x.to_string().parse().unwrap_or(0) };
                    let integrator = |facts: &[Basic]| df::Integrator::new(facts, true, false, false, false, true);
                    match a[1].to_string().as_str() {
                        "exponential" => {
                            match df::exponentials::exponential_form(&b[0], &b[1], &b[2], &b[3], &b[4]).map_err(e)? {
                                None => none(),
                                Some(form) => tuple(form),
                            }
                        }
                        // (f, x, a, b, Tuple(assumptions)) -> the infinity to which the integral diverges
                        "exponential_divergence" => opt(integrator(b[4].args())
                            .exponential_divergence(&b[0], &b[1], &b[2], &b[3])
                            .map_err(e)?
                            .map(|found| found.value)),
                        "one_radical_form" => truth(
                            integrator(b[4].args())
                                .has_one_radical_form(&b[0], &b[1], &b[2], &b[3])
                                .map_err(e)?,
                        ),
                        // (f, formula, Tuple(names), Tuple(assumptions)) -> bool
                        "region_diverges" => truth(
                            sympy_extras_core::integrals::regions::diverges_exponentially(
                                &b[0],
                                &b[1],
                                b[2].args(),
                                b[3].args(),
                            )
                            .map_err(e)?,
                        ),
                        "tightest" => df::exponentials::tightest(&b[0]).map_err(e)?,
                        "vanishing" => tuple(
                            df::exponentials::vanishing_values(&b[0], &b[1])
                                .map_err(e)?
                                .into_iter()
                                .map(|(p, v)| tuple(vec![p, v]))
                                .collect(),
                        ),
                        "positions" => ints(df::positions(&b[0], &b[1], &b[2], truth_of(&b[3])).map_err(e)?),
                        "merged" => df::merged_disjunction(&b[0]).map_err(e)?,
                        "strict" => df::strict_where_undefined(&b[0], &b[1]).map_err(e)?,
                        "odd_roots" => df::real_odd_roots(&b[0]).map_err(e)?,
                        "nowhere" => truth(df::holds_nowhere(&b[0], b[1].args(), b[2].args()).map_err(e)?),
                        "outside" => {
                            truth(df::holds_outside(&b[0], &b[1], &b[2], &b[3], &b[4], &b[5], b[6].args()).map_err(e)?)
                        }
                        "real_for_real" => truth(df::real_for_real_parameters(&b[0]).map_err(e)?),
                        "complex_for_real" => truth(df::complex_for_real_parameters(&b[0]).map_err(e)?),
                        "arcsine" => df::arcsine_substitution(&b[0], &b[1], &b[2]).map_err(e)?,
                        "factored" => match df::factored(&b[0], &b[1]).map_err(e)? {
                            None => none(),
                            Some((c, fs, sq)) => tuple(vec![
                                c,
                                tuple(fs.into_iter().map(|(f, m)| tuple(vec![f, m])).collect()),
                                truth(sq),
                            ]),
                        },
                        "squares" => df::trigonometric_squares(&b[0]).map_err(e)?,
                        "combined" => df::combined_exponentials(&b[0], b.get(1)).map_err(e)?,
                        "sums_to_products" => df::sums_to_products(&b[0], &b[1]).map_err(e)?,
                        "forms" => tuple(df::forms(&b[0], &b[1], b[2].args()).map_err(e)?),
                        "generator" => opt(df::exponential_generator(&b[0], &b[1], truth_of(&b[2])).map_err(e)?),
                        "trig_zeros" => opt(df::trigonometric_zeros(&b[0], &b[1], &b[2], &b[3])
                            .map_err(e)?
                            .map(tuple)),
                        "singular" => opt(df::singular_points(&b[0], &b[1], &b[2], &b[3]).map_err(e)?.map(tuple)),
                        "candidates" => opt(df::candidate_points(&b[0], &b[1], &b[2], &b[3]).map_err(e)?.map(tuple)),
                        "flattened" => df::flattened_powers(&b[0], &b[1], &b[2], &b[3]).map_err(e)?,
                        "algebraic" => truth(df::algebraic(&b[0], &b[1]).map_err(e)?),
                        "radical_base" => opt(df::radical_base(&b[0], &b[1])
                            .map_err(e)?
                            .map(|(q, k)| tuple(vec![q, Basic::int(k)]))),
                        "denest" => df::denest(&b[0], b[1].args()).map_err(e)?,
                        "signed_nodes" => tuple(df::signed_nodes(&b[0], &b[1])),
                        "log_inside" => truth(df::logarithm_inside(&b[0], &b[1]).map_err(e)?),
                        "zeta_one" => df::zeta_about_one(&b[0], &b[1]).map_err(e)?,
                        "finite_at" => truth(df::finite_at(&b[0], &b[1], &b[2]).map_err(e)?),
                        // (f, x, end, side): the side plus or minus
                        "rational_pole" | "divergence_at" => {
                            let side: &str = if b[3].to_string() == "plus" { "+" } else { "-" };
                            opt(if a[1].to_string() == "rational_pole" {
                                df::rational_pole_divergence(&b[0], &b[1], &b[2], side).map_err(e)?
                            } else {
                                integrator(&[]).divergence_at(&b[0], &b[1], &b[2], side).map_err(e)?
                            })
                        }
                        "powers_of_zero" => {
                            let (value, condition) = df::powers_of_zero(&b[0]).map_err(e)?;
                            tuple(vec![value, condition])
                        }
                        // (F, f, x, a, b) -> Tuple(value, condition) | NONE
                        "evaluated_antiderivative" => {
                            match integrator(&[])
                                .evaluated_antiderivative(&b[0], &b[1], &b[2], &b[3], &b[4])
                                .map_err(e)?
                            {
                                None => none(),
                                Some(found) => tuple(vec![found.value, found.condition]),
                            }
                        }
                        "powers_of_logs" => df::powers_of_logarithms(&b[0], &b[1]).map_err(e)?,
                        "log_powers_only" => truth(df::log_powers_only(&b[0], &b[1]).map_err(e)?),
                        "hermite" => df::hermite_as_kummer(&b[0], b[1].args()).map_err(e)?,
                        "quarter" => opt(df::quarter(&b[0]).map_err(e)?.map(Basic::int)),
                        "tangent" => df::tangent_of(&b[0]).map_err(e)?,
                        "endpoint" => opt(df::endpoint(&b[0], &b[1], &b[2], &b[3].to_string()).map_err(e)?),
                        "from_integrate" => match df::from_integrate(&b[0], &b[1]) {
                            None => none(),
                            Some(c) => tuple(vec![c.value, c.condition]),
                        },
                        "even" => truth(df::even(&b[0])),
                        "folded_at_one" => opt(df::folded_at_one(&b[0], &b[1], &b[2]).map_err(e)?),
                        "logarithms_of_powers" => df::logarithms_of_powers(&b[0], &b[1]).map_err(e)?,
                        "searched_in_vain" => {
                            match df::searched_in_vain_steps(&b[0], &b[1], &b[2], &b[3], &b[4], &b[5]).map_err(e)? {
                                // (f, x, a, b, other, known) -> (empty, found, Tuple(searched), f, other, other in the
                                // set, other with its known antiderivative)
                                None => none(),
                                Some((empty, found, searched, steps)) => {
                                    let mut items: Vec<Basic> = vec![truth(empty), truth(found), tuple(searched)];
                                    items.extend(steps.iter().map(|s| truth(*s)));
                                    tuple(items)
                                }
                            }
                        }
                        // (Tuple(conditions), Tuple(assumptions)); (value, Tuple(assumptions))
                        "covers_the_line" => match df::covers_the_line(b[0].args(), b[1].args()).map_err(e)? {
                            None => none(),
                            Some(v) => truth(v),
                        },
                        "exhausted_by_points" => df::exhausted_by_points(&b[0], b[1].args()).map_err(e)?,
                        "line_diverges" => match df::line_diverges(&b[0], &b[1], &b[2], &b[3]).map_err(e)? {
                            // (f, x, a, b) -> _parameter_cases(...).diverges_everywhere()
                            None => none(),
                            Some(v) => truth(v),
                        },
                        "walls_diverge" => match df::walls_diverge(&b[0], &b[1], &b[2], &b[3]).map_err(e)? {
                            // (f, x, a, b) -> Tuple of Tuple(Tuple(*signs), _diverges_on(...))
                            None => none(),
                            Some(cells) => tuple(
                                cells
                                    .into_iter()
                                    .map(|(signs, v)| {
                                        let signs: Vec<Basic> =
                                            signs.iter().map(|sign| Basic::int(i64::from(*sign))).collect();
                                        tuple(vec![tuple(signs), truth(v)])
                                    })
                                    .collect(),
                            ),
                        },
                        "line_methods" => match df::line_methods(&b[0], &b[1], &b[2], &b[3], b[4].args()).map_err(e)? {
                            // (legendre_first, number of binomial cubics, half powers)
                            None => none(),
                            Some(m) => tuple(vec![
                                truth(m.legendre_first),
                                Basic::int(m.binomial_cubics as i64),
                                truth(m.half_powers),
                            ]),
                        },
                        _ => {
                            let _ = n;
                            return Err(e(sympy_extras_core::error::not_ported("unknown helper")));
                        }
                    }
                }
                _ => tuple(df::branch_regions(&a[1], a[2].args()).map_err(e)?),
            }
        }
        "validated" => {
            // (f, x, a, b, digits) -> Tuple(midpoint, radius) of the enclosure, or NONE
            use sympy_extras_core::integrals::validated as vd;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let digits: usize = a[4].to_string().parse().unwrap_or(15);
            match vd::validated_integral(&a[0], &a[1], &a[2], &a[3], digits).map_err(e)? {
                None => none(),
                Some((mid, radius)) => {
                    // the exact values of the two floats
                    let exact = |v: Basic| v.exact_value().cloned().map_or(v, Basic::from_rational);
                    Basic::new(Head::Tuple, vec![exact(mid), exact(radius)])
                }
            }
        }
        "validated_floats" => {
            // (f, x, a, b, digits) -> Tuple(value, error) as floats, or NONE (validated_integral)
            let digits: usize = a[4].to_string().parse().unwrap_or(15);
            match sympy_extras_core::integrals::validated::validated_integral(&a[0], &a[1], &a[2], &a[3], digits)
                .map_err(e)?
            {
                None => sympy_extras_core::core::Symbol::new("NONE", &[]).0,
                Some((value, error)) => Basic::new(Head::Tuple, vec![value, error]),
            }
        }
        "number_of" => {
            // the conversions of a numerical expression: (int | floor, e), (round, e[, places]), (comp, z1, z2[, tol])
            use sympy_extras_core::core::evalf as ev;
            match a[0].to_string().as_str() {
                "int" => Basic::integer(ev::to_int(&a[1]).map_err(e)?),
                "floor" => Basic::integer(ev::to_floor(&a[1]).map_err(e)?),
                "round" => ev::round_places(&a[1], a.get(2).and_then(|n| n.to_string().parse().ok())).map_err(e)?,
                "comp" => sympy_extras_core::core::logic::boolean(ev::comp(&a[1], &a[2], a.get(3)).map_err(e)?),
                other => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown op {}", other))),
            }
        }
        "jn_zeros" => {
            // (n, k, dps) -> Tuple of floats
            let small = |b: &Basic| -> PyResult<i64> {
                b.to_string()
                    .parse()
                    .map_err(|_| pyo3::exceptions::PyValueError::new_err("an integer is expected"))
            };
            let zeros =
                sympy_extras_core::functions::special::bessel::jn_zeros(small(&a[0])?, small(&a[1])?, small(&a[2])?);
            Basic::new(Head::Tuple, zeros.map_err(e)?)
        }
        "chain_numerical_solutions" => {
            // (Tuple(equations), Tuple(symbols), digits) -> for each chain the Tuple of its points, each a Tuple of
            // Tuple(symbol, value)
            let digits: usize = a[2].to_string().parse().unwrap_or(15);
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let chains = sympy_extras_core::polys::regularchains::regularchain::triangularize(
                a[0].args(),
                a[1].args(),
                &[],
                false,
            )
            .map_err(e)?;
            let mut out: Vec<Basic> = Vec::new();
            for c in chains {
                let points = c.numerical_solutions(digits).map_err(e)?;
                out.push(tuple(
                    points
                        .into_iter()
                        .map(|p| tuple(p.into_iter().map(|(s, v)| tuple(vec![s, v])).collect()))
                        .collect(),
                ));
            }
            tuple(out)
        }
        "asymptotic" => {
            // (integral, f, x, a, b, t, order, uniform); (watson, phi, x, t, order); (laplace, phi, h, x, a, b, t, order);
            // (stationary | uniform, phi, h, x, a, b, t, kind); (steepest, phi, h, x, t);
            // (stationary_points, h, x, a, b, Tuple(assumptions));
            // (exponential_part | oscillatory_part, f, x, t) -> Tuple; NONE for None
            use sympy_extras_core::integrals::asymptotic as asy;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let sym = |s: &str| sympy_extras_core::core::Symbol::new(s, &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let n = |b: &Basic| -> i64 { b.to_string().parse().unwrap_or(1) };
            let opt = |r: Option<Basic>| r.unwrap_or_else(none);
            match a[0].to_string().as_str() {
                "integral" => opt(asy::asymptotic_integral(
                    &a[1],
                    &a[2],
                    &a[3],
                    &a[4],
                    &a[5],
                    n(&a[6]),
                    &[],
                    a[7].to_string() == "True",
                )
                .map_err(e)?),
                "watson" => opt(asy::watson_lemma(&a[1], &a[2], &a[3], n(&a[4]) as usize).map_err(e)?),
                "laplace" => {
                    opt(asy::laplace_method(&a[1], &a[2], &a[3], &a[4], &a[5], &a[6], n(&a[7]), &[]).map_err(e)?)
                }
                "stationary" => {
                    opt(
                        asy::stationary_phase(&a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7].to_string(), &[])
                            .map_err(e)?,
                    )
                }
                "uniform" => {
                    opt(
                        asy::uniform_expansion(&a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7].to_string(), &[])
                            .map_err(e)?,
                    )
                }
                "steepest" => opt(asy::steepest_descent(&a[1], &a[2], &a[3], &a[4], &[]).map_err(e)?),
                "stationary_points" => {
                    // (stationary_points, h, x, a, b, Tuple(assumptions)) -> Tuple or NONE
                    match asy::stationary_points(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                        Some(points) => tuple(points),
                        None => none(),
                    }
                }
                "exponential_part" => match asy::exponential_part(&a[1], &a[2], &a[3]).map_err(e)? {
                    Some((p, h)) => tuple(vec![p, h]),
                    None => none(),
                },
                _ => match asy::oscillatory_part(&a[1], &a[2], &a[3]).map_err(e)? {
                    Some((p, h, k)) => tuple(vec![p, h, sym(k)]),
                    None => none(),
                },
            }
        }
        "antiderivative" => {
            // (integral | pv | fp, f, x, a, b) -> the value or NONE; (antiderivative, f, x); (singularities, f, x)
            // (antiderivative, f, x); and (discontinuities, F, x, a, b) -> Tuple or NONE; (shape, f, x) -> Tuple(elementary, quick, by_parts);
            // (select, F, x, a, b); (generic, F, x); (continuous, F, x, p); (limit, F, x, p, dir);
            // (continuous_generic, F, x, p); (cancelled, F, x); (real_logs, F, x); (real_candidates, zeros, x);
            // (finite_part, jump, epsilon); (order_at_infinity, f, x) of integrals.brackets
            use sympy_extras_core::integrals::antiderivative as ad;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let b = sympy_extras_core::core::logic::boolean;
            let value = |r: Option<sympy_extras_core::integrals::conditions::ConditionalValue>| match r {
                Some(c) => c.value,
                None => none(),
            };
            match a[0].to_string().as_str() {
                "integral" => {
                    value(ad::antiderivative_integral(&a[1], &a[2], &a[3], &a[4], &[], false, None, None).map_err(e)?)
                }
                "pv" => value(ad::principal_value_integral(&a[1], &a[2], &a[3], &a[4], &[], None).map_err(e)?),
                "finite_part" => ad::finite_part(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "order_at_infinity" => sympy_extras_core::integrals::brackets::order_at_infinity(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "fp" => value(ad::finite_part_integral(&a[1], &a[2], &a[3], &a[4], &[], None).map_err(e)?),
                "antiderivative" => ad::antiderivative(&a[1], &a[2], &[], false)
                    .map_err(e)?
                    .unwrap_or_else(none),
                "real_candidates" => ad::real_candidates(&a[1], &a[2]).map(tuple).unwrap_or_else(none),
                "at_fixed_parameters" => b(ad::at_fixed_parameters(&a[1], &a[2])),
                // (singularities, f, x[, assumption])
                "singularities" => ad::singularities(&a[1], &a[2], &a[3..], None)
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "discontinuities" => ad::discontinuities(&a[1], &a[2], &a[3], &a[4], &[])
                    .map_err(e)?
                    .map(tuple)
                    .unwrap_or_else(none),
                "shape" => tuple(vec![
                    b(ad::elementary_polynomial(&a[1], &a[2]).map_err(e)?),
                    b(ad::quick_shape(&a[1], &a[2]).map_err(e)?),
                    b(ad::by_parts_shape(&a[1], &a[2]).map_err(e)?),
                ]),
                "arctangent_shape" => b(ad::arctangent_shape(&a[1], &a[2]).map_err(e)?),
                "select" => ad::select_branch(&a[1], &a[2], &a[3], &a[4], &[])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "generic" => ad::generic_antiderivative(&a[1], &a[2]).map_err(e)?,
                "continuous" => b(ad::continuous_at(&a[1], &a[2], &a[3], &[], false).map_err(e)?),
                "continuous_generic" => b(ad::continuous_at(&a[1], &a[2], &a[3], &[], true).map_err(e)?),
                // (limit, F, x, point, direction[, assumption, ...])
                "limit" => ad::one_sided_limit(&a[1], &a[2], &a[3], &a[4].to_string(), &a[5..])
                    .map_err(e)?
                    .unwrap_or_else(none),
                "cancelled" => ad::cancelled_logarithms(&a[1], &a[2]).map_err(e)?,
                // (on_the_real_line, F, x, a, b)
                "on_the_real_line" => ad::on_the_real_line(&a[1], &a[2], &a[3], &a[4]).map_err(e)?,
                "branchcuts" => crate::core_extra::branchcuts(&a[1..])?,
                "symbolic_order" => crate::core_extra::symbolic_order(&a[1..])?,
                _ => ad::real_logarithms(&a[1], &a[2]).map_err(e)?,
            }
        }
        "deltafunctions" => {
            // (integrate, f, x) -> the value or NONE; (expand, d, x); (change_mul, node, x) -> Tuple(delta | NONE, rest | NONE)
            use sympy_extras_core::integrals::deltafunctions as df;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            match a[0].to_string().as_str() {
                "integrate" => df::deltaintegrate(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                "expand" => df::expand_diracdelta(&a[1], &a[2]).map_err(e)?,
                _ => {
                    let (d, r) = df::change_mul(&a[1], &a[2]).map_err(e)?;
                    Basic::new(Head::Tuple, vec![d.unwrap_or_else(none), r.unwrap_or_else(none)])
                }
            }
        }
        "brackets" => {
            // (mellin | ramanujan | brackets, f, x, s) -> Tuple(transform, lower, upper) or NONE;
            // (taylor, f, x) -> Tuple(coefficient, index, period, offset) or NONE;
            // (formal, f, x) -> Tuple(formula, index, start, independent) or NONE
            use sympy_extras_core::integrals::brackets as br;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let transform = |t: Option<sympy_extras_core::integrals::mellin::MellinTransform>| match t {
                Some(t) => tuple(vec![t.transform, t.strip.0, t.strip.1]),
                None => none(),
            };
            match a[0].to_string().as_str() {
                "mellin" => transform(br::mellin_transform_series(&a[1], &a[2], &a[3], &[]).map_err(e)?),
                "ramanujan" => transform(br::ramanujan_master_theorem(&a[1], &a[2], &a[3]).map_err(e)?),
                "brackets" => transform(br::method_of_brackets(&a[1], &a[2], &a[3], &[]).map_err(e)?),
                "taylor" => match br::taylor_coefficient(&a[1], &a[2]).map_err(e)? {
                    Some(c) => tuple(vec![c.coefficient, c.index, Basic::int(c.period), c.offset]),
                    None => none(),
                },
                _ => match br::formal_series_terms(&a[1], &a[2]).map_err(e)? {
                    Some(t) => tuple(vec![t.formula, t.index, t.start, t.independent]),
                    None => none(),
                },
            }
        }
        "indefinite" => {
            // (verified, f, x[, Tuple(assumptions)[, method]]) -> Tuple(F, method) or NONE; (integral, f, x, special_values) -> the value;
            // (check, F, f, x) -> True | False | NONE; (real_form, F, f, x); (conjugate, F, x)
            use sympy_extras_core::integrals::indefinite as ind;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let sym = |s: &str| sympy_extras_core::core::Symbol::new(s, &[]).0;
            match a[0].to_string().as_str() {
                // (cylinder, f, x) -> the antiderivative in Struve functions or NONE
                "cylinder" => {
                    use sympy_extras_core::integrals::cylinderfunctions::cylinder_antiderivative;
                    cylinder_antiderivative(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none)
                }
                // (error_functions, f, x) -> Tuple(F | NONE, whether f is kept as proved to have no antiderivative in
                // elementary functions and error functions)
                "error_functions" => {
                    let found: Basic = ind::error_functions(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none);
                    let excluded: bool = ind::not_erf_elementary(&a[1], &a[2]);
                    Basic::new(
                        Head::Tuple,
                        vec![found, sympy_extras_core::core::logic::boolean(excluded)],
                    )
                }
                "verified" => {
                    let assumptions: &[Basic] = a.get(3).map(|v| v.args()).unwrap_or(&[]);
                    let method: Option<String> = a.get(4).map(|v| v.to_string().replace('_', " "));
                    let methods: Option<Vec<&str>> = method.as_deref().map(|m| vec![m]);
                    match ind::verified_antiderivative(&a[1], &a[2], assumptions, methods.as_deref()).map_err(e)? {
                        Some((v, name)) => Basic::new(Head::Tuple, vec![v, sym(&name.replace(' ', "_"))]),
                        None => none(),
                    }
                }
                "integral" => {
                    let assumptions: &[Basic] = a.get(4).map(|v| v.args()).unwrap_or(&[]);
                    ind::indefinite_integral(&a[1], &a[2], assumptions, a[3].to_string() == "True").map_err(e)?
                }
                // (branch_nodes, f, x, Tuple(assumptions)) -> Tuple(Tuple(node, principal, logarithm), ...)
                "branch_nodes" => {
                    let nodes = ind::branch_nodes(&a[1], &a[2], a[3].args()).map_err(e)?;
                    let triple = |n: ind::BranchNode| Basic::new(Head::Tuple, vec![n.node, n.principal, n.logarithm]);
                    Basic::new(Head::Tuple, nodes.into_iter().map(triple).collect())
                }
                "check" => match ind::is_antiderivative(&a[1], &a[2], &a[3], a.get(4).map(|v| v.args()).unwrap_or(&[]))
                    .map_err(e)?
                {
                    Some(b) => sympy_extras_core::core::logic::boolean(b),
                    None => none(),
                },
                "real_form" => ind::real_form(&a[1], &a[2], &a[3], &[]).map_err(e)?,
                _ => ind::conjugate_logarithms(&a[1], &a[2]).map_err(e)?,
            }
        }
        "meijerint" => {
            // (indefinite, f, x) | (definite, f, x, a, b) | (inversion, f, x, t) -> Tuple(value, cond) or NONE;
            // (antiderivative, f, x) -> the value or NONE; (rewrite, f, x, recursive) -> Tuple(terms, cond) or NONE
            use sympy_extras_core::integrals::meijerint as mj;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let pair = |r: Option<(Basic, Basic)>| r.map(|(v, c)| tuple(vec![v, c])).unwrap_or_else(none);
            match a[0].to_string().as_str() {
                "indefinite" => pair(mj::meijerint_indefinite(&a[1], &a[2]).map_err(e)?),
                "definite" => pair(mj::meijerint_definite(&a[1], &a[2], &a[3], &a[4]).map_err(e)?),
                "half_orders" => mj::elementary_half_orders(&a[1]).map_err(e)?,
                "named_g_functions" => mj::named_g_functions(&a[1]).map_err(e)?,
                "upper_gamma_sums" => mj::upper_gamma_sums(&a[1]).map_err(e)?,
                "inversion" => pair(mj::meijerint_inversion(&a[1], &a[2], &a[3]).map_err(e)?),
                // (definite_generic, f, x, a, b): without the cases of the parameters (cases=False)
                "definite_generic" => pair(mj::meijerint_definite_with(&a[1], &a[2], &a[3], &a[4], false).map_err(e)?),
                name if MEIJER_CALLS.contains(&name) => meijer_call(name, &a[1..]).map_err(e)?,
                // (off_the_circles, F, x, point): the point of the checks, no parameters
                "off_the_circles" => mj::off_the_circles(&a[1], &a[2], &a[3], &[]).map_err(e)?,
                "antiderivative" => mj::meijer_antiderivative(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                // (principal_arguments, e): the polar numbers on the principal sheet as plain numbers
                "principal_arguments" => mj::principal_arguments(&a[1]).map_err(e)?,
                _ => match mj::rewrite_single(&a[1], &a[2], a[3].to_string() == "True").map_err(e)? {
                    None => none(),
                    Some((terms, cond)) => tuple(vec![
                        tuple(terms.into_iter().map(|(c, s, g)| tuple(vec![c, s, g])).collect()),
                        cond,
                    ]),
                },
            }
        }
        "sum_doit" => sympy_extras_core::concrete::summations::sum_doit(&a[0], true).map_err(e)?,
        "product_doit" => sympy_extras_core::concrete::products::product_doit(&a[0], true).map_err(e)?,
        "euler_maclaurin" => {
            // (f, Tuple(i, a, b), m, n, eps) -> Tuple(s, error), or NONE
            use sympy_extras_core::concrete::evalf as ev;
            let count = |b: &Basic| {
                b.as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .unwrap_or(0)
            };
            let limit = a[1].args();
            match ev::euler_maclaurin(
                &a[0],
                &limit[0],
                &limit[1],
                &limit[2],
                count(&a[2]),
                count(&a[3]),
                &a[4],
                true,
            )
            .map_err(e)?
            {
                Some((s, error)) => Basic::new(Head::Tuple, vec![s, error]),
                None => sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0,
            }
        }
        "expand_log" => {
            // (e, deep, force, factor)
            let flag = |b: &Basic| matches!(b.head(), Head::BooleanTrue);
            sympy_extras_core::core::function::expand_log(&a[0], flag(&a[1]), flag(&a[2]), flag(&a[3])).map_err(e)?
        }
        "hyperexpand" => {
            // (f, allow_hyper, rewrite: default | nonrepsmall | nonrep | None, place | NONE)
            use sympy_extras_core::simplify::hyperexpand as hx;
            let rewrite = match a[2].to_string().as_str() {
                "default" => hx::Rewrite::Default,
                "nonrepsmall" => hx::Rewrite::NonRepSmall,
                "nonrep" => hx::Rewrite::NonRep,
                _ => hx::Rewrite::Keep,
            };
            let place: Option<Basic> = if a[3].to_string() == "NONE" {
                None
            } else {
                Some(a[3].clone())
            };
            hx::hyperexpand(&a[0], a[1].to_string() == "True", rewrite, place.as_ref()).map_err(e)?
        }
        "guess" => {
            // (kind, Tuple(terms), max_order | NONE, max_degree | NONE, margin): the polynomials, highest degree first
            use sympy_extras_core::concrete::guess as gs;
            use sympy_extras_core::numbers::{Int, Rat};
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let terms: Vec<Rat> = a[1]
                .args()
                .iter()
                .map(|t| {
                    t.as_rational()
                        .cloned()
                        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("a rational term"))
                })
                .collect::<PyResult<_>>()?;
            let size =
                |b: &Basic| -> Option<usize> { b.as_rational().and_then(|v| usize::try_from(v.numerator()).ok()) };
            let (max_order, max_degree) = (size(&a[2]), size(&a[3]));
            let margin: usize = size(&a[4]).unwrap_or(gs::MARGIN);
            let n_symbol: Basic = if a.len() > 5 {
                a[5].clone()
            } else {
                sympy_extras_core::core::Symbol::new("n", &[]).0
            };
            let polynomial =
                |p: &Vec<Int>| tuple(p.iter().map(|c| Basic::from_rational(Rat::from(c.clone()))).collect());
            let polynomials = |ps: &Vec<Vec<Int>>| tuple(ps.iter().map(polynomial).collect());
            match a[0].to_string().as_str() {
                "recurrence" => gs::guess_recurrence(&terms, max_order, max_degree, margin)
                    .map_err(e)?
                    .map(|g| polynomials(&g.coefficients))
                    .unwrap_or_else(none),
                "differential" => gs::guess_differential_equation(&terms, max_order, max_degree, margin)
                    .map_err(e)?
                    .map(|g| tuple(vec![polynomials(&g.coefficients), polynomial(&g.inhomogeneous)]))
                    .unwrap_or_else(none),
                "algebraic" => gs::guess_algebraic_equation(&terms, max_order, max_degree, margin)
                    .map_err(e)?
                    .map(|g| polynomials(&g.coefficients))
                    .unwrap_or_else(none),
                _ => gs::guess_closed_form(&terms, &n_symbol, max_order, max_degree, margin)
                    .map_err(e)?
                    .unwrap_or_else(none),
            }
        }
        "elliptic" => {
            // ("integral", f, x, a, b, facts) -> Tuple(value, condition) | NONE
            // ("real_roots", P, x, facts) -> Tuple(roots) | NONE; ("radicand", f, x) -> Tuple(R, P, e) | NONE
            // ("legendre", Q, m, s, lower, upper, facts) -> value | NONE
            use sympy_extras_core::integrals::elliptic as el;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match a[0].to_string().as_str() {
                "integral" => match el::elliptic_integral(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                    Some(found) => tuple(vec![found.value, found.condition]),
                    None => none(),
                },
                // ("settled", f, x, a, b, facts) -> whether the value is a SettledValue | NONE
                "settled" => match el::elliptic_integral(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                    Some(found) => sympy_extras_core::core::logic::boolean(found.settled),
                    None => none(),
                },
                // ("indefinite", f, x, facts) -> F | NONE; ("by_parts", f, x, facts) -> F | NONE; ("trigonometric", f, x) -> F | NONE;
                // ("sine_reduction", U, w, m) -> Tuple(first, second, Tuple(Tuple(c, n)...), algebraic) | NONE
                "indefinite" => {
                    use sympy_extras_core::integrals::elliptic_indefinite as ei;
                    let facts: &[Basic] = a.get(3).map(|v| v.args()).unwrap_or(&[]);
                    ei::elliptic_antiderivative(&a[1], &a[2], facts)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "by_parts" => {
                    use sympy_extras_core::integrals::elliptic_indefinite as ei;
                    let facts: &[Basic] = a.get(3).map(|v| v.args()).unwrap_or(&[]);
                    ei::elliptic_by_parts(&a[1], &a[2], facts)
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "trigonometric" => {
                    use sympy_extras_core::integrals::elliptic_trigonometric as et;
                    et::trigonometric_elliptic_antiderivative(&a[1], &a[2])
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
                "sine_reduction" => {
                    use sympy_extras_core::integrals::elliptic_trigonometric as et;
                    match et::sine_reduction(&a[1], &a[2], &a[3]).map_err(e)? {
                        Some(found) => {
                            let third = found.third.into_iter();
                            let pairs = third.map(|t| tuple(vec![t.coefficient, t.characteristic])).collect();
                            tuple(vec![found.first, found.second, tuple(pairs), found.algebraic])
                        }
                        None => none(),
                    }
                }
                "real_roots" => match el::real_roots(&a[1], &a[2], a[3].args()).map_err(e)? {
                    Some(found) => tuple(found),
                    None => none(),
                },
                "radicand" => match el::radicand(&a[1], &a[2]).map_err(e)? {
                    Some((r, p, x)) => tuple(vec![r, p, x]),
                    None => none(),
                },
                // ("sine", f, x, a, b, facts) -> Tuple(value, condition) | NONE
                "sine" => match el::sine_substitution(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                    Some(found) => tuple(vec![found.value, found.condition]),
                    None => none(),
                },
                // ("cosine", f, x, a, b, facts) -> Tuple(h, u, lower, upper) | NONE
                "cube_root" => match el::quadratic_cube_root(&a[1]).map_err(e)? {
                    None => none(),
                    Some(root) => root,
                },
                "cosine" => match el::cosine_substitution(&a[1], &a[2], &a[3], &a[4], a[5].args()).map_err(e)? {
                    Some((h, u, lower, upper)) => tuple(vec![h, u, lower, upper]),
                    None => none(),
                },
                _ => {
                    let reduction = el::Reduction {
                        q: a[1].clone(),
                        m: a[2].clone(),
                        s: a[3].clone(),
                        lower: a[4].clone(),
                        upper: a[5].clone(),
                    };
                    el::legendre_reduction(&reduction, a[6].args())
                        .map_err(e)?
                        .unwrap_or_else(none)
                }
            }
        }
        "ellipticfractions" => {
            // the typed fields of the constants of the elliptic reduction:
            // (op, exprs, variables, squares, algebraic, ...) with squares a
            // Tuple of Tuple(A, N) and algebraic Tuple() or Tuple(r, *minimal)
            // ("partial_fractions", ..., candidates, Q) -> Tuple(polynomial, poles, failed) | NONE
            // ("normal", ..., e) -> the reduced form
            // ("pole_reduction", ..., W, alpha, beta, k) -> Tuple(leading, rest) | NONE
            // ("cosine_parts", ..., G, t, points) -> Tuple(even, odd, poles, failed, mirrors) | NONE
            // ("signature", exprs, variables, squares) -> Tuple(symbols sorted, constants)
            // ("poles_of", ..., R, x) -> Tuple(poles) | NONE
            // ("sign", e, parameter, lower | NONE, upper | NONE, squares, collect) -> Tuple(sign | NONE, points)
            // ("region_sign", e, parameter, lower, upper, squares) -> Tuple(sign | NONE, points); the ends and points
            // are real algebraic numbers: NONE (infinity), a rational number q or Tuple(q, n) for the real root q**(1/n)
            // as an end, the symbol named by its repr as a point
            // ("real_roots", Tuple(Tuple(coefficients)...), lower, upper) -> points
            // ("rational_between", lower, upper) -> a rational number
            // ("reduced", exprs, variables, squares, algebraic, e) -> the reduced form over several parameters
            // ("decompose", numerator, denominator, roots) over QQ -> Tuple(polynomial, poles)
            use sympy_extras_core::integrals::ellipticfractions as ef;
            use sympy_extras_core::numbers::Rat;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let truth = |b: bool| if b { lg::true_() } else { lg::false_() };
            let rational = |b: &Basic| -> PyResult<Rat> {
                b.as_rational()
                    .cloned()
                    .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("not a rational number: {}", b)))
            };
            let rationals = |b: &Basic| -> PyResult<Vec<Rat>> { b.args().iter().map(rational).collect() };
            let pairs = |b: &Basic| -> Vec<(Basic, Basic)> {
                b.args()
                    .iter()
                    .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                    .collect()
            };
            let small = |b: &Basic| -> i64 {
                b.as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .unwrap_or(0)
            };
            let kind: String = a[0].to_string();
            use sympy_extras_core::polys::numberfields::qqbar::Algebraic;
            let algebraic_end = |b: &Basic| -> PyResult<ef::Bound> {
                if *b == none() {
                    return Ok(None);
                }
                if b.args().len() == 2 && b.as_rational().is_none() {
                    let radicand: Algebraic = Algebraic::from_rational(&rational(&b.args()[0])?);
                    return radicand.nth_root(small(&b.args()[1]) as usize).map(Some).map_err(e);
                }
                Ok(Some(Algebraic::from_rational(&rational(b)?)))
            };
            let shown = |points: &[Algebraic]| -> PyResult<Basic> {
                let texts: Vec<Basic> = points
                    .iter()
                    .map(|point| Ok(sympy_extras_core::core::Symbol::new(&point.repr().map_err(e)?, &[]).0))
                    .collect::<PyResult<_>>()?;
                Ok(tuple(texts))
            };
            match kind.as_str() {
                "region_sign" => {
                    let (lower, upper) = (algebraic_end(&a[3])?, algebraic_end(&a[4])?);
                    let found = ef::region_sign(&a[1], &a[2], &lower, &upper, &pairs(&a[5])).map_err(e)?;
                    tuple(vec![
                        found.sign.map(Basic::int).unwrap_or_else(none),
                        shown(&found.points)?,
                    ])
                }
                "real_roots" => {
                    let polynomials: Vec<Vec<Rat>> = a[1].args().iter().map(rationals).collect::<PyResult<_>>()?;
                    let (lower, upper) = (algebraic_end(&a[2])?, algebraic_end(&a[3])?);
                    shown(&ef::real_roots_between(&polynomials, &lower, &upper).map_err(e)?)?
                }
                "rational_between" => {
                    let (lower, upper) = (algebraic_end(&a[1])?, algebraic_end(&a[2])?);
                    Basic::from_rational(ef::rational_between(&lower, &upper).map_err(e)?)
                }
                "sign" => {
                    let bound = |b: &Basic| -> PyResult<Option<Rat>> {
                        if *b == none() {
                            Ok(None)
                        } else {
                            rational(b).map(Some)
                        }
                    };
                    let (lower, upper) = (bound(&a[3])?, bound(&a[4])?);
                    let mut points: Vec<Basic> = Vec::new();
                    let collect: bool = lg::truth(&a[6]) == Some(true);
                    let sign = ef::sign_on_interval(
                        &a[1],
                        &a[2],
                        lower.as_ref(),
                        upper.as_ref(),
                        &pairs(&a[5]),
                        if collect { Some(&mut points) } else { None },
                    )
                    .map_err(e)?;
                    tuple(vec![sign.map(Basic::int).unwrap_or_else(none), tuple(points)])
                }
                "signature" => {
                    let found = ef::constant_signature(a[1].args(), a[2].args(), &pairs(&a[3])).map_err(e)?;
                    let mut symbols: Vec<Basic> = found.symbols.into_iter().collect();
                    symbols.sort_by_key(|symbol| symbol.to_string());
                    tuple(vec![tuple(symbols), tuple(found.constants)])
                }
                "decompose" => {
                    use sympy_extras_core::polys::domains::rationalfield::QQ;
                    let roots: Vec<ef::Root<Rat>> = a[3]
                        .args()
                        .iter()
                        .map(|p| {
                            Ok(ef::Root {
                                point: rational(&p.args()[0])?,
                                multiplicity: small(&p.args()[1]) as usize,
                            })
                        })
                        .collect::<PyResult<_>>()?;
                    let found = ef::decompose(&QQ, &rationals(&a[1])?, &rationals(&a[2])?, &roots).map_err(e)?;
                    let as_tuple = |v: &[Rat]| tuple(v.iter().map(|q| Basic::from_rational(q.clone())).collect());
                    let poles: Vec<Basic> = found
                        .poles
                        .iter()
                        .map(|p| tuple(vec![Basic::from_rational(p.point.clone()), as_tuple(&p.numerators)]))
                        .collect();
                    tuple(vec![as_tuple(&found.polynomial), tuple(poles)])
                }
                _ => {
                    let algebraic: Option<ef::AlgebraicRoot> = if a[4].args().is_empty() {
                        None
                    } else {
                        Some(ef::AlgebraicRoot {
                            symbol: a[4].args()[0].clone(),
                            minimal: a[4].args()[1..].iter().map(rational).collect::<PyResult<_>>()?,
                        })
                    };
                    let field = ef::constant_field(
                        a[1].args(),
                        a[2].args(),
                        &pairs(&a[3]),
                        algebraic.as_ref(),
                        kind == "reduced",
                    )
                    .map_err(e)?;
                    match kind.as_str() {
                        "partial_fractions" => {
                            field.add_candidates(a[5].args()).map_err(e)?;
                            match field.partial_fractions(&a[6]).map_err(e)? {
                                Some(parts) => {
                                    let polynomial: Vec<Basic> = parts
                                        .polynomial
                                        .iter()
                                        .map(|(j, c)| tuple(vec![Basic::int(*j), c.clone()]))
                                        .collect();
                                    let poles: Vec<Basic> = parts
                                        .poles
                                        .iter()
                                        .map(|p| {
                                            let powers: Vec<Basic> = p
                                                .powers
                                                .iter()
                                                .map(|(k, c)| tuple(vec![Basic::int(*k), c.clone()]))
                                                .collect();
                                            tuple(vec![p.alpha.clone(), p.beta.clone(), tuple(powers)])
                                        })
                                        .collect();
                                    tuple(vec![tuple(polynomial), tuple(poles), truth(field.failed())])
                                }
                                None => tuple(vec![none(), truth(field.failed())]),
                            }
                        }
                        "normal" | "reduced" => field.normal(&a[5]).map_err(e)?,
                        "pole_reduction" => match field.pole_reduction(&a[5], &a[6], &a[7], small(&a[8])).map_err(e)? {
                            Some(found) => tuple(vec![found.leading, found.rest]),
                            None => none(),
                        },
                        "cosine_parts" => match field.cosine_parts(&a[5], &a[6], a[7].args()).map_err(e)? {
                            Some(parts) => {
                                let mirrors: Vec<Basic> = parts
                                    .mirrors
                                    .iter()
                                    .map(|mirror| tuple(vec![mirror.point.clone(), mirror.tau.clone()]))
                                    .collect();
                                tuple(vec![
                                    parts.even,
                                    parts.odd,
                                    tuple(parts.poles),
                                    truth(field.failed()),
                                    tuple(mirrors),
                                ])
                            }
                            None => none(),
                        },
                        "poles_of" => match field.poles_of(&a[5], &a[6]).map_err(e)? {
                            Some(poles) => tuple(poles),
                            None => none(),
                        },
                        _ => {
                            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                                "unknown ellipticfractions op {}",
                                kind
                            )))
                        }
                    }
                }
            }
        }
        "heurisch" => {
            // ("antiderivative", f, x, hints, degree_offset, retries) | ("cases", f, x[, erf_excluded]): the
            // antiderivative or NONE
            use sympy_extras_core::integrals::heurisch as hr;
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            let int_of = |b: &Basic| {
                b.as_rational()
                    .and_then(|v| i64::try_from(v.numerator()).ok())
                    .unwrap_or(0)
            };
            let found = if a[0].to_string() == "cases" {
                let excluded: bool = matches!(a.get(3).map(|b| b.head()), Some(Head::BooleanTrue));
                hr::heurisch_cases(&a[1], &a[2], excluded).map_err(e)?
            } else {
                hr::heurisch_antiderivative(&a[1], &a[2], a[3].args(), int_of(&a[4]), int_of(&a[5]), false)
                    .map_err(e)?
            };
            found.unwrap_or_else(none)
        }
        "gammasimp" | "combsimp" => {
            use sympy_extras_core::simplify::gammasimp as gs;
            if name == "gammasimp" {
                gs::gammasimp(&a[0]).map_err(e)?
            } else {
                gs::combsimp(&a[0]).map_err(e)?
            }
        }
        "rewrite" => {
            // e, Symbol(target name), piecewise (0 or 1), sample nodes of the patterns
            use sympy_extras_core::core::rewriting::{rewrite, RewriteHints};
            if a.len() < 3 {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            let mut patterns: Vec<Function> = Vec::new();
            for node in &a[3..] {
                match node.head() {
                    Head::Function(f) => patterns.push(*f),
                    _ => return Err(pyo3::exceptions::PyTypeError::new_err("a pattern is a function node")),
                }
            }
            let hints = RewriteHints {
                piecewise: a[2] != Basic::zero(),
            };
            rewrite(&a[0], &patterns, &a[1].to_string(), &hints).map_err(e)?
        }
        "order_integral" | "crootof_minpoly" => {
            // the integral of an order term; the minimal polynomial of an exact algebraic number (NONE without)
            let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
            if a.len() < 2 && name == "order_integral" || a.is_empty() {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments"));
            }
            if name == "order_integral" {
                sympy_extras_core::integrals::indefinite::order_integral(&a[0], &a[1])
                    .map_err(e)?
                    .unwrap_or_else(none)
            } else {
                match sympy_extras_core::polys::complexrootof::exact_algebraic(&a[0]).map_err(e)? {
                    Some(v) => Basic::new(Head::Tuple, v.minpoly().into_iter().map(Basic::integer).collect()),
                    None => none(),
                }
            }
        }
        "count_ops" | "count_ops_visual" => {
            use sympy_extras_core::core::function as fc;
            if name == "count_ops" {
                Basic::integer(fc::count_ops(&a[0]).map_err(e)?.into())
            } else {
                fc::count_ops_visual(&a[0]).map_err(e)?
            }
        }
        "postorder_traversal" | "iterargs" | "iterfreeargs" | "fuzzy_group" | "bottom_up_x2" | "use_x2" => {
            use sympy_extras_core::core::{fuzzy, traversal as tv};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| sympy_extras_core::core::logic::truth(b) == Some(true);
            // the function of the tests: the symbol x replaced by 2
            let x2 = |n: &Basic| -> sympy_extras_core::error::PolyResult<Basic> {
                Ok(if n.is_symbol() && n.to_string() == "x" {
                    Basic::integer(2i64.into())
                } else {
                    n.clone()
                })
            };
            match (name, a.len()) {
                ("postorder_traversal", 1) => tuple(tv::postorder_traversal(&a[0])),
                ("iterargs", 1) => tuple(tv::iterargs(&a[0])),
                ("iterfreeargs", 1) => tuple(tv::iterfreeargs(&a[0])),
                ("fuzzy_group", 2) => {
                    let values: Vec<Option<bool>> =
                        a[0].args().iter().map(sympy_extras_core::core::logic::truth).collect();
                    match fuzzy::fuzzy_group(values, flag(&a[1])) {
                        Some(v) => sympy_extras_core::core::logic::boolean(v),
                        None => Basic::integer(0i64.into()),
                    }
                }
                ("bottom_up_x2", 2) => tv::bottom_up(&a[0], &x2, flag(&a[1])).map_err(e)?,
                ("use_x2", 2) => {
                    let level: usize = a[1]
                        .as_rational()
                        .and_then(|v| usize::try_from(v.numerator()).ok())
                        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("a level"))?;
                    tv::use_at(&a[0], &x2, level).map_err(e)?
                }
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "rootof" | "all_roots" | "real_roots" | "root_count" | "real_roots_indexed" | "crootof_address"
        | "crootof_data" | "complex_root_of" | "radical_form" => {
            use sympy_extras_core::polys::complexrootof as cr;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let flag = |b: &Basic| sympy_extras_core::core::logic::truth(b) == Some(true);
            // the variable: a symbol, or 0 for none
            let gen = |b: &Basic| if b.is_symbol() { Some(b.clone()) } else { None };
            let int = |n: usize| Basic::integer((n as i64).into());
            match (name, a.len()) {
                // the root in radicals, or the symbol NONE
                ("radical_form", 1) => sympy_extras_core::polys::roots::radical_form(&a[0])
                    .map_err(e)?
                    .unwrap_or_else(|| sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0),
                ("rootof", 4) => {
                    let k: i64 = a[1]
                        .as_rational()
                        .filter(|v| v.is_int())
                        .and_then(|v| i64::try_from(v.numerator()).ok())
                        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("expected an integer root index"))?;
                    cr::rootof(&a[0], k, gen(&a[2]).as_ref(), flag(&a[3])).map_err(e)?
                }
                ("all_roots", 3) => tuple(cr::all_roots(&a[0], gen(&a[1]).as_ref(), flag(&a[2])).map_err(e)?),
                ("real_roots", 3) => tuple(cr::real_roots(&a[0], gen(&a[1]).as_ref(), flag(&a[2])).map_err(e)?),
                ("root_count", 2) => {
                    let (r, n) = cr::root_count(&a[0], gen(&a[1]).as_ref()).map_err(e)?;
                    tuple(vec![int(r), int(n)])
                }
                ("real_roots_indexed", 1) => cr::real_roots_indexed(&a[0]).map_err(e)?,
                ("complex_root_of", 2) => cr::complex_root_of(&a[0], &a[1]).map_err(e)?,
                // (the coefficients as expressions, the degree, whether they are rational)
                ("crootof_data", 1) if matches!(a[0].head(), Head::ComplexRootOf(_)) => {
                    let data = cr::data_of(&a[0]);
                    tuple(vec![
                        tuple(data.ground_coefficients()),
                        int(data.degree()),
                        sympy_extras_core::core::logic::boolean(data.has_rational_coefficients()),
                    ])
                }
                ("crootof_address", 1) if matches!(a[0].head(), Head::ComplexRootOf(_)) => {
                    let (f, i) = cr::address(&a[0]).map_err(e)?;
                    tuple(vec![tuple(f.into_iter().map(Basic::integer).collect()), int(i)])
                }
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "inequalities" => {
            // op: floor | extrema | constant_pieces | logarithms | combined_logarithms | conjuncts | disjuncts |
            // unsolved (formula, x) -> set or NONE; set (formula, x[, domain]); univariate (formula, x); reduce (Tuple(statements), Tuple(symbols));
            // is_unsolved (formula, x), is_solved (set) -> Boolean; integer_bounds (interval) -> Tuple(low, high) or
            // NONE, integer_ranges (set) -> Tuple of them or NONE (an infinite side is NONE); range_set (low, high);
            // integer_points (set); tightened, over_integers (formula, Tuple(unknowns)) -> formula, set or NONE
            use sympy_extras_core::solvers::{
                inequalities as iq, inequalities_cases as cases, inequalities_floor as floors,
                inequalities_integers as ranges, inequalities_logarithmic as logs,
            };
            let _evaluating = sympy_extras_core::core::parameters::evaluating();
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let none = || sympy_extras_core::core::symbol::Symbol::new("NONE", &[]).0;
            let boolean = sympy_extras_core::core::logic::boolean;
            let pair = |(low, high): ranges::IntegerRange| -> Basic {
                tuple(vec![
                    low.map_or_else(none, Basic::integer),
                    high.map_or_else(none, Basic::integer),
                ])
            };
            let end = |b: &Basic| b.as_rational().map(|v| v.numerator().clone());
            match (a[0].to_string().as_str(), a.len()) {
                ("floor", 3) => floors::solve_floor_relations(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                ("extrema", 3) => cases::solve_by_cases_of_extrema(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                ("conjuncts", 3) => cases::solve_by_conjuncts(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                ("disjuncts", 3) => cases::solve_by_disjuncts(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                ("constant_pieces", 3) => cases::solve_by_constant_pieces(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                ("logarithms", 3) => logs::solve_by_logarithms(&a[1], &a[2]).map_err(e)?.unwrap_or_else(none),
                ("combined_logarithms", 3) => logs::solve_by_combined_logarithms(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                ("unsolved", 3) => iq::solve_unsolved_univariate(&a[1], &a[2])
                    .map_err(e)?
                    .unwrap_or_else(none),
                ("set", 3 | 4) => iq::inequality_set(&a[1], &a[2], a.get(3)).map_err(e)?,
                ("univariate", 3 | 4) => iq::solve_univariate_inequality(&a[1], &a[2], a.get(3)).map_err(e)?,
                ("reduce", 3) => {
                    // (a bare statement and a bare symbol too, as in SymPy)
                    let listed = |b: &Basic| match b.head() {
                        Head::Tuple => b.args().to_vec(),
                        _ => vec![b.clone()],
                    };
                    iq::reduce_inequalities(&listed(&a[1]), &listed(&a[2])).map_err(e)?
                }
                ("is_unsolved", 3) => boolean(iq::unsolved_by_solve(&a[1], &a[2]).map_err(e)?),
                ("is_solved", 2) => boolean(iq::is_solved(&a[1])),
                ("integer_bounds", 2) => ranges::integer_bounds(&a[1]).map_err(e)?.map_or_else(none, pair),
                ("integer_ranges", 2) => ranges::integer_ranges(&a[1])
                    .map_err(e)?
                    .map_or_else(none, |found| tuple(found.into_iter().map(pair).collect())),
                ("range_set", 3) => ranges::range_set(&(end(&a[1]), end(&a[2]))),
                ("integer_points", 2) => ranges::integer_points(&a[1]).map_err(e)?,
                ("tightened", 3) => ranges::tightened_over_integers(&a[1], a[2].args())
                    .map_err(e)?
                    .unwrap_or_else(none),
                ("over_integers", 3) => ranges::solve_over_integers(&a[1], a[2].args())
                    .map_err(e)?
                    .unwrap_or_else(none),
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "named_set" | "image_set" => {
            use sympy_extras_core::sets::fancysets as fs;
            match (name, a.len()) {
                ("named_set", 1) => match a[0].to_string().as_str() {
                    "Naturals" => Basic::atom(Head::Naturals),
                    "Naturals0" => Basic::atom(Head::Naturals0),
                    "Integers" => Basic::atom(Head::Integers),
                    "Rationals" => Basic::atom(Head::Rationals),
                    _ => Basic::atom(Head::Complexes),
                },
                ("image_set", n) if n >= 2 => fs::image_set(&a[0], &a[1], &a[2..]).map_err(e)?,
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "set_of_sets" | "power_set" | "powerset" | "power_set_elements" | "finite_elements" | "product_elements" => {
            use sympy_extras_core::sets::sets as st;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            match (name, a.len()) {
                ("set_of_sets", _) => st::set_of_sets(&a).map_err(e)?,
                ("power_set", 1) => st::power_set(&a[0]).map_err(e)?,
                ("powerset", 1) => st::powerset(&a[0]).map_err(e)?,
                ("power_set_elements", 1) if matches!(a[0].head(), Head::PowerSet) => {
                    tuple(st::power_set_elements(&a[0]).map_err(e)?)
                }
                ("product_elements", 1) if matches!(a[0].head(), Head::ProductSet) => {
                    tuple(st::product_elements(&a[0]).map_err(e)?)
                }
                ("finite_elements", 1) => match st::finite_elements(&a[0]) {
                    Some(v) => tuple(v),
                    None => sympy_extras_core::core::logic::false_(),
                },
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "forall" | "exists" | "prenex" => {
            use sympy_extras_core::assumptions::quantifiers as qf;
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let vars = |b: &Basic| -> Vec<Basic> {
                if matches!(b.head(), Head::Tuple) {
                    b.args().to_vec()
                } else {
                    vec![b.clone()]
                }
            };
            match (name, a.len()) {
                ("forall", 2) => qf::forall(&vars(&a[0]), &a[1]).map_err(e)?,
                ("exists", 2) => qf::exists(&vars(&a[0]), &a[1]).map_err(e)?,
                ("prenex", 1) => {
                    let (prefix, matrix) = qf::prenex(&a[0]).map_err(e)?;
                    let pairs: Vec<Basic> = prefix
                        .into_iter()
                        .map(|(k, v)| tuple(vec![sympy_extras_core::core::Symbol::new(k.name(), &[]).0, v]))
                        .collect();
                    tuple(vec![tuple(pairs), matrix])
                }
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "to_clauses" | "clauses_conjunction" | "propositional_models" | "is_satisfiable" => {
            use sympy_extras_core::logic::{cnf, dpll2};
            let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
            let encode = |c: &cnf::Clauses| -> Basic {
                tuple(vec![
                    tuple(c.atoms.clone()),
                    tuple(
                        c.clauses
                            .iter()
                            .map(|cl| tuple(cl.iter().map(|l| Basic::integer((*l).into())).collect()))
                            .collect(),
                    ),
                ])
            };
            let clauses: Vec<cnf::Clauses> = a.iter().map(|f| cnf::to_clauses(f, None)).collect();
            match (name, a.len()) {
                ("to_clauses", 1) => encode(&clauses[0]),
                ("clauses_conjunction", _) => encode(&cnf::conjunction(&clauses)),
                ("propositional_models", 1) => tuple(
                    dpll2::propositional_models(&clauses[0], None)
                        .into_iter()
                        .map(|m| {
                            tuple(
                                m.into_iter()
                                    .map(|(atom, v)| tuple(vec![atom, sympy_extras_core::core::logic::boolean(v)]))
                                    .collect(),
                            )
                        })
                        .collect(),
                ),
                ("is_satisfiable", 1) => sympy_extras_core::core::logic::boolean(dpll2::is_satisfiable(&clauses[0])),
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "simplify_logic"
        | "SOPform"
        | "POSform"
        | "is_literal"
        | "is_cnf"
        | "is_dnf"
        | "is_nnf"
        | "to_nnf"
        | "eliminate_implications"
        | "distribute_and_over_or"
        | "distribute_or_over_and"
        | "to_cnf"
        | "to_dnf" => {
            use sympy_extras_core::logic::boolalg as ba;
            let wrong = || pyo3::exceptions::PyTypeError::new_err("wrong arguments");
            // flags are passed as the Booleans true/false, the form as the
            // symbols cnf/dnf (anything else: none), no dontcare as 0
            let flag = |b: &Basic| sympy_extras_core::core::logic::truth(b) == Some(true);
            let terms = |b: &Basic| -> PyResult<Vec<ba::Term>> {
                b.args()
                    .iter()
                    .map(|t| {
                        t.args()
                            .iter()
                            .map(|v| {
                                v.as_rational()
                                    .and_then(|r| u8::try_from(r.numerator()).ok())
                                    .ok_or_else(wrong)
                            })
                            .collect()
                    })
                    .collect()
            };
            let boolean = |v: bool| sympy_extras_core::core::logic::boolean(v);
            match (name, a.len()) {
                ("simplify_logic", 4) => {
                    let form: Option<ba::Form> = match a[1].to_string().as_str() {
                        "cnf" => Some(ba::Form::Cnf),
                        "dnf" => Some(ba::Form::Dnf),
                        _ => None,
                    };
                    let dontcare: Option<&Basic> = if a[3].is_number_node() { None } else { Some(&a[3]) };
                    ba::simplify_logic(&a[0], form, flag(&a[2]), dontcare).map_err(e)?
                }
                ("SOPform", 3) => ba::sop_form(a[0].args(), &terms(&a[1])?, &terms(&a[2])?).map_err(e)?,
                ("POSform", 3) => ba::pos_form(a[0].args(), &terms(&a[1])?, &terms(&a[2])?).map_err(e)?,
                ("is_literal", 1) => boolean(ba::is_literal(&a[0])),
                ("is_cnf", 1) => boolean(ba::is_cnf(&a[0])),
                ("is_dnf", 1) => boolean(ba::is_dnf(&a[0])),
                ("is_nnf", 2) => boolean(ba::is_nnf(&a[0], flag(&a[1]))),
                ("to_nnf", 2) => ba::to_nnf(&a[0], flag(&a[1])).map_err(e)?,
                ("eliminate_implications", 1) => ba::eliminate_implications(&a[0]).map_err(e)?,
                ("distribute_and_over_or", 1) => ba::distribute_and_over_or(&a[0]),
                ("distribute_or_over_and", 1) => ba::distribute_or_over_and(&a[0]),
                ("to_cnf", 3) => ba::to_cnf(&a[0], flag(&a[1]), flag(&a[2])).map_err(e)?,
                ("to_dnf", 3) => ba::to_dnf(&a[0], flag(&a[1]), flag(&a[2])).map_err(e)?,
                _ => return Err(wrong()),
            }
        }
        "hyperrep" | "rewrite_nonrep" | "rewrite_nonrepsmall" => {
            use sympy_extras_core::core::basic::Function as F;
            use sympy_extras_core::functions::special::hyperrep as hr;
            match name {
                "rewrite_nonrep" if a.len() == 1 => hr::rewrite_nonrep(&a[0], false).map_err(e)?,
                "rewrite_nonrepsmall" if a.len() == 1 => hr::rewrite_nonrep(&a[0], true).map_err(e)?,
                "hyperrep" if !a.is_empty() => {
                    // the head by its Python name, then the arguments
                    let label: String = a[0].to_string();
                    let f: F = [
                        F::HyperRepPower1,
                        F::HyperRepPower2,
                        F::HyperRepLog1,
                        F::HyperRepAtanh,
                        F::HyperRepAsin1,
                        F::HyperRepAsin2,
                        F::HyperRepSqrts1,
                        F::HyperRepSqrts2,
                        F::HyperRepLog2,
                        F::HyperRepCosasin,
                        F::HyperRepSinasin,
                    ]
                    .into_iter()
                    .find(|f| f.name() == label)
                    .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("unknown HyperRep"))?;
                    if a.len() - 1 != hr::hyperrep_arity(f) {
                        return Err(pyo3::exceptions::PyTypeError::new_err("wrong number of arguments"));
                    }
                    hr::hyperrep(f, &a[1..]).map_err(e)?
                }
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong arguments")),
            }
        }
        "airyai" | "airybi" | "airyaiprime" | "airybiprime" | "marcumq" => {
            use sympy_extras_core::core::basic::Function as F;
            use sympy_extras_core::functions::special::bessel as bs;
            match (name, a.len()) {
                ("marcumq", 3) => bs::marcumq(&a).map_err(e)?,
                ("airyai", 1) => bs::airy(F::AiryAi, &a[0]).map_err(e)?,
                ("airybi", 1) => bs::airy(F::AiryBi, &a[0]).map_err(e)?,
                ("airyaiprime", 1) => bs::airy(F::AiryAiPrime, &a[0]).map_err(e)?,
                ("airybiprime", 1) => bs::airy(F::AiryBiPrime, &a[0]).map_err(e)?,
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong number of arguments")),
            }
        }
        "besselj" | "bessely" | "besseli" | "besselk" | "hankel1" | "hankel2" | "besselis" | "besselks" | "jn"
        | "yn" | "hn1" | "hn2" => {
            use sympy_extras_core::core::basic::Function as F;
            let f: F = match name {
                "besselj" => F::BesselJ,
                "bessely" => F::BesselY,
                "besseli" => F::BesselI,
                "besselk" => F::BesselK,
                "hankel1" => F::Hankel1,
                "hankel2" => F::Hankel2,
                "besselis" => F::BesselIs,
                "besselks" => F::BesselKs,
                "jn" => F::SphericalJ,
                "yn" => F::SphericalY,
                "hn1" => F::SphericalHankel1,
                _ => F::SphericalHankel2,
            };
            if a.len() != 2 {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong number of arguments"));
            }
            sympy_extras_core::functions::special::bessel::bessel(f, &a).map_err(e)?
        }
        "chebyshevt_root" | "chebyshevu_root" | "jacobi_normalized" => {
            use sympy_extras_core::functions::special::polynomials as op;
            match (name, a.len()) {
                ("chebyshevt_root", 2) => op::chebyshevt_root(&a[0], &a[1]).map_err(e)?,
                ("chebyshevu_root", 2) => op::chebyshevu_root(&a[0], &a[1]).map_err(e)?,
                ("jacobi_normalized", 4) => op::jacobi_normalized(&a[0], &a[1], &a[2], &a[3]).map_err(e)?,
                _ => return Err(pyo3::exceptions::PyTypeError::new_err("wrong number of arguments")),
            }
        }
        "legendre" | "chebyshevt" | "chebyshevu" | "hermite" | "laguerre" | "assoc_laguerre" | "jacobi"
        | "gegenbauer" | "assoc_legendre" | "hermite_prob" => {
            use sympy_extras_core::core::basic::Function as F;
            use sympy_extras_core::functions::special::polynomials as op;
            let f: F = match name {
                "legendre" => F::Legendre,
                "chebyshevt" => F::ChebyshevT,
                "chebyshevu" => F::ChebyshevU,
                "hermite" => F::Hermite,
                "laguerre" => F::Laguerre,
                "assoc_laguerre" => F::AssocLaguerre,
                "jacobi" => F::Jacobi,
                "gegenbauer" => F::Gegenbauer,
                "assoc_legendre" => F::AssocLegendre,
                _ => F::HermiteProb,
            };
            if !op::arity_fits(f, a.len()) {
                return Err(pyo3::exceptions::PyTypeError::new_err("wrong number of arguments"));
            }
            op::orthogonal(f, &a).map_err(e)?
        }
        "mathieus" | "mathieuc" | "mathieusprime" | "mathieucprime" => {
            use sympy_extras_core::core::basic::Function as F;
            let f: F = match name {
                "mathieus" => F::MathieuS,
                "mathieuc" => F::MathieuC,
                "mathieusprime" => F::MathieuSPrime,
                _ => F::MathieuCPrime,
            };
            sympy_extras_core::functions::special::mathieu_functions::mathieu(f, &a).map_err(e)?
        }
        "Ynm" | "Znm" | "Ynm_c" => {
            use sympy_extras_core::functions::special::spherical_harmonics as sh;
            match name {
                "Ynm" => sh::ynm(&a[0], &a[1], &a[2], &a[3]),
                "Znm" => sh::znm(&a[0], &a[1], &a[2], &a[3]),
                _ => sh::ynm_c(&a[0], &a[1], &a[2], &a[3]),
            }
            .map_err(e)?
        }
        "SingularityFunction" => {
            sympy_extras_core::functions::special::singularity_functions::singularity_function(&a[0], &a[1], &a[2])
                .map_err(e)?
        }
        "lowergamma" | "uppergamma" | "multigamma" => {
            use sympy_extras_core::functions::special::gamma_functions as gf;
            match name {
                "lowergamma" => gf::lowergamma(&a[0], &a[1]),
                "uppergamma" => gf::uppergamma(&a[0], &a[1]),
                _ => gf::multigamma(&a[0], &a[1]),
            }
            .map_err(e)?
        }
        "gamma" | "loggamma" | "polygamma" | "digamma" | "trigamma" => {
            use sympy_extras_core::functions::special::gamma_functions as gf;
            match name {
                "gamma" => gf::gamma(&a[0]),
                "loggamma" => gf::loggamma(&a[0]),
                "polygamma" => gf::polygamma(&a[0], &a[1]),
                "digamma" => gf::digamma(&a[0]),
                _ => gf::trigamma(&a[0]),
            }
            .map_err(e)?
        }
        "factorial" | "binomial" | "rf" | "ff" | "subfactorial" | "factorial2" => {
            use sympy_extras_core::functions::combinatorial::factorials as fc;
            match name {
                "factorial" => fc::factorial(&a[0]),
                "binomial" => fc::binomial(&a[0], &a[1]),
                "rf" => fc::rf(&a[0], &a[1]),
                "ff" => fc::ff(&a[0], &a[1]),
                "subfactorial" => fc::subfactorial(&a[0]),
                _ => fc::factorial2(&a[0]),
            }
            .map_err(e)?
        }
        "reversed" => rl::reversed(&a[0]),
        "negated" => rl::negated(&a[0]),
        "reversedsign" => rl::reversedsign(&a[0]).map_err(e)?,
        "canonical" => rl::canonical(&a[0]).map_err(e)?,
        _ => return Err(PyTypeError::new_err(format!("unknown logic function {}", name))),
    };
    to_python(py, &value)
}

#[pyfunction]
fn number_pow<'py>(py: Python<'py>, b: &Bound<'py, PyAny>, e: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_floats(|| {
        to_python(
            py,
            &rust_core::power::number_pow(&from_python(b)?, &from_python(e)?).map_err(crate::convert::err)?,
        )
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(roundtrip, m)?)?;
    m.add_function(wrap_pyfunction!(crate::core_extra::core_extra_call, m)?)?;
    m.add_function(wrap_pyfunction!(facts, m)?)?;
    m.add_function(wrap_pyfunction!(is_number_py, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_value_py, m)?)?;
    m.add_function(wrap_pyfunction!(compare, m)?)?;
    m.add_function(wrap_pyfunction!(count_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(free_symbols, m)?)?;
    m.add_function(wrap_pyfunction!(equal, m)?)?;
    m.add_function(wrap_pyfunction!(add, m)?)?;
    m.add_function(wrap_pyfunction!(mul, m)?)?;
    m.add_function(wrap_pyfunction!(pow, m)?)?;
    m.add_function(wrap_pyfunction!(sub, m)?)?;
    m.add_function(wrap_pyfunction!(div, m)?)?;
    m.add_function(wrap_pyfunction!(neg, m)?)?;
    m.add_function(wrap_pyfunction!(number_pow, m)?)?;
    m.add_function(wrap_pyfunction!(sstr, m)?)?;
    m.add_function(wrap_pyfunction!(latex, m)?)?;
    m.add_function(wrap_pyfunction!(pretty, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(as_numer_denom, m)?)?;
    m.add_function(wrap_pyfunction!(dict_from_expr, m)?)?;
    m.add_function(wrap_pyfunction!(gcd_terms, m)?)?;
    m.add_function(wrap_pyfunction!(together, m)?)?;
    m.add_function(wrap_pyfunction!(diff, m)?)?;
    m.add_function(wrap_pyfunction!(subs, m)?)?;
    m.add_function(wrap_pyfunction!(solve_linear_unique, m)?)?;
    m.add_function(wrap_pyfunction!(linear_root, m)?)?;
    m.add_function(wrap_pyfunction!(solve_one, m)?)?;
    m.add_function(wrap_pyfunction!(numeric_linear_solution, m)?)?;
    m.add_function(wrap_pyfunction!(differential_terms, m)?)?;
    m.add_function(wrap_pyfunction!(differential_integral, m)?)?;
    m.add_function(wrap_pyfunction!(differential_leader, m)?)?;
    m.add_function(wrap_pyfunction!(differential_polynomial_ops, m)?)?;
    m.add_function(wrap_pyfunction!(janet_basis_ops, m)?)?;
    m.add_function(wrap_pyfunction!(integral_basis, m)?)?;
    m.add_function(wrap_pyfunction!(function_field_bases, m)?)?;
    m.add_function(wrap_pyfunction!(pisigma_report_ops, m)?)?;
    m.add_function(wrap_pyfunction!(expand, m)?)?;
    m.add_function(wrap_pyfunction!(poly_report, m)?)?;
    m.add_function(wrap_pyfunction!(polytools_call, m)?)?;
    m.add_function(wrap_pyfunction!(roots, m)?)?;
    m.add_function(wrap_pyfunction!(cad_projection_sets, m)?)?;
    m.add_function(wrap_pyfunction!(samplepoint_report, m)?)?;
    m.add_function(wrap_pyfunction!(cad_report, m)?)?;
    m.add_function(wrap_pyfunction!(qe_call, m)?)?;
    m.add_function(wrap_pyfunction!(cylindrical_call, m)?)?;
    m.add_function(wrap_pyfunction!(indexed_root, m)?)?;
    m.add_function(wrap_pyfunction!(logic_call, m)?)?;
    m.add_function(wrap_pyfunction!(sorted_by_key, m)?)?;
    m.add_function(wrap_pyfunction!(factor_terms, m)?)?;
    m.add_function(wrap_pyfunction!(as_content_primitive, m)?)?;
    m.add_function(wrap_pyfunction!(decompose_power, m)?)?;
    m.add_function(wrap_pyfunction!(expr_from_dict, m)?)?;
    m.add_function(wrap_pyfunction!(re, m)?)?;
    m.add_function(wrap_pyfunction!(im, m)?)?;
    m.add_function(wrap_pyfunction!(conjugate, m)?)?;
    m.add_function(wrap_pyfunction!(sign, m)?)?;
    m.add_function(wrap_pyfunction!(abs_, m)?)?;
    m.add_function(wrap_pyfunction!(sin, m)?)?;
    m.add_function(wrap_pyfunction!(cos, m)?)?;
    m.add_function(wrap_pyfunction!(tan, m)?)?;
    m.add_function(wrap_pyfunction!(cot, m)?)?;
    m.add_function(wrap_pyfunction!(sec, m)?)?;
    m.add_function(wrap_pyfunction!(csc, m)?)?;
    m.add_function(wrap_pyfunction!(sinh, m)?)?;
    m.add_function(wrap_pyfunction!(arg, m)?)?;
    m.add_function(wrap_pyfunction!(atan2, m)?)?;
    m.add_function(wrap_pyfunction!(asin, m)?)?;
    m.add_function(wrap_pyfunction!(acos, m)?)?;
    m.add_function(wrap_pyfunction!(atan, m)?)?;
    m.add_function(wrap_pyfunction!(acot, m)?)?;
    m.add_function(wrap_pyfunction!(asec, m)?)?;
    m.add_function(wrap_pyfunction!(acsc, m)?)?;
    m.add_function(wrap_pyfunction!(asinh, m)?)?;
    m.add_function(wrap_pyfunction!(floor, m)?)?;
    m.add_function(wrap_pyfunction!(dirac_delta, m)?)?;
    m.add_function(wrap_pyfunction!(heaviside, m)?)?;
    m.add_function(wrap_pyfunction!(ceiling, m)?)?;
    m.add_function(wrap_pyfunction!(frac, m)?)?;
    m.add_function(wrap_pyfunction!(acosh, m)?)?;
    m.add_function(wrap_pyfunction!(atanh, m)?)?;
    m.add_function(wrap_pyfunction!(acoth, m)?)?;
    m.add_function(wrap_pyfunction!(asech, m)?)?;
    m.add_function(wrap_pyfunction!(acsch, m)?)?;

    m.add_function(wrap_pyfunction!(cosh, m)?)?;
    m.add_function(wrap_pyfunction!(tanh, m)?)?;
    m.add_function(wrap_pyfunction!(coth, m)?)?;
    m.add_function(wrap_pyfunction!(sech, m)?)?;
    m.add_function(wrap_pyfunction!(csch, m)?)?;
    m.add_function(wrap_pyfunction!(as_real_imag, m)?)?;
    m.add_function(wrap_pyfunction!(fraction, m)?)?;
    m.add_function(wrap_pyfunction!(expand_mul, m)?)?;
    m.add_function(wrap_pyfunction!(expand_multinomial, m)?)?;
    Ok(())
}

/// A sequence from its encoding for the agree tests: `(formula, f, limits)`,
/// `(per, Tuple(elements), limits)`, `(rec, f, y(n), n, Tuple(initial),
/// start)`, `(add|mul, s, t)`, `(neg, s)`, `(coeff_mul, s, c)`; `limits` an
/// empty Tuple, `(a, b)` or `(v, a, b)`.
fn seq_from(spec: &Basic) -> sympy_extras_core::error::PolyResult<sympy_extras_core::series::sequences::Seq> {
    use sympy_extras_core::series::sequences as sq;
    let a: &[Basic] = spec.args();
    let limits = |l: &Basic| -> Option<sq::SeqLimits> {
        let v: &[Basic] = l.args();
        match v.len() {
            2 => Some(sq::SeqLimits::Range(v[0].clone(), v[1].clone())),
            3 => Some(sq::SeqLimits::Variable(v[0].clone(), v[1].clone(), v[2].clone())),
            _ => None,
        }
    };
    match a[0].to_string().as_str() {
        "formula" => sq::sequence(&sq::SeqSource::Formula(a[1].clone()), limits(&a[2]).as_ref()),
        "per" => sq::sequence(&sq::SeqSource::Periodical(a[1].args().to_vec()), limits(&a[2]).as_ref()),
        "rec" => Ok(sq::Seq::Recursive(sq::RecursiveSeq::new(
            &a[1],
            &a[2],
            &a[3],
            Some(a[4].args()),
            &a[5],
        )?)),
        "add" => seq_from(&a[1])?.plus(&seq_from(&a[2])?),
        "sub" => seq_from(&a[1])?.minus(&seq_from(&a[2])?),
        "mul" => seq_from(&a[1])?.times(&seq_from(&a[2])?),
        "neg" => seq_from(&a[1])?.neg(),
        "coeff_mul" => seq_from(&a[1])?.coeff_mul(&a[2]),
        other => Err(sympy_extras_core::error::value_error(format!(
            "unknown sequence {}",
            other
        ))),
    }
}

/// What [`formal_from`] gives.
enum Formal {
    Series(sympy_extras_core::series::formal::FormalPowerSeries),
    Finite(sympy_extras_core::series::formal::FiniteFps),
    Expr(Basic),
}

impl Formal {
    /// The expression: the node of a series.
    fn into_basic(self) -> Basic {
        match self {
            Formal::Series(s) => s.as_basic(),
            Formal::Finite(s) => s.as_basic(),
            Formal::Expr(e) => e,
        }
    }
}

/// A formal power series from its encoding for the agree tests: `(fps, f,
/// x, x0, dir)`, `(diff|integrate, s, v)`, `(product|compose, s, t)`,
/// `(inverse, s)`, `(plus|times, s, t)`, `(expr, e)`.
fn formal_from(spec: &Basic) -> sympy_extras_core::error::PolyResult<Formal> {
    use sympy_extras_core::error::value_error;
    use sympy_extras_core::series::formal::{self as fm, Fps};
    let a: &[Basic] = spec.args();
    let of = |found: Fps| match found {
        Fps::Series(s) => Formal::Series(s),
        Fps::Expr(v) => Formal::Expr(v),
    };
    let series = |b: &Basic| match formal_from(b)? {
        Formal::Series(s) => Ok(s),
        _ => Err(value_error("no formal power series".to_string())),
    };
    Ok(match a[0].to_string().as_str() {
        "fps" => {
            let dir: i64 = if a[4] == Basic::int(-1) { -1 } else { 1 };
            of(fm::fps(&a[1], Some(&a[2]), &a[3], dir, true, 4, true, false)?)
        }
        "diff" => of(series(&a[1])?.derivative(&a[2])?),
        "integrate" => of(series(&a[1])?.integrate(&a[2])?),
        "product" => Formal::Finite(series(&a[1])?.product(&series(&a[2])?)?),
        "compose" => Formal::Finite(series(&a[1])?.compose(&series(&a[2])?)?),
        "inverse" => Formal::Finite(series(&a[1])?.inverse()?),
        "plus" => of(series(&a[1])?.plus_expr(&formal_from(&a[2])?.into_basic())?),
        "times" => of(series(&a[1])?.scale(&formal_from(&a[2])?.into_basic())?),
        "expr" => Formal::Expr(a[1].clone()),
        other => return Err(value_error(format!("unknown formal power series {}", other))),
    })
}

/// A Fourier series from its encoding for the agree tests: `(series, f,
/// limits, finite)` with `limits` an empty Tuple, `(a, b)` or `(x, a, b)`
/// and `finite` `True` or `False`; `(sine|cosine, f, limits)`, the half-range
/// series; `(shift|shiftx|scale|scalex, s, c)`, `(neg, s)`, `(add|sub, s,
/// t)`, `(expr, e)`.
fn fourier_from(spec: &Basic) -> sympy_extras_core::error::PolyResult<sympy_extras_core::series::fourier::Fourier> {
    use sympy_extras_core::error::value_error;
    use sympy_extras_core::series::fourier::{self as fs, Fourier};
    let a: &[Basic] = spec.args();
    let kind: String = a[0].to_string();
    if matches!(kind.as_str(), "series" | "sine" | "cosine") {
        let l: &[Basic] = a[2].args();
        let limits: fs::GivenLimits = match l.len() {
            0 => fs::GivenLimits::Default,
            2 => fs::GivenLimits::Range(l[0].clone(), l[1].clone()),
            _ => fs::GivenLimits::Variable(l[0].clone(), l[1].clone(), l[2].clone()),
        };
        return match kind.as_str() {
            "sine" => fs::fourier_sine_series(&a[1], &limits).map(Fourier::Series),
            "cosine" => fs::fourier_cosine_series(&a[1], &limits).map(Fourier::Series),
            _ => fs::fourier_series(&a[1], &limits, a[3].to_string() == "True"),
        };
    }
    if kind == "expr" {
        return Ok(Fourier::Expr(a[1].clone()));
    }
    let inner: Fourier = fourier_from(&a[1])?;
    let unary = |s: &Fourier| -> sympy_extras_core::error::PolyResult<Fourier> {
        match (s, kind.as_str()) {
            (Fourier::Series(s), "shift") => Ok(Fourier::Series(s.shift(&a[2])?)),
            (Fourier::Series(s), "shiftx") => Ok(Fourier::Series(s.shiftx(&a[2])?)),
            (Fourier::Series(s), "scale") => Ok(Fourier::Series(s.scale(&a[2])?)),
            (Fourier::Series(s), "scalex") => Ok(Fourier::Series(s.scalex(&a[2])?)),
            (Fourier::Series(s), "neg") => Ok(Fourier::Series(s.neg()?)),
            (Fourier::Finite(s), "shift") => Ok(Fourier::Finite(s.shift(&a[2])?)),
            (Fourier::Finite(s), "shiftx") => Ok(Fourier::Finite(s.shiftx(&a[2])?)),
            (Fourier::Finite(s), "scale") => Ok(Fourier::Finite(s.scale(&a[2])?)),
            (Fourier::Finite(s), "scalex") => Ok(Fourier::Finite(s.scalex(&a[2])?)),
            (Fourier::Finite(s), "neg") => Ok(Fourier::Finite(s.neg()?)),
            _ => Err(value_error(format!("unknown operation {}", kind))),
        }
    };
    match kind.as_str() {
        "add" | "sub" => {
            let mut other: Fourier = fourier_from(&a[2])?;
            if kind == "sub" {
                other = other.neg()?;
            }
            match &inner {
                Fourier::Series(s) => s.plus(&other),
                Fourier::Finite(s) => s.plus(&other),
                Fourier::Expr(x) => {
                    sympy_extras_core::core::add::add(&[x.clone(), other.as_basic()]).map(Fourier::Expr)
                }
            }
        }
        _ => unary(&inner),
    }
}

/// The functions of `integrals/holonomic_constants` for `logic_call("telescoping",
/// ...)`, an interval by its two ends, a direction as `1` (`'+'`) or `-1` (`'-'`),
/// an unknown value as the symbol `NONE`, `None` for the `None` of the Python:
/// `(interval, l, h, t, p)` -> `Tuple(condition, contains)`; `(intervals, l, h,
/// Tuple(points))`, `(parameter_domain, t, Tuple(assumptions))` -> `Tuple(l, h)`;
/// `(singular_points, Tuple(a_k), rhs, t, l, h)`; `(asymptotic_behaviour, F, x, a, b,
/// t, Tuple(assumptions))` and `(end_behaviour, F, x, a, b, t, end, direction, l, h,
/// Tuple(assumptions), value 0 | 1)` -> `Tuple(value, scale)`; `(end_conditions,
/// Tuple(functions), t, end, direction, value, scale)` -> the forms;
/// `(fixed_constants, particular, Tuple(basis), Tuple(constants), F, x, a, b, t, l, h,
/// Tuple(assumptions), ends 0 | 1)` -> the constants.
fn holonomic_constants_call(a: &[Basic]) -> sympy_extras_core::error::PolyResult<Option<Basic>> {
    use sympy_extras_core::integrals::holonomic_constants as hc;
    let none: Basic = sympy_extras_core::core::Symbol::new("NONE", &[]).0;
    let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
    let ends = |j: hc::Interval| tuple(vec![j.lower, j.upper]);
    let direction = |d: &Basic| if *d == Basic::one() { "+" } else { "-" };
    let shown = |b: hc::EndBehaviour| tuple(vec![b.value.unwrap_or_else(|| none.clone()), b.scale]);
    Ok(match a[0].to_string().as_str() {
        "interval" => {
            let j: hc::Interval = hc::Interval::new(&a[1], &a[2]);
            let inside: Basic = sympy_extras_core::core::logic::boolean(j.contains(&a[4])?);
            Some(tuple(vec![j.condition(&a[3])?, inside]))
        }
        "intervals" => {
            let pieces: Vec<hc::Interval> = hc::intervals(&hc::Interval::new(&a[1], &a[2]), a[3].args());
            Some(tuple(pieces.into_iter().map(ends).collect()))
        }
        "parameter_domain" => hc::parameter_domain(&a[1], a[2].args())?.map(ends),
        "singular_points" => {
            hc::singular_points(a[1].args(), &a[2], &a[3], &hc::Interval::new(&a[4], &a[5]))?.map(tuple)
        }
        "asymptotic_behaviour" => hc::asymptotic_behaviour(&a[1], &a[2], &a[3], &a[4], &a[5], a[6].args())?.map(shown),
        "end_behaviour" => hc::end_behaviour(
            &a[1],
            &a[2],
            &a[3],
            &a[4],
            &a[5],
            &a[6],
            direction(&a[7]),
            &hc::Interval::new(&a[8], &a[9]),
            a[10].args(),
            a[11] != Basic::zero(),
        )?
        .map(shown),
        "end_conditions" => {
            let behaviour: hc::EndBehaviour = hc::EndBehaviour {
                value: Some(a[5].clone()).filter(|v| *v != none),
                scale: a[6].clone(),
            };
            let forms: Vec<hc::Form> = hc::end_conditions(a[1].args(), &a[2], &a[3], direction(&a[4]), &behaviour)?;
            Some(tuple(forms.into_iter().map(tuple).collect()))
        }
        _ => hc::fixed_constants(
            &a[1],
            a[2].args(),
            a[3].args(),
            &a[4],
            &a[5],
            &a[6],
            &a[7],
            &a[8],
            &hc::Interval::new(&a[9], &a[10]),
            a[11].args(),
            a[12] != Basic::zero(),
        )?
        .map(tuple),
    })
}

/// The holonomic sequences for `logic_call("holonomic", ...)`: a sequence is
/// `Tuple(Tuple(p_0, ..., p_r), Tuple(initial), start)`, a power series
/// `Tuple(Tuple(Q_0, ..., Q_d), Tuple(initial), Tuple(g))`, a polynomial the
/// `Tuple` of its coefficients, an option left out the symbol `NONE`.
///
/// `(new | neg | partial_sums | zero_from, s)`, `(terms | shifted | minimized,
/// s, k)`, `(scaled | add_number, s, c)`, `(add | mul | sub | cauchy_product |
/// equals, s, t)`, `(apply_operator, s, polynomials)`, `(recurrence, s, a(n))`,
/// `(differential_equation, s, f(x), homogeneous 0 | 1)`, `(formal_solutions |
/// asymptotic_estimate, s)`, `(discrete_asymptotic, s, n, order)`, `(function, Q, initial, g)`, `(function_expr, h,
/// f(x))`, `(function_sequence | homogeneous, h)`, `(guess, terms, order, degree,
/// check)`, `(find, terms, order, check)`, `(holonomic_sequence, equation, y(n),
/// initial)`, `(holonomic_function, equation, f(x), initial)`, `(to_ode, equation,
/// y(n), f(x), initial)`, `(to_recurrence, equation, f(x), y(n))`.
fn holonomic_call(a: &[Basic]) -> sympy_extras_core::error::PolyResult<Basic> {
    use sympy_extras_core::error::PolyResult;
    use sympy_extras_core::numbers::Rat;
    use sympy_extras_core::solvers::holonomic_sequences as hs;
    let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
    let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
    let rationals = |t: &Basic| -> PolyResult<Vec<Rat>> { t.args().iter().map(hs::fraction).collect() };
    let operator = |t: &Basic| -> PolyResult<Vec<Vec<Rat>>> { t.args().iter().map(rationals).collect() };
    let small = |t: &Basic| -> i64 { t.to_string().parse().unwrap_or(0) };
    let size = |t: &Basic| -> Option<usize> { t.to_string().parse().ok() };
    let values = |v: &[Rat]| tuple(v.iter().cloned().map(Basic::from_rational).collect());
    let polynomials = |v: &[Vec<Rat>]| tuple(v.iter().map(|p| values(p)).collect());
    let sequence = |t: &Basic| -> PolyResult<hs::HolonomicSequence> {
        hs::HolonomicSequence::new(&operator(&t.args()[0])?, &rationals(&t.args()[1])?, small(&t.args()[2]))
    };
    let series = |t: &Basic| -> PolyResult<hs::HolonomicFunction> {
        hs::HolonomicFunction::new(
            &operator(&t.args()[0])?,
            &rationals(&t.args()[1])?,
            &rationals(&t.args()[2])?,
        )
    };
    let shown = |s: &hs::HolonomicSequence| {
        tuple(vec![
            polynomials(&s.coefficients),
            values(&s.initial),
            Basic::int(s.start),
        ])
    };
    let shown_series = |h: &hs::HolonomicFunction| {
        tuple(vec![
            polynomials(&h.coefficients),
            values(&h.initial),
            values(&h.inhomogeneous),
        ])
    };
    let applied = |t: &Basic| -> PolyResult<std::sync::Arc<sympy_extras_core::core::basic::UndefinedFunction>> {
        match t.head() {
            Head::Undefined(function) => Ok(function.clone()),
            _ => Err(sympy_extras_core::error::value_error(format!(
                "{} is not a function",
                t
            ))),
        }
    };
    Ok(match a[0].to_string().as_str() {
        "new" => shown(&sequence(&a[1])?),
        "neg" => shown(&sequence(&a[1])?.neg()?),
        "partial_sums" => shown(&sequence(&a[1])?.partial_sums()?),
        "zero_from" => sequence(&a[1])?.zero_from()?.map_or_else(none, Basic::int),
        "terms" => values(&sequence(&a[1])?.terms(small(&a[2]))),
        "shifted" => shown(&sequence(&a[1])?.shifted(small(&a[2]))?),
        "minimized" => shown(&sequence(&a[1])?.minimized(size(&a[2]).map(|k| k as i64))?),
        "scaled" => shown(&sequence(&a[1])?.scaled(&hs::fraction(&a[2])?)?),
        "add_number" => shown(&sequence(&a[1])?.add_number(&hs::fraction(&a[2])?)?),
        "add" => shown(&sequence(&a[1])?.add(&sequence(&a[2])?)?),
        "sub" => shown(&sequence(&a[1])?.sub(&sequence(&a[2])?)?),
        "mul" => shown(&sequence(&a[1])?.mul(&sequence(&a[2])?)?),
        "cauchy_product" => shown(&sequence(&a[1])?.cauchy_product(&sequence(&a[2])?)?),
        "equals" => Basic::int(i64::from(sequence(&a[1])?.equals(&sequence(&a[2])?)?)),
        "apply_operator" => shown(&sequence(&a[1])?.apply_operator(&operator(&a[2])?)?),
        "recurrence" => sequence(&a[1])?.recurrence(&applied(&a[2])?, &a[2].args()[0])?,
        "differential_equation" => {
            sequence(&a[1])?.differential_equation(&applied(&a[2])?, &a[2].args()[0], small(&a[3]) != 0)?
        }
        "formal_solutions" => {
            let mut found: Vec<Basic> = Vec::new();
            for s in sequence(&a[1])?.formal_solutions()? {
                found.push(tuple(vec![
                    Basic::from_rational(s.factorial_power),
                    s.base,
                    Basic::int(s.multiplicity as i64),
                    s.power.unwrap_or_else(none),
                ]));
            }
            tuple(found)
        }
        "asymptotic_estimate" => match sequence(&a[1])?.asymptotic_estimate()? {
            Some(s) => tuple(vec![
                s.constant.unwrap_or_else(none),
                Basic::int(i64::from(s.sign)),
                Basic::from_rational(s.factorial_power),
                s.base,
                s.power,
                sympy_extras_core::core::Symbol::new(s.method.name(), &[]).0,
            ]),
            None => none(),
        },
        "discrete_asymptotic" => {
            use sympy_extras_core::series::discreteasymptotic as da;
            da::discrete_asymptotic(&da::Sequence::Holonomic(&sequence(&a[1])?), &a[2], small(&a[3]))?
                .unwrap_or_else(none)
        }
        "function" => shown_series(&hs::HolonomicFunction::new(
            &operator(&a[1])?,
            &rationals(&a[2])?,
            &rationals(&a[3])?,
        )?),
        "function_expr" => series(&a[1])?.as_expr(&applied(&a[2])?, &a[2].args()[0])?,
        "function_sequence" => shown(series(&a[1])?.sequence()),
        "homogeneous" => shown_series(&series(&a[1])?.homogeneous()?),
        "guess" => hs::guess_holonomic_sequence(&rationals(&a[1])?, size(&a[2]), size(&a[3]), size(&a[4]))?
            .map_or_else(none, |s| shown(&s)),
        "find" => {
            hs::find_linear_recurrence(&rationals(&a[1])?, size(&a[2]), size(&a[3]))?.map_or_else(none, |s| shown(&s))
        }
        "holonomic_sequence" => shown(&hs::holonomic_sequence(&a[1], &a[2], &rationals(&a[3])?)?),
        "holonomic_function" => shown_series(&hs::holonomic_function(&a[1], &a[2], &rationals(&a[3])?)?),
        "to_ode" => {
            let initial: Option<Vec<Rat>> = if a[4] == none() { None } else { Some(rationals(&a[4])?) };
            hs::recurrence_to_differential_equation(&a[1], &a[2], &a[3], initial.as_deref())?
        }
        _ => {
            let (recurrence, start) = hs::differential_equation_to_recurrence(&a[1], &a[2], &a[3])?;
            tuple(vec![recurrence, Basic::int(start)])
        }
    })
}

/// The calls of the modules `integrals/meijer_*.py` and `integrals/foxh.py`
/// ([`meijer_call`]).
const MEIJER_CALLS: [&str; 32] = [
    "continued",
    "constants",
    "in_integrand_terms",
    "candidates",
    "expanded_terms",
    "power_antiderivative",
    "integrate_by_parts",
    "series",
    "zeta_mellin",
    "series_sum",
    "lerch_sum",
    "dirichlet_beta",
    "up_to",
    "finite",
    "half_line",
    "monomial_arguments",
    "substitutions",
    "rotate_bessel",
    "inverse_mellin",
    "hankel",
    "inverse_hankel",
    "sine",
    "cosine",
    "foxh",
    "mellin_foxh",
    "splitting_points",
    "sector",
    "cut_arguments",
    "sheet_condition",
    "roots_in",
    "numbers_decided",
    "laplace_transform",
];

/// `(name, *args)` of the call `meijerint`: a pair `(value, condition)` as a
/// `Tuple`, an expression, a `Tuple` of them, or `NONE`.
fn meijer_call(name: &str, a: &[Basic]) -> sympy_extras_core::error::PolyResult<Basic> {
    use sympy_extras_core::integrals::{
        foxh, meijer_branches as branches, meijer_products as products, meijer_series as series,
        meijer_sheets as sheets, meijer_substitutions as changes, meijer_transforms as transforms, meijerint as mj,
    };
    let none = || sympy_extras_core::core::Symbol::new("NONE", &[]).0;
    let tuple = |v: Vec<Basic>| Basic::new(Head::Tuple, v);
    let pair = |r: Option<(Basic, Basic)>| r.map(|(v, c)| tuple(vec![v, c])).unwrap_or_else(none);
    let flag = |b: &Basic| b.to_string() == "True";
    let whole = |b: &Basic| {
        b.as_rational()
            .and_then(|v| i64::try_from(v.numerator()).ok())
            .unwrap_or(0)
    };
    Ok(match name {
        "continued" => branches::continued(&a[0], &a[1])?,
        "constants" => branches::constants(&a[0], &a[1])?,
        "in_integrand_terms" => branches::in_integrand_terms(&a[0], &a[1], &a[2])?,
        "candidates" => tuple(branches::candidates(&a[0], &a[1], &a[2])?),
        "expanded_terms" => products::expanded_terms(&a[0], &a[1])?.map(tuple).unwrap_or_else(none),
        "power_antiderivative" => products::power_antiderivative(&a[0], &a[1])?.unwrap_or_else(none),
        "integrate_by_parts" => pair(products::integrate_by_parts(&a[0], &a[1], &|g| {
            mj::meijerint_indefinite(g, &a[1])
        })?),
        "series" => pair(series::meijerint_series(&a[0], &a[1])?),
        "zeta_mellin" => pair(series::zeta_mellin_transform(&a[0], &a[1], &a[2])?),
        "series_sum" => pair(series::series_sum(&a[0], &a[1], &a[2], whole(&a[3]))?),
        "lerch_sum" => series::lerch_sum(&a[0], &a[1], &a[2])?.unwrap_or_else(none),
        "dirichlet_beta" => series::dirichlet_beta_value(&a[0])?,
        // (up_to, f, x, upper, heaviside_form)
        "up_to" => pair(changes::integral_up_to(&a[0], &a[1], &a[2], flag(&a[3]))?),
        // (finite, f, x, lower, upper, Tuple(points)), (half_line, f, x, lower, Tuple(points))
        "finite" => pair(changes::finite_integral(&a[0], &a[1], &a[2], &a[3], a[4].args())?),
        "half_line" => pair(changes::half_line_integral(&a[0], &a[1], &a[2], a[3].args())?),
        "monomial_arguments" => sympy_extras_core::core::logic::boolean(changes::monomial_arguments(&a[0], &a[1])?),
        "substitutions" => tuple(
            changes::substitutions(&a[0], &a[1], &a[2], &a[3])?
                .into_iter()
                .map(|(name, pieces)| {
                    let mut all: Vec<Basic> = vec![sympy_extras_core::core::Symbol::new(name, &[]).0];
                    all.extend(pieces.into_iter().map(|p| tuple(vec![p.integrand, p.lower, p.upper])));
                    tuple(all)
                })
                .collect(),
        ),
        "rotate_bessel" => transforms::rotate_bessel(&a[0])?,
        "inverse_mellin" => {
            let strip: (Basic, Basic) = (a[3].clone(), a[4].clone());
            pair(transforms::inverse_mellin_transform(&a[0], &a[1], &a[2], &strip)?)
        }
        "hankel" => pair(transforms::hankel_transform(&a[0], &a[1], &a[2], &a[3])?),
        "inverse_hankel" => pair(transforms::inverse_hankel_transform(&a[0], &a[1], &a[2], &a[3])?),
        "sine" => pair(transforms::sine_transform(&a[0], &a[1], &a[2])?),
        "cosine" => pair(transforms::cosine_transform(&a[0], &a[1], &a[2])?),
        "foxh" => pair(foxh::foxh_integrate(&a[0], &a[1])?),
        "mellin_foxh" => pair(foxh::mellin_transform_foxh(&a[0], &a[1], &a[2])?),
        // (sector, value, Tuple(parameters)), (cut_arguments, value, Tuple(parameters)),
        // (sheet_condition, value, exact, condition)
        "sector" => sheets::sector(&a[0], a[1].args())?.unwrap_or_else(none),
        "cut_arguments" => sheets::cut_arguments(&a[0], a[1].args())?
            .map(tuple)
            .unwrap_or_else(none),
        "sheet_condition" => sheets::sheet_condition(&a[0], &a[1], &a[2])?.unwrap_or_else(none),
        "roots_in" => tuple(changes::roots_in(&a[0], &a[1])?),
        "numbers_decided" => changes::numbers_decided(&a[0])?,
        // (laplace_transform, f, t, s)
        "laplace_transform" => {
            sympy_extras_core::integrals::laplace::transform(&a[0], &a[1], &a[2], &[])?.unwrap_or_else(none)
        }
        _ => tuple(mj::find_splitting_points(&a[0], &a[1])?),
    })
}
