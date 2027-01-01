//! Port of the series machinery of the core: `sympy_extras/core/series.py`
//! (`series`) and the `as_leading_term`, `leadterm`, `nseries`,
//! `_eval_nseries`, `_eval_as_leading_term`, `taylor_term` and `dir`
//! methods of `core/expr.py`, `core/add.py`, `core/mul.py`,
//! `core/power.py`, `core/function.py` and of `Exp` and `Log`
//! (`functions/elementary/exponential.py`).
//!
//! The rules of the functions are in `core/series_trig.rs`,
//! `core/series_inverse.rs`, `functions/series_rules.rs` and
//! `functions/aseries.rs`. The
//! fallbacks of Python which catch `NotImplementedError` never catch a
//! "not ported" error, so that a missing part does not change a result.

#![allow(clippy::mutable_key_type, clippy::too_many_arguments)]

use super::basic::{Basic, Function, Head};
use crate::core::add::add_operator;
use crate::core::assumptions::Predicate;
use crate::core::expr::{factors_of, is, terms_of};
use crate::core::order::{get_o, getn, order, order_at_zero, remove_o};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{pole_error, value_error, PolyError, PolyResult};
use crate::numbers::*;

type R = PolyResult<Basic>;

fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(b: &Basic, e: &Basic) -> R {
    crate::core::power::pow(b, e)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &Basic::negative_one())?])
}
fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}

/// The factor of `f**e` for a negative `f` approached from a side of the
/// cut which the parameters decide (`_undecided_side`): `exp(-2*pi*I*e)`
/// from below (`imaginary`, the imaginary part of the direction,
/// negative), 1 from above, as the Heaviside jump of the series of `log`.
/// Not SymPy's, which takes the upper side whenever the sign is not known
/// (sympy/sympy#31275, V212).
fn undecided_side(e: &Basic, imaginary: &Basic) -> R {
    let jump: Basic = crate::functions::special::delta_functions::heaviside(
        &mul(&[int(-1), imaginary.clone()])?,
        Some(&Basic::zero()),
    )?;
    exp(&mul(&[int(-2), Basic::pi(), Basic::imaginary_unit(), e.clone(), jump])?)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn yes(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn is_zero_number(e: &Basic) -> bool {
    e.is_number_class() && *e == Basic::zero()
}
fn has_order(e: &Basic) -> bool {
    e.preorder().iter().any(is_order)
}
fn is_infinite_atom(e: &Basic) -> bool {
    matches!(
        e.head(),
        Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
    )
}
fn symbol_name(x: &Basic) -> String {
    match x.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => x.to_string(),
    }
}
/// `im(e).is_negative` true, and `im(e)` of a sign not known.
fn imaginary_side(e: &Basic) -> PolyResult<(Basic, bool, bool)> {
    let part: Basic = crate::functions::elementary::complexes::im(e)?;
    let negative: Option<bool> = is(&part, Predicate::negative);
    let unknown: bool = negative.is_none() && !yes(&part, Predicate::zero);
    Ok((part, negative == Some(true), unknown))
}
fn powsimp_exp(e: &Basic) -> R {
    crate::simplify::powsimp::powsimp(
        e,
        true,
        crate::simplify::powsimp::Combine::Exp,
        false,
        &crate::simplify::powsimp::count_ops,
    )
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn hints() -> crate::core::function::Hints {
    crate::core::function::Hints {
        mul: false,
        multinomial: false,
        power_base: false,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    }
}
fn expand_logs(e: &Basic, force: bool) -> R {
    crate::core::function::expand_with(
        e,
        true,
        crate::core::function::Hints {
            log: true,
            force,
            ..hints()
        },
    )
}
fn expand_mul(e: &Basic) -> R {
    crate::core::function::expand_mul(e, true)
}
fn mexpand(e: &Basic) -> R {
    expand_mul(&crate::core::function::expand_multinomial(e, true)?)
}

/// Whether `e` is an order term (`is_Order`).
pub fn is_order(e: &Basic) -> bool {
    matches!(e.head(), Head::Order)
}

fn not_implemented(message: &str) -> PolyError {
    PolyError::NotImplemented(message.to_string())
}

/// Whether the error is one of the exceptions a Python `except` clause
/// of the kinds `value`, `not_implemented`, `type_`, `pole` catches; a
/// "not ported" error is never caught.
pub(crate) fn caught(e: &PolyError, value: bool, not_implemented: bool, type_: bool, pole: bool) -> bool {
    match e {
        PolyError::Value(_) => value,
        PolyError::NotImplemented(m) => not_implemented && !m.starts_with("not ported"),
        PolyError::Type(_) => type_,
        PolyError::Pole(_) => pole,
        _ => false,
    }
}

/// `a < b` for numbers (`_less`; `TypeError` when undecided).
pub fn less(a: &Basic, b: &Basic) -> PolyResult<bool> {
    match is(&sub(a, b)?, Predicate::extended_negative) {
        Some(v) => Ok(v),
        None => Err(PolyError::Type(format!(
            "cannot determine truth value of {} < {}",
            a, b
        ))),
    }
}

/// The integer ceiling of a number (`_ceiling_int`).
pub fn ceiling_int(e: &Basic) -> PolyResult<i64> {
    let c: Basic = crate::functions::elementary::integers::ceiling(e)?;
    match c.as_rational() {
        Some(r) if c.is_integer_value() => {
            i64::try_from(&numer(r)).map_err(|_| value_error("an order too large".to_string()))
        }
        _ if !e.free_symbols().is_empty() => {
            // the number of terms of exp(w**b) to O(w**3) is 3/b for a
            // positive symbol b: no expansion with a number of terms holds
            // for all its values (UnknownSignError)
            Err(crate::error::unknown_sign(format!(
                "the number of terms depends on the symbols of {}",
                e
            )))
        }
        _ if e.preorder().iter().any(super::accumbounds::is_bounds) => {
            // exp(x*sin(x)): the order of the leading term oscillates (the limit at oo raised TypeError)
            Err(pole_error(&format!("no expansion to the order {}", e)))
        }
        _ if is(e, Predicate::extended_real) == Some(false) => {
            // a complex order: (x + 1)**(1/3 + I) - x**(1/3 + I) at oo, whose terms cancel to the order 2/3 - I,
            // raised TypeError (sympy/sympy#32055 LG19)
            Err(pole_error(&format!("no expansion to the complex order {}", e)))
        }
        _ => Err(PolyError::Type(format!("the order {} is not a number", e))),
    }
}

// -- the limit at a point, for continuous expressions

/// `limit(e, x, point)` from the right (`Expr.limit`): the
/// unevaluated `Limit` when it is not found.
pub fn limit_lite(e: &Basic, x: &Basic, point: &Basic) -> R {
    crate::core::limits::limit(e, x, point, "+")
}

// -- leading terms

/// The leading term of `e` in the symbols, one after the other
/// (`as_leading_term`).
pub fn as_leading_term(e: &Basic, symbols: &[Basic], logx: Option<&Basic>, cdir: &Basic) -> R {
    if symbols.len() > 1 {
        let mut c: Basic = e.clone();
        for v in symbols {
            c = as_leading_term(&c, std::slice::from_ref(v), logx, cdir)?;
        }
        return Ok(c);
    }
    let Some(x) = symbols.first() else { return Ok(e.clone()) };
    if !x.is_symbol() {
        return Err(value_error(format!("expecting a Symbol but got {}", x)));
    }
    if !e.free_symbols().contains(x) {
        return Ok(e.clone());
    }
    let obj: Basic = eval_as_leading_term(e, x, logx, cdir)?;
    powsimp_exp(&obj)
}

fn lt(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    as_leading_term(e, std::slice::from_ref(x), logx, cdir)
}

/// `leadterm`: the leading term as `(c, e)` with the term `c*x**e`.
pub fn leadterm(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut l: Basic = lt(e, x, logx, cdir)?;
    let d: Basic = Dummy::new("logx", &[]).0;
    let logarithm: Basic = log(x)?;
    if l.has(&logarithm) {
        l = subs(&l, &logarithm, &d)?;
    }
    let (c, ex) = crate::solvers::solvers::as_coeff_exponent(&l, x)?;
    if c.free_symbols().contains(x) {
        return Err(value_error(format!(
            "cannot compute leadterm({}, {}). The coefficient should have been free of {} but got {}",
            e, x, x, c
        )));
    }
    Ok((subs(&c, &d, &logarithm)?, ex))
}

/// The function classes whose SymPy counterpart has an
/// `_eval_as_leading_term` of its own (`_SYMPY_OWN_LEADING_TERM`).
const OWN_LEADING_TERM: &[&str] = &[
    // Abs: its rule is not SymPy's
    "Abs",
    "Acos",
    "Acosh",
    "Acot",
    "Acoth",
    "Acsc",
    "Acsch",
    "Arg",
    "Asec",
    "Asech",
    "Asin",
    "Asinh",
    "Atan",
    "Atanh",
    "BesselI",
    "BesselJ",
    "BesselK",
    "BesselY",
    "Binomial",
    "Ceiling",
    "ChiNode",
    "CiNode",
    "Cos",
    "Cosh",
    "Cot",
    "Coth",
    "Csc",
    "Csch",
    "DiGamma",
    "EiNode",
    "Erf",
    "Erfc",
    "Erfi",
    "Exp",
    "Factorial",
    "Floor",
    "Frac",
    "FresnelC",
    "FresnelS",
    "Gamma",
    "LambertW",
    "Log",
    "PolyGamma",
    "Sec",
    "Sech",
    "ShiNode",
    "SiNode",
    "Sin",
    "SingularityFunctionNode",
    "Sinh",
    "Tan",
    "Tanh",
    "TriGamma",
    "Zeta",
    "Eis",
];

/// The function classes with a series rule of their own (the rules of
/// `functions/_series_rules.py` and the `_eval_nseries` methods).
const OWN_NSERIES: &[&str] = &[
    "Sinc",
    "Abs",
    "Arg",
    "BesselI",
    "BesselJ",
    "BesselK",
    "BesselY",
    "Beta",
    "Ceiling",
    "ChiNode",
    "CiNode",
    "EiNode",
    "EllipticE",
    "EllipticK",
    "Expint",
    "Factorial",
    "Floor",
    "Frac",
    "Gamma",
    "LambertW",
    "LerchPhi",
    "LiNode",
    "LogGamma",
    "OffsetLiNode",
    "LowerGamma",
    "UpperGamma",
    "PolyGamma",
    "PolyLog",
    "ShiNode",
    "SiNode",
    "Sign",
    "Sinc",
    "SingularityFunctionNode",
    "Acos",
    "Acosh",
    "Acot",
    "Acoth",
    "Acsc",
    "Acsch",
    "Asec",
    "Asech",
    "Asin",
    "Asinh",
    "Atan",
    "Atanh",
    "BesselIs",
    "BesselKs",
    "Cos",
    "Cosh",
    "Cot",
    "Coth",
    "Csc",
    "Csch",
    "Eis",
    "MinMaxBase",
    "Max",
    "Min",
    "Sec",
    "Sech",
    "Sin",
    "Sinh",
    "Tan",
    "Tanh",
    "Zeta",
];

/// The classes whose expansion is SymPy's generic one by derivatives or
/// Taylor terms (`generic_nseries`).
const GENERIC_NSERIES: &[&str] = &[
    "Adjoint",
    "AiryAiPrime",
    "AiryAis",
    "AiryBiPrime",
    "AiryBis",
    "Andre",
    "AngerJ",
    "AssocLaguerre",
    "AssocLegendre",
    "Atan2",
    "Bell",
    "Bernoulli",
    "Beta",
    "BetaInc",
    "BetaIncRegularized",
    "Binomial",
    "ChebyshevT",
    "ChebyshevU",
    "Conjugate",
    "DiGamma",
    "DiracDelta",
    "DirichletEta",
    "DivisorSigma",
    "EllipticF",
    "Erf",
    "Erf2",
    "Erf2inv",
    "Erfc",
    "Erfcinv",
    "Erfi",
    "Erfinv",
    "Erfs",
    "Euler",
    "Factorial2",
    "FallingFactorial",
    "Fibonacci",
    "FresnelC",
    "FresnelS",
    "Gegenbauer",
    "Genocchi",
    "Hankel1",
    "Hankel2",
    "Harmonic",
    "Heaviside",
    "Hermite",
    "HermiteProb",
    "Im",
    "Jacobi",
    "JacobiSymbol",
    "KelvinBei",
    "KelvinBer",
    "KelvinKei",
    "KelvinKer",
    "KroneckerDeltaNode",
    "KroneckerSymbol",
    "Laguerre",
    "Legendre",
    "LegendreSymbol",
    "LerchPhi",
    "LommelS1",
    "LommelS2",
    "LowerGamma",
    "Lucas",
    "MarcumQ",
    "MathieuC",
    "MathieuCPrime",
    "MathieuS",
    "MathieuSPrime",
    "MittagLeffler",
    "Mobius",
    "MultiGamma",
    "ParabolicCylinderD",
    "ParabolicCylinderV",
    "Partition",
    "PeriodicArgument",
    "PolarLift",
    "PolyGamma",
    "PrimeNu",
    "PrimeOmega",
    "PrimePi",
    "PrincipalBranch",
    "Re",
    "ReducedTotient",
    "Rem",
    "RiemannXi",
    "RisingFactorial",
    "SphericalHankel1",
    "SphericalHankel2",
    "SphericalJ",
    "SphericalY",
    "Stieltjes",
    "StruveH",
    "StruveL",
    "Subfactorial",
    "Totient",
    "Transpose",
    "TriGamma",
    "Tribonacci",
    "UDivisorSigma",
    "UpperGamma",
    "WeberE",
    "WhittakerM",
    "WhittakerW",
    "WrightPhi",
    "YnmNode",
    "Zeta",
    "ZnmNode",
];

/// The classes whose `nargs` is not `{1}` (the others take one argument).
const NOT_ONE_ARGUMENT: &[&str] = &[
    "AngerJ",
    "AppellF1",
    "AssocLaguerre",
    "AssocLegendre",
    "Atan2",
    "Bell",
    "Bernoulli",
    "BesselI",
    "BesselIs",
    "BesselJ",
    "BesselK",
    "BesselKs",
    "BesselY",
    "Beta",
    "BetaInc",
    "BetaIncRegularized",
    "Binomial",
    "ChebyshevT",
    "ChebyshevU",
    "DiracDelta",
    "DirichletEta",
    "DivisorSigma",
    "EllipticE",
    "EllipticF",
    "EllipticPi",
    "Erf2",
    "Erf2inv",
    "Euler",
    "Expint",
    "FallingFactorial",
    "Fibonacci",
    "Gegenbauer",
    "Genocchi",
    "Hankel1",
    "Hankel2",
    "Harmonic",
    "Heaviside",
    "Hermite",
    "HermiteProb",
    "Jacobi",
    "JacobiSymbol",
    "KelvinBei",
    "KelvinBer",
    "KelvinKei",
    "KelvinKer",
    "KroneckerDeltaNode",
    "KroneckerSymbol",
    "Laguerre",
    "LambertW",
    "Legendre",
    "LegendreSymbol",
    "LerchPhi",
    "LeviCivitaNode",
    "LommelS1",
    "LommelS2",
    "LowerGamma",
    "MarcumQ",
    "MathieuC",
    "MathieuCPrime",
    "MathieuS",
    "MathieuSPrime",
    "Max",
    "Min",
    "MittagLeffler",
    "MultiGamma",
    "ParabolicCylinderD",
    "ParabolicCylinderV",
    "PeriodicArgument",
    "PolyGamma",
    "PolyLog",
    "PrincipalBranch",
    "Rem",
    "RisingFactorial",
    "SingularityFunctionNode",
    "SphericalHankel1",
    "SphericalHankel2",
    "SphericalJ",
    "SphericalY",
    "Stieltjes",
    "StruveH",
    "StruveL",
    "Tribonacci",
    "UDivisorSigma",
    "UpperGamma",
    "WeberE",
    "WhittakerM",
    "WhittakerW",
    "WrightPhi",
    "YnmNode",
    "Zeta",
    "ZnmNode",
];

fn class_name(e: &Basic) -> String {
    e.class_name().to_string()
}

pub(crate) fn eval_as_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    match e.head() {
        Head::Add => add_leading_term(e, x, logx, cdir),
        Head::Mul => {
            let factors: Vec<Basic> = e
                .args()
                .iter()
                .map(|t| lt(t, x, logx, cdir))
                .collect::<PolyResult<_>>()?;
            mul(&factors)
        }
        Head::Pow => pow_leading_term(e, x, logx, cdir),
        Head::Order => Ok(e.clone()),
        Head::Function(Function::Exp) => exp_leading_term(e, x, logx, cdir),
        Head::Function(Function::Log) => log_leading_term(e, x, logx, cdir),
        Head::Function(f) if super::series_trig::is_trig(*f) => super::series_trig::leading_term(e, *f, x, logx, cdir),
        Head::Function(f) if super::series_inverse::is_inverse(*f) => {
            super::series_inverse::leading_term(e, *f, x, logx, cdir)
        }
        Head::Function(Function::Sinc) => {
            // the leading term of sin(arg)/arg (none before here nor in SymPy: limit(sinc(x), x, 0)
            // raised NotImplementedError)
            let arg: &Basic = &e.args()[0];
            if is(&subs(arg, x, &Basic::zero())?, Predicate::zero) != Some(false) {
                let quotient: Basic = div(&crate::functions::elementary::trigonometric::sin(arg)?, arg)?;
                return lt(&quotient, x, logx, cdir);
            }
            Ok(e.clone())
        }
        Head::Function(Function::Sign) => match sign_leading_term(e, x, logx, cdir)? {
            Some(found) => Ok(found),
            None => function_leading_term(e, x, logx, cdir),
        },
        Head::Function(Function::Mod) => {
            // not SymPy's, whose Mod has no leading term: the limit of Mod(x, 2) at 2 from the left was 0, where
            // Mod(x, 2) is x (sympy/sympy#32055 LF3) (`Mod._eval_as_leading_term`)
            match super::modulo::floor_form(e, x)? {
                Some(form) => lt(&form, x, logx, cdir),
                None => function_leading_term(e, x, logx, cdir),
            }
        }
        Head::Function(_) => {
            // the class methods _eval_as_leading_term of LerchPhi and PolyLog (that of PolyLog is its arm of
            // leading_term_rule; Zeta, whose SymPy class has a method, goes there below)
            if matches!(e.head(), Head::Function(Function::LerchPhi)) {
                if let Some(found) =
                    crate::functions::special::zeta_functions::leading_term_at_the_argument_one(e, x, logx, cdir)?
                {
                    return Ok(found);
                }
            }
            if matches!(e.head(), Head::Function(Function::PolyLog)) {
                if let Some(found) = crate::functions::leading_terms::leading_term_rule(e, x, logx, cdir)? {
                    return Ok(found);
                }
            }
            if matches!(e.head(), Head::Function(Function::Erfs | Function::Eis)) {
                if let Some(found) = crate::functions::special::error_functions::helper_leading_term(e, x, logx, cdir)?
                {
                    return Ok(found);
                }
            }
            // (those of LowerGamma, UpperGamma, Beta and of the helpers of the modified Bessel functions)
            if let Some(found) = crate::functions::aseries::class_leading_term(e, x, logx, cdir)? {
                return Ok(found);
            }
            // (and those of the helpers of the tractable forms)
            if let Head::Function(f) = e.head() {
                if crate::functions::special::tractable::is_tractable_helper(*f) {
                    return crate::functions::special::tractable::helper_leading_term(e, x, logx, cdir);
                }
            }
            function_leading_term(e, x, logx, cdir)
        }
        Head::Series(_) => crate::series::nodes::leading_term(e, x, logx, cdir),
        Head::Undefined(_) => Ok(e.clone()),
        Head::Subs => {
            // (the substitution first: the term was left in the bound variable,
            // Subs(sin(y), y, x) had the leading term y)
            let mut done: Basic = crate::core::function::doit(e)?;
            if !matches!(done.head(), Head::Subs) {
                return lt(&done, x, logx, cdir);
            }
            if done.args()[1].args().contains(x) {
                let name: String = match x.head() {
                    Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
                    _ => x.to_string(),
                };
                let rule: std::collections::HashMap<Basic, Basic> =
                    std::collections::HashMap::from([(x.clone(), Dummy::new(&name, &[]).0)]);
                done = crate::core::traversal::rename_bound(&done, &rule)?;
            }
            // a derivative of an undefined function at a point: regular there
            let (expr, variables, point) = (&done.args()[0], done.args()[1].args(), done.args()[2].args());
            let limits: Vec<Basic> = point
                .iter()
                .map(|p| subs(p, x, &Basic::zero()))
                .collect::<PolyResult<_>>()?;
            if !expr.free_symbols().contains(x) && limits.len() == 1 && yes(&limits[0], Predicate::zero) {
                let inner: Basic = lt(expr, &variables[0], None, &Basic::zero())?;
                let term: Basic = subs(&inner, &variables[0], &point[0])?;
                return if matches!(term.head(), Head::Subs) {
                    Ok(term)
                } else {
                    lt(&term, x, logx, cdir)
                };
            }
            let term: Basic = crate::core::function::subs_node(&lt(expr, x, logx, cdir)?, variables.to_vec(), limits);
            let undefined: bool = has_any(&term, &|n| {
                matches!(
                    n.head(),
                    Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
                )
            });
            Ok(if undefined { e.clone() } else { term })
        }
        Head::Derivative => {
            // the derivative of the first term of the series with a
            // nonzero derivative
            let mut terms = LSeries::new(&e.args()[0], Some(x), &Basic::zero(), "+", None, &Basic::zero())?;
            if crate::core::function::has_symbolic_order(e) {
                // the derivative of symbolic order of the first term stays
                return match terms.next_term()? {
                    Some(term) => crate::core::function::derivative_node_orders(
                        &term,
                        &crate::core::function::derivative_orders(e),
                    ),
                    None => Ok(Basic::zero()),
                };
            }
            let counts: Vec<(Basic, u64)> = crate::core::function::derivative_counts(e);
            let mut d: Basic = Basic::zero();
            while let Some(term) = terms.next_term()? {
                d = crate::core::function::diff(&term, &counts)?;
                if !is_zero_number(&d) {
                    break;
                }
            }
            Ok(d)
        }
        Head::Hyper => hyper_leading_term(e, x, logx, cdir),
        Head::MeijerG => meijerg_leading_term(e, x, logx, cdir),
        Head::Integral => crate::integrals::integral::as_leading_term(e, x, logx, cdir),
        Head::Piecewise => piecewise_leading_term(e, x, cdir),
        // Expr._eval_as_leading_term, which the other classes keep (Sum,
        // Product, NonElementaryIntegral, RootSum, Limit): the node itself
        _ => Ok(e.clone()),
    }
}

/// The sign of the leading term `c*x**e` of the argument (`e` real):
/// `sign(c)` from the right, `sign(c)*(-1)**e` for an integer `e` from the
/// left; `None` for the rule of every function. (That rule went through the
/// series of the argument, and the leading term of `sign(exp(a*x) - 1)` was 1
/// for a real `a`, the limit of `sign(exp(a/x) - 1)` at `oo` too, where it is
/// `sign(a)`; SymPy 1.14 has no rule and raises.)
/// (`Sign._eval_as_leading_term`)
fn sign_leading_term(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::sign;
    let argument: &Basic = &f.args()[0];
    if !argument.has(x) {
        return Ok(None);
    }
    let (c, ex) = match leadterm(argument, x, logx, cdir) {
        Ok(found) => found,
        Err(err) if caught(&err, true, true, false, true) => (argument.clone(), Basic::zero()),
        Err(err) => return Err(err),
    };
    if !c.has(x) && yes(&ex, Predicate::extended_real) && !yes(&c, Predicate::zero) {
        if *cdir == Basic::one() || yes(x, Predicate::positive) {
            return Ok(Some(sign(&c)?));
        }
        if *cdir == Basic::negative_one() && ex.is_integer_value() {
            return Ok(Some(mul(&[sign(&c)?, pow(&Basic::negative_one(), &ex)?])?));
        }
    }
    if yes(&c, Predicate::zero) && yes(cdir, Predicate::extended_real) {
        // an argument whose leading term is 0: 0 near the point, or flat there (not SymPy's, for which the
        // limit of sign(floor(x)) at 1/2 was 1; sympy/sympy#32055 LF10)
        if let Some(side) = super::series_inverse::side_along(argument, x, cdir)? {
            return Ok(Some(int(side)));
        }
    }
    Ok(None)
}

/// `DefinedFunction._eval_as_leading_term`: the rule of the class, or the
/// value at the limits of the arguments when they tend to them faster than
/// any power of `x`.
fn function_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let found: Basic = match dispatched_leading_term(e, x, logx, cdir) {
        Ok(found) => found,
        Err(err @ PolyError::Pole(_)) => {
            return match flat_leading_term(e, x, logx, cdir)? {
                Some(flat) => Ok(flat),
                None => Err(err),
            };
        }
        Err(err) => return Err(err),
    };
    if matches!(found.head(), Head::NaN) && e.has(x) {
        // (the leading term of gamma(1 + exp(-1/x)) was nan)
        if let Some(flat) = flat_leading_term(e, x, logx, cdir)? {
            return Ok(flat);
        }
    }
    Ok(found)
}

/// `DefinedFunction._dispatched_leading_term`.
fn dispatched_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    if let Some(regular) = crate::functions::regular_form(e, x)? {
        return lt(&regular, x, logx, cdir);
    }
    let name: String = class_name(e);
    if OWN_LEADING_TERM.contains(&name.as_str()) {
        // the ported rules of the classes without a method of their own
        if let Some(found) = crate::functions::leading_terms::leading_term_rule(e, x, logx, cdir)? {
            return Ok(found);
        }
    }
    generic_leading_term(e, x, logx, cdir)
}

/// The verdicts of [`equation_near_zero`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum NearZero {
    Holds,
    Fails,
    Undecided,
    Other,
}

/// Whether the equation, inequation or inequality `c` in `x` whose sides
/// are equal at `x = 0` holds for the small `x` which are not zero, on the
/// side `cdir` for an inequality; `Other` for another condition
/// (`_equation_near_zero`). The difference of the sides of an equation
/// without other symbols is not zero next to 0 (the zeros of an analytic
/// function are isolated); with parameters the verdict is `Undecided`. An
/// inequality has the sign of the leading term of the difference on the
/// side of the limit.
fn equation_near_zero(c: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<NearZero> {
    use crate::core::basic::RelOp;
    let Head::Relational(op) = c.head() else {
        return Ok(NearZero::Other);
    };
    let op: RelOp = *op;
    if !c.free_symbols().contains(x) {
        return Ok(NearZero::Other);
    }
    let equation: bool = matches!(op, RelOp::Eq | RelOp::Ne);
    let difference: Basic = crate::core::add::sub(&c.args()[0], &c.args()[1])?;
    let at: Basic = crate::core::subs::subs(&difference, x, &Basic::zero())?;
    if crate::core::logic::is_boolean(&at) || is(&at, Predicate::zero) != Some(true) {
        return Ok(NearZero::Other);
    }
    let free = difference.free_symbols();
    if free.len() != 1 || !free.contains(x) {
        return Ok(if equation { NearZero::Undecided } else { NearZero::Other });
    }
    let simplified: Basic =
        crate::simplify::simplify::simplify(&difference, &crate::simplify::simplify::Options::default())?;
    if simplified == Basic::zero() {
        return Ok(if matches!(op, RelOp::Eq | RelOp::Ge | RelOp::Le) {
            NearZero::Holds
        } else {
            NearZero::Fails
        });
    }
    if equation {
        return Ok(if op == RelOp::Eq {
            NearZero::Fails
        } else {
            NearZero::Holds
        });
    }
    if is(cdir, Predicate::zero) != Some(false) {
        return Ok(NearZero::Other);
    }
    let side: Basic = match as_leading_term(&difference, std::slice::from_ref(x), None, cdir)
        .and_then(|l| crate::core::subs::subs(&l, x, cdir))
    {
        Ok(side) => side,
        Err(PolyError::NotImplemented(_) | PolyError::Value(_)) => return Ok(NearZero::Other),
        Err(e) => return Err(e),
    };
    if crate::core::logic::is_boolean(&side)
        || is(&side, Predicate::real) != Some(true)
        || is(&side, Predicate::zero) != Some(false)
    {
        return Ok(NearZero::Other);
    }
    let positive: bool = is(&side, Predicate::positive) == Some(true);
    Ok(if positive == matches!(op, RelOp::Gt | RelOp::Ge) {
        NearZero::Holds
    } else {
        NearZero::Fails
    })
}

/// The leading term of a piecewise expression: that of the first piece
/// whose condition holds next to `x = 0` (`Piecewise._eval_as_leading_term`).
fn piecewise_leading_term(e: &Basic, x: &Basic, cdir: &Basic) -> R {
    for (index, pair) in e.args().iter().enumerate() {
        let (expr, c) = (&pair.args()[0], &pair.args()[1]);
        if matches!(c.head(), Head::BooleanTrue) {
            return as_leading_term(expr, std::slice::from_ref(x), None, &Basic::zero());
        }
        if !c.free_symbols().contains(x) && !matches!(c.head(), Head::BooleanFalse) {
            // not SymPy's: a condition on the parameters only, undecided, keeps its case (the leading term of
            // Piecewise((0, Ne(a, 0)), (x, True)) was that of x, sympy/sympy#30249)
            let rest: Vec<(Basic, Basic)> = e.args()[index + 1..]
                .iter()
                .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
                .collect();
            if rest.is_empty() {
                return Err(PolyError::NotImplemented(format!("as_leading_term({}, {})", e, x)));
            }
            let otherwise: Basic = crate::functions::elementary::piecewise::piecewise(&rest)?;
            let leading =
                |piece: &Basic| -> R { as_leading_term(piece, std::slice::from_ref(x), None, &Basic::zero()) };
            return crate::functions::elementary::piecewise::piecewise(&[
                (leading(expr)?, c.clone()),
                (leading(&otherwise)?, crate::core::logic::true_()),
            ]);
        }
        let near: NearZero = equation_near_zero(c, x, cdir)?;
        if near == NearZero::Undecided {
            // not SymPy's: an equation in x and parameters which holds at x = 0 need not hold next to it
            return Err(PolyError::NotImplemented(format!(
                "as_leading_term({}, {}): the condition {} next to 0",
                e, x, c
            )));
        }
        if near == NearZero::Holds {
            return as_leading_term(expr, std::slice::from_ref(x), None, &Basic::zero());
        }
        if near == NearZero::Other {
            match crate::core::subs::subs(c, x, &Basic::zero())?.head() {
                Head::BooleanTrue => return as_leading_term(expr, std::slice::from_ref(x), None, &Basic::zero()),
                Head::BooleanFalse => {}
                // (not SymPy's: a condition which the parameters decide at 0
                // was passed over as false, so that the leading term of
                // Piecewise((sin(x)/x, (x < 1) & (y > 0)), (x, True)) was x for
                // every y, sympy/sympy#32181 PC12)
                _ => {
                    return Err(PolyError::NotImplemented(format!(
                        "as_leading_term({}, {}): the condition {} at 0",
                        e, x, c
                    )))
                }
            }
        }
    }
    Err(PolyError::NotImplemented(format!("as_leading_term({}, {})", e, x)))
}

/// `Function._eval_as_leading_term`: the function itself, unless an
/// argument vanishes at `x = 0`.
// PORTED FROM SYMPY: sympy/functions/special/hyper.py:hyper._eval_as_leading_term
/// 1 when the argument vanishes, otherwise SymPy's generic rule of
/// functions on the argument (`Hyper._eval_as_leading_term`).
fn hyper_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let zero: Basic = Basic::zero();
    let arg: &Basic = &e.args()[2];
    let mut x0: Basic = crate::core::subs::subs(arg, x, &zero)?;
    if matches!(x0.head(), Head::NaN) {
        let negative: bool = is(&crate::functions::elementary::complexes::re(cdir)?, Predicate::negative) == Some(true);
        x0 = crate::core::limits::limit(arg, x, &zero, if negative { "-" } else { "+" })?;
    }
    if x0 == zero {
        // 1 when the terms of the series tend to 0: not with a parameter
        // which is infinite at 0, nor with a lower one tending to a
        // nonpositive integer (hyper([1], [x], x) tends to 2)
        if crate::functions::special::hyper::parameters_depend(e, x)
            && !crate::functions::special::hyper::continuous_parameters(e, x)?
        {
            let value: Option<Basic> =
                match crate::functions::special::hyper::pole_in_a_lower_parameter(e, x, &x0, logx, cdir)? {
                    Some(v) => Some(v),
                    None => crate::functions::special::hyper_confluence::confluent_value(e, x, cdir)?,
                };
            return value
                .ok_or_else(|| not_implemented("hyper has no _eval_as_leading_term routine for these parameters"));
        }
        return Ok(Basic::one());
    }
    if crate::functions::special::hyper::parameters_depend(e, x) {
        // not SymPy's (it raises AttributeError, sympy/sympy#31017 C5): the
        // value at the limits of the parameters where the series converges
        // locally uniformly in them
        let mut value: Option<Basic> = crate::functions::special::hyper::value_at_parameters(e, x, &x0)?;
        if value.is_none() {
            value = crate::functions::special::hyper::pole_in_a_lower_parameter(e, x, &x0, logx, cdir)?;
        }
        if value.is_none() {
            value = crate::functions::special::hyper_confluence::confluent_value(e, x, cdir)?;
        }
        return value.ok_or_else(|| not_implemented("hyper has no _eval_as_leading_term routine for these parameters"));
    }
    let lead: Basic = as_leading_term(arg, std::slice::from_ref(x), logx, &zero)?;
    let o: Basic = order(&Basic::one(), &[(x.clone(), zero.clone())])?;
    if lead.free_symbols().contains(x) && crate::core::order::contains(&o, &lead)? == Some(true) {
        return Err(PolyError::NotImplemented(
            "hyper has no _eval_as_leading_term routine".to_string(),
        ));
    }
    let contained: bool = crate::core::order::contains(&o, &lead)? == Some(true);
    if is(&x0, Predicate::infinite) == Some(true) || (lead.free_symbols().contains(x) && !contained) {
        // not SymPy's, which answers the function itself, as if it were
        // bounded and not 0 (x*exp(-x)*hyper((1,), (2,), x) at oo); the
        // asymptotic expansions at infinity where they are known
        if let Some(found) = crate::functions::special::meijerg_expansions::hyper_leading_term_at_infinity(
            e.args()[0].args(),
            e.args()[1].args(),
            arg,
            x,
            logx,
            cdir,
        )? {
            return Ok(found);
        }
        return Err(PolyError::NotImplemented(
            "hyper has no leading term where its argument is infinite".to_string(),
        ));
    }
    if crate::functions::special::hyper::singular_at(e, &x0)? {
        // not SymPy's, which answers the function itself here too: its limit of hyper((1, 1), (3,), x) at 1
        // is zoo (the value is 2), that of sqrt(1 - x)*hyper((1, 1), (3/2,), x) is 0 (pi/2)
        let w: Option<Basic> = distance_from_one(e, x, logx, cdir)?;
        let s: Basic = crate::core::add::sub(&add(e.args()[1].args())?, &add(e.args()[0].args())?)?;
        let mut behaviour: Option<Basic> = match w {
            Some(w) if is(&s, Predicate::zero) != Some(true) => {
                crate::functions::special::hyper::behaviour_at_one(e, &w)?
            }
            _ => None,
        };
        if behaviour.is_none() {
            behaviour = crate::functions::special::hyper::leading_term_at_one(e, x, logx, cdir)?;
        }
        return behaviour.ok_or_else(|| {
            PolyError::NotImplemented("hyper has no leading term at the singular point 1 here".to_string())
        });
    }
    Ok(e.clone())
}

/// The leading term of `1 - argument` at `x = 0` when it is positive on
/// the side `cdir` (the argument tends to 1 from below, where the function
/// is its series), `None` otherwise (`Hyper._distance_from_one`).
fn distance_from_one(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let rest: Basic = crate::core::add::sub(&Basic::one(), &e.args()[2])?;
    let w: Basic = as_leading_term(&rest, std::slice::from_ref(x), logx, cdir)?;
    if is(cdir, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let side: Basic = subs(&w, x, cdir)?;
    if crate::core::logic::is_boolean(&side) || is(&side, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    Ok(Some(w))
}

/// The parameter lists of a `MeijerG` node.
fn g_data(e: &Basic) -> crate::functions::special::meijerg_expansions::GammaData {
    let [an, aother, bm, bother] = crate::functions::special::hyper::meijerg_lists(e);
    crate::functions::special::meijerg_expansions::GammaData::new(an, aother, bm, bother)
}

/// Whether the argument of a `MeijerG` node with parameters free of `x` tends
/// to 0 or to an infinity as `x` tends to 0 from the side `cdir`
/// (`MeijerG._at_zero_or_infinity`).
fn at_zero_or_infinity(e: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<bool> {
    if node_parameters(e).iter().any(|a| a.free_symbols().contains(x)) || !e.args()[2].free_symbols().contains(x) {
        return Ok(false);
    }
    let negative: bool = is(&crate::functions::elementary::complexes::re(cdir)?, Predicate::negative) == Some(true);
    match crate::core::limits::limit(&e.args()[2], x, &Basic::zero(), if negative { "-" } else { "+" }) {
        Ok(x0) => Ok(is(&x0, Predicate::zero) == Some(true) || is(&x0, Predicate::infinite) == Some(true)),
        Err(err) if caught(&err, true, true, false, false) => Ok(false),
        Err(err) => Err(err),
    }
}

/// `MeijerG._eval_as_leading_term`: where the argument tends to 0 or to an
/// infinity, the first residues of the Mellin-Barnes integral (not SymPy's: it
/// takes the leading term of the closed form, and recursed without end on a
/// function without one); otherwise SymPy's rule.
///
/// Symbolic parameters are generic (two collide only when their difference is
/// an integer); the leading term is 0 where the residue series converges and
/// has no term; where it has none and diverges (`G^{q,0}_{p,q}` at infinity) the
/// exponential of Luke's expansion is kept as a factor.
fn meijerg_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    if at_zero_or_infinity(e, x, cdir)? {
        let found: Option<Basic> =
            crate::functions::special::meijerg_expansions::g_leading_term(&g_data(e), &e.args()[2], x, logx, cdir)?;
        if let Some(found) = found {
            return Ok(found);
        }
    }
    let closed: Basic =
        crate::simplify::hyperexpand::hyperexpand(e, false, crate::simplify::hyperexpand::Rewrite::Default, None)?;
    if closed.preorder().iter().any(|n| matches!(n.head(), Head::MeijerG)) {
        return Err(PolyError::NotImplemented(format!(
            "meijerg has no leading term here: {}",
            e
        )));
    }
    as_leading_term(&closed, std::slice::from_ref(x), logx, cdir)
}

/// The node with its parameters and the argument `w` (the Python's
/// `Hyper(ap, bq, w)` and `MeijerG(an, aother, bm, bother, w)`, as given).
fn with_argument(e: &Basic, w: &Basic) -> Basic {
    Basic::new(
        e.head().clone(),
        vec![e.args()[0].clone(), e.args()[1].clone(), w.clone()],
    )
}

/// The parameters of a `Hyper` or `MeijerG` node, in the Python's order
/// (`ap + bq`, `an + aother + bm + bother`).
fn node_parameters(e: &Basic) -> Vec<Basic> {
    e.args()[..2]
        .iter()
        .flat_map(|t| {
            if matches!(e.head(), Head::MeijerG) {
                t.args().iter().flat_map(|l| l.args().to_vec()).collect::<Vec<Basic>>()
            } else {
                t.args().to_vec()
            }
        })
        .collect()
}

/// `_generic_function_nseries` of a node whose only expression argument is
/// `z` (the parameter tuples are not expressions): `None` for an argument
/// going to an infinity (these classes have no `_eval_aseries`), the
/// series by the derivatives otherwise.
fn node_generic_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let z0: Basic = crate::core::limits::limit(&e.args()[2], x, &Basic::zero(), side_of(cdir))?;
    if is(&z0, Predicate::finite) == Some(false) {
        return Ok(None);
    }
    Ok(Some(derivative_series(
        e,
        x,
        n,
        logx,
        cdir,
        Some(std::slice::from_ref(&z0)),
    )?))
}

/// The side of the limits of the arguments in the generic expansion: `-`
/// for a negative number `cdir` (SymPy: from the right always, so that
/// `(erf(1/x) + 1)/x` had the limit `-oo` at 0 from the left).
fn side_of(cdir: &Basic) -> &'static str {
    if crate::core::assumptions::is_number(cdir) && yes(cdir, Predicate::negative) {
        "-"
    } else {
        "+"
    }
}

/// SymPy's generic expansion when an argument goes to an infinity
/// (`_asymptotic_nseries`): `PoleError` when a leading term goes to one
/// (no `_eval_aseries`); otherwise, the argument growing like `log(x)`,
/// the node at `a0 + p` expanded in `p` with `p` the rest of the series
/// of the argument.
fn asymptotic_node_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    let zero: Basic = Basic::zero();
    let name: &str = if matches!(e.head(), Head::MeijerG) {
        "meijerg"
    } else {
        "hyper"
    };
    let parameters: Vec<Basic> = node_parameters(e);
    let z: &Basic = &e.args()[2];
    let mut args: Vec<Basic> = parameters.clone();
    args.push(z.clone());
    let mut a0: Vec<Basic> = Vec::new();
    for a in &args {
        let leading: Basic = as_leading_term(a, std::slice::from_ref(x), logx, &zero)?;
        a0.push(crate::core::limits::limit(&leading, x, &zero, "+")?);
    }
    let infinite = |t: &Basic| {
        t.preorder().iter().any(|u| {
            matches!(
                u.head(),
                Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
            )
        })
    };
    if a0.iter().any(infinite) {
        let points: Vec<String> = args
            .iter()
            .map(|a| crate::core::limits::limit(a, x, &zero, "+").map(|v| v.to_string()))
            .collect::<PolyResult<_>>()?;
        return Err(pole_error(&format!(
            "Asymptotic expansion of {} around [{}] is not implemented.",
            name,
            points.join(", ")
        )));
    }
    if parameters.iter().any(|a| a.free_symbols().contains(x)) {
        return Err(PolyError::NotImplemented(format!(
            "the parameters of {} depend on {}",
            name, x
        )));
    }
    let z0: Basic = a0[a0.len() - 1].clone();
    let series: Basic = eval_nseries(z, x, n, logx, &zero)?;
    let rest: Basic = sub(&series, &z0)?;
    if !rest.has(x) {
        return Ok(with_argument(e, &z0));
    }
    let p: Basic = Dummy::new("p", &[]).0;
    let s: Basic = eval_nseries(&with_argument(e, &add(&[z0, p.clone()])?), &p, n, logx, &zero)?;
    let o: Option<Basic> = get_o(&s)?;
    let terms: Basic = remove_o(&s)?;
    let expanded: Basic = expand(&subs(&terms, &p, &rest)?)?;
    match o {
        None => Ok(expanded),
        Some(o) => {
            let big: Basic = subs(&o.args()[0], &p, &rest)?;
            add(&[expanded, order(&big, &[(x.clone(), zero.clone())])?])
        }
    }
}

/// `hyper._eval_nseries`: the power series when the argument is `x`
/// itself, else the generic expansion, hyperexpanded; `meijerg`'s is the
/// generic expansion (SymPy's `Function._eval_nseries`).
fn hyper_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let zero: Basic = Basic::zero();
    let arg: &Basic = &e.args()[2];
    if matches!(e.head(), Head::MeijerG) {
        if at_zero_or_infinity(e, x, cdir)? {
            // not SymPy's: the expansions by the residues of the Mellin-Barnes integral (the series at 0 of
            // meijerg(((1/3,), (1/2,)), ((1/7, 2/9), (1/5,)), x) was meijerg(..., 0) + O(x), its value at 0 being
            // 0, and the limits at infinity of the functions without a closed form stayed)
            use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
            let found: Option<Basic> =
                crate::functions::special::meijerg_expansions::g_expansion(&g_data(e), arg, x, n, logx, cdir)?;
            if let Some(found) = found {
                return Ok(found);
            }
            let closed: Basic = hyperexpand(e, false, Rewrite::Default, None)?;
            if closed
                .preorder()
                .iter()
                .any(|n| matches!(n.head(), Head::MeijerG | Head::NaN | Head::ComplexInfinity))
            {
                return Err(pole_error(&format!("meijerg has no expansion here: {}", e)));
            }
            return eval_nseries(&closed, x, n, logx, cdir);
        }
        return match node_generic_nseries(e, x, n, logx, cdir) {
            Ok(Some(g)) => Ok(g),
            Ok(None) => asymptotic_node_nseries(e, x, n, logx),
            Err(err @ PolyError::Pole(_)) => {
                // the derivatives at 0 are zoo*meijerg(..., 0), the terms of SymPy's series; the closed form
                // has one
                use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
                let closed: Basic = hyperexpand(e, false, Rewrite::Default, None)?;
                if closed
                    .preorder()
                    .iter()
                    .any(|n| matches!(n.head(), Head::MeijerG | Head::NaN | Head::ComplexInfinity))
                {
                    return Err(err);
                }
                eval_nseries(&closed, x, n, logx, cdir)
            }
            Err(err) => Err(err),
        };
    }
    let x0: Basic = crate::core::limits::limit(arg, x, &zero, "+")?;
    let parameters_depend: bool = crate::functions::special::hyper::parameters_depend(e, x);
    if parameters_depend && !crate::functions::special::hyper::analytic_in_parameters(e, x, &x0)? {
        // not SymPy's: the expansion by the derivatives at x = 0 is that of a function analytic there,
        // and the function at x = 0 is not its limit at a pole of a lower parameter
        return crate::functions::special::hyper_confluence::confluent_nseries(e, x, n, logx, cdir)?
            .ok_or_else(|| not_implemented("hyper has no series at these parameters"));
    }
    if !parameters_depend && crate::functions::special::hyper::singular_at(e, &x0)? {
        // not SymPy's: the expansion by the derivatives at the singular point 1 (hyper((1, 1), (3,), 1 + x)
        // was 2 + zoo*x + O(x**2)); that of the closed form, from below
        use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
        let closed: Basic = hyperexpand(e, false, Rewrite::Default, None)?;
        let unusable: bool = closed.preorder().iter().any(|n| {
            matches!(
                n.head(),
                Head::Hyper
                    | Head::MeijerG
                    | Head::NaN
                    | Head::ComplexInfinity
                    | Head::Function(Function::EllipticK | Function::EllipticE)
            )
        }) || crate::functions::special::hyper::has_polar(&closed);
        if !(distance_from_one(e, x, logx, cdir)?.is_none() || unusable) {
            match eval_nseries(&closed, x, n, logx, cdir) {
                Ok(series) => return Ok(series),
                Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {}
                Err(PolyError::Pole(_) | PolyError::Value(_)) => {}
                Err(err) => return Err(err),
            }
        }
        // the terms of the expansion at 1 which are known, to the order asked or not at all (the value
        // at 1 with an order term for the rest was once given: where the value cancels, the limit of
        // (hyper((1/3, 1/2), (2,), x) - value)/(1 - x) was then taken for 0; it is minus the derivative)
        return match crate::functions::special::hyper::nseries_at_one(e, x, n, logx, cdir)? {
            Some(expansion) => Ok(expansion),
            None => Err(PolyError::NotImplemented(
                "hyper has no series at the singular point 1".to_string(),
            )),
        };
    }
    if !(arg == x && x0 == zero) {
        use crate::functions::special::hyper::{has_polar, with_parameter_derivatives};
        use crate::simplify::hyperexpand::{hyperexpand, Rewrite};
        let found: PolyResult<Option<Basic>> = match node_generic_nseries(e, x, n, logx, cdir) {
            Err(err @ PolyError::Pole(_)) => {
                // not SymPy's (nan): an argument tending to 0 with no value at 0, x*log(x), whose terms are put into
                // the series one by one (sympy/sympy#32178 HH4)
                let composed: Option<Basic> = if parameters_depend || x0 != zero {
                    None
                } else {
                    composed_nseries(e, x, n, logx, cdir)?
                };
                return match composed {
                    Some(series) => hyperexpand(&series, false, Rewrite::Default, None),
                    None => Err(err),
                };
            }
            other => other,
        };
        let generic: Basic = match found? {
            Some(g) => g,
            None => {
                if !parameters_depend && is(&x0, Predicate::infinite) == Some(true) {
                    // not SymPy's (PoleError): the asymptotic expansions at infinity
                    let found: Option<Basic> =
                        crate::functions::special::meijerg_expansions::hyper_expansion_at_infinity(
                            e.args()[0].args(),
                            e.args()[1].args(),
                            arg,
                            x,
                            n,
                            logx,
                            cdir,
                        )?;
                    if let Some(found) = found {
                        return Ok(found);
                    }
                }
                asymptotic_node_nseries(e, x, n, logx)?
            }
        };
        let evaluated: Basic = with_parameter_derivatives(&generic)?;
        let with_derivatives: bool = evaluated != generic;
        let generic: Basic = evaluated;
        let expanded: Basic = hyperexpand(&generic, false, Rewrite::Default, None)?;
        let depends: bool = e.args()[0].has(x) || e.args()[1].has(x);
        let undefined: bool = expanded
            .preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity));
        if depends && undefined {
            // a closed form in a parameter with a removable singularity
            return Ok(generic);
        }
        if with_derivatives && has_polar(&expanded) && !has_polar(&generic) {
            // function by function, without those whose closed form is on
            // another sheet
            let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
            for h in generic.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Hyper))) {
                let closed: Basic = hyperexpand(&h, false, Rewrite::Default, None)?;
                if !has_polar(&closed) {
                    rules.insert(h, closed);
                }
            }
            if rules.is_empty() {
                return Ok(generic);
            }
            return crate::core::function::xreplace_evaluated(&generic, &rules);
        }
        return Ok(expanded);
    }
    use crate::functions::combinatorial::factorials::{factorial, rf};
    let mut terms: Vec<Basic> = Vec::new();
    for i in 0..n {
        let k: Basic = int(i);
        let num: Basic = mul(&e.args()[0]
            .args()
            .iter()
            .map(|a| rf(a, &k))
            .collect::<PolyResult<Vec<Basic>>>()?)?;
        let den: Basic = mul(&e.args()[1]
            .args()
            .iter()
            .map(|b| rf(b, &k))
            .collect::<PolyResult<Vec<Basic>>>()?)?;
        terms.push(mul(&[
            div(&num, &den)?,
            pow(arg, &k)?,
            pow(&factorial(&k)?, &int(-1))?,
        ])?);
    }
    add(&[add(&terms)?, order_at_zero(&pow(x, &int(n))?, x)?])
}

/// The value of `arg` at `x = 0`; where the substitution gives `nan`
/// (`sin(x)/x`) and the leading term is a finite constant, that constant;
/// where `arg` may jump at `x = 0` (see [`one_sided_value`]), the constant
/// leading term from the side `cdir` (`_value_at_zero`).
pub(crate) fn value_at_zero(arg: &Basic, x: &Basic, cdir: &Basic) -> R {
    let x0: Basic = crate::polys::polytools::cancel(&subs(arg, x, &Basic::zero())?, &[])?;
    if matches!(x0.head(), Head::NaN) {
        let leading: Basic = as_leading_term(arg, std::slice::from_ref(x), None, &Basic::zero())?;
        if !leading.has(x) && is(&leading, Predicate::finite) == Some(true) {
            return Ok(leading);
        }
        return Ok(x0);
    }
    one_sided_value(arg, x, &x0, cdir)
}

/// Whether `arg` has a function of `x` which may jump where its argument
/// is a real number (`floor`, `ceiling`, `frac`, `sign`, `Heaviside`,
/// `acot` at 0; `atan` at an infinity is `AccumBounds(-pi/2, pi/2)` by
/// substitution) (`_may_jump`).
fn may_jump(arg: &Basic, x: &Basic) -> bool {
    arg.preorder().iter().any(|node| {
        matches!(
            node.head(),
            Head::Function(
                Function::Floor
                    | Function::Ceiling
                    | Function::Frac
                    | Function::Sign
                    | Function::Heaviside
                    | Function::Acot
            )
        ) && node.has(x)
    })
}

/// The value `x0` of `arg` at `x = 0` found by substitution, replaced by
/// the constant leading term of `arg` from the side `cdir` when `arg` has a
/// function which may jump there (the substitution gives the value at the
/// point, not the one-sided limit: `acot(x)` is `pi/2` at 0 and tends to
/// `-pi/2` from the left, `floor(x)` is 0 and tends to `-1`; `sin(acot(x))`
/// at 0 from the left was 1, SymPy has the same for `exp` and `gamma`)
/// (`one_sided_value`).
pub(crate) fn one_sided_value(arg: &Basic, x: &Basic, x0: &Basic, cdir: &Basic) -> R {
    let bounded: bool = x0.preorder().iter().any(|n| matches!(n.head(), Head::AccumBounds));
    if !(bounded || may_jump(arg, x)) {
        return Ok(x0.clone());
    }
    let leading: Basic = match as_leading_term(arg, std::slice::from_ref(x), None, cdir) {
        Ok(leading) => leading,
        Err(err) if caught(&err, true, true, false, true) => return Ok(x0.clone()),
        Err(err) => return Err(err),
    };
    if !leading.has(x) && is(&leading, Predicate::finite) == Some(true) {
        return Ok(leading);
    }
    let (c, e) = crate::solvers::solvers::as_coeff_exponent(&leading, x)?;
    if !c.has(x) && is(&e, Predicate::positive) == Some(true) {
        // (a vanishing argument: atan(cos(atan(x))) at oo was AccumBounds(0, pi/4), the bounds of cos at
        // AccumBounds(-pi/2, pi/2))
        return Ok(Basic::zero());
    }
    Ok(x0.clone())
}

/// The functions which grow at most like a power of their argument at
/// infinity (on the log scale, below: of the order of a power of `logx`
/// there, never of a power of `x`) (`_SLOW_AT_INFINITY`).
const SLOW_AT_INFINITY: &[&str] = &["Harmonic", "LogGamma", "PolyGamma", "DiGamma", "TriGamma"];

/// `f` at the leading terms of its arguments when these are free of `x` and
/// in `logx` (`digamma(log(1/x))` is `digamma(-logx)`, a coefficient of
/// `x**0`), for a function in [`SLOW_AT_INFINITY`]; `None` otherwise. Not
/// SymPy's: the leading term kept the argument `-log(x)` while the other
/// terms of a sum had `logx`, and the term of the order of `log(x)` won over
/// the constant `log(-logx)`: the limit of `digamma(log(x)) - log(log(x))` at
/// `oo` was `oo`, it is 0 (sympy/sympy#32055 LG1) (`on_the_log_scale`).
pub(crate) fn on_the_log_scale(f: &Basic, x: &Basic, logx: &Basic, cdir: &Basic) -> PolyResult<Option<Basic>> {
    // (a symbol of its own for logx, which Gruntz's algorithm gives as -X)
    let lx: Basic = Dummy::new("logx", &[]).0;
    let back: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::from([(lx.clone(), logx.clone())]);
    let mut found: Vec<Basic> = Vec::new();
    let mut on_scale: bool = false;
    for a in f.args() {
        if !(crate::core::expr::is_expr(a) && a.has(x)) {
            found.push(a.clone());
            continue;
        }
        let lead: Basic = match lt(a, x, Some(&lx), cdir) {
            Ok(lead) => lead,
            Err(err) if caught(&err, true, true, false, true) => return Ok(None),
            Err(err) => return Err(err),
        };
        if lead.has(x) || !lead.has(&lx) {
            return Ok(None);
        }
        on_scale = true;
        found.push(lead.xreplace(&back));
    }
    if !on_scale {
        return Ok(None);
    }
    Ok(Some(crate::core::function::rebuild_evaluated(f, found)?))
}

pub(crate) fn generic_leading_term_pub(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    generic_leading_term(f, x, logx, cdir)
}

/// The function itself, unless an argument vanishes at `x = 0`: then the
/// class needs a rule of its own. An argument which jumps at `x = 0`
/// (`floor(x) + 1/3`) is replaced by its value from the side `cdir` (the
/// function was taken at the point: `zeta(floor(x) + 13/3)` at 0 from the
/// left was `zeta(13/3)`, SymPy has the same) (`_generic_leading_term`).
fn generic_leading_term(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    if let Some(l) = logx {
        if SLOW_AT_INFINITY.contains(&class_name(f).as_str()) {
            if let Some(slow) = on_the_log_scale(f, x, l, cdir)? {
                return Ok(slow);
            }
        }
        if f.is_function(Function::LogIntegral) {
            // li(z) = Ei(log(z)) on the log scale (sympy/sympy#32055 LG1)
            if let Some(found) = crate::functions::leading_terms::li_on_the_log_scale(&f.args()[0], x, l, cdir)? {
                return Ok(found);
            }
        }
    }
    let o: Basic = order_at_zero(&Basic::one(), x)?;
    let mut leads: Vec<Basic> = Vec::new();
    for a in f.args() {
        if crate::core::expr::is_expr(a) {
            leads.push(lt(a, x, logx, &Basic::zero())?);
        }
    }
    for l in &leads {
        if l.free_symbols().contains(x) && crate::core::order::contains(&o, l)? == Some(true) {
            if let Some(found) = leading_term_by_series(f, x, logx, cdir)? {
                return Ok(found);
            }
            return Err(not_implemented(&format!(
                "{} has no _eval_as_leading_term routine",
                f.class_name()
            )));
        }
    }
    let value: Option<Basic> = value_at(f, x, &Basic::zero())?;
    if let Some(value) = &value {
        if unknown_value(f, x, value)? {
            return Err(not_implemented(&format!(
                "{} has no value at this point",
                f.class_name()
            )));
        }
    }
    let singular: bool = value.as_ref().is_some_and(|v| is(v, Predicate::finite) == Some(false));
    if !f.free_symbols().is_empty() && (singular || infinite_argument(f, x, &leads)?) {
        // a singularity at the point (elliptic_k(1 - x), loggamma(1/x)): the node was its own leading term
        if let Some(found) = leading_term_by_series(f, x, logx, cdir)? {
            return Ok(found);
        }
    }
    let mut sided: Vec<Basic> = Vec::new();
    let mut moved: bool = false;
    for a in f.args() {
        if crate::core::expr::is_expr(a) && a.has(x) {
            let at: Basic = subs(a, x, &Basic::zero())?;
            let one: Basic = one_sided_value(a, x, &at, cdir)?;
            if one != at {
                moved = true;
                sided.push(one);
                continue;
            }
        }
        sided.push(a.clone());
    }
    if moved {
        return crate::core::function::rebuild_evaluated(f, sided);
    }
    Ok(f.clone())
}

thread_local! {
    /// The depth of the leading terms being found from series, bounded (a
    /// series which asks for the leading term of the function again does not
    /// recurse without end) (`_LEADING_BY_SERIES`).
    static LEADING_BY_SERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
const MAX_LEADING_BY_SERIES: usize = 3;

/// The depth put back at the end of the scope, a panic of a time limit
/// included.
struct LeadingBySeries(usize);

impl LeadingBySeries {
    fn deeper() -> LeadingBySeries {
        let depth: usize = LEADING_BY_SERIES.with(|d| d.get());
        LEADING_BY_SERIES.with(|d| d.set(depth + 1));
        LeadingBySeries(depth)
    }
}

impl Drop for LeadingBySeries {
    fn drop(&mut self) {
        LEADING_BY_SERIES.with(|d| d.set(self.0));
    }
}

/// The functions whose leading term at an argument going to an infinity is
/// that of their asymptotic series (the others, and the helpers of the
/// Gruntz algorithm, `_besseli`, `_erfs`, ..., stay their own leading terms)
/// (`_LEADING_BY_ASERIES`).
const LEADING_BY_ASERIES: &[&str] = &["LogGamma", "Expint", "AiryAi", "AiryBi"];

/// Whether an argument of `f` goes to an infinity at `x = 0` where `f` has
/// an asymptotic series of its own whose leading term is taken
/// (`_infinite_argument`).
fn infinite_argument(f: &Basic, x: &Basic, leads: &[Basic]) -> PolyResult<bool> {
    if !LEADING_BY_ASERIES.contains(&class_name(f).as_str()) {
        return Ok(false);
    }
    let o: Basic = order_at_zero(&Basic::one(), x)?;
    for a in leads {
        if a.free_symbols().contains(x) && crate::core::order::contains(&o, a)? != Some(true) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The variable `x` on the side `cdir` of 0: negative or positive.
fn side_dummy(cdir: &Basic) -> Basic {
    if side_of(cdir) == "-" {
        Dummy::new("x", &[(Predicate::negative, true)]).0
    } else {
        positive_dummy("x")
    }
}

fn replaced(e: &Basic, old: &Basic, new: &Basic) -> R {
    let rule: std::collections::HashMap<Basic, Basic> = [(old.clone(), new.clone())].into_iter().collect();
    crate::core::function::xreplace_evaluated(e, &rule)
}

/// The leading term of `f` at `x = 0` as that of its series, for the
/// functions without a rule of their own (the leading term of `polylog(2,
/// x)`, `loggamma(x)`, `elliptic_k(x)` at 0 raised NotImplementedError, that
/// of `elliptic_k(1 - x)` was the node); `None` when no series is found (an
/// oscillation, `sin(1/x)`) or its terms do not start before the fourth
/// order (`_leading_term_by_series`).
fn leading_term_by_series(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    if LEADING_BY_SERIES.with(|d| d.get()) >= MAX_LEADING_BY_SERIES {
        return Ok(None);
    }
    // on the side of cdir, as series does (li(1 - x) for a symbol x of no sign has I*pi + log(x) + ...)
    let side: Basic = side_dummy(cdir);
    let _depth: LeadingBySeries = LeadingBySeries::deeper();
    let found: Option<Basic> = leading_term_on_side(&replaced(f, x, &side)?, &side, logx, cdir, &class_name(f))?;
    found.map(|t| replaced(&t, &side, x)).transpose()
}

/// [`leading_term_by_series`] on a variable of a sign
/// (`_leading_term_on_side`).
fn leading_term_on_side(
    f: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
    cls: &str,
) -> PolyResult<Option<Basic>> {
    for n in [1, 2, 4] {
        let series: Basic = match eval_nseries(f, x, n, logx, cdir) {
            Ok(series) => series,
            Err(PolyError::ZeroDivision(_)) => return Ok(None),
            Err(err) if caught(&err, true, true, true, true) => return Ok(None),
            Err(err) => return Err(err),
        };
        if series == *f || has_any(&series, &|t| matches!(t.head(), Head::Subs | Head::Derivative)) {
            return Ok(None);
        }
        let terms: Basic = without_orders(&series)?;
        if yes(&terms, Predicate::zero) || terms == Basic::zero() {
            continue;
        }
        let lead: Basic = match lt(&terms, x, logx, cdir) {
            Ok(lead) => lead,
            Err(PolyError::Pole(_)) => {
                // an exponential with an essential singularity (airyai(1/x)): a single term is its own
                if terms.is_add() {
                    return Ok(None);
                }
                terms
            }
            // (the terms not ordered: gamma(1 - n)*x**(n - 1) - 1/(1 - n) for a symbolic n)
            Err(err) if caught(&err, true, true, true, false) => return Ok(None),
            Err(err) => return Err(err),
        };
        if has_any(&lead, &|t| {
            crate::core::accumbounds::is_bounds(t) || (matches!(t.head(), Head::Function(_)) && class_name(t) == cls)
        }) {
            // (an oscillation, airyai(-1/x): its bounds are no leading term; the function at the point
            // itself, where the generic series put its value at a pole: lowergamma(h, z) at h = 0 had the
            // leading term lowergamma(0, z), and the Laplace transform of b/(t + a) was -oo)
            return Ok(None);
        }
        return Ok(Some(lead));
    }
    Ok(None)
}

/// `e` with its order terms dropped, inside products and powers too
/// (`(1 + O(x))*exp(-1/x)*x` is `x*exp(-1/x)`) (`_without_orders`).
fn without_orders(e: &Basic) -> R {
    if is_order(e) {
        return Ok(Basic::zero());
    }
    if !has_any(e, &is_order) {
        return Ok(e.clone());
    }
    let parts = || -> PolyResult<Vec<Basic>> { e.args().iter().map(without_orders).collect() };
    match e.head() {
        Head::Add => add(&parts()?),
        Head::Mul => mul(&parts()?),
        Head::Pow => pow(&without_orders(&e.args()[0])?, &without_orders(&e.args()[1])?),
        _ => Ok(e.clone()),
    }
}

fn has_nan_or_zoo(e: &Basic) -> bool {
    has_any(e, &|t| matches!(t.head(), Head::NaN | Head::ComplexInfinity))
}

/// `f` at the limits `args0` of its arguments plus `O(x**n)` when every
/// argument tends to its limit faster than any power of `x` (its series is
/// an order term, as that of `exp(-1/x)`); `None` otherwise
/// (`_flat_arguments_nseries`). `args0` has one entry for every argument
/// which is an expression.
fn flat_arguments_nseries(
    f: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
    args0: &[Basic],
) -> PolyResult<Option<Basic>> {
    let mut values: Vec<Basic> = Vec::new();
    let mut i: usize = 0;
    for a in f.args() {
        if !crate::core::expr::is_expr(a) {
            values.push(a.clone());
            continue;
        }
        let limit_value: &Basic = &args0[i];
        i += 1;
        if !a.has(x) {
            values.push(a.clone());
            continue;
        }
        let s: Basic = match nseries(a, x, n, logx, cdir) {
            Ok(s) => remove_o(&s)?,
            Err(err) if caught(&err, true, true, true, true) => return Ok(None),
            Err(err) => return Err(err),
        };
        if s.has(x) || limit_value.has(x) || !yes(limit_value, Predicate::finite) {
            return Ok(None);
        }
        if !yes(&sub(&s, limit_value)?, Predicate::zero) {
            return Ok(None);
        }
        values.push(limit_value.clone());
    }
    let value: Basic = crate::core::function::rebuild_evaluated(f, values)?;
    if !crate::core::expr::is_expr(&value) || is(&value, Predicate::finite) == Some(false) || has_nan_or_zoo(&value) {
        return Ok(None);
    }
    Ok(Some(add(&[value, order_at_zero(&pow(x, &int(n))?, x)?])?))
}

/// The finite limits of the arguments of `f` at `x = 0` from the side
/// `cdir`, `None` when one is infinite or not found (`_flat_limits`).
fn flat_limits(f: &Basic, x: &Basic, cdir: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut limits: Vec<Basic> = Vec::new();
    for a in f.args() {
        if !crate::core::expr::is_expr(a) {
            continue;
        }
        let value: Basic = if a.has(x) {
            match crate::core::limits::limit(a, x, &Basic::zero(), side_of(cdir)) {
                Ok(value) => value,
                Err(err) if caught(&err, true, true, true, true) => return Ok(None),
                Err(err) => return Err(err),
            }
        } else {
            a.clone()
        };
        if !yes(&value, Predicate::finite) || value.has(x) {
            return Ok(None);
        }
        limits.push(value);
    }
    Ok(Some(limits))
}

/// [`flat_arguments_nseries`] at the limits of the arguments
/// (`_flat_limits_nseries`).
fn flat_limits_nseries(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let Some(limits) = flat_limits(f, x, cdir)? else {
        return Ok(None);
    };
    flat_arguments_nseries(f, x, n, logx, cdir, &limits)
}

/// The leading term of `f` whose arguments tend to their limits faster than
/// any power of `x` (`exp(-1/x)`): the value at the limits when it is not 0,
/// else, for one such argument, the leading term of `f` in it with the
/// argument put back (`besselj(1, exp(-1/x))` is `exp(-1/x)/2`)
/// (`_flat_leading_term`).
fn flat_leading_term(f: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let Some(flat) = flat_limits_nseries(f, x, 1, logx, cdir)? else {
        return Ok(None);
    };
    let value: Basic = remove_o(&flat)?;
    if !(yes(&value, Predicate::zero) || value == Basic::zero()) {
        return Ok(Some(value));
    }
    let moving: Vec<usize> = (0..f.args().len())
        .filter(|i| crate::core::expr::is_expr(&f.args()[*i]) && f.args()[*i].has(x))
        .collect();
    let [i] = moving.as_slice() else {
        return Ok(None);
    };
    let Some(limits) = flat_limits(f, x, cdir)? else {
        return Ok(None);
    };
    let mut at: Vec<Basic> = f.args().to_vec();
    let argument: Basic = at[*i].clone();
    // (the limits are those of the arguments which are expressions, as in Python, indexed by the argument)
    let Some(end) = limits.get(*i).cloned() else {
        return Ok(None);
    };
    // the side from which the argument reaches its limit (frac(2 - exp(-1/x)) tends to 1, from below 2)
    let offset: Basic = replaced(&sub(&argument, &end)?, x, &side_dummy(cdir))?;
    if !yes(&offset, Predicate::extended_real) || is(&offset, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let direction: Basic = if yes(&offset, Predicate::positive) {
        Basic::one()
    } else if yes(&offset, Predicate::negative) {
        Basic::negative_one()
    } else {
        return Ok(None);
    };
    let u: Basic = positive_dummy("u");
    at[*i] = add(&[end.clone(), mul(&[direction.clone(), u.clone()])?])?;
    let lead: Basic =
        match crate::core::function::rebuild_evaluated(f, at).and_then(|g| lt(&g, &u, None, &Basic::zero())) {
            Ok(lead) => lead,
            Err(err) if caught(&err, true, true, true, true) => return Ok(None),
            Err(err) => return Err(err),
        };
    let cls: String = class_name(f);
    if has_nan_or_zoo(&lead)
        || has_any(&lead, &|t| {
            matches!(t.head(), Head::Function(_)) && class_name(t) == cls
        })
    {
        return Ok(None);
    }
    Ok(Some(subs(&lead, &u, &mul(&[direction, sub(&argument, &end)?])?)?))
}

/// Whether an argument of `f` has a series at `x = 0` with a fractional
/// power of `x` or a logarithm of `x` below `x**n` (`_not_power_series`).
fn not_power_series(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<bool> {
    for a in f.args() {
        if !(crate::core::expr::is_expr(a) && a.has(x)) {
            continue;
        }
        let body: Basic = match nseries(a, x, n, logx, cdir) {
            Ok(s) => remove_o(&s)?,
            Err(err) if caught(&err, true, true, true, true) => return Ok(false),
            Err(err) => return Err(err),
        };
        for t in terms_of(&expand(&body)?) {
            let (coeff, exponent) = crate::solvers::solvers::as_coeff_exponent(&t, x)?;
            let whole: bool = matches!(
                exponent.head(),
                Head::Rational {
                    integer_class: true,
                    ..
                }
            );
            if !whole || coeff.has(x) || has_logarithm_of(&t, x) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Whether the `value` of `f` at `x = 0` is a node without a number, while
/// `f` has numbers next to the point: such a node, as `yn(1, 0)` was, counts
/// as a finite constant and may be a pole (`_unknown_value`).
fn unknown_value(f: &Basic, x: &Basic, value: &Basic) -> PolyResult<bool> {
    let free = f.free_symbols();
    if free.len() != 1
        || !free.contains(x)
        || !value.free_symbols().is_empty()
        || is(value, Predicate::finite) == Some(false)
    {
        return Ok(false);
    }
    let nodes: Vec<Basic> = value.preorder();
    if !nodes.iter().any(|n| matches!(n.head(), Head::Function(_))) {
        return Ok(false);
    }
    if nodes.iter().any(|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    }) {
        return Ok(false); // (a point at infinity; zeta(-1/x) at 1/1024 is a Bernoulli number of 1700 digits)
    }
    if crate::core::evalf::numeric_value(value, 53).is_some() {
        return Ok(false);
    }
    let near: Option<Basic> = value_at(f, x, &Basic::from_rational(crate::numbers::rat(1, 1024)))?;
    Ok(near.is_some_and(|near| crate::core::evalf::numeric_value(&near, 53).is_some()))
}

/// `f` at a point, `None` where it refuses the argument (`partition(1/2)`,
/// `factorial2(zoo)`) (`_value_at`).
fn value_at(f: &Basic, x: &Basic, point: &Basic) -> PolyResult<Option<Basic>> {
    match subs(f, x, point) {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::Type(_) | PolyError::Value(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

fn order_contains(o: &Basic, e: &Basic) -> PolyResult<bool> {
    if !is_order(o) {
        return Err(PolyError::Type(format!("an order term is expected, got {}", o)));
    }
    match crate::core::order::contains(o, e)? {
        Some(v) => Ok(v),
        None => Err(PolyError::Type("contains did not evaluate to a bool".to_string())),
    }
}

fn add_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let o: Basic = match get_o(e)? {
        Some(o) => o,
        None => Basic::zero(),
    };
    let mut old: Basic = remove_o(e)?;
    if old.preorder().iter().any(|n| matches!(n.head(), Head::Piecewise)) {
        old = crate::functions::elementary::piecewise::piecewise_fold(&old, None)?;
    }
    if e.args()
        .iter()
        .any(|a| matches!(a.head(), Head::Function(Function::Log)))
    {
        old = expand_logs(&old, false)?;
    }
    let expr: Basic = expand_mul(&old)?;
    if !expr.is_add() {
        return lt(&expr, x, logx, cdir);
    }
    let infinite: Vec<Basic> = expr
        .args()
        .iter()
        .filter(|t| yes(t, Predicate::infinite))
        .cloned()
        .collect();
    let dummy_logx: Basic = Dummy::new("logx", &[]).0;
    let logx_: &Basic = logx.unwrap_or(&dummy_logx);
    let leading_terms: Vec<Basic> = expr
        .args()
        .iter()
        .map(|t| lt(t, x, Some(logx_), cdir))
        .collect::<PolyResult<_>>()?;
    let mut smallest: Basic = Basic::zero();
    let mut new_expr: Basic = Basic::zero();
    let decided: PolyResult<()> = (|| {
        for term in &leading_terms {
            let o_term: Basic = order_at_zero_or_free(term, x)?;
            if yes(&o_term, Predicate::zero) {
                continue;
            }
            if yes(&smallest, Predicate::zero) || !order_contains(&smallest, &o_term)? {
                smallest = o_term;
                new_expr = term.clone();
            } else if order_contains(&o_term, &smallest)? {
                new_expr = add(&[new_expr.clone(), term.clone()])?;
            }
        }
        Ok(())
    })();
    if let Err(err) = decided {
        if matches!(err, PolyError::Type(_)) {
            return Ok(expr);
        }
        return Err(err);
    }
    if logx.is_none() {
        new_expr = subs(&new_expr, &dummy_logx, &log(x)?)?;
    }
    let mut is_zero: Option<bool> = is(&new_expr, Predicate::zero);
    if is_zero.is_none() && !matches!(crate::core::expr::as_coeff_mul(&new_expr).1.head(), Head::Function(_)) {
        // (one function is no sum which may cancel, and the simplification of sin(((x + 1)*sqrt(x) + 1)**3)
        // did not end: limit(exp(-x) - sin((sqrt(x)*(x + 1) + 1)**3), x, oo))
        new_expr = cancel(&crate::simplify::trigsimp::trigsimp(
            &new_expr,
            crate::simplify::trigsimp::Method::Matching,
        )?)?;
        is_zero = is(&new_expr, Predicate::zero);
    }
    if is_zero != Some(true) && new_expr.is_add() && vanishing(&new_expr, x)? {
        is_zero = Some(true);
    }
    if is_zero.is_none()
        && new_expr.has(x)
        && is(x, Predicate::positive).is_none()
        && is(x, Predicate::negative).is_none()
        && (yes(cdir, Predicate::zero) || yes(cdir, Predicate::extended_real))
    {
        // not SymPy's: the terms cancel on the side of the expansion only (x**(-1/3) - (1/x)**(1/3) is 0 for
        // x > 0): the leading term of (1/x + 1)**(1/3) - (1/x)**(1/3) was (x**(1/3)*(1/x)**(1/3) - 1)/x**(1/3),
        // which is 0 for x > 0 and does not tend to 0 for x < 0 (SymPy has the same)
        let side: Basic = side_dummy(cdir);
        let mut on_side: Basic = subs(&new_expr, x, &side)?;
        if is(&on_side, Predicate::zero).is_none() {
            on_side = cancel(&crate::simplify::trigsimp::trigsimp(
                &on_side,
                crate::simplify::trigsimp::Method::Matching,
            )?)?;
        }
        if yes(&on_side, Predicate::zero) {
            // the leading term of the sum on that side, in x again
            return subs(&lt(&subs(&old, x, &side)?, &side, logx, cdir)?, &side, x);
        }
        if is(&on_side, Predicate::zero).is_none() && logx.is_none() {
            // roots of x and -x together (I*sqrt(x)*sqrt(-x) - x, from the series of
            // sqrt(x)*log(1 + sqrt(x)) - x from the left), which cancel for x < 0 but not
            // structurally: x = -t**2 (t**2 on the right) with a positive t makes them powers of t.
            // The two terms were returned as the leading term, a function which is 0 on that side
            // (sympy/sympy#32055 LS16)
            let t: Basic = positive_dummy("t");
            let sign: Basic = int(if yes(&side, Predicate::negative) { -1 } else { 1 });
            let square: Basic = mul(&[sign.clone(), pow(&t, &int(2))?])?;
            let mut squared: Basic = expand(&subs(&new_expr, x, &square)?)?;
            if is(&squared, Predicate::zero).is_none() {
                squared = cancel(&squared)?;
            }
            if yes(&squared, Predicate::zero) {
                let lead: Basic = lt(&subs(&old, x, &square)?, &t, None, &Basic::one())?;
                return subs(&lead, &t, &pow(&mul(&[sign, x.clone()])?, &Basic::half())?);
            }
        }
    }
    if is_zero == Some(true) {
        if let Some(through_logarithms) = leading_term_in_logarithm(&old, x, logx, cdir)? {
            return Ok(through_logarithms);
        }
        // the terms cancelled: the leading term of the series
        let mut n0: Basic = match getn(&smallest) {
            Ok(Some(v)) => v,
            Ok(None) => Basic::one(),
            Err(err) if caught(&err, false, true, false, false) => Basic::one(),
            Err(err) => return Err(err),
        };
        if n0.preorder().iter().any(|n| n.is_symbol()) {
            n0 = Basic::one();
        }
        let mut res: Basic = order(&Basic::one(), &[])?;
        let mut incr: i64 = 1;
        while is_order(&res) {
            if incr > 64 {
                // every term cancels up to a high order: a sum which
                // vanishes on this side without simplifying to 0
                return Ok(Basic::zero());
            }
            res = eval_nseries(&old, x, ceiling_int(&add(&[n0.clone(), int(incr)])?)?, logx, cdir)?;
            let o_res: Option<Basic> = get_o(&res)?;
            res = crate::simplify::trigsimp::trigsimp(
                &crate::simplify::powsimp::powsimp_default(&cancel(&res)?)?,
                crate::simplify::trigsimp::Method::Matching,
            )?;
            if let (Some(o_res), false) = (o_res, is_order(&res)) {
                // (sech(1) - 1/cosh(1) + O(x) is simplified to 0: the leading term was 0)
                res = if res == Basic::zero() {
                    order(&o_res, &[(x.clone(), Basic::zero())])?
                } else {
                    without_hidden_zeros(&res, x)?
                };
            }
            incr *= 2;
        }
        return lt(&res, x, logx, cdir);
    }
    if matches!(new_expr.head(), Head::NaN) {
        let mut parts: Vec<Basic> = infinite;
        parts.push(o);
        return Ok(crate::core::add::raw_add(parts));
    }
    Ok(new_expr)
}

/// The leading term of a sum `e` in which `x` occurs only in `log(x)`, as
/// `x` goes to 0 from the right: the leading term in `u = -1/log(x)`, which
/// goes to 0 from the right, written with `log(x)` again; `None` for another
/// sum. The series of such a sum is itself (its coefficients may have
/// `log(x)`), so that the leading term of `cos(1/log(x)) - 1` asked for the
/// series of the sum without end (RecursionError; SymPy's was -1,
/// sympy/sympy#32055 LS5); it is `-1/(2*log(x)**2)`
/// (`_leading_term_in_logarithm`).
fn leading_term_in_logarithm(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    if !(yes(x, Predicate::positive) || *cdir == Basic::one() || *cdir == Basic::zero()) || yes(x, Predicate::negative)
    {
        return Ok(None);
    }
    let logarithm: Basic = log(x)?;
    let marker: Basic = Dummy::new("L", &[]).0;
    let mut marked: Basic = subs(e, &logarithm, &marker)?;
    if let Some(l) = logx {
        marked = subs(&marked, l, &marker)?;
    }
    if marked.has(x) || !marked.has(&marker) {
        return Ok(None);
    }
    let u: Basic = positive_dummy("u");
    let in_u: Basic = subs(&marked, &marker, &neg(&pow(&u, &Basic::negative_one())?)?)?;
    let lead: Basic = match lt(&in_u, &u, None, &Basic::one()) {
        Ok(lead) => lead,
        Err(err) if caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if has_order(&lead) || lead == in_u {
        return Ok(None);
    }
    let back: Basic = neg(&pow(logx.unwrap_or(&logarithm), &Basic::negative_one())?)?;
    Ok(Some(subs(&lead, &u, &back)?))
}

/// Whether the sum of leading terms `e` is zero once the functions which
/// are their own leading terms, not expanded, have their values at `x = 0`:
/// `a*besseli(1/2, x + I) - a*besseli(1/2, I)`, divided by `x`, had the
/// limit 0 (`_vanishing`).
fn vanishing(e: &Basic, x: &Basic) -> PolyResult<bool> {
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in e.atoms(Some(&|n: &Basic| matches!(n.head(), Head::Function(_)) && n.has(x))) {
        let value: Basic = subs(&node, x, &Basic::zero())?;
        if !crate::core::assumptions::is_number(&value)
            || is(&value, Predicate::finite) == Some(false)
            || value.has(&Basic::nan())
        {
            return Ok(false);
        }
        rules.insert(node, value);
    }
    if rules.is_empty() {
        return Ok(false);
    }
    let c: Basic = crate::core::function::xreplace_evaluated(e, &rules)?;
    let (c, _) = crate::solvers::solvers::as_coeff_exponent(&c, x)?;
    Ok(yes(&c, Predicate::zero) || crate::core::limits::hidden_zero(&c)?)
}

/// The order term alone when the terms of the series `res` are 0 or numbers
/// whose sum is numerically 0 (`sech(1) - 1/cosh(1)`), `res` without these
/// numbers otherwise (`_without_hidden_zeros`).
fn without_hidden_zeros(res: &Basic, x: &Basic) -> R {
    let terms: Basic = expand(res)?;
    let Some(o) = get_o(&terms)? else {
        return Ok(res.clone());
    };
    let mut rest: Basic = remove_o(&terms)?;
    let (constant, moving) = crate::core::expr::as_independent(&rest, x, true)?;
    if constant != Basic::zero() && crate::core::limits::hidden_zero(&constant)? {
        rest = moving;
    } else if rest != Basic::zero() {
        return Ok(res.clone());
    }
    if rest == Basic::zero() {
        return order(&o, &[(x.clone(), Basic::zero())]);
    }
    add(&[rest, o])
}

/// `Order(term, x)`.
fn order_at_zero_or_free(term: &Basic, x: &Basic) -> R {
    order_at_zero(term, x)
}

fn is_exp1_power(e: &Basic) -> bool {
    e.is_pow() && matches!(e.args()[0].head(), Head::Exp1)
}

/// For a base `b` whose leading term `f = c*x**m` (`m != 0`) is negative for
/// `x` going to `0` from the right (`c < 0`): the leading coefficient of `b -
/// f`, whose imaginary part tells the side of the negative real axis on which
/// `b` lies (below it when negative, where `b**e` is
/// `f**e*exp(-2*pi*I*e)`); `None` when `f` is not such a term or the side is
/// not known. SymPy corrected the side only for a constant `f` (`m = 0`):
/// `sqrt(-x - I*x**2)` came out as `I*sqrt(x) + ...` where the function is
/// `-I*sqrt(x) + ...` (sympy/sympy#32055 LS6) (`_side_of_negative_power`).
fn side_of_negative_power(
    b: &Basic,
    f: &Basic,
    x: &Basic,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    if yes(x, Predicate::negative) || !(yes(x, Predicate::positive) || *cdir == Basic::one() || *cdir == Basic::zero())
    {
        return Ok(None);
    }
    let (c, m) = crate::solvers::solvers::as_coeff_exponent(f, x)?;
    if c.has(x)
        || is(&m, Predicate::zero) != Some(false)
        || !yes(&m, Predicate::real)
        || !yes(&c, Predicate::negative)
        || mul(&[c, pow(x, &m)?])? != *f
    {
        return Ok(None);
    }
    let found: PolyResult<Option<Basic>> = (|| {
        let rest: Basic = cancel(&sub(b, f)?)?;
        if yes(&rest, Predicate::zero) {
            return Ok(None);
        }
        Ok(Some(leadterm(&rest, x, logx, cdir)?.0))
    })();
    match found {
        Ok(c1) => Ok(c1.filter(|c| !c.has(x))),
        Err(err) if caught(&err, true, true, false, false) => Ok(None),
        Err(err) => Err(err),
    }
}

fn pow_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let (b, ex) = (&e.args()[0], &e.args()[1]);
    if matches!(b.head(), Head::Exp1) {
        let arg: Basic = lt(ex, x, logx, &Basic::zero())?;
        let mut arg0: Basic = subs(&arg, x, &Basic::zero())?;
        if matches!(arg0.head(), Head::NaN) {
            arg0 = limit_lite(&arg, x, &Basic::zero())?;
        }
        if is(&arg0, Predicate::infinite) == Some(false) {
            return pow(b, &arg0);
        }
        return Err(pole_error(&format!("Cannot expand {} around 0", e)));
    }
    if ex.has(x) {
        return lt(&exp(&mul(&[ex.clone(), log(b)?])?)?, x, logx, cdir);
    }
    let f: Basic = match lt(b, x, logx, cdir) {
        Ok(f) => f,
        Err(PolyError::Pole(_)) => return Ok(e.clone()),
        Err(err) => return Err(err),
    };
    if !yes(ex, Predicate::integer) && yes(&f, Predicate::negative) && !f.has(x) {
        let ndir: Basic = dir(&sub(b, &f)?, x, cdir)?;
        let im_ndir: Basic = crate::functions::elementary::complexes::im(&ndir)?;
        if yes(&im_ndir, Predicate::negative) {
            // on the branch cut: exp(e*(log(f) - 2*pi*I)) == f**e*(-1)**(-2*e)
            let doit: Basic = crate::core::function::doit(&crate::core::power::pow_node(f.clone(), ex.clone()))?;
            return mul(&[doit, pow(&Basic::negative_one(), &mul(&[int(-2), ex.clone()])?)?]);
        }
        if yes(&im_ndir, Predicate::zero) {
            let log_leadterm: Basic = log_leading_term(&log(b)?, x, logx, cdir)?;
            if is(&log_leadterm, Predicate::infinite) == Some(false) {
                return exp(&mul(&[ex.clone(), log_leadterm])?);
            }
        } else if is(&im_ndir, Predicate::negative).is_none() {
            let doit: Basic = crate::core::function::doit(&crate::core::power::pow_node(f.clone(), ex.clone()))?;
            return mul(&[doit, undecided_side(ex, &im_ndir)?]);
        }
    } else if !yes(ex, Predicate::integer) {
        if let Some(side) = side_of_negative_power(b, &f, x, logx, cdir)? {
            let (part, below, unknown) = imaginary_side(&side)?;
            if below {
                return mul(&[
                    pow(&f, ex)?,
                    pow(&Basic::negative_one(), &mul(&[int(-2), ex.clone()])?)?,
                ]);
            }
            if unknown {
                return mul(&[pow(&f, ex)?, undecided_side(ex, &part)?]);
            }
        }
    }
    pow(&f, ex)
}

fn exp_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    // (the leading term of the argument from the side cdir: exp(acot(x)) and exp(floor(x)) at 0 from the
    // left were exp(pi/2) and 1, the leading terms of acot(x) and floor(x) from the right; SymPy has the same)
    let arg: Basic = lt(&cancel(&e.args()[0])?, x, logx, cdir)?;
    if let Some(l) = logx.filter(|l| arg.has(l) && !arg.has(x)) {
        // not SymPy's: exp(c*logx + r) is x**c*exp(r), a power of x and no constant (the leading term of
        // x**(-x - 1) - 1/x was -1/x with the sum of logarithms, its exp(-logx) taken for a constant;
        // sympy/sympy#32055 LG4)
        // (a rest free of the symbol of logx: with logx = -x in Gruntz's algorithm, the rest exp(digamma(x)) of
        // -x + exp(digamma(x)), which is about x - 1/2, was free of -x, and x*exp(rest) was taken for the
        // leading term of a function of the order of 1)
        if let Some((c, r)) = power_of_x_apart(&arg, x, logx)? {
            if r.free_symbols().is_disjoint(&l.free_symbols()) {
                return mul(&[pow(x, &c)?, exp(&r)?]);
            }
        }
    }
    let mut arg0: Basic = subs(&arg, x, &Basic::zero())?;
    if matches!(arg.head(), Head::NaN) {
        return Ok(Basic::nan());
    }
    if crate::core::accumbounds::is_bounds(&arg0) {
        let re_cdir: Basic = crate::functions::elementary::complexes::re(cdir)?;
        if yes(&re_cdir, Predicate::negative) {
            // (the sign of x is lost at x = 0: from the left the leading term is taken at -x; not SymPy's
            // exp(-arg0), which is wrong for a leading term without x: the limit of exp(sin(1/x) + 1) at 0
            // from the left was AccumBounds(exp(-2), 1))
            arg0 = subs(&subs(&arg, x, &neg(x)?)?, x, &Basic::zero())?;
        }
        return exp(&arg0);
    }
    if matches!(arg0.head(), Head::NaN) {
        arg0 = limit_lite(&arg, x, &Basic::zero())?;
    } else if unresolved_leading_term(&arg, x)? {
        // not SymPy's: a leading term which is not c*x**e (that of x*log(catalan(1/x)) is itself) has no value
        // by substitution: 0*log(catalan(zoo)) is 0, and the limit of catalan(n)**(1/n) at oo was 1 for 4
        // (SymPy has the same)
        let re_cdir: Basic = crate::functions::elementary::complexes::re(cdir)?;
        let side: &str = if yes(&re_cdir, Predicate::negative) { "-" } else { "+" };
        let found: Basic = crate::core::limits::limit(&arg, x, &Basic::zero(), side)?;
        if !yes(&found, Predicate::finite) || found.has(x) {
            return Err(pole_error(&format!("Cannot expand {} around 0", e)));
        }
        arg0 = found;
    }
    let stands_for_log: bool = logx.is_some_and(|l| {
        let symbols = arg0.free_symbols();
        l.free_symbols().iter().any(|s| symbols.contains(s))
    });
    let constant: bool = is(&arg0, Predicate::infinite) == Some(false) || finite_constant(&arg0, x);
    if !stands_for_log && constant {
        return exp(&arg0);
    }
    if !yes(&crate::functions::elementary::complexes::re(cdir)?, Predicate::negative) {
        // an exponent c*log(x) + (a part with a limit r): the leading term is x**c*exp(r); x**(x + 1)
        // raised PoleError, and limit((x**(x + 1) - x)/(x**2*log(x)), x, 0) was oo for 1
        // (sympy/sympy#32055 LO2)
        // (with logx, the symbol which stands for log(x), the leading term of the exponent was taken
        // for a finite constant: x**(x + 1) had the leading term exp(logx), of the order of 1)
        if let Some((c, _, r)) = logarithmic_split(&e.args()[0], x, logx)? {
            return mul(&[pow(x, &c)?, exp(&r)?]);
        }
    }
    if let Some(l) = logx.filter(|_| stands_for_log) {
        // not SymPy's: an exponent which is a function of logx (the symbol for log(x)) of its order
        // (exp(exp(digamma(-logx))), exp(digamma(-logx)) being about -logx - 1/2) is a power of x hidden in
        // what is taken for a constant: the leading term of x*exp(exp(digamma(digamma(1/x)))) was of the order
        // of x, and that of 2*sqrt(E) - 2*E*x*exp(exp(digamma(digamma(1/x)))), which tends to 0, 2*sqrt(E).
        // Written x**k*exp(arg0 - k*logx)
        if let Some(hidden) = hidden_power(&arg0, l)? {
            let rest: Basic = add(&[arg0, mul(&[int(-1), hidden.clone(), l.clone()])?])?;
            return mul(&[pow(x, &hidden)?, exp(&rest)?]);
        }
    }
    if stands_for_log && constant {
        return exp(&arg0);
    }
    Err(pole_error(&format!("Cannot expand {} around 0", e)))
}

/// `k`, the limit of `a/logx` as `logx` (which stands for `log(x)`: a symbol,
/// or a nonzero number times a symbol, `-x` in Gruntz's algorithm) goes to
/// `-oo`, when it is a nonzero real number: `exp(a)` is then `x**k` times a
/// function of `logx` which varies more slowly than any power of `x`. `None`
/// when the limit is 0, infinite or not found, and when `logx` is of another
/// form (the leading term is then what it was: `exp(a)`, or `PoleError`)
/// (`_hidden_power`).
fn hidden_power(a: &Basic, logx: &Basic) -> PolyResult<Option<Basic>> {
    let number = crate::core::assumptions::is_number;
    let (c, s) = crate::core::expr::as_coeff_mul(logx);
    if !s.is_symbol()
        || !number(&c)
        || is(&c, Predicate::extended_real) != Some(true)
        || is(&c, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    // (logx goes to -oo: s to -oo for a positive c)
    let toward: Basic = if yes(&c, Predicate::positive) {
        Basic::negative_oo()
    } else {
        Basic::oo()
    };
    let k: Basic = match crate::core::limits::limit(&div(a, logx)?, &s, &toward, "+") {
        Ok(k) => k,
        Err(err) if caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if matches!(k.head(), Head::Limit)
        || k.has(&s)
        || !number(&k)
        || is(&k, Predicate::extended_real) != Some(true)
        || is(&k, Predicate::finite) != Some(true)
        || is(&k, Predicate::zero) != Some(false)
    {
        return Ok(None);
    }
    Ok(Some(k))
}

/// `(c, r)` with `arg = c*log(x) + r` (`c*logx` when `logx` is given), `c` a
/// nonzero rational number and `r` with a finite limit at `x = 0`; `None`
/// otherwise (`_power_of_x_apart`).
fn power_of_x_apart(arg: &Basic, x: &Basic, logx: Option<&Basic>) -> PolyResult<Option<(Basic, Basic)>> {
    let lx: Basic = match logx {
        Some(l) => l.clone(),
        None => log(x)?,
    };
    let mut ks: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(arg)?) {
        let k: Basic = cancel(&div(&term, &lx)?)?;
        if k.as_rational().is_some_and(|v| !v.is_zero()) {
            ks.push(k);
        } else {
            rest.push(term);
        }
    }
    let c: Basic = add(&ks)?;
    if !c.as_rational().is_some_and(|v| !v.is_zero()) {
        return Ok(None);
    }
    let r: Basic = add(&rest)?;
    if r.has(x) {
        let limit_r: Basic = limit_lite(&r, x, &Basic::zero())?;
        if !yes(&limit_r, Predicate::finite) || limit_r.has(x) {
            return Ok(None);
        }
    }
    Ok(Some((c, r)))
}

/// `a` written `c*log(x) + rest` with a number or symbol `c` free of `x` and
/// a `rest` which has a finite limit at `x = 0` (from the right): `(c, rest,
/// limit)`, `None` when `a` is not of this form (`exp(a)` is then not `x**c`
/// times a function with a limit) (`_logarithmic_split`).
fn logarithmic_split(a: &Basic, x: &Basic, logx: Option<&Basic>) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let marker: Basic = Dummy::new("L", &[]).0;
    let logarithm: Basic = log(x)?;
    let mut marked: Basic = subs(a, &logarithm, &marker)?;
    if let Some(l) = logx {
        marked = subs(&marked, l, &marker)?;
    }
    marked = expand(&marked)?;
    // (the part of the coefficient of log(x) free of x: 1 for (x + 1)*log(x), whose x*log(x) has a limit)
    let c: Basic = crate::core::expr::as_independent(&crate::core::expr::coeff(&marked, &marker)?, x, true)?.0;
    if c.has(x) || c.has(&marker) || is(&c, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let rest: Basic = subs(
        &add(&[marked, mul(&[int(-1), c.clone(), marker.clone()])?])?,
        &marker,
        &logarithm,
    )?;
    let rest0: Basic = match limit_lite(&rest, x, &Basic::zero()) {
        Ok(found) => found,
        Err(err) if caught(&err, true, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    if !yes(&rest0, Predicate::finite) || rest0.has(x) {
        return Ok(None);
    }
    Ok(Some((c, rest, rest0)))
}

/// The series of `f = exp(a)` at `x = 0` when `a` goes to `-oo`: `O(x**n)`
/// when `a` does so as a negative power of `x` (`-1/x`), `x**c*exp(a -
/// c*log(x))` expanded when `a` is `c*log(x)` plus a part with a finite limit,
/// the function itself otherwise (`exp(-sqrt(-log(x)))`, which goes to 0 more
/// slowly than every power). SymPy's `O(x**n)` for every `a` going to `-oo`
/// was false for these: `x**(x + 1)` and `x**(1 + 1/log(x))`, which is `E*x`,
/// came out as `O(x**3)` (sympy/sympy#32055 LO2; docs/conventions.md,
/// "Exponentials of slowly diverging exponents in a series")
/// (`_exp_of_negative_infinity`).
fn exp_of_negative_infinity(f: &Basic, arg_series: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let body: Basic = remove_o(arg_series)?;
    let k: Basic = match leadterm(&body, x, logx, &Basic::zero()) {
        Ok((_, k)) => k,
        Err(err) if caught(&err, true, true, false, true) => Basic::zero(),
        Err(err) => return Err(err),
    };
    if yes(&k, Predicate::negative) {
        return order_at_zero(&pow(x, &int(n))?, x);
    }
    // faster than every multiple of log(x) (-exp(1/x), -log(x)**2): smaller than every power too
    let logarithm: Basic = log(x)?;
    let ratio: R = (|| {
        let in_x: Basic = match logx {
            Some(l) => subs(&body, l, &logarithm)?,
            None => body.clone(),
        };
        limit_lite(&div(&in_x, &logarithm)?, x, &Basic::zero())
    })();
    let ratio: Basic = match ratio {
        Ok(found) => found,
        Err(err) if caught(&err, true, true, false, true) => Basic::zero(),
        Err(err) => return Err(err),
    };
    if matches!(ratio.head(), Head::Infinity) {
        return order_at_zero(&pow(x, &int(n))?, x);
    }
    let Some((c, rest, _)) = logarithmic_split(&body, x, logx)? else {
        return Ok(f.clone());
    };
    let power: Basic = pow(x, &c)?;
    if yes(&rest, Predicate::zero) {
        return Ok(power);
    }
    // the terms of exp(rest) up to x**(n - c), which the power moves to x**n
    let mut more: i64 = n;
    if c.as_rational().is_some() {
        more = ceiling_int(&sub(&int(n), &c)?)?.max(1);
    }
    let inner: Basic = match exp(&rest).and_then(|e| eval_nseries(&e, x, more, logx, cdir)) {
        Ok(found) => found,
        Err(err) if caught(&err, true, true, false, true) => return Ok(f.clone()),
        Err(err) => return Err(err),
    };
    expand_mul(&mul(&[power, inner])?)
}

/// Whether `e` is free of `x` and of the infinities, and each of its symbols
/// stands for a finite number (a plain symbol does, see
/// `docs/conventions.md`; one declared infinite or extended real does not):
/// `I*pi*D`, the leading term of `D*log(N - 1)` at `N = 0`, whose
/// `is_infinite` is `None`, made the series of `(N - 1)**D` raise `PoleError`
/// (sympy/sympy#6235, #6236) (`_finite_constant`).
fn finite_constant(e: &Basic, x: &Basic) -> bool {
    let infinite = |n: &Basic| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    };
    if e.has(x) || has_any(e, &infinite) {
        return false;
    }
    e.free_symbols()
        .iter()
        .all(|s| yes(s, Predicate::finite) || (!yes(s, Predicate::infinite) && !yes(s, Predicate::extended_real)))
}

/// Whether the leading term `lead` has a term which is not
/// `c*x**e*log(x)**k` with `c` free of `x` (`_unresolved_leading_term`).
fn unresolved_leading_term(lead: &Basic, x: &Basic) -> PolyResult<bool> {
    for t in terms_of(lead) {
        let (coeff, _) = crate::solvers::solvers::as_coeff_exponent(&t, x)?;
        for factor in factors_of(&coeff) {
            let base: Basic = if factor.is_pow() {
                factor.args()[0].clone()
            } else {
                factor.clone()
            };
            if base.has(x) && !(is_log_of(&base, x) && base.args()[0] == *x) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn positive_dummy(name: &str) -> Basic {
    Dummy::new(name, &[(Predicate::positive, true)]).0
}

fn log_leading_term(e: &Basic, x: &Basic, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg0: Basic = crate::polys::rationaltools::together(&e.args()[0], false, true)?;
    let t: Basic = positive_dummy("t");
    let cdir: Basic = if is_zero_number(cdir) {
        Basic::one()
    } else {
        cdir.clone()
    };
    let z: Basic = subs(&arg0, x, &mul(&[cdir.clone(), t.clone()])?)?;
    let (mut c, ex) = match leadterm(&z, &t, logx, &Basic::one()) {
        Ok(v) => v,
        Err(PolyError::Value(_)) => return log(&lt(&arg0, x, logx, &cdir)?),
        Err(err) => return Err(err),
    };
    if c.has(&t) {
        c = subs(&c, &t, &div(x, &cdir)?)?;
        if ex != Basic::zero() {
            return Err(pole_error(&format!("Cannot expand {} around 0", e)));
        }
        return log(&c);
    }
    if c == Basic::one() && ex == Basic::zero() {
        // (from the side cdir: log(ceiling(x)) at 1 from the left was 1, the leading term of ceiling(x) - 1
        // from the right; sympy/sympy#32055 LF3)
        return lt(&sub(&arg0, &Basic::one())?, x, logx, &cdir);
    }
    let logx_: Basic = match logx {
        Some(l) => l.clone(),
        None => log(x)?,
    };
    let mut res: Basic = add(&[
        log(&c)?,
        neg(&mul(&[ex.clone(), log(&cdir)?])?)?,
        mul(&[ex.clone(), logx_])?,
    ])?;
    if yes(&c, Predicate::negative) && crate::functions::elementary::complexes::im(&z)? != Basic::zero() {
        res = add(&[res, branch_jump(&z, &t)?])?;
    }
    Ok(res)
}

/// `-2*I*pi*Heaviside(-im(c), 0)` for the first non-real term `c*t**e`
/// among the first five of the series of `z` (the jump of `log` across
/// its branch cut), 0 when they are real (`_branch_jump`).
fn branch_jump(z: &Basic, t: &Basic) -> R {
    let mut terms = LSeries::new(z, Some(t), &Basic::zero(), "+", None, &Basic::zero())?;
    let mut term: Basic = Basic::zero();
    let mut i: usize = 0;
    let mut index: usize = 0;
    while let Some(next) = terms.next_term()? {
        i = index;
        term = next;
        if !yes(&term, Predicate::real) || i == 5 {
            break;
        }
        index += 1;
    }
    if i < 5 {
        let (coeff, _) = crate::solvers::solvers::as_coeff_exponent(&term, t)?;
        let h: Basic = crate::functions::special::delta_functions::heaviside(
            &mul(&[
                Basic::negative_one(),
                crate::functions::elementary::complexes::im(&coeff)?,
            ])?,
            Some(&Basic::zero()),
        )?;
        return mul(&[int(-2), Basic::imaginary_unit(), Basic::pi(), h]);
    }
    Ok(Basic::zero())
}

// -- lseries

/// The terms of `_eval_lseries`: the series of increasing orders, the
/// new terms of each.
struct EvalLSeries {
    e: Basic,
    x: Basic,
    logx: Option<Basic>,
    cdir: Basic,
    k: i64,
    last: Option<Basic>,
    done: bool,
}

impl EvalLSeries {
    fn next_term(&mut self) -> PolyResult<Option<Basic>> {
        if self.done {
            return Ok(None);
        }
        let logx: Option<&Basic> = self.logx.as_ref();
        let Some(e) = self.last.clone() else {
            let mut series: Basic = eval_nseries(&self.e, &self.x, self.k, logx, &self.cdir)?;
            // (a sum of order terms has no term either: O(1) + O(x**(a + 1)) for log(1 + x)*x**a, whose first
            // term was taken to be 0, sympy/sympy#32055 LO1)
            while is_order(&series) || (get_o(&series)?.is_some() && remove_o(&series)? == Basic::zero()) {
                self.k += 1;
                series = eval_nseries(&self.e, &self.x, self.k, logx, &self.cdir)?;
            }
            let first: Basic = remove_o(&series)?;
            if is_zero_number(&first) {
                self.done = true;
            }
            self.last = Some(first.clone());
            return Ok(Some(first));
        };
        loop {
            self.k += 1;
            let series: Basic = remove_o(&eval_nseries(&self.e, &self.x, self.k, logx, &self.cdir)?)?;
            if e != series {
                self.last = Some(series.clone());
                return Ok(Some(sub(&series, &e)?));
            }
            if is_the_series(&series, &self.e)? {
                self.done = true;
                return Ok(None);
            }
        }
    }
}

/// Whether the partial sum `series` is the whole series of `e`, being equal
/// to it, or for a root `b**(p/q)` by `series**q == b**p` (the terms found
/// fix the branch near the point). The identities which `cancel` does not
/// see count too: the terms of `sin(x)**2 + cos(x)**2` and of
/// `sqrt(x**2 + 2*x + 1)` did not end (`_is_the_series`).
fn is_the_series(series: &Basic, e: &Basic) -> PolyResult<bool> {
    if cancel(&sub(series, e)?)? == Basic::zero() {
        return Ok(true);
    }
    if e.is_pow() {
        if let Some(r) = e.args()[1].as_rational().filter(|r| !r.is_int()) {
            let (p, q): (Basic, Basic) = (Basic::integer(numer(r)), Basic::integer(denom(r)));
            return crate::core::expr::equals(&pow(series, &q)?, &pow(&e.args()[0], &p)?);
        }
    }
    crate::core::expr::equals(series, e)
}

/// The terms of the series one by one (`lseries`): the point moved to
/// zero from the right as `series` does, the sums of `_eval_lseries`
/// split by increasing order (`_yield_lseries`).
pub struct LSeries {
    inner: Option<EvalLSeries>,
    x: Basic,
    /// the substitutions moving the terms back, the innermost last
    back: Vec<Vec<(Basic, Basic)>>,
    pending: std::collections::VecDeque<Basic>,
    /// the expression itself, free of `x`, yielded once
    constant: Option<Basic>,
}

impl LSeries {
    pub fn new(
        e: &Basic,
        x: Option<&Basic>,
        x0: &Basic,
        dir: &str,
        logx: Option<&Basic>,
        cdir: &Basic,
    ) -> PolyResult<LSeries> {
        let x: Basic = match x {
            Some(v) => v.clone(),
            None => {
                let syms = e.free_symbols();
                if syms.len() > 1 {
                    return Err(value_error("x must be given for multivariate functions.".to_string()));
                }
                match syms.into_iter().next() {
                    Some(s) => s,
                    None => {
                        return Ok(LSeries {
                            inner: None,
                            x: e.clone(),
                            back: vec![],
                            pending: Default::default(),
                            constant: Some(e.clone()),
                        })
                    }
                }
            }
        };
        if !e.free_symbols().contains(&x) {
            return Ok(LSeries {
                inner: None,
                x,
                back: vec![],
                pending: Default::default(),
                constant: Some(e.clone()),
            });
        }
        let mut e: Basic = e.clone();
        let mut x: Basic = x;
        let mut back: Vec<Vec<(Basic, Basic)>> = Vec::new();
        if yes(&x, Predicate::nonpositive) && !yes(&x, Predicate::zero) {
            // a plain symbol for a negative one, as in series (sympy/sympy#32055 LS7)
            let plain: Basic = Dummy::new(&symbol_name(&x), &[]).0;
            e = subs(&e, &x, &plain)?;
            back.push(vec![(plain.clone(), x)]);
            x = plain;
        }
        let (_, cdir) = direction(x0, dir, cdir)?;
        let mut logx: Option<Basic> = logx.cloned();
        let mut cdir: Basic = cdir;
        if !is_zero_number(x0) && yes(x0, Predicate::infinite) {
            e = subs(&e, &x, &div(&cdir, &x)?)?;
            back.push(vec![(x.clone(), div(&cdir, &x)?)]);
            logx = None;
            cdir = Basic::one();
        } else if !is_zero_number(x0) || cdir != Basic::one() {
            e = crate::core::subs::subs_mapping(
                &e,
                &[(x.clone(), add(&[x0.clone(), mul(&[cdir.clone(), x.clone()])?])?)],
            )?;
            back.push(vec![(x.clone(), sub(&div(&x, &cdir)?, &div(x0, &cdir)?)?)]);
            cdir = Basic::one();
        }
        let mut var: Basic = x.clone();
        if is(&x, Predicate::positive).is_none() && is(&x, Predicate::negative).is_none() {
            let xpos: Basic = positive_dummy("x");
            e = subs(&e, &x, &xpos)?;
            back.push(vec![(xpos.clone(), x.clone())]);
            var = xpos;
        }
        let inner = EvalLSeries {
            e: remove_o(&e)?,
            x: var.clone(),
            logx,
            cdir,
            k: 0,
            last: None,
            done: false,
        };
        Ok(LSeries {
            inner: Some(inner),
            x: var,
            back,
            pending: Default::default(),
            constant: None,
        })
    }

    fn moved_back(&self, term: Basic) -> R {
        let mut t: Basic = term;
        for step in self.back.iter().rev() {
            t = crate::core::subs::subs_mapping(&t, step)?;
        }
        Ok(t)
    }

    /// The next term, `None` at the end.
    pub fn next_term(&mut self) -> PolyResult<Option<Basic>> {
        if let Some(c) = self.constant.take() {
            return Ok(Some(c));
        }
        if let Some(t) = self.pending.pop_front() {
            return Ok(Some(self.moved_back(t)?));
        }
        let Some(inner) = self.inner.as_mut() else {
            return Ok(None);
        };
        let Some(si) = inner.next_term()? else {
            self.inner = None;
            return Ok(None);
        };
        if !si.is_add() {
            return Ok(Some(self.moved_back(si)?));
        }
        // _yield_lseries: the terms of the sum by increasing order
        let x: Basic = self.x.clone();
        if let Some(powers) = by_power(&si, &x)? {
            self.pending.extend(powers);
            return match self.pending.pop_front() {
                Some(t) => Ok(Some(self.moved_back(t)?)),
                None => self.next_term(),
            };
        }
        let mut yielded: Basic = Basic::zero();
        let mut o: Basic = mul(&[order(&si, &[(x.clone(), Basic::zero())])?, x.clone()])?;
        let mut ndid: usize = 0;
        let ndo: usize = si.args().len();
        loop {
            let d: Basic = remove_o(&add(&[sub(&si, &yielded)?, o.clone()])?)?;
            o = mul(&[o, x.clone()])?;
            if is_zero_number(&d) || is_order(&d) {
                continue;
            }
            ndid += if d.is_add() { d.args().len() } else { 1 };
            self.pending.push_back(d.clone());
            if ndid == ndo {
                break;
            }
            yielded = add(&[yielded, d])?;
        }
        let first: Basic = self.pending.pop_front().expect("a term");
        Ok(Some(self.moved_back(first)?))
    }
}

/// The terms of the sum `si` grouped by their power of `x` (the coefficients
/// may have `log(x)`), by increasing power; `None` when a term is not a
/// numerical power of `x` times such a coefficient. The shells `O(x**k)`,
/// `O(x**(k + 1))`, ... of the other terms took the terms of a Puiseux series
/// together: `x**(1/3) + x` was one term, `log(x + sqrt(x))` gave
/// `x**(3/2)/3 - x/2` (`_by_power`).
fn by_power(si: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let logw: Basic = Dummy::new("logw", &[]).0;
    let mut groups: std::collections::BTreeMap<Rat, Vec<Basic>> = std::collections::BTreeMap::new();
    for t in terms_of(si) {
        let Some((_, p)) = x_log_monomial(&t, x, &logw)? else {
            return Ok(None);
        };
        let Some(power) = p.as_rational() else {
            return Ok(None);
        };
        groups.entry(power.clone()).or_default().push(t);
    }
    Ok(Some(
        groups.values().map(|g| add(g)).collect::<PolyResult<Vec<Basic>>>()?,
    ))
}

/// The direction from which `e` approaches its value at `x = 0` along
/// `cdir` (`dir`, with its default of ten derivatives).
pub fn dir(e: &Basic, x: &Basic, cdir: &Basic) -> R {
    dir_among(e, x, cdir, 10)
}

/// The direction from which `e` approaches its value at `x = 0` along `cdir`
/// (the first nonzero derivative times a power of `cdir`); `nan` when the
/// first `most` derivatives vanish at 0 (not SymPy's, whose loop has no end
/// for a function flat at the point, `exp(-1/x)`, each limit longer than the
/// one before: sympy/sympy#32055 LG21) (`dir`).
pub fn dir_among(e: &Basic, x: &Basic, cdir: &Basic, most: i64) -> R {
    if yes(e, Predicate::zero) {
        return Ok(Basic::zero());
    }
    let mut minexp: i64 = 0;
    let mut arg: Basic = e.clone();
    let mut coeff: Basic = Basic::zero();
    while !is_zero_number(&arg) {
        if minexp == most {
            return Ok(Basic::nan());
        }
        minexp += 1;
        arg = crate::core::function::derivative(&arg, x)?;
        coeff = subs(&arg, x, &Basic::zero())?;
        if matches!(coeff.head(), Head::NaN) {
            coeff = limit_lite(&arg, x, &Basic::zero())?;
        }
        if matches!(coeff.head(), Head::ComplexInfinity) {
            coeff = match leadterm(&arg, x, None, &Basic::zero()) {
                Ok((c, _)) if !c.has(&log(x)?) => c,
                Ok(_) | Err(PolyError::Value(_)) => limit_lite(&arg, x, &Basic::zero())?,
                Err(err) => return Err(err),
            };
        }
        if coeff != Basic::zero() {
            break;
        }
    }
    mul(&[coeff, pow(cdir, &int(minexp))?])
}

// -- nseries

/// `Expr.nseries(x, 0, n, '+', logx, cdir)`: the expression itself when
/// free of `x`.
pub fn nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    if !e.free_symbols().contains(x) {
        return Ok(e.clone());
    }
    if crate::functions::elementary::piecewise_germs::has_piecewise_of(e, x)
        && is(cdir, Predicate::negative) != Some(true)
    {
        // (a Piecewise whose branch next to 0 depends on the parameters: the Piecewise of the series of the
        // branches, sympy/sympy#32181 PI2)
        if let Some(expanded) = crate::functions::elementary::piecewise_germs::piecewise_series(e, x, n, logx, cdir)? {
            return Ok(expanded);
        }
    }
    eval_nseries(e, x, n, logx, cdir)
}

/// `_eval_nseries`: the terms of the series up to `O(x**n)` at zero from
/// the right.
pub fn eval_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    match e.head() {
        Head::Add => {
            let terms: Vec<Basic> = e
                .args()
                .iter()
                .map(|t| nseries(t, x, n, logx, cdir))
                .collect::<PolyResult<_>>()?;
            add(&terms)
        }
        Head::Mul => mul_nseries(e, x, n, logx, cdir),
        Head::Pow => pow_nseries(e, x, n, logx, cdir),
        Head::Order => Ok(e.clone()),
        Head::Hyper | Head::MeijerG => hyper_nseries(e, x, n, logx, cdir),
        Head::Function(Function::Exp) => exp_nseries(e, x, n, logx, cdir),
        Head::Function(Function::Log) => log_nseries(e, x, n, logx, cdir),
        Head::Function(f) if super::series_trig::is_trig(*f) => super::series_trig::nseries(e, *f, x, n, logx, cdir),
        Head::Function(f) if super::series_inverse::is_inverse(*f) => {
            super::series_inverse::nseries_of(e, *f, x, n, logx, cdir)
        }
        Head::Function(_) => {
            // the class methods _eval_nseries of Zeta, PolyLog, LerchPhi, Hermite and HermiteProb, before
            // DefinedFunction._eval_nseries
            if let Some(found) = crate::functions::special::zeta_functions::zeta_class_nseries(e, x, n, logx, cdir)? {
                return Ok(found);
            }
            if let Some(found) = crate::functions::special::polynomials::hermite_nseries(e, x, n, logx, cdir)? {
                return Ok(found);
            }
            if let Some(found) = crate::functions::special::mb_common::mb_nseries(e, x, n, logx, cdir)? {
                return Ok(found);
            }
            // EllipticPi._eval_nseries
            if let Some(found) =
                crate::functions::special::elliptic_integrals::elliptic_pi_nseries(e, x, n, logx, cdir)?
            {
                return Ok(found);
            }
            if let Head::Function(f) = e.head() {
                if crate::functions::special::tractable::is_tractable_helper(*f) {
                    return crate::functions::special::tractable::helper_nseries(e, x, n, logx, cdir);
                }
            }
            if e.is_function(Function::Mod) {
                // Mod._eval_nseries
                if let Some(form) = super::modulo::floor_form(e, x)? {
                    return nseries(&form, x, n, logx, cdir);
                }
            }
            match dispatched_nseries(e, x, n, logx, cdir) {
                Err(err @ PolyError::Pole(_)) => {
                    // an argument tending to its limit faster than any power (besselj(0, exp(-1/x)) raised
                    // PoleError)
                    flat_limits_nseries(e, x, n, logx, cdir)?.ok_or(err)
                }
                found => found,
            }
        }
        Head::Undefined(u) => {
            let one: Option<bool> = u.nargs.as_ref().map(|v| v.len() == 1 && v[0] == 1);
            application_nseries(e, x, n, logx, cdir, one)
        }
        Head::Derivative => {
            let arg: Basic = nseries(&e.args()[0], x, n, logx, &Basic::zero())?;
            let o: Option<Basic> = get_o(&arg)?;
            // the order term divided by x once for every differentiation
            // with respect to x (SymPy divides it once whatever the order)
            let orders: Vec<(Basic, Basic)> = crate::core::function::derivative_orders(e);
            let mut times: i64 = 0;
            for (s, count) in &orders {
                if s == x {
                    let Some(c) = count.as_rational().filter(|r| r.is_int()) else {
                        return Err(PolyError::NotImplemented(format!(
                            "the series of the derivative of symbolic order {}",
                            e
                        )));
                    };
                    times += c.to_string().parse::<i64>().unwrap_or(1);
                }
            }
            let mut terms: Vec<Basic> = Vec::new();
            for a in terms_of(&remove_o(&arg)?) {
                terms.push(crate::core::function::derivative_node_orders(&a, &orders)?);
            }
            if let Some(o) = o {
                terms.push(div(&o, &pow(x, &int(times))?)?);
            }
            add(&terms)
        }
        Head::Subs => {
            // (the substitution first: a Subs is left around the derivative of
            // an undefined function only)
            use crate::core::function::{doit, subs_node};
            let done: Basic = doit(e)?;
            if !matches!(done.head(), Head::Subs) {
                return eval_nseries(&done, x, n, logx, cdir);
            }
            if !done.free_symbols().contains(x) {
                return Ok(done);
            }
            let (expr, variables, points) = (&done.args()[0], done.args()[1].args(), done.args()[2].args());
            if variables.len() != 1 || (*x != variables[0] && expr.free_symbols().contains(x)) {
                return crate::core::function::taylor_of_undefined(&done, x, n);
            }
            let (variable, point) = (&variables[0], &points[0]);
            let polynomial: bool = crate::core::expr::polynomial_like(
                point,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Polynomial,
            ) == Some(true);
            if !polynomial || !yes(&subs(point, x, &Basic::zero())?, Predicate::zero) {
                return crate::core::function::taylor_of_undefined(&done, x, n);
            }
            let arg: Basic = nseries(expr, variable, n, logx, &Basic::zero())?;
            let o: Option<Basic> = get_o(&arg)?;
            let mut parts: Vec<Basic> = Vec::new();
            for a in terms_of(&remove_o(&arg)?) {
                parts.push(doit(&subs_node(
                    &doit(&a)?,
                    vec![variable.clone()],
                    vec![point.clone()],
                ))?);
            }
            let mut rv: Basic = add(&parts)?;
            if let Some(o) = o {
                rv = add(&[rv, subs(&o, variable, point)?])?;
            }
            Ok(rv)
        }
        Head::Integral | Head::NonElementaryIntegral => crate::integrals::integral::nseries(e, x, n, logx),
        Head::Piecewise => crate::functions::elementary::piecewise_germs::piecewise_nseries(e, x, n, logx, cdir),
        _ if e.is_atom() => Ok(e.clone()),
        // Expr._eval_nseries, which the other classes keep
        _ => Err(no_nseries_method(e)),
    }
}

/// The error of `Expr._eval_nseries` for a class without a method.
fn no_nseries_method(e: &Basic) -> PolyError {
    PolyError::NotImplemented(format!(
        "The _eval_nseries method should be added to {} to give terms up to O(x**n) at x=0 from the positive \
         direction so it is available when nseries calls it.",
        class_name(e)
    ))
}

/// `DefinedFunction._dispatched_nseries`.
fn dispatched_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    if let Some(regular) = crate::functions::regular_form(e, x)? {
        return eval_nseries(&regular, x, n, logx, cdir);
    }
    let name: String = class_name(e);
    if OWN_NSERIES.contains(&name.as_str()) {
        if let Some(found) = crate::functions::series_rules::series_rule(e, x, n, logx, cdir)? {
            return Ok(found);
        }
        if name == "Max" || name == "Min" {
            // Expr._eval_nseries: no routine in the Python either
            return Err(no_nseries_method(e));
        }
    }
    if GENERIC_NSERIES.contains(&name.as_str()) {
        if let Some(found) = generic_function_nseries(e, x, n, logx, cdir)? {
            return Ok(found);
        }
    }
    application_nseries(e, x, n, logx, cdir, Some(!NOT_ONE_ARGUMENT.contains(&name.as_str())))
}

fn uniquely_named_symbol(name: &str, e: &Basic) -> Basic {
    let names: Vec<String> = e
        .atoms(Some(&|n: &Basic| n.is_symbol()))
        .iter()
        .map(|s| s.to_string())
        .collect();
    if !names.iter().any(|s| s == name) {
        return Symbol::new(name, &[]).0;
    }
    let mut k: usize = 0;
    while names.iter().any(|s| *s == format!("{}{}", name, k)) {
        k += 1;
    }
    Symbol::new(&format!("{}{}", name, k), &[]).0
}

/// The series of a function by its derivatives at zero (the general
/// algorithm, `sin(x + 1)`, `f(x)`). With the limits `generic` of the
/// arguments the
/// expansion of [`generic_function_nseries`], which refuses the values which
/// are not known and composes the series where a derivative is infinite;
/// without it that of an application.
fn derivative_series(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic, generic: Option<&[Basic]>) -> R {
    let expanded: Basic = expand(f)?;
    if *f != expanded {
        return nseries(&expanded, x, n, logx, &Basic::zero());
    }
    let mut e: Basic = f.clone();
    if e.args().len() == 1 && matches!(e.head(), Head::Function(_) | Head::Undefined(_)) {
        e = crate::core::function::rebuild_evaluated(&e, vec![cancel(&e.args()[0])?])?;
    }
    let term: Basic = subs(&e, x, &Basic::zero())?;
    if let Some(args0) = generic {
        if has_nan_or_zoo(&term) && !matches!(term.head(), Head::NaN | Head::ComplexInfinity) {
            // not SymPy's: an argument with no value at 0 (exp(-1/x)), whose limit is finite; the series of
            // elliptic_k(exp(-1/x)) was elliptic_k(polar_lift(nan)) + O(x**2)
            return flat_arguments_nseries(f, x, n, logx, cdir, args0)?
                .ok_or_else(|| pole_error(&format!("Cannot expand {} around 0", f)));
        }
    }
    if is(&term, Predicate::finite) == Some(false)
        || matches!(term.head(), Head::NaN)
        // (an argument going to oo*sign(a) for a symbol a of unknown sign: the terms were
        // atan(zoo*a) + zoo*a/(zoo*a**2 + 1), not a series, sympy/sympy#32055 LO7)
        || (generic.is_none() && !yes(&term, Predicate::finite) && has_any(&term, &is_infinite_atom))
        || (generic.is_some() && unknown_value(f, x, &term)?)
    {
        return Err(pole_error(&format!("Cannot expand {} around 0", f)));
    }
    if not_power_series(f, x, n, logx, cdir)? {
        // not SymPy's: the Taylor series in x needs an argument with a power series in x; with zeta(2 +
        // x**(3/2)) to O(x**2) the first derivative was 0 at 0, the second (infinite) was not reached, and the
        // series was pi**2/6 + O(x**2) (SymPy has the same); sin(1 + x**(3/2)) was sin(1) + O(x**2)
        if let Some(composed) = composed_nseries(f, x, n, logx, cdir)? {
            return Ok(composed);
        }
    }
    let mut result: Basic = term;
    let mut fact: Int = Int::ONE;
    let xi: Basic = uniquely_named_symbol("xi", f);
    e = subs(&e, x, &xi)?;
    for i in 1..n {
        fact *= Int::from(i);
        e = crate::core::function::derivative(&e, &xi)?;
        let mut value: Basic = subs(&e, &xi, &Basic::zero())?;
        if matches!(value.head(), Head::NaN) {
            value = limit_lite(&e, &xi, &Basic::zero())?;
        }
        if generic.is_some() {
            if is(&value, Predicate::finite) == Some(false)
                || value
                    .preorder()
                    .iter()
                    .any(|n| matches!(n.head(), Head::ComplexInfinity | Head::NaN))
            {
                // (elliptic_e(sqrt(x)), no function of x with derivatives at 0, was pi/2 + zoo*x + O(x**2),
                // and its limit at 0 zoo, in SymPy too)
                return composed_nseries(f, x, n, logx, cdir)?
                    .ok_or_else(|| pole_error(&format!("Cannot expand {} around 0", f)));
            }
        } else if is(&value, Predicate::finite) == Some(false) {
            return Err(pole_error(&format!("Cannot expand {} around 0", f)));
        }
        let piece: Basic = mul(&[value, pow(x, &int(i))?, Basic::rational(Int::ONE, fact.clone())?])?;
        result = add(&[result, expand(&piece)?])?;
    }
    add(&[result, order_at_zero(&pow(x, &int(n))?, x)?])
}

/// The series of `f(a)`, `a` the only argument with `x`, by the derivatives
/// of `f` at the limit `a0` of `a` and the series of `a - a0`, which may
/// have fractional powers of `x` (`_composed_nseries`).
fn composed_nseries(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    let zero: Basic = Basic::zero();
    let moving: Vec<usize> = (0..f.args().len()).filter(|i| f.args()[*i].has(x)).collect();
    let [index] = moving.as_slice() else {
        return Ok(None);
    };
    let a: &Basic = &f.args()[*index];
    if matches!(a.head(), Head::Tuple) {
        return Ok(None);
    }
    let a0: Basic = crate::core::limits::limit(a, x, &zero, side_of(cdir))?;
    if !yes(&a0, Predicate::finite) || a0.has(x) {
        return Ok(None);
    }
    let distance: Basic = expand(&sub(a, &a0)?)?;
    let (_, exponent) = leadterm(&distance, x, logx, &zero)?;
    let Some(exponent) = exponent
        .as_rational()
        .filter(|r| **r > crate::numbers::Rat::ZERO)
        .cloned()
    else {
        return Ok(None);
    };
    let xi: Basic = uniquely_named_symbol("xi", f);
    let mut args: Vec<Basic> = f.args().to_vec();
    args[*index] = xi.clone();
    let mut g: Basic = crate::core::function::rebuild_evaluated(f, args)?;
    let mut total: Basic = zero.clone();
    let mut power: Basic = Basic::one();
    let step: Basic = nseries(&distance, x, n, logx, cdir)?;
    let mut fact: Int = Int::ONE;
    let mut k: i64 = 0;
    while crate::numbers::rat(k, 1) * &exponent < crate::numbers::rat(n, 1) {
        let value: Basic = subs(&g, &xi, &a0)?;
        if is(&value, Predicate::finite) == Some(false)
            || value
                .preorder()
                .iter()
                .any(|n| matches!(n.head(), Head::ComplexInfinity | Head::NaN))
            || (k == 0 && unknown_value(f, x, &value)?)
        {
            return Ok(None);
        }
        let term: Basic = mul(&[value, power.clone(), Basic::rational(Int::ONE, fact.clone())?])?;
        total = add(&[total, expand(&term)?])?;
        g = crate::core::function::derivative(&g, &xi)?;
        power = expand(&mul(&[power, step.clone()])?)?;
        k += 1;
        fact *= Int::from(k);
    }
    Ok(Some(add(&[total, order_at_zero(&pow(x, &int(n))?, x)?])?))
}

/// The series by the Taylor terms of the function in its argument.
fn taylor_series(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> R {
    let arg: Basic = f.args()[0].clone();
    let mut nterms: i64 = n + 2;
    let lead: Basic = lt(&arg, x, None, &Basic::zero())?;
    let cf: Option<Basic> = getn(&order_at_zero(&lead, x)?)?;
    if let Some(cf) = cf {
        if cf != Basic::zero() {
            // (the first term, the pole of coth and csch, whatever the order: coth(x) was O(1) for n = 0, so
            // that the leading term of coth(x) - 1/x was -1/x; SymPy has the same)
            nterms = ceiling_int(&div(&int(n), &cf)?)?.max(1);
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    let mut g: Option<Basic> = None;
    for i in 0..nterms {
        let term: Basic = taylor_term(f, i, &arg, g.as_ref())?;
        let term: Basic = nseries(&term, x, n, logx, &Basic::zero())?;
        terms.push(term.clone());
        g = Some(term);
    }
    add(&[add(&terms)?, taylor_remainder(&lead, nterms, x, n)?])
}

/// Whether `e` has a logarithm whose argument has `x`
/// (`_has_logarithm_of` of `core/mul.py`).
fn has_logarithm_of(e: &Basic, x: &Basic) -> bool {
    e.preorder().iter().any(|t| is_log_of(t, x))
}

fn is_log_of(t: &Basic, x: &Basic) -> bool {
    matches!(t.head(), Head::Function(Function::Log)) && t.has(x)
}

/// The order term of the Taylor series of `f(a)` in `a` cut after `nterms`
/// terms, `lead` the leading term of `a`: `O(x**n)`, and `O(lead**nterms)`
/// when `lead` has logarithms of `x`, which the count of the terms (by the
/// power of `x` only) ignores (`atan(x*log(x)).series(x, 0, 3)` was
/// `x*log(x) + O(x**3)`, the error `-x**3*log(x)**3/3`; SymPy has the
/// same) (`_taylor_remainder`).
fn taylor_remainder(lead: &Basic, nterms: i64, x: &Basic, n: i64) -> R {
    let remainder: Basic = order_at_zero(&pow(x, &int(n))?, x)?;
    if has_logarithm_of(lead, x) {
        return add(&[remainder, order_at_zero(&pow(lead, &int(nterms))?, x)?]);
    }
    Ok(remainder)
}

/// The series of `f(a)`, `a` the only argument with `x`, when the series of
/// `a` has a part `b` with `x` only in logarithms (`1/log(x)`,
/// `2 + 1/log(x)`: of order `x**0`, as the coefficients of the series):
/// `f(b)` and the derivatives of `f` at `b` times the powers of `a - b`,
/// which vanishes as a power of `x`. `None` when `a` has no such part. (The
/// Taylor terms of `f` in `a` dropped the part: `atan(1/log(x))` was
/// `O(x**4)`, the order of `O(1/log(x))` taken as `-1`; SymPy has the
/// same.) (`_logarithmic_nseries`)
fn logarithmic_nseries(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>) -> PolyResult<Option<Basic>> {
    let moving: Vec<usize> = (0..f.args().len()).filter(|i| f.args()[*i].has(x)).collect();
    let [moving] = moving.as_slice() else {
        return Ok(None);
    };
    let a: &Basic = &f.args()[*moving];
    if crate::core::logic::is_boolean(a) || !has_logarithm_of(a, x) {
        return Ok(None);
    }
    let series: Basic = nseries(a, x, n, logx, &Basic::zero())?;
    let body: Basic = remove_o(&series)?;
    // (the order of the series of a bounds the error of f(b + distance),
    // f' bounded near b: O(x**3*log(x)) stays so)
    let remainder: Basic = match get_o(&series)? {
        Some(o) if is_order(&o) => o,
        _ => order_at_zero(&pow(x, &int(n))?, x)?,
    };
    let mut logarithmic: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(&body)?) {
        // (the logarithms of the term: the series of 1/log(-x) has log(x))
        let marks: std::collections::HashMap<Basic, Basic> = term
            .preorder()
            .iter()
            .filter(|t| is_log_of(t, x))
            .map(|t| (t.clone(), Dummy::new("L", &[]).0))
            .collect();
        if term.xreplace(&marks).has(x) {
            rest.push(term);
        } else {
            logarithmic.push(term);
        }
    }
    let b: Basic = add(&logarithmic)?;
    let in_logx: bool = logx.is_some_and(|l| {
        let free = b.free_symbols();
        l.free_symbols().iter().any(|s| free.contains(s))
    });
    if !b.has(x) && !in_logx {
        return Ok(None);
    }
    let distance: Basic = add(&rest)?;
    let xi: Basic = uniquely_named_symbol("xi", f);
    let mut args: Vec<Basic> = f.args().to_vec();
    args[*moving] = xi.clone();
    let mut g: Basic = crate::core::function::rebuild_evaluated(f, args)?;
    if distance == Basic::zero() || !distance.has(x) {
        let value: Basic = subs(&g, &xi, &add(&[b, distance])?)?;
        return Ok(Some(add(&[value, remainder])?));
    }
    let exponent: Basic = leadterm(&distance, x, logx, &Basic::zero())?.1;
    let Some(exponent) = exponent
        .as_rational()
        .filter(|_| matches!(exponent.head(), Head::Rational { .. }))
        .cloned()
    else {
        return Ok(None);
    };
    if exponent <= Rat::ZERO {
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    let mut power: Basic = Basic::one();
    let mut fact: Int = Int::ONE;
    let mut k: i64 = 0;
    while Rat::from(Int::from(k)) * &exponent < Rat::from(Int::from(n)) {
        let value: Basic = subs(&g, &xi, &b)?;
        if is(&value, Predicate::finite) == Some(false)
            || value
                .preorder()
                .iter()
                .any(|t| matches!(t.head(), Head::ComplexInfinity | Head::NaN))
        {
            return Ok(None);
        }
        let piece: Basic = mul(&[value, power.clone(), Basic::rational(Int::ONE, fact.clone())?])?;
        total = add(&[total, expand(&piece)?])?;
        g = crate::core::function::derivative(&g, &xi)?;
        power = expand(&mul(&[power, distance.clone()])?)?;
        k += 1;
        fact *= Int::from(k);
    }
    // the first Taylor term left out, of the order of distance**k: with the
    // logarithms of distance (exp(x*log(x) + 1/log(x)) was given O(x**3)
    // for an error of the order of x**3*log(x)**3)
    Ok(Some(add(&[total, order_at_zero(&power, x)?, remainder])?))
}

pub(crate) fn generic_function_nseries_pub(
    f: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    generic_function_nseries(f, x, n, logx, cdir)
}

fn generic_function_nseries(
    f: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    let args: Vec<Basic> = f.args().to_vec();
    let side: &str = side_of(cdir);
    let args0: Vec<Basic> = args
        .iter()
        .map(|a| crate::core::limits::limit(a, x, &Basic::zero(), side))
        .collect::<PolyResult<_>>()?;
    if args0.iter().any(|a| is(a, Predicate::finite) == Some(false)) {
        // (None for an argument going to an infinity logarithmically: Application._eval_nseries)
        return asymptotic_branch(f, &args, &args0, x, n, logx, side);
    }
    if let Some(found) = logarithmic_nseries(f, x, n, logx)? {
        return Ok(Some(found));
    }
    let one_argument: bool = !NOT_ONE_ARGUMENT.contains(&class_name(f).as_str());
    if !one_argument || args0[0] != Basic::zero() {
        return Ok(Some(derivative_series(f, x, n, logx, cdir, Some(&args0))?));
    }
    let at_zero: Basic = crate::core::function::rebuild_evaluated(f, vec![Basic::zero()])?;
    if at_zero
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Infinity | Head::NegativeInfinity))
    {
        // (erfcinv(x): the Taylor terms in nan, or oo, made x*erfcinv(2*x**2) tend to oo)
        return Err(pole_error(&format!("Cannot expand {} around 0", f)));
    }
    Ok(Some(taylor_series(f, x, n, logx)?))
}

/// SymPy's asymptotic branch of `Function._eval_nseries`: an argument
/// going to an infinity faster than logarithmically takes the class's own
/// `_eval_aseries` (`functions/aseries.rs`), SymPy's `PoleError` for a
/// class without one; `None` for an argument going there logarithmically
/// ([`logarithmic_infinity`]).
fn asymptotic_branch(
    f: &Basic,
    args: &[Basic],
    args0: &[Basic],
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    side: &str,
) -> PolyResult<Option<Basic>> {
    let mut infinite: bool = false;
    for a in args {
        let leading: Basic = as_leading_term(a, std::slice::from_ref(x), logx, &Basic::zero())?;
        let a0: Basic = crate::core::limits::limit(&leading, x, &Basic::zero(), side)?;
        if a0.preorder().iter().any(|t| {
            matches!(
                t.head(),
                Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
            )
        }) {
            infinite = true;
        }
    }
    if !infinite {
        return Ok(None);
    }
    if let Some(found) = crate::functions::aseries::aseries_rule(f, n, args0, x, logx)? {
        return Ok(Some(found));
    }
    let name: String = class_name(f);
    let listed: Vec<String> = args0.iter().map(|a| a.to_string()).collect();
    Err(crate::error::pole_error(&format!(
        "Asymptotic expansion of {} around [{}] is not implemented.",
        name,
        listed.join(", ")
    )))
}

/// The logarithmic case of SymPy's `Function._eval_nseries`: the argument
/// goes to `oo` logarithmically only, and the series is a power series
/// around the logarithmic term, `f(1 + x + log(x))` is
/// `f(1 + logx) + x*f'(1 + logx) + O(x**2)`.
fn logarithmic_infinity(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let mut q: Vec<Basic> = Vec::new();
    let mut moving: Option<(Basic, Basic)> = None;
    for t in f.args() {
        let leading: Basic = as_leading_term(t, std::slice::from_ref(x), logx, &Basic::zero())?;
        let ai: Basic = crate::core::limits::limit(&leading, x, &Basic::zero(), "+")?;
        let zi: Basic = sub(&eval_nseries(t, x, n, logx, cdir)?, &ai)?;
        if zi.has(x) {
            if moving.is_some() {
                return Err(PolyError::NotImplemented(String::new()));
            }
            let p: Basic = Dummy::new("", &[]).0;
            q.push(add(&[ai, p.clone()])?);
            moving = Some((p, zi));
        } else {
            q.push(ai);
        }
    }
    let e1: Basic = crate::core::function::rebuild_evaluated(f, q)?;
    let Some((v, zv)) = moving else {
        return Ok(e1);
    };
    let series: Basic = eval_nseries(&e1, &v, n, logx, cdir)?;
    let o: Option<Basic> = get_o(&series)?;
    let known: Basic = crate::core::function::expand_method(&subs(&remove_o(&series)?, &v, &zv)?)?;
    let o_expr: Basic = match &o {
        Some(o) if is_order(o) => o.args()[0].clone(),
        _ => Basic::zero(),
    };
    add(&[known, order_at_zero(&subs(&o_expr, &v, &zv)?, x)?])
}

/// `Application._eval_nseries` (`one_argument`: whether `nargs` is `{1}`,
/// `None` for any number of arguments).
pub(crate) fn application_nseries(
    f: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
    one_argument: Option<bool>,
) -> R {
    let args0: Vec<Basic> = f
        .args()
        .iter()
        .map(|t| limit_lite(t, x, &Basic::zero()))
        .collect::<PolyResult<_>>()?;
    if args0.iter().any(|t| is(t, Predicate::finite) == Some(false)) {
        return match asymptotic_branch(f, f.args(), &args0, x, n, logx, "+")? {
            Some(found) => Ok(found),
            None => logarithmic_infinity(f, x, n, logx, cdir),
        };
    }
    if let Some(found) = logarithmic_nseries(f, x, n, logx)? {
        return Ok(found);
    }
    let more_than_one: bool = !matches!(f.head(), Head::Function(_)) && f.args().len() > 1;
    if one_argument != Some(true) || !is_zero_number(&args0[0]) || more_than_one {
        return derivative_series(f, x, n, logx, cdir, None);
    }
    taylor_series(f, x, n, logx)
}

/// The `n`-th term of the Taylor series of `f` at zero in the argument
/// `a` (`taylor_term`: the classes' own, the derivatives otherwise).
pub fn taylor_term(f: &Basic, n: i64, a: &Basic, previous: Option<&Basic>) -> R {
    match f.head() {
        Head::Function(Function::Exp) => {
            if n < 0 {
                return Ok(Basic::zero());
            }
            if n == 0 {
                return Ok(Basic::one());
            }
            if let Some(p) = previous {
                return mul(&[p.clone(), a.clone(), pow(&int(n), &Basic::negative_one())?]);
            }
            let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&int(n))?;
            mul(&[pow(a, &int(n))?, pow(&factorial, &Basic::negative_one())?])
        }
        Head::Function(Function::Log) => {
            if n < 0 {
                return Ok(Basic::zero());
            }
            if n == 0 {
                return Ok(a.clone());
            }
            if let Some(p) = previous {
                return powsimp_exp(&mul(&[
                    int(-n),
                    p.clone(),
                    a.clone(),
                    pow(&int(n + 1), &Basic::negative_one())?,
                ])?);
            }
            mul(&[
                int(1 - 2 * (n % 2)),
                pow(a, &int(n + 1))?,
                pow(&int(n + 1), &Basic::negative_one())?,
            ])
        }
        Head::Function(g) if super::series_trig::is_trig(*g) => super::series_trig::taylor_term(*g, n, a),
        Head::Function(g) if super::series_inverse::is_inverse(*g) => super::series_inverse::taylor_term(*g, n, a),
        Head::Function(g @ (Function::AiryAi | Function::AiryBi)) => {
            // the closed forms of airyai.taylor_term and airybi.taylor_term
            // (SymPy's recurrence on the previous terms needs two of them)
            use crate::functions::combinatorial::factorials::factorial;
            use crate::functions::elementary::trigonometric::sin;
            use crate::functions::special::gamma_functions::gamma;
            if n < 0 {
                return Ok(Basic::zero());
            }
            let k: Basic = int(n);
            let third = |p: i64| Basic::from_rational(crate::numbers::rat(p, 3));
            let ai: bool = *g == Function::AiryAi;
            let scale: Basic = pow(
                &int(3),
                &Basic::from_rational(crate::numbers::rat(if ai { 2 } else { 1 }, if ai { 3 } else { 6 })),
            )?;
            let mut wave: Basic = sin(&mul(&[third(2), Basic::pi(), add(&[k.clone(), Basic::one()])?])?)?;
            if !ai {
                wave = crate::functions::elementary::complexes::abs_(&wave)?;
            }
            let shifted: Basic = mul(&[add(&[k.clone(), Basic::one()])?, third(1)])?;
            mul(&[
                pow(&mul(&[scale, Basic::pi()])?, &Basic::negative_one())?,
                gamma(&shifted)?,
                wave,
                pow(&factorial(&k)?, &Basic::negative_one())?,
                pow(&mul(&[pow(&int(3), &third(1))?, a.clone()])?, &k)?,
            ])
        }
        _ => {
            let d: Basic = Dummy::new("x", &[]).0;
            let mut e: Basic = subs(f, a, &d)?;
            for _ in 0..n {
                e = crate::core::function::derivative(&e, &d)?;
            }
            let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&int(n))?;
            let value: Basic = if a.is_symbol() {
                subs(&subs(&e, &d, a)?, a, &Basic::zero())?
            } else {
                subs(&e, &d, &Basic::zero())?
            };
            mul(&[value, pow(a, &int(n))?, pow(&factorial, &Basic::negative_one())?])
        }
    }
}

fn coeff_exp_in(term: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut lt_: (Basic, Basic) = crate::solvers::solvers::as_coeff_exponent(term, x)?;
    if lt_.0.has(x) {
        lt_ = match leadterm(term, x, None, &Basic::zero()) {
            Ok(v) => v,
            Err(PolyError::Value(_)) => return Ok((term.clone(), Basic::zero())),
            Err(err) => return Err(err),
        };
        // not SymPy's: the term itself over the power of its leading term,
        // not the coefficient of the leading term, which dropped the
        // variation of exp(1/log(x)) (of the order x**0): x*exp(1/log(x))
        // had the series x + O(x**3)
        if !lt_.0.has(x) && has_logarithm_of(term, x) {
            return Ok((mul(&[term.clone(), pow(x, &neg(&lt_.1)?)?])?, lt_.1));
        }
    }
    Ok(lt_)
}

/// The coefficient and exponent of a term `c*x**e` by its factors (the
/// `coeff_exp` of `Pow._eval_nseries` and `log._eval_nseries`).
fn coeff_exp_by_factors(term: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    // the coefficient multiplied factor by factor, as Python does (a -1
    // meeting a sum distributes over it)
    let mut coeff: Basic = Basic::one();
    let mut exponent: Basic = Basic::zero();
    for factor in factors_of(term) {
        if factor.has(x) {
            let (base, ex) = crate::core::expr::as_base_exp(&factor)?;
            exponent = ex;
            if base != *x {
                return match leadterm(term, x, None, &Basic::zero()) {
                    Ok(v) => Ok(v),
                    Err(PolyError::Value(_)) => Ok((term.clone(), Basic::zero())),
                    Err(err) => Err(err),
                };
            }
        } else {
            coeff = mul(&[coeff, factor])?;
        }
    }
    Ok((coeff, exponent))
}

fn mul_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let mut ords: Vec<(Basic, Basic)> = Vec::new();
    let mut nn: Basic = int(n);
    let mut facs: Vec<Basic> = Vec::new();
    let attempt: PolyResult<()> = (|| {
        for t in e.args() {
            let (coeff, ex) = leadterm(t, x, None, &Basic::zero())?;
            if coeff.has(x) {
                return Err(value_error("a coefficient in x".to_string()));
            }
            ords.push((t.clone(), ex));
        }
        let numeric: Vec<Basic> = ords
            .iter()
            .filter(|(_, m)| crate::core::assumptions::is_number(m))
            .map(|(_, m)| m.clone())
            .collect();
        let n0: Basic = add(&numeric)?;
        for (t, m) in &ords {
            let m_: Basic = if crate::core::assumptions::is_number(m) {
                m.clone()
            } else {
                Basic::zero()
            };
            let n1: i64 = ceiling_int(&add(&[nn.clone(), neg(&n0)?, m_])?)?;
            let mut series: Basic = nseries(t, x, n1, logx, cdir)?;
            if terms_of(&series)
                .iter()
                .any(|term| term.is_mul() && term.args().iter().any(|f| f.is_add() && f.has(x)))
            {
                // not SymPy's: a series written as a product with a sum (the asymptotic series of _besseli,
                // sqrt(2)*(sqrt(w) - 3*w**(3/2)/8)/(2*sqrt(pi)) + O(w**(5/2))) distributed, the terms below being
                // read one by one (only its leading term was kept)
                series = expand_mul(&series)?;
            }
            if let Some(ns) = getn(&series)? {
                if less(&ns, &int(n1))? {
                    nn = sub(&nn, &sub(&int(n1), &ns)?)?;
                }
            }
            facs.push(series);
        }
        Ok(())
    })();
    if let Err(err) = attempt {
        if !caught(&err, true, true, true, true) {
            return Err(err);
        }
        let numeric: Vec<Basic> = ords
            .iter()
            .filter(|(_, m)| crate::core::assumptions::is_number(m))
            .map(|(_, m)| m.clone())
            .collect();
        let mut n0: Basic = add(&numeric)?;
        if yes(&n0, Predicate::nonnegative) {
            n0 = Basic::zero();
        }
        let k: i64 = ceiling_int(&sub(&nn, &n0)?)?;
        let facs: Vec<Basic> = e
            .args()
            .iter()
            .map(|t| nseries(t, x, k, logx, cdir))
            .collect::<PolyResult<_>>()?;
        let mut fallback: Basic = powsimp_exp(&expand(&mul(&facs)?)?)?;
        if fallback.preorder().iter().any(is_order) {
            fallback = add(&[fallback, order_at_zero(&pow(x, &nn)?, x)?])?;
        }
        return Ok(fallback);
    }
    let mut res: Basic = Basic::zero();
    let ords2: Vec<Vec<Basic>> = facs
        .iter()
        .map(|f| if f.is_add() { f.args().to_vec() } else { vec![f.clone()] })
        .collect();
    let mut indices: Vec<usize> = vec![0; ords2.len()];
    if ords2.iter().all(|v| !v.is_empty()) {
        loop {
            let fac: Vec<Basic> = indices.iter().zip(&ords2).map(|(i, v)| v[*i].clone()).collect();
            let ords3: Vec<(Basic, Basic)> = fac.iter().map(|t| coeff_exp_in(t, x)).collect::<PolyResult<_>>()?;
            let power: Basic = add(&ords3.iter().map(|(_, p)| p.clone()).collect::<Vec<_>>())?;
            // not SymPy's: a term whose exponent is not known to reach the
            // order is kept (the series of exp(x)*x**a for a positive a)
            if !yes(&sub(&power, &nn)?, Predicate::nonnegative) {
                let c: Basic = mul(&ords3.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>())?;
                res = add(&[res, mul(&[c, pow(x, &power)?])?])?;
            }
            // the next element of the product (the last index fastest)
            let mut k: usize = indices.len();
            loop {
                if k == 0 {
                    break;
                }
                k -= 1;
                indices[k] += 1;
                if indices[k] < ords2[k].len() {
                    break;
                }
                indices[k] = 0;
                if k == 0 {
                    k = usize::MAX;
                    break;
                }
            }
            if k == usize::MAX || indices.is_empty() {
                break;
            }
        }
    }
    let polynomial: bool = crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true);
    if polynomial {
        let decided = (|| -> PolyResult<bool> {
            let maxd: Basic = max_degree(e, x)?;
            if !less(&maxd, &nn)? {
                return Ok(true);
            }
            Ok(degree(e, x)? != degree(&res, x)?)
        })();
        match decided {
            Ok(add_order) => {
                if add_order {
                    res = add(&[res, order_at_zero(&pow(x, &nn)?, x)?])?;
                }
                return Ok(res);
            }
            Err(PolyError::Polys(..)) => {}
            Err(err) => return Err(err),
        }
    }
    if res != *e {
        let vanishes: bool = match subs(&sub(e, &res)?, x, &Basic::zero()) {
            Ok(value) => value == Basic::zero(),
            // (bounds with an end which is infinite at 0, 2*ceiling(1/x): no value there)
            Err(PolyError::Value(_)) => false,
            Err(err) => return Err(err),
        };
        if vanishes && less(&Basic::zero(), &nn)? {
            let l: Basic = eval_as_leading_term(e, x, logx, cdir)?;
            if l == Basic::zero() {
                return Ok(res);
            }
        }
        res = add(&[res, order_at_zero(&pow(x, &nn)?, x)?])?;
    }
    Ok(res)
}

fn polynomial_error(message: String) -> PolyError {
    PolyError::Polys(crate::error::PolysErrorKind::PolynomialError, message)
}

/// The degree of `e` in `x` (`_degree`: SymPy's `degree`, term by term
/// for coefficients outside the typed domains).
fn degree(e: &Basic, x: &Basic) -> PolyResult<i64> {
    if let Ok(p) = crate::polys::polytools::Poly::new(e, std::slice::from_ref(x)) {
        if let Ok(d) = p.degree(0) {
            return Ok(d);
        }
    }
    let expanded: Basic = expand(e)?;
    if is_zero_number(&expanded) {
        return Err(polynomial_error(format!("the degree of {} is -oo", e)));
    }
    let mut best: i64 = 0;
    for term in terms_of(&expanded) {
        let dependent: Basic = crate::core::expr::as_independent(&term, x, false)?.1;
        let mut n: i64 = 0;
        for f in factors_of(&dependent) {
            if f == *x {
                n += 1;
            } else if f.is_pow()
                && f.args()[0] == *x
                && f.args()[1].is_integer_value()
                && !rat_is_negative(f.args()[1].as_rational().expect("an integer"))
            {
                n += i64::try_from(&numer(f.args()[1].as_rational().expect("an integer"))).unwrap_or(i64::MAX);
            } else if f != Basic::one() {
                return Err(polynomial_error(format!("{} is not a polynomial in {}", e, x)));
            }
        }
        best = best.max(n);
    }
    Ok(best)
}

/// `_max_degree`.
fn max_degree(e: &Basic, x: &Basic) -> R {
    if e == x {
        return Ok(Basic::one());
    }
    if e.args().is_empty() {
        return Ok(Basic::zero());
    }
    if e.is_add() {
        let mut best: Basic = max_degree(&e.args()[0], x)?;
        for a in &e.args()[1..] {
            let d: Basic = max_degree(a, x)?;
            if less(&best, &d)? {
                best = d;
            }
        }
        return Ok(best);
    }
    if e.is_mul() {
        let parts: Vec<Basic> = e.args().iter().map(|a| max_degree(a, x)).collect::<PolyResult<_>>()?;
        return add(&parts);
    }
    if e.is_pow() {
        return mul(&[max_degree(&e.args()[0], x)?, e.args()[1].clone()]);
    }
    Ok(Basic::zero())
}

fn exp_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = e.args()[0].clone();
    let mut arg_series: Basic = eval_nseries(&arg, x, n, logx, &Basic::zero())?;
    if is_order(&arg_series) {
        let vanishes: bool = match getn(&arg_series)? {
            Some(v) => v.is_number_class() && less(&Basic::zero(), &v)?,
            None => false,
        };
        if vanishes {
            return add(&[Basic::one(), arg_series]);
        }
        // (an argument of the order O(log(x)), which does not vanish: exp(-(x + 1)*log(x)) to O(1) was
        // 1 + O(log(x)), and it is 1/x + O(log(x)); sympy/sympy#32055 LG4)
        arg_series = eval_nseries(&arg, x, n.max(0) + 1, logx, &Basic::zero())?;
        if is_order(&arg_series) {
            return add(&[Basic::one(), arg_series]);
        }
    }
    let arg0: Basic = limit_lite(&remove_o(&arg_series)?, x, &Basic::zero())?;
    if matches!(arg0.head(), Head::Infinity | Head::NegativeInfinity) {
        // not SymPy's: an argument c*log(x) + r with r finite is x**c*exp(r) (exp((-x - 1)*log(x)), which is
        // x**(-x - 1), was its own series, and the leading term of x**(-x - 1) - log(1/x) - 1/x, which is
        // x*log(x)**2/2, was -1/x; sympy/sympy#32055 LG4)
        if let Some((c, mut rest)) = power_of_x_apart(&remove_o(&arg_series)?, x, logx)? {
            if let Some(remainder) = get_o(&arg_series)? {
                rest = add(&[rest, remainder])?;
            }
            let order_left: i64 = ceiling_int(&sub(&int(n), &c)?)?;
            let factor: Basic = Basic::new(Head::Function(Function::Exp), vec![rest]);
            return expand(&mul(&[pow(x, &c)?, exp_nseries(&factor, x, order_left, logx, cdir)?])?);
        }
    }
    if matches!(arg0.head(), Head::NegativeInfinity) {
        return exp_of_negative_infinity(e, &arg_series, x, n, logx, cdir);
    }
    if matches!(arg0.head(), Head::Infinity) {
        return Ok(e.clone());
    }
    if yes(&arg0, Predicate::infinite) {
        return Err(pole_error(&format!("Cannot expand {} around 0", e)));
    }
    if arg0
        .args()
        .iter()
        .any(|a| matches!(a.head(), Head::Function(Function::Sign)))
    {
        return Ok(e.clone());
    }
    // an argument with a part of the order x**0 through logarithms only
    // (1/log(x)): exp of that part times the Taylor terms of the rest. The
    // Taylor terms in the whole argument left O((1/log(x))**n), which is not
    // O(x**n): exp(1/log(x)).series(x, 0, 3) raised ValueError from the
    // right and hung from the left
    if let Some(found) = logarithmic_nseries(e, x, n, logx)? {
        return Ok(found);
    }
    let t: Basic = Dummy::new("t", &[]).0;
    let mut nterms: i64 = n;
    let cf: Option<Basic> = match lt(&arg, x, logx, &Basic::zero())
        .and_then(|l| order_at_zero(&l, x))
        .and_then(|o| getn(&o))
    {
        Ok(v) => v,
        Err(err) if caught(&err, false, true, false, true) => Some(Basic::zero()),
        Err(err) => return Err(err),
    };
    let positive_cf: bool = match &cf {
        Some(c) => !is_zero_number(c) && less(&Basic::zero(), c)?,
        None => false,
    };
    if positive_cf {
        nterms = ceiling_int(&div(&int(n), cf.as_ref().expect("cf"))?)?;
    }
    // Exp(t)._taylor(t, nterms)
    let exp_t: Basic = Basic::new(Head::Function(Function::Exp), vec![t.clone()]);
    let mut taylor: Vec<Basic> = Vec::new();
    let mut g: Option<Basic> = None;
    for i in 0..nterms {
        let term: Basic = nseries(
            &taylor_term(&exp_t, i, &t, g.as_ref())?,
            &t,
            nterms,
            None,
            &Basic::zero(),
        )?;
        taylor.push(remove_o(&term)?);
        g = Some(term);
    }
    let exp_series: Basic = add(&taylor)?;
    let shift: Basic = sub(&arg_series, &arg0)?;
    let mut r: Basic = mul(&[exp(&arg0)?, subs(&exp_series, &t, &shift)?])?;
    match logx {
        Some(l) => {
            if subs(&r, l, &log(x)?)? == *e {
                return Ok(r);
            }
        }
        None => {
            if r == *e {
                return Ok(r);
            }
        }
    }
    if positive_cf && less(&Basic::one(), cf.as_ref().expect("cf"))? {
        let c: Basic = cf.expect("cf");
        let factor: Basic = pow(x, &mul(&[int(-1), sub(&c, &Basic::one())?, int(n)])?)?;
        r = add(&[r, mul(&[order_at_zero(&pow(&shift, &int(n))?, x)?, factor])?])?;
    } else if positive_cf {
        // the remainder of the nterms Taylor terms in the shift: O(shift**nterms), which is O(x**n) or
        // smaller. SymPy's O(shift**n) is O(x**(cf*n)), larger for cf < 1: exp(sqrt(x)) to O(x**2) was
        // 1 + sqrt(x) + O(x), and log(1 + exp(sqrt(x))) took it for O(x**2), so that its series had
        // -x/8 for x/8 (sympy/sympy#32055 LS1)
        r = add(&[r, order_at_zero(&pow(&shift, &int(nterms))?, x)?])?;
    } else {
        r = add(&[r, order_at_zero(&pow(&shift, &int(n))?, x)?])?;
    }
    r = expand(&r)?;
    r = powsimp_exp(&r)?;
    // powsimp may introduce unexpanded (-1)**Rational (SymPy's PR #17201)
    let query = |n: &Basic| -> bool {
        n.is_pow()
            && n.args()[0] == Basic::negative_one()
            && n.args()[1].as_rational().is_some_and(|q| {
                let d: Int = denom(q);
                d == Int::from(3) || d == Int::from(4) || d == Int::from(6)
            })
            && !n.args()[1].is_integer_value()
    };
    let value = |n: &Basic| -> R {
        crate::core::function::expand_with(
            n,
            true,
            crate::core::function::Hints {
                complex: true,
                ..hints()
            },
        )
    };
    crate::core::function::replace_where(&r, &query, &value)
}

fn log_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let arg: Basic = e.args()[0].clone();
    if arg == *x {
        return match logx {
            Some(l) => Ok(l.clone()),
            None => log(x),
        };
    }
    let t: Basic = positive_dummy("t");
    let cdir: Basic = if is_zero_number(cdir) {
        Basic::one()
    } else {
        cdir.clone()
    };
    let z: Basic = subs(&arg, x, &mul(&[cdir.clone(), t.clone()])?)?;
    let wk: Basic = crate::core::symbol::Wild::new("k", vec![], vec![], &[]).0;
    let wl: Basic = crate::core::symbol::Wild::new("l", vec![], vec![], &[]).0;
    let pattern: Basic = mul(&[wk.clone(), pow(&t, &wl)?])?;
    if let Some(bindings) = crate::core::matching::match_pattern(&z, &pattern, &[], false)? {
        let k: Option<&Basic> = bindings.iter().find(|(w, _)| *w == wk).map(|(_, v)| v);
        let l: Option<&Basic> = bindings.iter().find(|(w, _)| *w == wl).map(|(_, v)| v);
        if let (Some(k), Some(l)) = (k, l) {
            if *l != Basic::zero() && !l.has(&t) && !k.has(&t) {
                let logx_: Basic = match logx {
                    Some(v) => v.clone(),
                    None => log(x)?,
                };
                let r: Basic = mul(&[l.clone(), logx_])?;
                return add(&[r, log(k)?, neg(&mul(&[l.clone(), log(&cdir)?])?)?]);
            }
        }
    }
    let mut nn: Basic = int(n);
    let (a, b) = match leadterm(&z, &t, logx, &Basic::one()) {
        Ok(v) => v,
        Err(err) if caught(&err, true, true, false, true) => {
            let mut m: i64 = n;
            let mut s: Basic = eval_nseries(&z, &t, m, logx, &Basic::one())?;
            while is_order(&s) {
                m += 1;
                s = eval_nseries(&z, &t, m, logx, &Basic::one())?;
            }
            nn = int(m);
            let removed: Basic = remove_o(&s)?;
            match leadterm(&removed, &t, None, &Basic::one()) {
                Ok(v) => v,
                Err(PolyError::Value(_)) => (lt(&removed, &t, None, &Basic::one())?, Basic::zero()),
                Err(err) => return Err(err),
            }
        }
        Err(err) => return Err(err),
    };
    let p0: Basic = cancel(&sub(&div(&z, &mul(&[a.clone(), pow(&t, &b)?])?)?, &Basic::one())?)?;
    let mut p: Basic = eval_nseries(&p0, &t, ceiling_int(&nn)?, logx, &Basic::one())?;
    let has_float = |e: &Basic| e.preorder().iter().any(|n| n.float_precision().is_some());
    if p.is_add() && has_float(&p) {
        // z/(a*t**b) - 1 tends to 0: a constant term is the rounding residue of Float coefficients (the series of
        // log((x + 0.491)/(0.509 - x)) was its constant term alone, the residue -2.2e-16 taken for the leading
        // term of p; SymPy has the bug too)
        let kept: Vec<Basic> = p
            .args()
            .iter()
            .filter(|term| !(crate::core::assumptions::is_number(term) && has_float(term)))
            .cloned()
            .collect();
        p = add(&kept)?;
    }
    if p.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(Function::Exp)))
    {
        p = crate::simplify::simplify::logcombine(&p, false)?;
    }
    if is_order(&p) {
        if let Some(found) = getn(&p)? {
            nn = found;
        }
    }
    let (_, d) = coeff_exp_by_factors(&p, &t)?;
    let logx_: Basic = match logx {
        Some(v) => v.clone(),
        None => log(x)?,
    };
    // (a leading coefficient with t in logarithms, 1 + 1/log(t) for log(1 + 1/log(x)), is written in x: the
    // dummy t was left in the series)
    let a_x: Basic = if a.has(&t) {
        subs(&a, &t, &div(x, &cdir)?)?
    } else {
        a.clone()
    };
    if !yes(&d, Predicate::positive) {
        let res: Basic = add(&[
            log(&a_x)?,
            neg(&mul(&[b.clone(), log(&cdir)?])?)?,
            mul(&[b.clone(), logx_.clone()])?,
        ])?;
        let expr: Basic = expand_logs(e, true)?;
        let log_x: Basic = log(x)?;
        let restored: Basic = if !crate::core::printing::could_extract_minus_sign(&a)
            && crate::core::printing::could_extract_minus_sign(&logx_)
        {
            subs(&res, &neg(&logx_)?, &neg(&log_x)?)?
        } else {
            subs(&res, &logx_, &log_x)?
        };
        if expand_logs(&restored, true)? == expr {
            return Ok(res);
        }
        return add(&[res, order_at_zero(&pow(x, &nn)?, x)?]);
    }
    let mut pterms: Vec<(Basic, Basic)> = Vec::new();
    for term in terms_of(&remove_o(&p)?) {
        let (co1, e1) = coeff_exp_by_factors(&term, &t)?;
        accumulate(&mut pterms, e1, co1)?;
    }
    let mut kk: i64 = 1;
    let mut terms: Vec<(Basic, Basic)> = Vec::new();
    let mut pk: Vec<(Basic, Basic)> = pterms.clone();
    while less(&mul(&[int(kk), d.clone()])?, &nn)? {
        let coeff: Basic = mul(&[
            int(-1),
            pow(&int(-1), &int(kk))?,
            pow(&int(kk), &Basic::negative_one())?,
        ])?;
        for (ex, c) in &pk {
            accumulate(&mut terms, ex.clone(), mul(&[coeff.clone(), c.clone()])?)?;
        }
        pk = product(&pk, &pterms, &nn)?;
        kk += 1;
    }
    let mut res: Basic = add(&[
        log(&a_x)?,
        neg(&mul(&[b.clone(), log(&cdir)?])?)?,
        mul(&[b.clone(), logx_])?,
    ])?;
    for (ex, c) in &terms {
        res = add(&[res, mul(&[cancel(c)?, pow(&t, ex)?])?])?;
    }
    if yes(&a, Predicate::negative) && crate::functions::elementary::complexes::im(&z)? != Basic::zero() {
        res = add(&[res, branch_jump(&z, &t)?])?;
    }
    res = subs(&res, &t, &div(x, &cdir)?)?;
    add(&[res, order_at_zero(&pow(x, &nn)?, x)?])
}

/// `d[k] = d.get(k, 0) + v` on an insertion-ordered dict.
fn accumulate(d: &mut Vec<(Basic, Basic)>, k: Basic, v: Basic) -> PolyResult<()> {
    match d.iter().position(|(key, _)| *key == k) {
        Some(i) => d[i].1 = add(&[d[i].1.clone(), v])?,
        None => d.push((k, v)),
    }
    Ok(())
}

/// The product of two series as dicts exponent -> coefficient, the
/// exponents below `bound` kept (`product` of the series methods).
fn product(d1: &[(Basic, Basic)], d2: &[(Basic, Basic)], bound: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    let mut res: Vec<(Basic, Basic)> = Vec::new();
    for (e1, c1) in d1 {
        for (e2, c2) in d2 {
            let ex: Basic = add(&[e1.clone(), e2.clone()])?;
            if less(&ex, bound)? {
                accumulate(&mut res, ex, mul(&[c1.clone(), c2.clone()])?)?;
            }
        }
    }
    Ok(res)
}

fn has_any(e: &Basic, heads: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(heads)
}

fn pow_nseries(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    if is_exp1_power(e) {
        let e_series: Basic = nseries(&e.args()[1], x, n, logx, &Basic::zero())?;
        if is_order(&e_series) {
            return add(&[Basic::one(), e_series]);
        }
        let e0: Basic = limit_lite(&remove_o(&e_series)?, x, &Basic::zero())?;
        if matches!(e0.head(), Head::NegativeInfinity) {
            return order_at_zero(&pow(x, &int(n))?, x);
        }
        if matches!(e0.head(), Head::Infinity) {
            return Ok(e.clone());
        }
        let t: Basic = sub(&e_series, &e0)?;
        let mut term: Basic = exp(&e0)?;
        let mut exp_series: Basic = term.clone();
        for i in 1..n {
            term = mul(&[term, t.clone(), pow(&int(i), &Basic::negative_one())?])?;
            term = nseries(&term, x, n, logx, &Basic::zero())?;
            exp_series = add(&[exp_series, term.clone()])?;
        }
        exp_series = add(&[exp_series, order_at_zero(&pow(&t, &int(n))?, x)?])?;
        return powsimp_exp(&exp_series);
    }
    // SymPy denests with force=True, which takes every symbol for
    // positive; only the variable of the expansion is positive here (the
    // expansion is at 0+)
    let x_name: String = match x.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => x.to_string(),
    };
    let positive_x: Basic = Dummy::new(&x_name, &[(Predicate::positive, true)]).0;
    let denested: Basic = crate::simplify::powsimp::powdenest(&subs(e, x, &positive_x)?, false, false)?;
    let me: Basic = crate::simplify::trigsimp::trigsimp(
        &subs(&denested, &positive_x, x)?,
        crate::simplify::trigsimp::Method::Matching,
    )?;
    let (mut b, mut ex) = crate::core::expr::as_base_exp(&me)?;
    if has_any(&ex, &|n| {
        matches!(
            n.head(),
            Head::NaN | Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity
        )
    }) {
        return Err(pole_error(""));
    }
    if ex.has(x) {
        return eval_nseries(&exp(&mul(&[ex.clone(), log(&b)?])?)?, x, n, logx, cdir);
    }
    let mut me: Basic = me;
    if let Some(l) = logx {
        if has_any(&b, &|n| matches!(n.head(), Head::Function(Function::Log))) {
            // log(c*x**ex) -> log(c) + ex*logx
            let wc: Basic = crate::core::symbol::Wild::new("c", vec![x.clone()], Vec::new(), &[]).0;
            let wex: Basic = crate::core::symbol::Wild::new("ex", vec![x.clone()], Vec::new(), &[]).0;
            let pattern: Basic = mul(&[wc.clone(), pow(x, &wex)?])?;
            b = crate::core::function::replace_where(
                &b,
                &|n| matches!(n.head(), Head::Function(Function::Log)),
                &|n| {
                    let found = crate::core::matching::match_pattern(&n.args()[0], &pattern, &[], false)?;
                    let Some(found) = found else { return Ok(n.clone()) };
                    let get = |w: &Basic| found.iter().find(|(k, _)| k == w).map(|(_, v)| v.clone());
                    let (Some(c), Some(k)) = (get(&wc), get(&wex)) else {
                        return Ok(n.clone());
                    };
                    add(&[log(&c)?, mul(&[k, l.clone()])?])
                },
            )?;
            me = pow(&b, &ex)?;
        }
    }
    b = remove_o(&b)?;
    let forced: bool = logx.is_some()
        && has_any(&b, &|n| {
            matches!(n.head(), Head::Function(Function::PolyGamma) | Head::EulerGamma)
        });
    let first = if forced {
        Err(value_error(String::new()))
    } else {
        leadterm(&b, x, None, &Basic::zero())
    };
    let m: Basic = match first {
        Ok((_, m)) => m,
        Err(err) if caught(&err, true, true, false, true) => {
            let base: Basic = b.clone();
            b = remove_o(&eval_nseries(&base, x, n.max(2), logx, cdir)?)?;
            if has_any(&b, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity)) {
                return Err(not_implemented(""));
            }
            let mut m: Basic = leadterm(&b, x, None, &Basic::zero())?.1;
            // the series of the base stands for the base from here on: it
            // must be known to x**(n - m*e + m), the relative order of the
            // binomial series
            let needed: Basic = add(&[int(n), neg(&mul(&[m.clone(), ex.clone()])?)?, m.clone()])?;
            if crate::core::assumptions::is_number(&needed)
                && yes(&needed, Predicate::real)
                && less(&int(n.max(2)), &needed)?
            {
                b = remove_o(&eval_nseries(&base, x, ceiling_int(&needed)?, logx, cdir)?)?;
                if has_any(&b, &|n| matches!(n.head(), Head::NaN | Head::ComplexInfinity)) {
                    return Err(not_implemented(""));
                }
                m = leadterm(&b, x, None, &Basic::zero())?.1;
            }
            m
        }
        Err(err) => return Err(err),
    };
    if has_any(&ex, &|n| matches!(n.head(), Head::Function(Function::Log))) {
        ex = cancel(&crate::simplify::simplify::logcombine(&ex, false)?)?;
    }
    if !(yes(&m, Predicate::zero) || (crate::core::assumptions::is_number(&ex) && yes(&ex, Predicate::real)))
        && me == pow_leading_term(&me, x, logx, cdir)?
    {
        let logarithmic: Basic = exp(&mul(&[ex.clone(), log(&b)?])?)?;
        let via_log: Basic = eval_nseries(&logarithmic, x, n, logx, cdir)?;
        if via_log == logarithmic {
            return Ok(me);
        }
        if is_order(&via_log) && !yes(&sub(&mul(&[m.clone(), ex.clone()])?, &int(n))?, Predicate::nonnegative) {
            // not SymPy's: exp(e*log(b)) with an exponent going to -oo is
            // taken to be smaller than every power, which does not hold for
            // x**a = exp(a*log(x))
            return Ok(me);
        }
        return Ok(via_log);
    }
    let f: Basic = lt(&b, x, logx, &Basic::zero())?;
    let mut g: Basic = cancel(&sub(&mexpand(&b)?, &f)?)?;
    g = div(&g, &f)?;
    if !crate::core::assumptions::is_number(&m) {
        return Err(not_implemented(""));
    }
    let mut maxpow: Basic = sub(&int(n), &mul(&[m.clone(), ex.clone()])?)?;
    if maxpow.preorder().iter().any(|n| n.is_symbol()) {
        // (the binomial series kept to the relative order n, as SymPy: the remainder x**(n + m*e) is
        // added by series for the power itself, see with_remainder_of_symbolic_power)
        maxpow = int(n);
    }
    if yes(&maxpow, Predicate::negative) {
        return order_at_zero(&pow(x, &mul(&[m.clone(), ex.clone()])?)?, x);
    }
    if yes(&g, Predicate::zero) {
        let mut r: Basic = pow(&f, &ex)?;
        if r != me {
            r = add(&[r, order_at_zero(&pow(x, &int(n))?, x)?])?;
        }
        return Ok(r);
    }
    let (c0, mut d) = match leadterm(&g, x, logx, &Basic::zero()) {
        Ok(v) => v,
        Err(err) if caught(&err, true, true, false, false) => {
            let ratio: Basic = div(&g, &pow(x, &maxpow)?)?;
            if limit_lite(&ratio, x, &Basic::zero())? == Basic::zero() {
                let fe: Basic = pow(&f, &ex)?;
                return add(&[fe.clone(), mul(&[ex.clone(), fe, g.clone()])?]);
            }
            return Err(not_implemented(""));
        }
        Err(err) => return Err(err),
    };
    let _ = c0;
    if !yes(&d, Predicate::positive) {
        g = crate::simplify::simplify::simplify(&g, &crate::simplify::simplify::Options::default())?;
        if yes(&g, Predicate::zero) {
            return pow(&f, &ex);
        }
        d = leadterm(&g, x, logx, &Basic::zero())?.1;
        if !yes(&d, Predicate::positive) {
            g = expand(&div(&sub(&b, &f)?, &f)?)?;
            d = leadterm(&g, x, logx, &Basic::zero())?.1;
            if !yes(&d, Predicate::positive) {
                return Err(not_implemented(""));
            }
        }
    }
    let mut gseries: Basic = eval_nseries(&g, x, ceiling_int(&maxpow)?, logx, cdir)?;
    // not SymPy's: an nseries may stop short of the order asked for (the series of Shi(sqrt(x)) to O(x**4) is
    // sqrt(x) + x**(3/2)/18 + O(x**2)); the order of g is asked for until it reaches maxpow, and the expansion
    // is known to that of g only when it does not. Its order term was dropped: 1/Shi(sqrt(x)) was 1/sqrt(x) -
    // sqrt(x)/18 + x**(3/2)/324 + ... + O(x**3), the geometric series of 1/(sqrt(x) + x**(3/2)/18)
    let falls_short = |got: &Option<Basic>| -> PolyResult<bool> {
        match got {
            Some(v) if crate::core::assumptions::is_number(v) => less(v, &maxpow),
            _ => Ok(false),
        }
    };
    let mut gotn: Option<Basic> = getn(&gseries)?;
    let mut more: i64 = 1;
    while falls_short(&gotn)? && more <= 8 {
        gseries = eval_nseries(&g, x, ceiling_int(&maxpow)? + more, logx, cdir)?;
        gotn = getn(&gseries)?;
        more += 1;
    }
    let short: bool = falls_short(&gotn)?;
    if let (true, Some(reached)) = (short, gotn) {
        maxpow = reached;
    }
    let gpoly: Basic = remove_o(&gseries)?;
    let mut gterms: Vec<(Basic, Basic)> = Vec::new();
    for term in terms_of(&gpoly) {
        let (co1, e1) = coeff_exp_by_factors(&term, x)?;
        accumulate(&mut gterms, e1, co1)?;
    }
    let mut k: i64 = 1;
    let mut terms: Vec<(Basic, Basic)> = vec![(Basic::zero(), Basic::one())];
    let mut tk: Vec<(Basic, Basic)> = gterms.clone();
    loop {
        let beyond: Basic = sub(&mul(&[int(k), d.clone()])?, &maxpow)?;
        if !yes(&beyond, Predicate::negative) {
            if !yes(&beyond, Predicate::nonnegative) {
                // not SymPy's: the order d of g has a symbol (1/(1 - w**b)
                // for a positive b), and how many terms g**k lie below the
                // order asked for depends on its value (UnknownSignError)
                return Err(crate::error::unknown_sign(format!("Not sure of sign of {}", beyond)));
            }
            break;
        }
        let coeff: Basic = div(
            &crate::functions::combinatorial::factorials::ff(&ex, &int(k))?,
            &crate::functions::combinatorial::factorials::factorial(&int(k))?,
        )?;
        for (e1, c) in &tk {
            accumulate(&mut terms, e1.clone(), mul(&[coeff.clone(), c.clone()])?)?;
        }
        tk = product(&tk, &gterms, &maxpow)?;
        k += 1;
    }
    let (inco, inex) = if !yes(&ex, Predicate::integer) && yes(&m, Predicate::zero) && yes(&f, Predicate::negative) {
        let ndir: Basic = dir(&sub(&b, &f)?, x, cdir)?;
        let im_ndir: Basic = crate::functions::elementary::complexes::im(&ndir)?;
        if yes(&im_ndir, Predicate::negative) {
            coeff_exp_by_factors(
                &mul(&[
                    pow(&f, &ex)?,
                    pow(&Basic::negative_one(), &mul(&[int(-2), ex.clone()])?)?,
                ])?,
                x,
            )?
        } else if yes(&im_ndir, Predicate::zero) {
            coeff_exp_by_factors(&lt(&exp(&mul(&[ex.clone(), log(&b)?])?)?, x, logx, cdir)?, x)?
        } else if is(&im_ndir, Predicate::negative).is_none() {
            coeff_exp_by_factors(&mul(&[pow(&f, &ex)?, undecided_side(&ex, &im_ndir)?])?, x)?
        } else {
            coeff_exp_by_factors(&pow(&f, &ex)?, x)?
        }
    } else {
        let side: Option<Basic> = if yes(&ex, Predicate::integer) || is(&m, Predicate::zero) != Some(false) {
            None
        } else {
            side_of_negative_power(&b, &f, x, logx, cdir)?
        };
        let mut factors: Vec<Basic> = vec![pow(&f, &ex)?];
        if let Some(side) = side {
            let (part, below, unknown) = imaginary_side(&side)?;
            if below {
                factors.push(pow(&Basic::negative_one(), &mul(&[int(-2), ex.clone()])?)?);
            } else if unknown {
                factors.push(undecided_side(&ex, &part)?);
            }
        }
        coeff_exp_by_factors(&mul(&factors)?, x)?
    };
    let mut res: Basic = Basic::zero();
    for (e1, c) in &terms {
        let power: Basic = add(&[e1.clone(), inex.clone()])?;
        res = add(&[res, mul(&[c.clone(), inco.clone(), pow(x, &power)?])?])?;
    }
    let exact: bool = yes(&ex, Predicate::integer)
        && yes(&ex, Predicate::positive)
        && yes(&sub(&mul(&[ex.clone(), d.clone()])?, &int(n))?, Predicate::nonpositive)
        && res == mexpand(&me)?;
    if !exact {
        let with_order = || -> R {
            let reached: Basic = add(&[maxpow.clone(), mul(&[m.clone(), ex.clone()])?])?;
            let end: Basic = if short && less(&reached, &int(n))? {
                reached
            } else {
                int(n)
            };
            add(&[res.clone(), order_at_zero(&pow(x, &end)?, x)?])
        };
        match with_order() {
            Ok(v) => res = v,
            Err(err) if caught(&err, false, true, false, false) => {
                return eval_nseries(&exp(&mul(&[ex.clone(), log(&b)?])?)?, x, n, logx, cdir);
            }
            Err(err) => return Err(err),
        }
    }
    Ok(res)
}

// -- series

fn direction(x0: &Basic, dir: &str, cdir: &Basic) -> PolyResult<(String, Basic)> {
    if dir != "+" && dir != "-" {
        return Err(value_error("Dir must be '+' or '-'".to_string()));
    }
    let mut dir: String = dir.to_string();
    let mut cdir: Basic = cdir.clone();
    if !yes(&cdir, Predicate::zero) {
        if yes(&cdir, Predicate::real) {
            dir = if yes(&cdir, Predicate::positive) { "+" } else { "-" }.to_string();
        } else {
            let im_c: Basic = crate::functions::elementary::complexes::im(&cdir)?;
            dir = if yes(&im_c, Predicate::positive) { "+" } else { "-" }.to_string();
        }
    } else if !is_zero_number(x0) && yes(x0, Predicate::infinite) {
        cdir = crate::simplify::simplify::simplify(
            &crate::functions::elementary::complexes::sign(x0)?,
            &crate::simplify::simplify::Options::default(),
        )?;
    } else if dir == "+" {
        cdir = Basic::one();
    } else {
        cdir = Basic::negative_one();
    }
    let a: Basic = crate::functions::elementary::complexes::abs_(&cdir)?;
    Ok((dir, div(&cdir, &a)?))
}

/// The series of `e` at `x = x0` up to `O((x - x0)**n, (x, x0))`
/// (`series`; `x` the only free symbol when `None`).
/// The series of a product `h(x)*u(x**D)`, `D` a symbol and `u` a rational
/// function bounded at `0` and at infinity, written `series(h)*u(x**D)`: `u`
/// is kept as a coefficient, as `x**D` alone is. For `re(D) != 0` the power
/// `x**D` tends to `0` or to infinity, where `u` is bounded, so the order
/// term of `h` is that of the product; the expansion of `u` itself has a
/// number of terms below the order asked for which grows as `D` decreases
/// (sympy/sympy#6235: `((N - 1)**D + 1)/(N**D - 1)` at `0` was returned
/// unchanged). `None` when `e` is not such a product
/// (`_with_bounded_power_factors`).
fn with_bounded_power_factors(
    e: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::polys::polytools::Poly;
    if !e.is_mul() {
        return Ok(None);
    }
    let powers: Vec<Basic> = e.atoms(Some(&|node: &Basic| {
        node.is_pow() && node.args()[0] == *x && !crate::core::assumptions::is_number(&node.args()[1])
    }));
    let [power] = powers.as_slice() else {
        return Ok(None);
    };
    let t: Basic = Dummy::new("t", &[]).0;
    let rule: std::collections::HashMap<Basic, Basic> = std::iter::once((power.clone(), t.clone())).collect();
    let mut kept: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in factors_of(e) {
        if factor.has(power) && !factor.xreplace(&rule).has(x) {
            kept.push(factor);
        } else {
            rest.push(factor);
        }
    }
    let h: Basic = mul(&rest)?;
    if kept.is_empty() || h.has(power) {
        return Ok(None);
    }
    let u: Basic = mul(&kept)?;
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(&u.xreplace(&rule), false, true)?)?;
    let both: PolyResult<(Poly, Poly)> = Poly::new(&numerator, std::slice::from_ref(&t))
        .and_then(|top| Ok((top, Poly::new(&denominator, std::slice::from_ref(&t))?)));
    let (top, bottom) = match both {
        Ok(found) => found,
        Err(PolyError::Polys(..)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if top.degree(0)? > bottom.degree(0)? || is(&bottom.TC()?, Predicate::zero) != Some(false) {
        return Ok(None);
    }
    let s: Basic = match series(&h, Some(x), &Basic::zero(), n, "+", logx, cdir) {
        Ok(s) => s,
        Err(err) if caught(&err, false, true, false, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(o) = get_o(&s)? else {
        return Ok(None);
    };
    Ok(Some(add(&[mul(&[remove_o(&s)?, u])?, o])?))
}

/// The series when the expansion has several order terms, none known to
/// contain the others (`w**b*exp(w)` with a symbol `b` of unknown sign):
/// both order terms with the terms which neither is known to contain, the
/// expansion taken further while an order term is known to be larger than
/// the one asked for (`_with_incomparable_orders`).
fn with_incomparable_orders(e: &Basic, first: Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> R {
    let target: Basic = order_at_zero(&pow(x, &int(n))?, x)?;
    let mut s1: Basic = first;
    let mut settled: bool = false;
    for more in 0..9 {
        if more > 0 {
            s1 = eval_nseries(e, x, n + more, logx, cdir)?;
        }
        let parts: Vec<Basic> = match get_o(&s1)? {
            Some(o) => args_of_add(&o).into_iter().filter(is_order).collect(),
            None => Vec::new(),
        };
        let mut larger: bool = false;
        for part in &parts {
            if known_larger(&target, part)? {
                larger = true;
                break;
            }
        }
        if !larger {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err(not_implemented(&format!("not sure of order of {}", s1)));
    }
    if !is_order(&target) {
        return Ok(s1);
    }
    add(&[s1, target])
}

/// Whether the order term `part` is known not to be contained in `target`
/// (`_known_larger`).
fn known_larger(target: &Basic, part: &Basic) -> PolyResult<bool> {
    if !is_order(target) {
        return Ok(false);
    }
    match crate::core::order::contains(target, part) {
        Ok(found) => Ok(found == Some(false)),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => Ok(false),
        Err(err) => Err(err),
    }
}

fn args_of_add(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

/// `int` of the exponent of `k` in the term, SymPy's sort key
/// (`_int_exponent`).
fn int_exponent(t: &Basic, k: &Basic) -> PolyResult<i64> {
    let (_, exponent) = crate::solvers::solvers::as_coeff_exponent(t, k)?;
    // (the part of the exponent which is a number: the terms k**(-p), k**(1 - p) of (1/k + 1)**p differ by it,
    // and a TypeError was raised for them, sympy/sympy#32055 LO16)
    let exponent: Basic = crate::core::expr::as_coeff_add(&exponent).0;
    let Some(r) = exponent.as_rational() else {
        return Err(PolyError::Type(format!("the exponent {} is not a number", exponent)));
    };
    // Python's int(p / q) truncates towards zero, as the integer division
    let p: i64 = i64::try_from(&numer(r)).map_err(|_| value_error("an exponent too large".to_string()))?;
    let q: i64 =
        i64::try_from(&crate::numbers::denom(r)).map_err(|_| value_error("an exponent too large".to_string()))?;
    Ok(p / q)
}

/// The series `s` with `value` for the positive `x` it was found with. The
/// ends of bounds must be real, which `value` need not be known to be:
/// `AccumBounds(x, x + 1)`, the series of `ceiling(x)` at `oo`, is written
/// `x + AccumBounds(0, 1)` then, as that of `ceiling(1/x)` at 0 is
/// (`_in_the_variable`).
fn in_the_variable(s: &Basic, x: &Basic, value: &Basic) -> R {
    use crate::core::accumbounds::{accum_bounds, is_bounds};
    let refused: PolyError = match subs(s, x, value) {
        Err(err @ PolyError::Value(_)) => err,
        found => return found,
    };
    let mut rules: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for node in s.atoms(Some(&|n: &Basic| is_bounds(n) && n.has(x))) {
        let (lo, hi) = (&node.args()[0], &node.args()[1]);
        let width: Basic = expand(&sub(hi, lo)?)?;
        if width.has(x) {
            return Err(refused);
        }
        let apart: Basic = add(&[lo.clone(), accum_bounds(&Basic::zero(), &width)?])?;
        rules.insert(node.clone(), apart);
    }
    if rules.is_empty() {
        return Err(refused);
    }
    subs(&crate::core::function::xreplace_evaluated(s, &rules)?, x, value)
}

/// The asymptotic series of `e` as `x` goes to `oo`, in terms of the most
/// rapidly varying subexpressions (Gruntz's mrv sets), the coefficients
/// expanded recursively (`bound` levels for the exponentials of the mrv
/// set); with `hir` the hierarchical series (`aseries`).
pub fn aseries(e: &Basic, x: &Basic, n: i64, bound: i64, hir: bool) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    use crate::functions::elementary::exponential::{exp, log};
    if n >= 1 && !hir {
        // a product of gamma functions (binomial(2*n, n)/4**n, for which
        // the mrv set is not computed)
        if let Some(stirling) = crate::series::stirling::stirling_series(e, x, n)? {
            return Ok(stirling);
        }
    }
    if is(x, Predicate::positive).is_none() && is(x, Predicate::negative).is_none() {
        let name: String = match x.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
            _ => x.to_string(),
        };
        let xpos: Basic = positive_dummy(&name);
        let s: Basic = aseries(&subs(e, x, &xpos)?, &xpos, n, bound, hir)?;
        return in_the_variable(&s, &xpos, x);
    }
    let (om, exps) = match crate::core::limits::mrv(e, x) {
        Ok(found) => found,
        Err(PolyError::Pole(_)) => return Ok(e.clone()),
        Err(err) => return Err(err),
    };
    if om.is_empty() {
        // free of x, or so once simplified (x**(1/log(x)) is E): the expression is its own expansion, as
        // series gives it (ValueError('Length cannot be 0') from rewrite, sympy/sympy#32055 LO18)
        return Ok(exps);
    }
    let infinity_order =
        |x: &Basic| -> R { crate::core::order::order(&pow(x, &int(-n))?, &[(x.clone(), Basic::oo())]) };
    // one level up, x replaced by exp(x), the series of f(exp(x)) taken
    // and moved back with x replaced by log(x)
    if om.contains(x) {
        let up: Basic = aseries(&subs(e, x, &exp(x)?)?, x, n, bound, hir)?;
        let s: Basic = subs(&up, x, &log(x)?)?;
        if get_o(&s)?.is_some() {
            return add(&[s, infinity_order(x)?]);
        }
        return Ok(s);
    }
    let k: Basic = positive_dummy("k");
    // e rewritten in terms of omega
    let (mut func, mut logw) = crate::core::limits::rewrite(&exps, &om, x, &k)?;
    if om.contains(e) {
        if bound <= 0 {
            return Ok(e.clone());
        }
        let exponent: Basic = e.args()[0].clone();
        let mut s: Basic = aseries(&exponent, x, n, bound, false)?;
        if !s.args().is_empty() {
            let removed: Vec<Basic> = s.args().iter().map(remove_o).collect::<PolyResult<Vec<Basic>>>()?;
            s = crate::core::function::rebuild_evaluated(&s, removed)?;
        }
        let inverse: Basic = div(&Basic::one(), x)?;
        let res: Basic = match as_leading_term(&subs(&s, x, &inverse)?, std::slice::from_ref(x), None, &Basic::zero())
            .and_then(|lead| subs(&lead, x, &inverse))
            .and_then(|lead| exp(&lead))
        {
            Ok(r) => r,
            Err(PolyError::Pole(_)) => e.clone(),
            Err(err) => return Err(err),
        };
        if !res.is_function(Function::Exp) {
            return Err(PolyError::Type(format!("an exponential is expected, got {}", res)));
        }
        func = div(&exp(&sub(&exponent, &res.args()[0])?)?, &k)?;
        logw = log(&div(&Basic::one(), &res)?)?;
    }
    let s: Basic = series(&func, Some(&k), &Basic::zero(), n, "+", None, &Basic::one())?;
    let s: Basic = crate::core::function::expand_mul(&s, true)?;
    let w: Basic = exp(&logw)?;
    // the hierarchical series
    if hir {
        return add(&[
            subs(&remove_o(&s)?, &k, &w)?,
            order_at_infinity(get_o(&s)?.as_ref(), &k, &logw, x)?,
        ]);
    }
    let o: Option<Basic> = get_o(&s)?;
    let removed: Basic = remove_o(&s)?;
    let mut terms: Vec<Basic> = if removed.is_add() {
        removed.args().to_vec()
    } else {
        vec![removed]
    };
    let mut symbolic: Vec<Basic> = Vec::new();
    for t in &terms {
        let (_, exponent) = crate::solvers::solvers::as_coeff_exponent(t, &k)?;
        let part: Basic = crate::core::expr::as_coeff_add(&exponent).1;
        if !symbolic.contains(&part) {
            symbolic.push(part);
        }
    }
    if symbolic.len() > 1 {
        // exponents of k which differ by symbols (k**(-p) and k**(1 - q)): no order is known
        return Err(not_implemented(&format!(
            "the exponents of the terms of {} are not comparable",
            remove_o(&s)?
        )));
    }
    let mut keyed: Vec<(i64, Basic)> = Vec::new();
    for t in terms.drain(..) {
        keyed.push((int_exponent(&t, &k)?, t));
    }
    // (a stable sort, as Python's sorted)
    keyed.sort_by_key(|(key, _)| *key);
    let mut result: Basic = Basic::zero();
    let mut has_ord: bool = false;
    // the coefficients expanded recursively in their own mrv sets
    for (_, t) in keyed {
        let (coeff, expo) = crate::solvers::solvers::as_coeff_exponent(&t, &k)?;
        if coeff.has(x) {
            let snew: Basic = aseries(&coeff, x, n, bound - 1, false)?;
            if is_order(&snew) && !is_zero_number(&expo) {
                // a coefficient below every power (erfc(x) for exp(x**2)*erfc(x)): its bare order term
                // times k**expo is the order term alone, the factor k free of x being dropped as a
                // constant, and exp(x**2)*erfc(x) came out as O(x**(-n)) (sympy/sympy#32055 LO6). Its
                // series at oo keeps the exponential scale, which k**expo then cancels; the coefficient
                // stays unexpanded when that series is a bare order term too
                let scaled: Basic = with_scale(&coeff, x, n, &k, &expo, &logw)?;
                result = add_operator(&result, &scaled)?;
                if get_o(&scaled)?.is_some() {
                    has_ord = true;
                }
                continue;
            }
            let ordered: bool = get_o(&snew)?.is_some();
            if has_ord && ordered {
                break;
            }
            if ordered {
                has_ord = true;
            }
            result = add_operator(&result, &mul(&[snew, pow(&k, &expo)?])?)?;
        } else {
            result = add_operator(&result, &t)?;
        }
    }
    match o {
        Some(o) if !has_ord => add(&[subs(&result, &k, &w)?, order_at_infinity(Some(&o), &k, &logw, x)?]),
        _ => subs(&result, &k, &w),
    }
}

/// The series `s1` of a power `e = b**p` to `O(x**n)` with the remainder
/// `O(x**(n + m*p))` of its binomial series, `x**m` being the leading power of
/// `b`, when the exponent `m*p` has a symbol and is not known to be
/// nonnegative.
///
/// [`pow_nseries`] keeps such a binomial series to the relative order `n` (the
/// terms `x**(m*p + k)`, `k < n`) and claims `O(x**n)`, as SymPy does: the
/// series at `oo` of `(x + 1)**p` for a positive `p` claimed `O(x**(-3))` for
/// the remainder `x**(p - 3)` (sympy/sympy#32055 LO16). The remainder is added
/// here, for the power itself, and not inside `_eval_nseries`: in a larger
/// expression the symbolic power is a coefficient of the order term, as in
/// `Mul`, and the expansions of the singular part of `polylog(a, x)` at 1 and
/// of the `gamma(1 - a)*(-log(x))**(a - 1)` taken from it, truncated alike,
/// cancel term by term (with the remainder their difference had no limit for a
/// symbolic `a < 1`, which is `zeta(a)`; see docs/conventions.md, "Branches,
/// signs and symbolic exponents in series")
/// (`_with_remainder_of_symbolic_power`).
fn with_remainder_of_symbolic_power(e: &Basic, s1: Basic, x: &Basic, n: i64) -> R {
    if !e.is_pow() || get_o(&s1)?.is_none() {
        return Ok(s1);
    }
    let (b, p) = (&e.args()[0], &e.args()[1]);
    if crate::core::assumptions::is_number(p) || p.has(x) || !b.has(x) {
        return Ok(s1);
    }
    let m: Basic = match leadterm(b, x, None, &Basic::zero()) {
        Ok((_, m)) => m,
        Err(err) if caught(&err, true, true, false, true) => return Ok(s1),
        Err(err) => return Err(err),
    };
    if !crate::core::assumptions::is_number(&m) || is(&m, Predicate::zero) != Some(false) {
        return Ok(s1);
    }
    let shift: Basic = mul(&[m, p.clone()])?;
    if yes(&shift, Predicate::nonnegative) {
        return Ok(s1);
    }
    let remainder: Basic = order_at_zero(&pow(x, &add(&[int(n), shift])?)?, x)?;
    add(&[s1, remainder])
}

/// The order term `O(k**n)` of the series in the mrv variable `k` (at 0) as
/// an order term at `x = oo`, `k` being `exp(logw)`. The substitution in the
/// order term cannot tell which symbol of `logw` is the variable when it has
/// others (`-p*x`): `O(1, p, x)` was made of it, an order at 0 in `p` and `x`
/// which absorbed every term (sympy/sympy#32055 LO4) (`_order_at_infinity`).
fn order_at_infinity(o: Option<&Basic>, k: &Basic, logw: &Basic, x: &Basic) -> R {
    let Some(o) = o else {
        return Ok(Basic::zero());
    };
    let w: Basic = exp(logw)?;
    if is_order(o) {
        let (inner, limits) = crate::core::order::parts(o);
        if let [(v, point)] = limits.as_slice() {
            if v == k && is_zero_number(point) {
                return order(&subs(&inner, k, &w)?, &[(x.clone(), Basic::oo())]);
            }
        }
    }
    subs(o, k, &w)
}

/// `coeff*k**expo` with `k = exp(logw)`, for a coefficient whose asymptotic
/// series is a bare order term: the series of the coefficient at `oo` (`(1/x +
/// ...)*exp(-x**2)/sqrt(pi)` for `erfc(x)`) times the scale, or the product
/// itself (`_with_scale`).
fn with_scale(coeff: &Basic, x: &Basic, n: i64, k: &Basic, expo: &Basic, logw: &Basic) -> R {
    let scale: Basic = exp(&mul(&[expo.clone(), logw.clone()])?)?;
    let exact: Basic = mul(&[coeff.clone(), scale.clone()])?;
    let s: Basic = match series(coeff, Some(x), &Basic::oo(), n, "+", None, &Basic::zero()) {
        Ok(s) => s,
        Err(err) if caught(&err, true, true, true, true) => return Ok(exact),
        Err(err) => return Err(err),
    };
    if is_order(&s) {
        return Ok(exact);
    }
    let product: Basic = expand_mul(&mul(&[s, scale])?)?;
    if is_order(&product) || get_o(&product)?.is_none() || product.has(k) {
        return Ok(exact);
    }
    Ok(product)
}

/// The rational number a float stands for (its exact binary value); another
/// point itself (`_exact_value`).
fn exact_value(x0: &Basic) -> Basic {
    if !x0.is_float() {
        return x0.clone();
    }
    match x0.exact_value() {
        Some(value) => Basic::from_rational(value.clone()),
        None => x0.clone(),
    }
}

/// The series `s` in `x` computed at the exact value of a float of `prec`
/// bits, its coefficients with fractions or floats evaluated to that
/// precision.
///
/// A series at a floating-point point is the series at the rational number
/// the float stands for: in floating-point arithmetic a leading term which
/// cancels exactly leaves a rounding error, and the terms after it were lost
/// (`log(x/(1 - x))` at `0.491` was `-0.036 + O((x - 0.491)**2)`, since `(x +
/// 0.491)/((0.509 - x)*0.9646...) - 1` had the constant term `2.2e-16`;
/// sympy/sympy#18842). See docs/conventions.md, "Series at a floating-point
/// point" (`_with_rounded_coefficients`).
fn with_rounded_coefficients(s: &Basic, x: &Basic, prec: u32) -> R {
    let o: Option<Basic> = get_o(s)?;
    let dps: usize = usize::try_from(crate::core::float::prec_to_dps(prec)).unwrap_or(15);
    let mut terms: Vec<Basic> = Vec::new();
    for term in terms_of(&remove_o(s)?) {
        let (mut c, rest) = crate::core::expr::as_independent(&term, x, false)?;
        // (a coefficient without fractions, I*pi from log(x - 0.1) at 0.1 from the left, is kept as the
        // floating-point arithmetic kept it)
        let rounds: bool = c
            .preorder()
            .iter()
            .any(|a| a.is_float() || a.as_rational().is_some_and(|q| !q.is_int()));
        if rounds {
            c = crate::core::evalf::evalf(&c, dps, &[])?;
        }
        terms.push(mul(&[c, rest])?);
    }
    let rounded: Basic = add(&terms)?;
    match o {
        Some(o) if is_order(&o) => add(&[rounded, o]),
        _ => Ok(rounded),
    }
}

/// Whether `e` has a `Piecewise` with `x` in it (`has_piecewise_of`).
// WAVE29: owned by base (functions/elementary/piecewise_germs.rs: pub fn has_piecewise_of(e: &Basic, x: &Basic) -> bool)
fn has_piecewise_of(e: &Basic, x: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Piecewise) && n.free_symbols().contains(x))
}

/// The series of `e` at `x = 0` from the right for an `e` with a `Piecewise`
/// in `x`: the series of the germs, or the `Piecewise` of the series of the
/// branches; `None` when `e` cannot be brought to that form.
// WAVE29: owned by base (functions/elementary/piecewise_germs.rs: pub fn piecewise_series(e: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>>);
// `None` until then: the expansion goes on as before
#[allow(clippy::unnecessary_wraps)]
fn piecewise_series(
    _e: &Basic,
    _x: &Basic,
    _n: i64,
    _logx: Option<&Basic>,
    _cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    Ok(None)
}

/// The values `re_p/re_q + I*im_p/im_q` tried for a parameter (the first six
/// which its assumptions allow): generic, real of both signs and complex,
/// integers for an integer parameter (`_SAMPLE_VALUES`).
const SAMPLE_VALUES: [(i64, i64, i64, i64); 16] = [
    (7, 3, 0, 1),
    (-5, 2, 0, 1),
    (3, 5, 4, 7),
    (-2, 7, -9, 4),
    (11, 4, 0, 1),
    (-13, 5, 1, 3),
    (17, 6, 0, 1),
    (-19, 7, 0, 1),
    (5, 1, 0, 1),
    (-3, 1, 0, 1),
    (8, 1, 0, 1),
    (-6, 1, 0, 1),
    (13, 1, 0, 1),
    (-11, 1, 0, 1),
    (2, 9, 0, 1),
    (23, 1, 0, 1),
];

/// Six points of the parameters which their assumptions allow, `None` when a
/// parameter has fewer than three such values (`_sample_points`).
fn sample_points(parameters: &[Basic]) -> PolyResult<Option<Vec<Vec<(Basic, Basic)>>>> {
    let mut columns: Vec<Vec<Basic>> = Vec::new();
    for p in parameters {
        let mut allowed: Vec<Basic> = Vec::new();
        for (re_p, re_q, im_p, im_q) in SAMPLE_VALUES {
            let v: Basic = add(&[
                Basic::from_rational(rat(re_p, re_q)),
                mul(&[Basic::from_rational(rat(im_p, im_q)), Basic::imaginary_unit()])?,
            ])?;
            if crate::core::assumptions::check_against(&v, p) == Some(true) {
                allowed.push(v);
            }
            if allowed.len() == 6 {
                break;
            }
        }
        if allowed.len() < 3 {
            return Ok(None);
        }
        columns.push(allowed);
    }
    Ok(Some(
        (0..6)
            .map(|k: usize| {
                parameters
                    .iter()
                    .zip(&columns)
                    .enumerate()
                    .map(|(j, (p, column))| (p.clone(), column[(k + 2 * j) % column.len()].clone()))
                    .collect()
            })
            .collect(),
    ))
}

/// How many of the points make a coefficient zero, nonzero, tiny (below
/// `1e-20`: a zero the evaluation did not see, as likely as not); the points
/// where it is undecided are not counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ZeroPattern {
    zeros: usize,
    nonzeros: usize,
    tiny: usize,
}

/// The [`ZeroPattern`] of `c` at the points (the values by
/// [`crate::numeric::reliable_value`], which writes the hidden zeros it finds
/// 0) (`_zero_pattern`).
fn zero_pattern(c: &Basic, points: &[Vec<(Basic, Basic)>]) -> PolyResult<ZeroPattern> {
    use crate::numeric::{proved_zero, reliable_value};
    let limit: Rat = rat(1, 10).pow(40);
    let mut found: ZeroPattern = ZeroPattern::default();
    for point in points {
        let value: Basic = crate::core::subs::subs_mapping(c, point)?;
        let known: Option<bool> = is(&value, Predicate::zero);
        if known == Some(true) || (value.free_symbols().is_empty() && proved_zero(&value)) {
            found.zeros += 1;
            continue;
        }
        if known == Some(false) {
            found.nonzeros += 1;
            continue;
        }
        let Some(numeric) = reliable_value(&value, 30, &[]) else {
            continue;
        };
        if numeric.is_zero() {
            found.zeros += 1;
        } else if squared_size(&numeric) < limit && !stable(&numeric, reliable_value(&value, 60, &[]).as_ref()) {
            // (sin(7/3)**2 + cos(7/3)**2 - 1 comes out as 7.8e-149 with 30 digits, -3.0e-269 with 60: a hidden zero
            // is noise, which moves with the precision; exp(-50*(7/3)**2) = 6.0e-119 does not)
            found.tiny += 1;
        } else {
            found.nonzeros += 1;
        }
    }
    Ok(found)
}

/// The square of the absolute value of a number (`_size` is the absolute
/// value, which a complex number has as a float only).
fn squared_size(numeric: &crate::core::evalf::Complex) -> Rat {
    let (re, im) = crate::core::evalf::parts(numeric);
    let exact = |x: &crate::core::evalf::Real| -> Rat { crate::core::evalf::real_to_fraction(x).unwrap_or(Rat::ZERO) };
    let (re, im): (Rat, Rat) = (exact(&re), exact(&im));
    &re * &re + &im * &im
}

/// Whether a value with 60 digits agrees with the one with 30 to 20 digits,
/// relative (`_stable`).
fn stable(low: &crate::core::evalf::Complex, high: Option<&crate::core::evalf::Complex>) -> bool {
    let Some(high) = high else { return false };
    let (a, b) = crate::core::evalf::parts(low);
    let (c, d) = crate::core::evalf::parts(high);
    let exact = |x: &crate::core::evalf::Real| -> Rat { crate::core::evalf::real_to_fraction(x).unwrap_or(Rat::ZERO) };
    let (re, im): (Rat, Rat) = (exact(&c) - exact(&a), exact(&d) - exact(&b));
    &re * &re + &im * &im <= squared_size(high) * rat(1, 10).pow(40)
}

/// `(c, p)` with `c*x**p` the leading term of `u` at `x = 0` as the series
/// takes it (the value at 0 when it is finite) (`_leading_part`).
fn leading_part(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let value: Basic = subs(u, x, &Basic::zero())?;
    if !value.preorder().iter().any(is_infinite_atom) && !is_zero_number(&value) {
        return Ok(Some((value, Basic::zero())));
    }
    let lead: Basic = match as_leading_term(u, std::slice::from_ref(x), None, &Basic::zero()) {
        Ok(lead) => lead,
        Err(err) if caught(&err, true, true, true, true) => return Ok(None),
        Err(err) => return Err(err),
    };
    let (c, p) = crate::solvers::solvers::as_coeff_exponent(&lead, x)?;
    if c.has(x) || p.has(x) {
        return Ok(None);
    }
    Ok(Some((c, p)))
}

/// The subexpressions of `e` whose leading coefficient its expansion divides
/// by or takes a root or a logarithm of: the bases of powers whose exponent is
/// not a nonnegative integer, the arguments of logarithms
/// (`_expanded_inner`).
fn expanded_inner(e: &Basic, x: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for node in e.preorder() {
        let inner: Option<&Basic> = if node.is_pow() {
            let whole: bool = node.args()[1]
                .as_rational()
                .is_some_and(|q| q.is_int() && *q >= Rat::ZERO);
            if whole {
                None
            } else {
                Some(&node.args()[0])
            }
        } else if node.is_function(Function::Log) {
            node.args().first()
        } else {
            None
        };
        if let Some(inner) = inner {
            if inner.has(x) && inner.free_symbols().iter().any(|s| s != x) && !found.contains(inner) {
                found.push(inner.clone());
            }
        }
    }
    found
}

/// `e` checked for leading coefficients of its inner expansions which vanish
/// for some values of the parameters only.
///
/// The expansion of `log(u)`, `u**p` and `1/u` starts from the leading term
/// `c*x**m` of `u`, a coefficient `c` of the parameters which the expansion
/// takes to be nonzero (the generic answer: at the isolated values where it
/// vanishes, `log(a + x)` at `a = 0`, the series is undefined, as SymPy has
/// it). When `c` vanishes on a whole region (`sqrt(a**2) - a`, zero for
/// `re(a) > 0`), the generic series is wrong there: `log(sqrt(a**2) - a + x)` was
/// `log(-a + sqrt(a**2)) - x/(a - sqrt(a**2)) + O(x**2)`, which divides by zero
/// for every positive `a`. `c` is evaluated at six points of the parameters
/// (real of both signs, complex, as their assumptions allow; a value below
/// `1e-20` which changes with the precision is a zero the evaluation did not
/// see): zero at some and not at others, `NotImplementedError` is raised; zero
/// at all, `c` is written 0 when `simplify` proves it (`re(a)**2 + im(a)**2 -
/// Abs(a)**2`, of which `log(x + re(a)**2 + im(a)**2 - Abs(a)**2)` is
/// `log(x)`), `NotImplementedError` is raised otherwise. A coefficient with no
/// zero among the points is taken nonzero, as before (see
/// docs/conventions.md, "Parameters in the coefficients of a series")
/// (`_with_parameter_coefficients`).
fn with_parameter_coefficients(e: &Basic, x: &Basic) -> R {
    let mut parameters: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|s| s != x && s.is_symbol())
        .collect();
    parameters.sort_by_key(crate::core::sorting::sort_key);
    if parameters.is_empty() {
        return Ok(e.clone());
    }
    let Some(points) = sample_points(&parameters)? else {
        return Ok(e.clone());
    };
    let mut e: Basic = e.clone();
    for _ in 0..4 {
        let mut rewritten: Option<Basic> = None;
        for u in expanded_inner(&e, x) {
            let Some((c, m)) = leading_part(&u, x)? else {
                continue;
            };
            if !c.free_symbols().iter().any(|s| s != x) || is(&c, Predicate::zero).is_some() {
                continue;
            }
            let pattern: ZeroPattern = zero_pattern(&c, &points)?;
            if pattern.zeros == 0 && pattern.tiny == 0 {
                // (no sign of a zero: generic, as before; f(a) of an undefined f is not evaluated at all)
                continue;
            }
            if pattern.nonzeros > 0 || !proved_identically_zero(&c)? {
                return Err(not_implemented(&format!(
                    "the series depends on whether {} is zero, which it is for some values of the parameters and not \
                     for others",
                    c
                )));
            }
            let without: Basic = add(&[u.clone(), mul(&[int(-1), c, pow(x, &m)?])?])?;
            rewritten = Some(e.xreplace(&std::collections::HashMap::from([(u, without)])));
            break;
        }
        match rewritten {
            Some(next) => e = next,
            None => return Ok(e),
        }
    }
    Ok(e)
}

/// Whether `simplify` proves `c` zero for every value of its symbols
/// (directly or after `expand_complex`) (`_proved_identically_zero`).
fn proved_identically_zero(c: &Basic) -> PolyResult<bool> {
    let simplify =
        |e: &Basic| -> R { crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default()) };
    let expand_complex = |e: &Basic| -> R {
        let mut complex: crate::core::function::Hints = hints();
        complex.complex = true;
        crate::core::function::expand_with(e, true, complex)
    };
    for parts in [false, true] {
        let result: Option<Basic> = crate::timeout::attempt_within(Some(5.0), || {
            if parts {
                simplify(&expand_complex(c)?)
            } else {
                simplify(c)
            }
        })?;
        if result.is_some_and(|r| yes(&r, Predicate::zero)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The functions whose expansions at a point bring no `log(x)` which is not
/// already in the terms below the order term (the other functions, a
/// logarithm, a power with `x` in the exponent may: `besselk(2, x)` is
/// `2/x**2 - 1/2 + O(x**2*log(x))`) (`_LOG_FREE`).
const LOG_FREE: [Function; 25] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
    Function::Sinh,
    Function::Cosh,
    Function::Tanh,
    Function::Coth,
    Function::Sech,
    Function::Csch,
    Function::Exp,
    Function::Asin,
    Function::Acos,
    Function::Atan,
    Function::Acot,
    Function::Asinh,
    Function::Abs,
    Function::Sign,
    Function::Re,
    Function::Im,
    Function::Floor,
    Function::Ceiling,
    Function::Frac,
];

/// Whether the expansion of `e` at `x = 0` may have `log(x)` in its terms
/// beyond the order asked for (`_may_have_logarithms`).
fn may_have_logarithms(e: &Basic, x: &Basic) -> bool {
    e.preorder().iter().any(|node| {
        if !crate::core::expr::is_expr(node) || !node.has(x) {
            return false;
        }
        match node.head() {
            Head::Pow => node.args()[1].has(x),
            Head::Function(f) => !LOG_FREE.contains(f),
            Head::Undefined(_) => true,
            _ => false,
        }
    })
}

/// Whether `e` is a sum of terms whose expansions have no `log(x)` and of
/// logarithms of such terms: `log(u)` is `log(c) + m*log(x) + log(1 + p)` with
/// `c*x**m` the leading term of `u` and `p` a series in powers of `x`, so
/// `log(x)` is in no term but the constant one (`log(cos(x)**2 +
/// sin(x)**2 - 1 + x)`, whose deeper expansions for the check below are slow)
/// (`_logarithms_only_in_the_constant_term`).
fn logarithms_only_in_the_constant_term(e: &Basic, x: &Basic) -> bool {
    !terms_of(e).iter().any(|term| {
        let inner: &Basic = if term.is_function(Function::Log) {
            &term.args()[0]
        } else {
            term
        };
        may_have_logarithms(inner, x)
    })
}

/// The degree in `logw` of a coefficient rational in it (`2` for `logw**2/3 -
/// logw`, `-1` for `1/logw`), its growth as `logw` goes to `-oo`; `None` when
/// it is not rational in `logw` (`_log_degree`).
fn log_degree(c: &Basic, logw: &Basic) -> PolyResult<Option<i64>> {
    use crate::polys::polytools::Poly;
    if !c.has(logw) {
        return Ok(Some(0));
    }
    let (numerator, denominator) =
        crate::simplify::radsimp::fraction(&crate::polys::rationaltools::together(c, false, true)?)?;
    let polynomial = |e: &Basic| -> PolyResult<Option<Poly>> {
        match Poly::new(e, std::slice::from_ref(logw)) {
            Ok(p) => Ok(Some(p)),
            Err(PolyError::Polys(..)) => Ok(None),
            Err(err) => Err(err),
        }
    };
    let (Some(top), Some(bottom)) = (polynomial(&numerator)?, polynomial(&denominator)?) else {
        return Ok(None);
    };
    if top.is_zero() {
        return Ok(None);
    }
    Ok(Some(top.degree(0)? - bottom.degree(0)?))
}

/// `(c, p)` for a term `c*x**p` with `c` free of `x` (rational in `logw`,
/// which stands for `log(x)`); `None` for another term (`_x_log_monomial`).
fn x_log_monomial(t: &Basic, x: &Basic, logw: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (c, p) = crate::solvers::solvers::as_coeff_exponent(&subs(t, &log(x)?, logw)?, x)?;
    if c.has(x) || !crate::core::assumptions::is_number(&p) || p.has(x) {
        return Ok(None);
    }
    Ok(Some((c, p)))
}

/// The order term `o = O(x**m*log(x)**k)` of the series `s1` of `e`, with the
/// power of `log(x)` of the remainder.
///
/// The `_eval_nseries` of the classes count the order of a term by its power
/// of `x`, `log(x)` being a constant, and the power of `log(x)` of their order
/// term is not always that of the remainder: the series of `1/(1 + x*log(x))`
/// to `O(x**2)` is `1 - x*log(x)`, and the remainder `x**2*log(x)**2` is not
/// `O(x**2)`; `log(x)/(1 + x*log(x))` was `log(x) - x*log(x)**2 +
/// O(x**2*log(x))`, its remainder `x**2*log(x)**3` (SymPy 1.14 the same). The
/// terms of a deeper expansion whose power of `x` is `m`, less those of `s1`,
/// are the leading part of the remainder: their coefficient, a rational
/// function of `log(x)`, gives the power of `log(x)` (the deeper expansion's
/// own order term is not used) (`_with_log_power_of_remainder`).
fn with_log_power_of_remainder(e: &Basic, s1: &Basic, o: &Basic, x: &Basic, n: i64, cdir: &Basic) -> R {
    let unchanged: Basic = o.clone();
    if !is_order(o) {
        return Ok(unchanged);
    }
    let (inner, limits) = crate::core::order::parts(o);
    if limits.len() != 1 || limits[0].0 != *x || !is_zero_number(&limits[0].1) {
        return Ok(unchanged);
    }
    let lx: Basic = log(x)?;
    if !(s1.has(&lx) || inner.has(&lx) || may_have_logarithms(e, x)) {
        return Ok(unchanged);
    }
    if logarithms_only_in_the_constant_term(e, x) {
        return Ok(unchanged);
    }
    let logw: Basic = Dummy::new("logw", &[]).0;
    let Some((claimed, m)) = x_log_monomial(&inner, x, &logw)? else {
        return Ok(unchanged);
    };
    let Some(k_claimed) = log_degree(&claimed, &logw)? else {
        return Ok(unchanged);
    };
    let mut deeper: Option<Basic> = None;
    for more in 1..=3 {
        let candidate: Basic = match eval_nseries(e, x, n + more, None, cdir) {
            Ok(candidate) => candidate,
            Err(err) if caught(&err, true, true, true, true) => return Ok(unchanged),
            Err(err) => return Err(err),
        };
        if let Some(reached) = getn(&candidate)? {
            if crate::core::assumptions::is_number(&reached) && less(&m, &reached)? {
                deeper = Some(candidate);
                break;
            }
        }
    }
    let Some(deeper) = deeper else {
        return Ok(unchanged);
    };
    let mut coefficient: Basic = Basic::zero();
    // (the terms of s1 subtracted: x**2*log(x)**2 + O(x**2) for atan(x*log(x))**2 is right, its remainder x**4*...)
    let difference: Basic = add(&[remove_o(&deeper)?, neg(s1)?])?;
    for t in terms_of(&crate::core::function::expand_default(&difference)?) {
        let Some((c, p)) = x_log_monomial(&t, x, &logw)? else {
            // a term which is not a power of x times logarithms (x**a, exp(-1/x)): not decided here
            return Ok(unchanged);
        };
        if p == m {
            coefficient = add(&[coefficient, c])?;
        }
    }
    match log_degree(&coefficient, &logw)? {
        Some(k) if k > k_claimed => order_at_zero(&mul(&[pow(x, &m)?, pow(&lx, &int(k))?])?, x),
        _ => Ok(unchanged),
    }
}

/// The series of `e` at `x = x0` up to `O((x - x0)**n, (x, x0))` (`series`;
/// `x` the only free symbol when `None`).
///
/// A symbol declared negative is expanded as a plain one (the expression is
/// already written with what its sign gave); an exponential whose exponent
/// goes to `-oo` more slowly than a power is `x**c*exp(r)` expanded or the
/// function itself, not `O(x**n)`; the series of `sign` of a complex argument
/// is that of `z/abs(z)` (see docs/conventions.md, "Branches, signs and
/// symbolic exponents in series").
pub fn series(e: &Basic, x: Option<&Basic>, x0: &Basic, n: i64, dir: &str, logx: Option<&Basic>, cdir: &Basic) -> R {
    let _evaluating = crate::core::parameters::evaluating();
    let x: Basic = match x {
        Some(v) => v.clone(),
        None => {
            let syms = e.free_symbols();
            if syms.is_empty() {
                return Ok(e.clone());
            }
            if syms.len() > 1 {
                return Err(value_error("x must be given for multivariate functions.".to_string()));
            }
            syms.into_iter().next().expect("a symbol")
        }
    };
    if !e.free_symbols().contains(&x) {
        return Ok(e.clone());
    }
    if n < 0 {
        return Err(value_error("Number of terms should be nonnegative".to_string()));
    }
    if yes(&x, Predicate::nonpositive) && !yes(&x, Predicate::zero) {
        // the substitutions below (x -> -x, x -> -1/x, x -> x0 + x) keep the symbol, which tends to 0 from the
        // right after them: a negative symbol would make sqrt(x**2) -x there, and the series of
        // sqrt(x**2 + 1) at -oo came out as x + 1/(2*x) (sympy/sympy#32055 LS7). The expression is
        // already written with what the sign gave; a plain symbol takes its place
        let plain: Basic = Dummy::new(&symbol_name(&x), &[]).0;
        let s: Basic = series(&subs(e, &x, &plain)?, Some(&plain), x0, n, dir, logx, cdir)?;
        return subs(&s, &plain, &x);
    }
    let (dir, cdir) = direction(x0, dir, cdir)?;
    if !is_zero_number(x0) && yes(x0, Predicate::infinite) {
        if matches!(x0.head(), Head::Infinity) && n >= 1 {
            // a product of gamma functions: Stirling's series, the
            // logarithms added before the exponential
            if let Some(stirling) = crate::series::stirling::stirling_series(e, &x, n)? {
                return Ok(stirling);
            }
        }
        let moved: Basic = subs(e, &x, &div(&cdir, &x)?)?;
        return match series(&moved, Some(&x), &Basic::zero(), n, "+", None, &Basic::one()) {
            Ok(s) => in_the_variable(&s, &x, &div(&cdir, &x)?),
            Err(PolyError::Pole(_)) => {
                let turned: Basic = subs(e, &x, &mul(&[cdir.clone(), x.clone()])?)?;
                let s: Basic = aseries(&turned, &x, n, 0, false)?;
                in_the_variable(&s, &x, &mul(&[cdir.clone(), x.clone()])?)
            }
            Err(err) => Err(err),
        };
    }
    if !is_zero_number(x0) || cdir != Basic::one() {
        // at the exact value of the float, the coefficients rounded to its precision (sympy/sympy#18842)
        let point: Basic = exact_value(x0);
        let moved: Basic =
            crate::core::subs::subs_mapping(e, &[(x.clone(), add(&[point, mul(&[cdir.clone(), x.clone()])?])?)])?;
        let mut s: Basic = series(&moved, Some(&x), &Basic::zero(), n, "+", logx, &Basic::one())?;
        if let Some(prec) = x0.float_precision() {
            s = with_rounded_coefficients(&s, &x, prec)?;
        }
        let back: Basic = sub(&div(&x, &cdir)?, &div(x0, &cdir)?)?;
        return crate::core::subs::subs_mapping(&s, &[(x.clone(), back)]);
    }
    let _ = dir;
    if is(&x, Predicate::positive).is_none() && is(&x, Predicate::negative).is_none() {
        let xpos: Basic = positive_dummy("x");
        let rv: Basic = series(&subs(e, &x, &xpos)?, Some(&xpos), x0, n, "+", logx, &cdir)?;
        return in_the_variable(&rv, &xpos, &x);
    }
    if has_piecewise_of(e, &x) {
        // each Piecewise by its branch next to 0, or the Piecewise of the series of the branches at the top: one
        // inside a product, a power or a function was one term there, of which the leading term was kept
        // (sympy/sympy#32181 PI2)
        if let Some(expanded) = piecewise_series(e, &x, n, logx, &cdir)? {
            return Ok(expanded);
        }
    }
    let checked: Basic = if e.free_symbols().iter().any(|s| *s != x) {
        with_parameter_coefficients(e, &x)?
    } else {
        e.clone()
    };
    let e: &Basic = &checked;
    let mut s1: Basic = match eval_nseries(e, &x, n, logx, &cdir) {
        Ok(s) => s,
        // exp(w**b) with a symbol b of unknown sign: no expansion holds for
        // all b; the expression itself, without an order term
        Err(err) if crate::error::is_unknown_sign(&err) => {
            return Ok(with_bounded_power_factors(e, &x, n, logx, &cdir)?.unwrap_or_else(|| e.clone()));
        }
        Err(err) => return Err(err),
    };
    s1 = with_remainder_of_symbolic_power(e, s1, &x, n)?;
    let mut o: Option<Basic> = get_o(&s1)?;
    if o.as_ref().is_some_and(|v| v.is_add()) {
        return with_incomparable_orders(e, s1, &x, n, logx, &cdir);
    }
    if o.as_ref().is_some_and(|v| !is_zero_number(v)) {
        // make sure that the order asked for is returned
        let ngot: Basic = match getn(&s1) {
            Ok(Some(v)) => v,
            Ok(None) => {
                return Err(not_implemented(&format!(
                    "not sure of order of {}",
                    o.as_ref().expect("o")
                )))
            }
            // O(w**6*exp(1/w**2)), of no order w**n: the expansion to the order it reached, a true statement
            Err(err) if caught(&err, false, true, false, false) && !is_order(&s1) => return Ok(s1),
            Err(err) => return Err(err),
        };
        if less(&int(n), &ngot)? {
            let ov: Basic = o.clone().expect("o");
            if n != 0 {
                s1 = add_operator(&s1, &subs(&ov, &x, &pow(&x, &div(&int(n), &ngot)?)?)?)?;
            } else {
                s1 = add_operator(&s1, &order_at_zero(&Basic::one(), &x)?)?;
            }
        } else if less(&ngot, &int(n))? {
            let expanded = |terms: i64| -> R {
                with_remainder_of_symbolic_power(e, eval_nseries(e, &x, terms, logx, &cdir)?, &x, terms)
            };
            let mut done: bool = false;
            let first: Basic = s1.clone();
            for more in 1..9 {
                s1 = expanded(n + more)?;
                let newn: Basic = match getn(&s1)? {
                    Some(v) => v,
                    None => return Err(not_implemented(&format!("not sure of order of {}", s1))),
                };
                if newn != ngot {
                    let predicted: Basic = crate::functions::elementary::integers::ceiling(&div(
                        &mul(&[sub(&int(n), &ngot)?, int(more)])?,
                        &sub(&newn, &ngot)?,
                    )?)?;
                    let Some(p) = predicted.as_rational().filter(|_| predicted.is_integer_value()) else {
                        // a symbolic exponent, exp(w)/w**b for a positive b:
                        // the expansion to the order it reached, a true
                        // statement of a lower order than the one asked for
                        return Ok(first);
                    };
                    let mut ndo: i64 =
                        n + i64::try_from(&numer(p)).map_err(|_| value_error("too many terms".to_string()))?;
                    s1 = expanded(ndo)?;
                    loop {
                        let got: Basic = match getn(&s1)? {
                            Some(v) => v,
                            None => return Err(PolyError::Type(format!("the series {} has no order term", s1))),
                        };
                        if !less(&got, &int(n))? {
                            break;
                        }
                        s1 = expanded(ndo)?;
                        ndo += 1;
                    }
                    done = true;
                    break;
                }
            }
            if !done {
                return Err(value_error(format!("Could not calculate {} terms for {}", n, e)));
            }
            s1 = add(&[s1, order_at_zero(&pow(&x, &int(n))?, &x)?])?;
        }
        o = get_o(&s1)?;
        s1 = remove_o(&s1)?;
    } else if s1.preorder().iter().any(is_order) {
        return Ok(s1);
    } else {
        o = Some(order_at_zero(&pow(&x, &int(n))?, &x)?);
        let s1done: Basic = crate::core::function::doit(&s1)?;
        match add_operator(&s1done, o.as_ref().expect("o")).and_then(|v| remove_o(&v)) {
            Ok(v) => {
                if v == s1done {
                    o = Some(Basic::zero());
                }
            }
            Err(err) if caught(&err, false, true, false, false) => return Ok(s1),
            Err(err) => return Err(err),
        }
    }
    let mut rest: Basic = o.unwrap_or_else(Basic::zero);
    if logx.is_none() && is_order(&rest) {
        rest = with_log_power_of_remainder(e, &s1, &rest, &x, n, &cdir)?;
    }
    match crate::simplify::radsimp::collect(&s1, std::slice::from_ref(&x), None, Some(false)) {
        Ok(c) => add_operator(&c, &rest),
        Err(err) if caught(&err, false, true, false, false) => add_operator(&s1, &rest),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;

    /// The degree in `log(x)` of a rational coefficient, and the monomials
    /// `c*x**p` with a coefficient in `log(x)`.
    #[test]
    fn degrees_of_logarithms() {
        let logw: Basic = Symbol::new("L", &[]).0;
        for (text, degree) in [
            ("L**2/3 - L", Some(2)),
            ("1/L", Some(-1)),
            ("3", Some(0)),
            ("exp(L)", None),
        ] {
            let c: Basic = parse(text, true).expect("an expression");
            assert_eq!(log_degree(&c, &logw).expect("no error"), degree, "{}", text);
        }
        let x: Basic = Symbol::new("x", &[]).0;
        let term: Basic = parse("3*x**2*log(x)", true).expect("an expression");
        let (c, p) = x_log_monomial(&term, &x, &logw).expect("no error").expect("a monomial");
        assert_eq!(p, int(2));
        assert_eq!(c, mul(&[int(3), logw]).expect("3*L"));
    }

    /// The terms of a Puiseux series are told apart by their power.
    #[test]
    fn terms_by_power() {
        let x: Basic = Symbol::new("x", &[]).0;
        let sum: Basic = parse("x + x**(1/3) + 2*x*log(x)", true).expect("an expression");
        let groups: Vec<Basic> = by_power(&sum, &x).expect("no error").expect("powers of x");
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].to_string(), "x**(1/3)");
    }

    /// Real parameters have real sample values only.
    #[test]
    fn sample_values_satisfy_the_assumptions() {
        let p: Basic = Symbol::new("p", &[(Predicate::positive, true)]).0;
        let points = sample_points(std::slice::from_ref(&p))
            .expect("no error")
            .expect("values");
        assert_eq!(points.len(), 6);
        assert!(points.iter().all(|point| yes(&point[0].1, Predicate::positive)));
    }
}
