//! Port of `sympy_extras/functions`: the function classes on the core.

pub mod aseries;
pub mod asymptotic_rules;
pub mod combinatorial;
pub mod confirmed;
pub mod elementary;
pub mod expand_func;
pub mod leading_terms;
pub mod rewrites_misc;
pub mod series_rules;
pub mod special;

use crate::core::basic::{Basic, Function};
use crate::error::PolyResult;

/// The partial derivative of the node `e` of the function `f` with
/// respect to its argument (`fdiff`).
/// `argindex` is the index of the argument from 1 (`Function.fdiff`).
pub fn fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    use crate::core::add::add;
    use crate::core::mul::mul;
    use crate::core::power::pow;
    use elementary::{hyperbolic as h, trigonometric as t};
    let x: &Basic = &e.args()[0];
    let minus: Basic = Basic::negative_one();
    let square = |b: &Basic| pow(b, &Basic::int(2));
    match f {
        Function::Exp => Ok(e.clone()),
        Function::Log => pow(x, &minus),
        Function::LambertW => elementary::exponential::lambertw_fdiff(e, argindex),
        Function::Sin => t::cos(x),
        Function::Cos => mul(&[minus, t::sin(x)?]),
        Function::Tan => add(&[Basic::one(), square(e)?]),
        Function::Cot => add(&[minus.clone(), mul(&[minus, square(e)?])?]),
        Function::Sec => mul(&[t::tan(x)?, e.clone()]),
        Function::Csc => mul(&[minus, t::cot(x)?, e.clone()]),
        // cos(x)/x - sin(x)/x**2
        Function::Sinc => add(&[
            mul(&[t::cos(x)?, pow(x, &minus)?])?,
            mul(&[minus.clone(), t::sin(x)?, pow(x, &Basic::int(-2))?])?,
        ]),
        Function::Sinh => h::cosh(x),
        Function::Cosh => h::sinh(x),
        Function::Tanh => add(&[Basic::one(), mul(&[minus, square(e)?])?]),
        Function::Coth => mul(&[minus, pow(&h::sinh(x)?, &Basic::int(-2))?]),
        Function::Sech => mul(&[minus, h::tanh(x)?, e.clone()]),
        Function::Csch => mul(&[minus, h::coth(x)?, e.clone()]),
        g @ (Function::Asin
        | Function::Acos
        | Function::Atan
        | Function::Acot
        | Function::Asec
        | Function::Acsc
        | Function::Asinh
        | Function::Acosh
        | Function::Atanh
        | Function::Acoth
        | Function::Asech
        | Function::Acsch) => elementary::inverse::inverse_fdiff(g, x),
        Function::Atan2 => elementary::argument::atan2_fdiff(e, argindex),
        Function::ExpPolar | Function::PolarLift | Function::PeriodicArgument | Function::PrincipalBranch => {
            special::hyper::default_fdiff(e, argindex)
        }
        g @ (Function::DiracDelta | Function::Heaviside) => special::delta_functions::delta_fdiff(g, e),
        g @ (Function::Zeta
        | Function::DirichletEta
        | Function::PolyLog
        | Function::LerchPhi
        | Function::RiemannXi
        | Function::Stieltjes) => special::zeta_functions::zeta_fdiff(g, e, argindex),
        g @ (Function::Expint
        | Function::Ei
        | Function::Si
        | Function::Ci
        | Function::Shi
        | Function::Chi
        | Function::LogIntegral
        | Function::OffsetLogIntegral
        | Function::FresnelS
        | Function::FresnelC) => special::error_functions::integral_fdiff(g, e, argindex),
        g @ (Function::Erf
        | Function::Erfc
        | Function::Erfi
        | Function::Erfinv
        | Function::Erfcinv
        | Function::Erf2
        | Function::Erf2inv) => special::error_functions::error_fdiff(g, e, argindex),
        g @ (Function::Beta | Function::BetaInc | Function::BetaIncRegularized) => {
            special::beta_functions::beta_fdiff(g, e, argindex)
        }
        g @ (Function::Catalan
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
        | Function::Andre) => combinatorial::numbers::number_fdiff(g, e, argindex),
        Function::Mod
        | Function::Rem
        | Function::Transpose
        | Function::Adjoint
        | Function::KroneckerDelta
        | Function::LeviCivita => crate::core::modulo::modulo_fdiff(e, argindex),
        Function::SingularityFunction => special::singularity_functions::singularity_fdiff(e, argindex),
        g @ (Function::Erfs | Function::Eis) => special::error_functions::helper_fdiff(g, e),
        Function::LerchTail
        | Function::UpperGammaTail
        | Function::IncompleteGammaShifted
        | Function::IncompleteGammaTail
        | Function::StruveTail
        | Function::ConfluentTail => {
            special::tractable::helper_fdiff(e, argindex)
        }
        g @ (Function::StruveH
        | Function::StruveL
        | Function::AngerJ
        | Function::WeberE
        | Function::LommelS1
        | Function::LommelS2
        | Function::KelvinBer
        | Function::KelvinBei
        | Function::KelvinKer
        | Function::KelvinKei
        | Function::WhittakerM
        | Function::WhittakerW
        | Function::ParabolicCylinderD
        | Function::ParabolicCylinderV
        | Function::WrightPhi
        | Function::MittagLeffler) => special::mb_common::mb_fdiff(g, e, argindex),
        g @ (Function::AiryAis | Function::AiryBis) => special::bessel::airy_scaled_fdiff(g, e),
        Function::AppellF1 => special::hyper::appellf1_fdiff(e, argindex),
        Function::QPochhammer | Function::Coeff => special::hyper::default_fdiff(e, argindex),
        g @ (Function::BesselJ
        | Function::BesselY
        | Function::BesselI
        | Function::BesselK
        | Function::Hankel1
        | Function::Hankel2
        | Function::BesselIs
        | Function::BesselKs
        | Function::SphericalJ
        | Function::SphericalY
        | Function::SphericalHankel1
        | Function::SphericalHankel2) => special::bessel::bessel_fdiff(g, e, argindex),
        g @ (Function::AiryAi | Function::AiryBi | Function::AiryAiPrime | Function::AiryBiPrime) => {
            special::bessel::airy_fdiff(g, e)
        }
        Function::MarcumQ => special::bessel::marcumq_fdiff(e, argindex),
        Function::HyperRepPower1
        | Function::HyperRepPower2
        | Function::HyperRepLog1
        | Function::HyperRepAtanh
        | Function::HyperRepAsin1
        | Function::HyperRepAsin2
        | Function::HyperRepSqrts1
        | Function::HyperRepSqrts2
        | Function::HyperRepLog2
        | Function::HyperRepCosasin
        | Function::HyperRepSinasin => special::hyper::default_fdiff(e, argindex),
        g @ (Function::Ynm | Function::Znm) => special::spherical_harmonics::spherical_fdiff(g, e, argindex),
        g @ (Function::Legendre
        | Function::ChebyshevT
        | Function::ChebyshevU
        | Function::Hermite
        | Function::Laguerre
        | Function::AssocLaguerre
        | Function::Jacobi
        | Function::Gegenbauer
        | Function::AssocLegendre
        | Function::HermiteProb) => special::polynomials::orthogonal_fdiff(g, e, argindex),
        g @ (Function::EllipticK | Function::EllipticF | Function::EllipticE | Function::EllipticPi) => {
            special::elliptic_integrals::elliptic_fdiff(g, e, argindex)
        }
        g @ (Function::MathieuS | Function::MathieuC | Function::MathieuSPrime | Function::MathieuCPrime) => {
            special::mathieu_functions::mathieu_fdiff(g, e, argindex)
        }
        g @ (Function::LowerGamma | Function::UpperGamma | Function::MultiGamma) => {
            special::gamma_functions::incomplete_fdiff(g, e, argindex)
        }
        g @ (Function::Gamma | Function::LogGamma | Function::PolyGamma | Function::DiGamma | Function::TriGamma) => {
            special::gamma_functions::gamma_fdiff(g, e, argindex)
        }
        Function::Factorial
        | Function::Binomial
        | Function::RisingFactorial
        | Function::FallingFactorial
        | Function::Subfactorial
        | Function::Factorial2 => combinatorial::factorials::combinatorial_derivative(f, e, argindex),
        Function::Re
        | Function::Im
        | Function::Conjugate
        | Function::Sign
        | Function::Abs
        | Function::Arg
        | Function::Max
        | Function::Min
        | Function::Floor
        | Function::Ceiling
        | Function::Frac => {
            unreachable!("these functions have their own derivatives")
        }
    }
}

/// The derivative of the node `e` of `f` with respect to `s` when the
/// function has its own rule (`_eval_derivative`: not holomorphic); `None`
/// for the chain rule with [`fdiff`].
pub fn eval_derivative(f: Function, e: &Basic, s: &Basic) -> PolyResult<Option<Basic>> {
    use crate::core::add::add;
    use crate::core::assumptions::Predicate::*;
    use crate::core::expr::is_true;
    use crate::core::function::{derivative, derivative_node};
    use crate::core::mul::mul;
    use crate::core::power::pow;
    use elementary::complexes as c;
    let Some(a) = e.args().first() else {
        return Ok(None); // (LeviCivita(), Max())
    };
    let i: Basic = Basic::imaginary_unit();
    let unevaluated = || derivative_node(e, &[(s.clone(), 1)]);
    Ok(Some(match f {
        Function::Re | Function::Im => {
            let (same, other): (fn(&Basic) -> PolyResult<Basic>, fn(&Basic) -> PolyResult<Basic>) =
                if matches!(f, Function::Re) {
                    (c::re, c::im)
                } else {
                    (c::im, c::re)
                };
            if is_true(s, extended_real) || is_true(a, extended_real) {
                same(&derivative(a, s)?)?
            } else if is_true(s, imaginary) || is_true(a, imaginary) {
                if matches!(f, Function::Re) {
                    // with s = I*t: d/ds re(a) = I*im(a') (SymPy has -I*im(a'))
                    mul(&[i, other(&derivative(a, s)?)?])?
                } else {
                    mul(&[Basic::negative_one(), i, other(&derivative(a, s)?)?])?
                }
            } else {
                unevaluated()
            }
        }
        Function::Abs => {
            if is_true(a, extended_real) || is_true(a, imaginary) {
                mul(&[derivative(a, s)?, c::sign(&c::conjugate(a)?)?])?
            } else {
                // 1/Abs(a) written with sign: sign(a)/a
                let (r, m) = (c::re(a)?, c::im(a)?);
                let numerator: Basic = add(&[
                    mul(&[r.clone(), derivative(&r, s)?])?,
                    mul(&[m.clone(), derivative(&m, s)?])?,
                ])?;
                mul(&[numerator, c::sign(a)?, pow(a, &Basic::negative_one())?])?
            }
        }
        Function::Sign => {
            use special::delta_functions::dirac_delta;
            if is_true(a, extended_real) {
                mul(&[Basic::int(2), derivative(a, s)?, dirac_delta(a, None)?])?
            } else if is_true(a, imaginary) {
                let rotated: Basic = mul(&[Basic::negative_one(), i, a.clone()])?;
                mul(&[Basic::int(2), derivative(a, s)?, dirac_delta(&rotated, None)?])?
            } else {
                unevaluated()
            }
        }
        Function::Arg => elementary::argument::arg_derivative(e, s)?,
        Function::Max | Function::Min => elementary::miscellaneous::minmax_derivative(e, s)?,
        Function::Floor | Function::Ceiling | Function::Frac => unevaluated(),
        Function::Conjugate => {
            if is_true(s, real) {
                c::conjugate(&derivative(a, s)?)?
            } else if is_true(s, imaginary) {
                mul(&[Basic::negative_one(), c::conjugate(&derivative(a, s)?)?])?
            } else {
                unevaluated()
            }
        }
        _ => return Ok(None),
    }))
}

/// The subpackage of `sympy_extras.functions` which holds the class of a
/// function head (Python asks the name of its module).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Package {
    Elementary,
    Combinatorial,
    Special,
    /// a class of another package (`Mod`, the coefficients of formal power series)
    Other,
}

/// The [`Package`] of the head `f`.
pub fn package_of(f: Function) -> Package {
    if combinatorial::factorials::is_combinatorial(f)
        || combinatorial::numbers::is_combinatorial_number(f)
        || combinatorial::numbertheory::is_number_theoretic(f)
    {
        return Package::Combinatorial;
    }
    match f {
        Function::Coeff | Function::QPochhammer | Function::Mod => Package::Other,
        Function::Exp
        | Function::Log
        | Function::LambertW
        | Function::ExpPolar
        | Function::PolarLift
        | Function::PeriodicArgument
        | Function::PrincipalBranch
        | Function::Atan2
        | Function::Arg
        | Function::Re
        | Function::Im
        | Function::Conjugate
        | Function::Transpose
        | Function::Adjoint
        | Function::Rem
        | Function::Sign
        | Function::Abs
        | Function::Max
        | Function::Min
        | Function::Floor
        | Function::Ceiling
        | Function::Frac
        | Function::Sin
        | Function::Cos
        | Function::Tan
        | Function::Cot
        | Function::Sec
        | Function::Csc
        | Function::Sinc
        | Function::Sinh
        | Function::Cosh
        | Function::Tanh
        | Function::Coth
        | Function::Sech
        | Function::Csch
        | Function::Asin
        | Function::Acos
        | Function::Atan
        | Function::Acot
        | Function::Asec
        | Function::Acsc
        | Function::Asinh
        | Function::Acosh
        | Function::Atanh
        | Function::Acoth
        | Function::Asech
        | Function::Acsch => Package::Elementary,
        _ => Package::Special,
    }
}

/// Whether the node is a function of the special or of the combinatorial
/// subpackage.
pub fn is_special_or_combinatorial(e: &Basic) -> bool {
    match e.head() {
        crate::core::basic::Head::Function(f) => {
            matches!(package_of(*f), Package::Special | Package::Combinatorial)
        }
        _ => false,
    }
}

/// The function by others whose expansions are known, where it is infinite
/// at `x = 0` and has no expansion of its own; `None` elsewhere
/// (`DefinedFunction._regular_form`).
pub fn regular_form(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let crate::core::basic::Head::Function(f) = e.head() else {
        return Ok(None);
    };
    match f {
        Function::DirichletEta | Function::LerchPhi => special::zeta_functions::zeta_regular_form(*f, e, x),
        Function::OffsetLogIntegral => special::error_functions::integral_regular_form(*f, e, x),
        Function::Hankel1
        | Function::Hankel2
        | Function::SphericalJ
        | Function::SphericalY
        | Function::SphericalHankel1
        | Function::SphericalHankel2 => special::bessel::bessel_regular_form(*f, e, x),
        Function::Atan2 => elementary::argument::atan2_regular_form(e, x),
        _ => Ok(None),
    }
}

/// The least and the greatest number of arguments of the evaluating function
/// of the head `f`; `None` for any number (`Max`, `Min`, `LeviCivita`).
pub fn arity(f: Function) -> Option<(usize, usize)> {
    use Function as F;
    if special::hyperrep::is_hyperrep(f) {
        let n: usize = special::hyperrep::hyperrep_arity(f);
        return Some((n, n));
    }
    Some(match f {
        F::Max | F::Min | F::LeviCivita => return None,
        // log(x, b) = log(x)/log(b)
        F::Log
        | F::LambertW
        | F::DiracDelta
        | F::Heaviside
        | F::EllipticE
        | F::Zeta
        | F::DirichletEta
        | F::Stieltjes
        | F::Fibonacci
        | F::Harmonic
        | F::Bernoulli
        | F::Euler
        | F::Bell
        | F::Genocchi
        | F::DivisorSigma
        | F::UDivisorSigma
        | F::Tribonacci
        | F::Beta => (1, 2),
        F::EllipticPi => (2, 3),
        F::Atan2
        | F::Mod
        | F::Rem
        | F::PeriodicArgument
        | F::PrincipalBranch
        | F::Binomial
        | F::RisingFactorial
        | F::FallingFactorial
        | F::PolyGamma
        | F::Legendre
        | F::ChebyshevT
        | F::ChebyshevU
        | F::Hermite
        | F::Laguerre
        | F::HermiteProb
        | F::BesselJ
        | F::BesselY
        | F::BesselI
        | F::BesselK
        | F::Hankel1
        | F::Hankel2
        | F::BesselIs
        | F::BesselKs
        | F::SphericalJ
        | F::SphericalY
        | F::SphericalHankel1
        | F::SphericalHankel2
        | F::EllipticF
        | F::LowerGamma
        | F::UpperGamma
        | F::MultiGamma
        | F::PolyLog
        | F::KroneckerDelta
        | F::LegendreSymbol
        | F::JacobiSymbol
        | F::KroneckerSymbol
        | F::Erf2
        | F::Erf2inv
        | F::StruveH
        | F::StruveL
        | F::AngerJ
        | F::WeberE
        | F::KelvinBer
        | F::KelvinBei
        | F::KelvinKer
        | F::KelvinKei
        | F::UpperGammaTail
        | F::IncompleteGammaTail
        | F::ParabolicCylinderD
        | F::ParabolicCylinderV
        | F::Expint => (2, 2),
        F::SingularityFunction
        | F::AssocLaguerre
        | F::Gegenbauer
        | F::AssocLegendre
        | F::MarcumQ
        | F::MathieuS
        | F::MathieuC
        | F::MathieuSPrime
        | F::MathieuCPrime
        | F::LerchPhi
        | F::Coeff
        | F::QPochhammer
        | F::LommelS1
        | F::LommelS2
        | F::WhittakerM
        | F::WhittakerW
        | F::LerchTail
        | F::StruveTail
        | F::IncompleteGammaShifted
        | F::WrightPhi => (3, 3),
        // mittag_leffler(alpha, z) = mittag_leffler(alpha, 1, z)
        F::MittagLeffler => (2, 3),
        F::Ynm | F::Znm | F::Jacobi | F::BetaInc | F::BetaIncRegularized | F::ConfluentTail => (4, 4),
        F::AppellF1 => (6, 6),
        _ => (1, 1),
    })
}

/// Whether the class of the head `f` has nodes of `n` arguments
/// (`cls.variadic or n in cls.nargs`).
pub fn is_node_arity(f: Function, n: usize) -> bool {
    match f {
        Function::Log => n == 1,
        Function::Heaviside => n == 2,
        Function::MittagLeffler => n == 3,
        _ => arity(f).map_or(true, |(least, most)| least <= n && n <= most),
    }
}

/// The error of a call of the function `name`, which takes from `least` to
/// `most` arguments, with `given` ones: Python's `TypeError`.
pub fn wrong_number_of_arguments(name: &str, bounds: (usize, usize), given: usize) -> crate::error::PolyError {
    let plural = |n: usize| if n == 1 { "" } else { "s" };
    let (least, most) = bounds;
    crate::error::PolyError::Type(if given < least {
        let missing: usize = least - given;
        format!(
            "{}() missing {} required positional argument{}",
            name,
            missing,
            plural(missing)
        )
    } else {
        let accepted: String = if least == most {
            format!("{} positional argument{}", most, plural(most))
        } else {
            format!("from {} to {} positional arguments", least, most)
        };
        let were: &str = if given == 1 { "was" } else { "were" };
        format!("{}() takes {} but {} {} given", name, accepted, given, were)
    })
}

/// Whether `error` is that of a wrong number of arguments
/// ([`wrong_number_of_arguments`] and the `ValueError` of `arity_error`).
pub fn is_wrong_number_of_arguments(error: &crate::error::PolyError) -> bool {
    match error {
        crate::error::PolyError::Type(m) => {
            m.contains("() missing ") || (m.contains("() takes ") && m.contains(" positional argument"))
        }
        crate::error::PolyError::Value(m) => m.contains(" values to unpack (expected "),
        _ => false,
    }
}

/// The error of `f` applied to `args`, a number of them which it does not
/// take: a `TypeError`, or the `ValueError` of the classes whose `eval`
/// unpacks its arguments first.
fn arity_error(f: Function, args: &[Basic], bounds: (usize, usize)) -> crate::error::PolyError {
    match f {
        Function::Abs | Function::RisingFactorial | Function::FallingFactorial | Function::Erfs => {
            crate::error::value_error(if args.len() > bounds.1 {
                format!("too many values to unpack (expected {})", bounds.1)
            } else {
                format!(
                    "not enough values to unpack (expected {}, got {})",
                    bounds.0,
                    args.len()
                )
            })
        }
        _ => {
            if f == Function::DiracDelta && args.len() > bounds.1 {
                // the order is looked at before the number of the arguments
                if let Err(e) = special::delta_functions::delta_function(f, &args[..bounds.1]) {
                    return e;
                }
            }
            wrong_number_of_arguments(f.name(), bounds, args.len())
        }
    }
}

/// The evaluating function of a function head (`cls.apply`) at the arguments
/// `args`; a wrong number of them is an error (see [`arity`]).
pub fn apply_function(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    use crate::error::PolyError;
    if let Some((least, most)) = arity(f) {
        if args.len() < least || args.len() > most {
            return Err(arity_error(f, args, (least, most)));
        }
    }
    let wrong_number = |f: Function, n: usize| PolyError::Type(format!("{} does not take {} arguments", f.name(), n));
    if f == Function::Log && args.len() == 2 {
        return elementary::exponential::log_base(&args[0], &args[1]);
    }
    if f == Function::LambertW {
        return elementary::exponential::lambertw(&args[0], args.get(1));
    }
    if f == Function::Atan2 {
        return elementary::argument::atan2(&args[0], &args[1]);
    }
    match f {
        Function::ExpPolar => return elementary::polar::exp_polar(&args[0]),
        Function::PolarLift => return elementary::polar::polar_lift(&args[0]),
        Function::PeriodicArgument => return elementary::polar::periodic_argument(&args[0], &args[1]),
        Function::PrincipalBranch => return elementary::polar::principal_branch(&args[0], &args[1]),
        _ => {}
    }
    if matches!(f, Function::Max | Function::Min) {
        return elementary::miscellaneous::minmax(f, args);
    }
    if matches!(f, Function::DiracDelta | Function::Heaviside) {
        return special::delta_functions::delta_function(f, args);
    }
    if special::error_functions::is_integral_function(f) {
        return special::error_functions::integral_function(f, args);
    }
    if special::error_functions::is_error_function(f) {
        return special::error_functions::error_function(f, args);
    }
    if special::mb_common::is_mb_function(f) {
        return special::mb_common::mb_function(f, args);
    }
    if special::beta_functions::is_beta_function(f) {
        return special::beta_functions::beta_function(f, args);
    }
    if combinatorial::numbertheory::is_number_theoretic(f) {
        return combinatorial::numbertheory::number_theoretic(f, args);
    }
    if combinatorial::numbers::is_combinatorial_number(f) {
        return combinatorial::numbers::combinatorial_number(f, args);
    }
    if matches!(f, Function::KroneckerDelta | Function::LeviCivita) {
        return special::tensor_functions::tensor_function(f, args);
    }
    if f == Function::Mod {
        return crate::core::modulo::modulo(&args[0], &args[1]);
    }
    if f == Function::Rem {
        return match args {
            [p, q] => elementary::miscellaneous::rem(p, q),
            _ => Err(wrong_number(f, args.len())),
        };
    }
    if special::zeta_functions::is_zeta_function(f) {
        return special::zeta_functions::zeta_function(f, args);
    }
    if special::mathieu_functions::is_mathieu(f) && args.len() == 3 {
        return special::mathieu_functions::mathieu(f, args);
    }
    if special::elliptic_integrals::is_elliptic(f) && special::elliptic_integrals::arity_fits(f, args.len()) {
        return special::elliptic_integrals::elliptic(f, args);
    }
    if special::bessel::is_airy(f) && args.len() == 1 {
        return special::bessel::airy(f, &args[0]);
    }
    if special::hyperrep::is_hyperrep(f) && args.len() == special::hyperrep::hyperrep_arity(f) {
        return special::hyperrep::hyperrep(f, args);
    }
    if f == Function::MarcumQ && args.len() == 3 {
        return special::bessel::marcumq(args);
    }
    if special::bessel::is_bessel(f) && args.len() == 2 {
        return special::bessel::bessel(f, args);
    }
    if f == Function::Coeff && args.len() == 3 {
        return crate::series::formal::coeff_eval(&args[0], &args[1], &args[2]);
    }
    if f == Function::QPochhammer && args.len() == 3 {
        return crate::concrete::qhyper::qpochhammer_eval(&args[0], &args[1], &args[2]);
    }
    if f == Function::AppellF1 && args.len() == 6 {
        return special::hyper::appellf1(args);
    }
    if special::polynomials::is_orthogonal(f) && special::polynomials::arity_fits(f, args.len()) {
        return special::polynomials::orthogonal(f, args);
    }
    if special::spherical_harmonics::is_spherical_harmonic(f) && args.len() == 4 {
        return special::spherical_harmonics::spherical_harmonic(f, args);
    }
    if f == Function::SingularityFunction && args.len() == 3 {
        return special::singularity_functions::singularity_function(&args[0], &args[1], &args[2]);
    }
    if special::gamma_functions::is_incomplete_gamma(f) {
        return special::gamma_functions::incomplete_gamma(f, args);
    }
    if special::gamma_functions::is_gamma_function(f) {
        return special::gamma_functions::gamma_function(f, args);
    }
    if combinatorial::factorials::is_combinatorial(f) {
        return combinatorial::factorials::combinatorial(f, args);
    }
    let x: &Basic = &args[0];
    use elementary::{complexes as c, exponential as e, hyperbolic as h, trigonometric as t};
    match f {
        Function::Exp => e::exp(x),
        Function::Log => e::log(x),
        Function::Re => c::re(x),
        Function::Im => c::im(x),
        Function::Conjugate => c::conjugate(x),
        Function::Transpose => c::transpose(x),
        Function::Adjoint => c::adjoint(x),
        Function::Sign => c::sign(x),
        Function::Abs => c::abs_(x),
        Function::Sin => t::sin(x),
        Function::Cos => t::cos(x),
        Function::Tan => t::tan(x),
        Function::Cot => t::cot(x),
        Function::Sec => t::sec(x),
        Function::Csc => t::csc(x),
        Function::Sinc => t::sinc(x),
        Function::Sinh => h::sinh(x),
        Function::Cosh => h::cosh(x),
        Function::Tanh => h::tanh(x),
        Function::Coth => h::coth(x),
        Function::Sech => h::sech(x),
        Function::Csch => h::csch(x),
        Function::Asin => elementary::inverse::asin(x),
        Function::Acos => elementary::inverse::acos(x),
        Function::Atan => elementary::inverse::atan(x),
        Function::Acot => elementary::inverse::acot(x),
        Function::Asec => elementary::inverse::asec(x),
        Function::Acsc => elementary::inverse::acsc(x),
        Function::Asinh => elementary::inverse::asinh(x),
        Function::Acosh => elementary::inverse::acosh(x),
        Function::Atanh => elementary::inverse::atanh(x),
        Function::Acoth => elementary::inverse::acoth(x),
        Function::Asech => elementary::inverse::asech(x),
        Function::Acsch => elementary::inverse::acsch(x),
        Function::Arg => elementary::argument::arg(x),
        Function::ExpPolar | Function::PolarLift | Function::PeriodicArgument | Function::PrincipalBranch => {
            unreachable!("the polar functions are applied above")
        }
        g @ (Function::Floor | Function::Ceiling | Function::Frac) => elementary::integers::rounding(g, x),
        Function::Erfs => special::error_functions::erfs(x),
        Function::Eis => special::error_functions::eis(x),
        g @ (Function::LerchTail
        | Function::UpperGammaTail
        | Function::IncompleteGammaShifted
        | Function::IncompleteGammaTail
        | Function::StruveTail
        | Function::ConfluentTail) => {
            special::tractable::helper(g, args)
        }
        g @ (Function::AiryAis | Function::AiryBis) => Ok(special::bessel::airy_scaled(g, x)),
        Function::Erf
        | Function::Erfc
        | Function::Erfi
        | Function::Erfinv
        | Function::Erfcinv
        | Function::Erf2
        | Function::Erf2inv => Err(wrong_number(f, args.len())),
        Function::Expint
        | Function::Ei
        | Function::Si
        | Function::Ci
        | Function::Shi
        | Function::Chi
        | Function::LogIntegral
        | Function::OffsetLogIntegral
        | Function::FresnelS
        | Function::FresnelC => Err(wrong_number(f, args.len())),
        Function::Beta | Function::BetaInc | Function::BetaIncRegularized => Err(wrong_number(f, args.len())),
        Function::Atan2
        | Function::Max
        | Function::Min
        | Function::DiracDelta
        | Function::Heaviside
        | Function::LambertW => Err(wrong_number(f, args.len())),
        Function::Factorial
        | Function::Binomial
        | Function::RisingFactorial
        | Function::FallingFactorial
        | Function::Subfactorial
        | Function::Factorial2 => Err(wrong_number(f, args.len())),
        Function::Zeta
        | Function::DirichletEta
        | Function::PolyLog
        | Function::LerchPhi
        | Function::RiemannXi
        | Function::Stieltjes
        | Function::Mod
        | Function::Rem
        | Function::KroneckerDelta
        | Function::LeviCivita => Err(wrong_number(f, args.len())),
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
        | Function::Andre => Err(wrong_number(f, args.len())),
        Function::Gamma | Function::LogGamma | Function::PolyGamma | Function::DiGamma | Function::TriGamma => {
            Err(wrong_number(f, args.len()))
        }
        Function::SingularityFunction => Err(wrong_number(f, args.len())),
        Function::StruveH
        | Function::StruveL
        | Function::AngerJ
        | Function::WeberE
        | Function::LommelS1
        | Function::LommelS2
        | Function::KelvinBer
        | Function::KelvinBei
        | Function::KelvinKer
        | Function::KelvinKei
        | Function::WhittakerM
        | Function::WhittakerW
        | Function::ParabolicCylinderD
        | Function::ParabolicCylinderV
        | Function::WrightPhi
        | Function::MittagLeffler => Err(wrong_number(f, args.len())),
        Function::AppellF1 | Function::QPochhammer | Function::Coeff => Err(wrong_number(f, args.len())),
        Function::BesselJ
        | Function::BesselY
        | Function::BesselI
        | Function::BesselK
        | Function::Hankel1
        | Function::Hankel2
        | Function::BesselIs
        | Function::BesselKs
        | Function::SphericalJ
        | Function::SphericalY
        | Function::SphericalHankel1
        | Function::SphericalHankel2
        | Function::AiryAi
        | Function::AiryBi
        | Function::AiryAiPrime
        | Function::AiryBiPrime
        | Function::MarcumQ
        | Function::HyperRepPower1
        | Function::HyperRepPower2
        | Function::HyperRepLog1
        | Function::HyperRepAtanh
        | Function::HyperRepAsin1
        | Function::HyperRepAsin2
        | Function::HyperRepSqrts1
        | Function::HyperRepSqrts2
        | Function::HyperRepLog2
        | Function::HyperRepCosasin
        | Function::HyperRepSinasin => Err(wrong_number(f, args.len())),
        Function::Ynm | Function::Znm => Err(wrong_number(f, args.len())),
        Function::Legendre
        | Function::ChebyshevT
        | Function::ChebyshevU
        | Function::Hermite
        | Function::Laguerre
        | Function::AssocLaguerre
        | Function::Jacobi
        | Function::Gegenbauer
        | Function::AssocLegendre
        | Function::HermiteProb => Err(wrong_number(f, args.len())),
        Function::EllipticK | Function::EllipticF | Function::EllipticE | Function::EllipticPi => {
            Err(wrong_number(f, args.len()))
        }
        Function::MathieuS | Function::MathieuC | Function::MathieuSPrime | Function::MathieuCPrime => {
            Err(wrong_number(f, args.len()))
        }
        Function::LowerGamma | Function::UpperGamma | Function::MultiGamma => Err(wrong_number(f, args.len())),
    }
}
