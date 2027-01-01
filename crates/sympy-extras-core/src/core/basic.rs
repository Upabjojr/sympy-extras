//! Port of the structure of `sympy_extras/core/basic.py`: the node of the
//! expression tree.
//!
//! A node is a [`Head`] (the class, with the data of an atom) and a vector
//! of arguments. Nodes are immutable and shared ([`Basic`] is an `Arc`); two
//! nodes are equal exactly when their heads and their arguments are equal,
//! and the hash is derived from the same data. Nothing is evaluated when a
//! node is built: `Add(x, x)` keeps its two arguments.
//!
//! The traversals and rebuilds of Python's `Basic` (`args`, `func`, `atoms`,
//! `free_symbols`, `has`, `xreplace`, `count`, the `compare` order) are
//! here; `subs`, `doit`, `match`, `replace` need the evaluating functions
//! and come with them.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use crate::numbers::*;

use super::assumptions::Facts;
use super::sorting::{compare_key, CompareItem, CompareKey, SortKey};
use super::symbol::{SymbolData, WildData};

/// The class of a node, with the data of an atom.
#[derive(Debug, Clone)]
pub enum Head {
    /// `Integer` and `Rational` (Python's two classes; `integer_class` says
    /// which one built the node, the value decides everything else).
    Rational {
        value: Rat,
        integer_class: bool,
    },
    /// `Float`: an exact dyadic value, already rounded to `prec` bits
    /// (`core.float`); equal to the floats of the same value.
    Float {
        value: Rat,
        prec: u32,
    },
    Infinity,
    NegativeInfinity,
    ComplexInfinity,
    NaN,
    Pi,
    Exp1,
    EulerGamma,
    Catalan,
    GoldenRatio,
    TribonacciConstant,
    ImaginaryUnit,
    Symbol(Arc<SymbolData>),
    /// A dummy with its index: equal only to itself.
    Dummy(Arc<SymbolData>, u64),
    Wild(Arc<WildData>),
    /// `WildFunction(name, nargs)`: a pattern matching any applied function
    /// (with one of the numbers of arguments, `None` for any).
    WildFunction(Arc<WildFunctionData>),
    Add,
    Mul,
    Pow,
    /// An applied function of the core (`Exp(x)`, `Log(x)`), unevaluated.
    Function(Function),
    /// An undefined function applied to the arguments (`f(x)`,
    /// `AppliedUndef`).
    Undefined(Arc<UndefinedFunction>),
    /// `Tuple(a, b, ...)` (a container, not an expression).
    Tuple,
    /// `Dict({k: v, ...})`: the arguments are the pairs `Tuple(k, v)`
    /// (`core/containers.rs`).
    Dict,
    /// `Lambda(x, expr)`: the arguments `(Tuple(variables), expr)`
    /// (`core/lambda.rs`).
    Lambda,
    /// `AlgebraicNumber(root, coefficients[, alias])`: the arguments `(root,
    /// Tuple(coefficients)[, alias])` (`core/algebraic_number.rs`).
    AlgebraicNumber,
    /// `Derivative(expr, Tuple(x, n), ...)`, unevaluated.
    Derivative,
    /// `Subs(expr, Tuple(variables), Tuple(points))`, unevaluated.
    Subs,
    /// `IndexedRoot(f, t, k)`: the `k`-th distinct real root of `f` in the
    /// bound variable `t` (`polys.cad.indexedroot`).
    IndexedRoot,
    /// `true` and `false` (`BooleanTrue`, `BooleanFalse`).
    BooleanTrue,
    BooleanFalse,
    /// The connectives, unevaluated (`core.logic`).
    And,
    Or,
    Not,
    Xor,
    Implies,
    Equivalent,
    Ite,
    /// A relation between two expressions (`Eq(a, b)`, `Lt(a, b)`, ...).
    Relational(RelOp),
    /// The sets of `sets.sets` (`EmptySet`, `UniversalSet`, `Reals` are
    /// atoms), and the boolean `Contains(x, s)`.
    EmptySet,
    UniversalSet,
    Reals,
    Interval,
    FiniteSet,
    Union,
    Intersection,
    Complement,
    Contains,
    ProductSet,
    PointSet,
    ConditionSet,
    /// `AccumBounds(min, max)` (`core.accumbounds`).
    AccumBounds,
    /// `Piecewise(ExprCondPair(e, c), ...)` and its pairs
    /// (`functions.elementary.piecewise`).
    Piecewise,
    ExprCondPair,
    /// `hyper(Tuple(ap), Tuple(bq), z)` and `meijerg(Tuple(Tuple(an),
    /// Tuple(aother)), Tuple(Tuple(bm), Tuple(bother)), z)`
    /// (`functions.special.hyper`).
    Hyper,
    MeijerG,
    /// `foxh(Tuple(Tuple(an), Tuple(aother)), Tuple(Tuple(bm),
    /// Tuple(bother)), z)`, each list a tuple of pairs `Tuple(parameter,
    /// scale)` (`functions.special.foxh`).
    FoxH,
    /// `ForAll(Tuple(variables), formula)` and `Exists(...)`
    /// (`assumptions.quantifiers`).
    ForAll,
    Exists,
    /// a predicate, `Q.positive` or one of the user (`core.assume.Predicate`)
    Predicate(Arc<crate::core::assume::PredicateData>),
    /// a predicate applied to arguments: `(predicate, *arguments)`
    /// (`core.assume.AppliedPredicate`)
    AppliedPredicate,
    /// A sequence or a series (the classes of
    /// `sympy_extras.series`, see [`crate::series::nodes`])
    Series(SeriesClass),
    /// a finite set of sets and the power set of a set (`sets.sets`,
    /// `sets.powerset`)
    SetOfSets,
    PowerSet,
    /// `CRootOf(f, k)`, with the coefficients and the variable of `f`
    /// (`polys.complexrootof`; equal by the coefficients and the index).
    ComplexRootOf(std::sync::Arc<crate::polys::complexrootof::RootData>),
    /// the named sets of numbers and the image of sets (`sets.fancysets`)
    Naturals,
    Naturals0,
    Integers,
    Rationals,
    Complexes,
    ImageSet,
    /// `RootSum(f, Lambda(var, body))`: the arguments `(f, Tuple(var), body,
    /// t)` (`polys/rootoftools.rs`).
    RootSum,
    /// `O(expr, (x, point), ...)`: the arguments `(expr, Tuple(x, point),
    /// ...)` (`core/order.rs`).
    Order,
    /// `Limit(e, z, z0, dir)`: the arguments `(e, z, z0, Symbol(dir))`
    /// (`core/limits.rs`).
    Limit,
    Sum,
    Product,
    /// `Integral(f, x)` or `Integral(f, (x, a, b))`: the arguments `(f, x)`
    /// or `(f, x, a, b)` (`integrals/integral.rs`).
    Integral,
    /// `NonElementaryIntegral(f, x)`: the integral proved not elementary by
    /// the Risch algorithm (`integrals/risch/risch.rs`), printed as
    /// `Integral(f, x)`.
    NonElementaryIntegral,
    /// `IntegralByRanges(f, condition, Tuple(variables)[, Symbol(measure)[, dimension]])`:
    /// the integral over the region of a condition (`integrals/regions.rs`).
    IntegralByRanges,
    /// `TranscendentalRoot(f, x, a, b)`: a real root of `f` isolated in
    /// `(a, b)` (`solvers/isolation.rs`).
    TranscendentalRoot,
}

/// The relations of `core.relational`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RelOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl RelOp {
    /// The name of the Python class.
    pub fn class_name(self) -> &'static str {
        match self {
            RelOp::Eq => "Eq",
            RelOp::Ne => "Ne",
            RelOp::Lt => "Lt",
            RelOp::Le => "Le",
            RelOp::Gt => "Gt",
            RelOp::Ge => "Ge",
        }
    }

    /// SymPy's class name (`Equality`, `StrictLessThan`, ...).
    pub fn sympy_name(self) -> &'static str {
        match self {
            RelOp::Eq => "Equality",
            RelOp::Ne => "Unequality",
            RelOp::Lt => "StrictLessThan",
            RelOp::Le => "LessThan",
            RelOp::Gt => "StrictGreaterThan",
            RelOp::Ge => "GreaterThan",
        }
    }

    /// The operator printed (`rel_op`).
    pub fn symbol(self) -> &'static str {
        match self {
            RelOp::Eq => "==",
            RelOp::Ne => "!=",
            RelOp::Lt => "<",
            RelOp::Le => "<=",
            RelOp::Gt => ">",
            RelOp::Ge => ">=",
        }
    }

    /// The relation with the sides exchanged (`_REVERSED`).
    pub fn reversed(self) -> RelOp {
        match self {
            RelOp::Lt => RelOp::Gt,
            RelOp::Gt => RelOp::Lt,
            RelOp::Le => RelOp::Ge,
            RelOp::Ge => RelOp::Le,
            other => other,
        }
    }

    /// The relation of the opposite meaning (`_NEGATED`).
    pub fn negated(self) -> RelOp {
        match self {
            RelOp::Eq => RelOp::Ne,
            RelOp::Ne => RelOp::Eq,
            RelOp::Lt => RelOp::Ge,
            RelOp::Ge => RelOp::Lt,
            RelOp::Le => RelOp::Gt,
            RelOp::Gt => RelOp::Le,
        }
    }
}

/// An undefined function (`UndefinedFunction`): its name, numbers of
/// arguments (any when `None`) and assumptions.
#[derive(Debug, Clone)]
pub struct UndefinedFunction {
    pub name: String,
    pub nargs: Option<Vec<usize>>,
    /// the assumptions as given
    pub assumptions: Vec<(super::assumptions::Predicate, bool)>,
    /// the assumptions with their consequences, which decide the equality
    /// as for the symbols (and in SymPy): `Function('g', real=True)` and
    /// `Function('g', real=True, finite=True)` are one function
    closed: super::assumptions::Facts,
}

impl PartialEq for UndefinedFunction {
    fn eq(&self, other: &UndefinedFunction) -> bool {
        self.name == other.name && self.closed == other.closed && self.nargs == other.nargs
    }
}

impl Eq for UndefinedFunction {}

impl std::hash::Hash for UndefinedFunction {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.name.hash(state);
        self.closed.hash(state);
        self.nargs.hash(state);
    }
}

impl UndefinedFunction {
    pub fn new(name: &str, nargs: Option<Vec<usize>>, assumptions: &[(super::assumptions::Predicate, bool)]) -> Self {
        let mut given: Vec<(super::assumptions::Predicate, bool)> = assumptions.to_vec();
        // Python's tuple(sorted(assumptions.items())): by the names
        given.sort_by(|a, b| a.0.name().cmp(b.0.name()));
        UndefinedFunction {
            name: name.to_string(),
            nargs: nargs.map(|mut n| {
                n.sort();
                n.dedup();
                n
            }),
            closed: super::assumptions::closure(&given),
            assumptions: given,
        }
    }

    /// The name in the `compare` order of the arguments: with the
    /// assumptions and the numbers of arguments when they were given, so
    /// that two functions which differ are not tied (`f(x) + g(x)` was not
    /// `g(x) + f(x)` for a `g` named `f` with `real=True`; `sort_name`).
    pub fn sort_name(&self) -> String {
        let mut facts: Vec<(&'static str, bool)> = self.closed.iter().map(|(p, v)| (p.name(), *v)).collect();
        facts.sort();
        let mut name: String = self.name.clone();
        for (p, v) in facts {
            name.push_str(&format!("\0{}={}", p, if v { "True" } else { "False" }));
        }
        if let Some(n) = &self.nargs {
            name.push_str(&format!("\0nargs={:?}", n));
        }
        name
    }

    /// The function applied to `args` (`f(*args)`); `Value` for a wrong
    /// number of arguments (Python's `TypeError`).
    pub fn apply(self: &Arc<Self>, args: Vec<Basic>) -> crate::error::PolyResult<Basic> {
        if let Some(n) = &self.nargs {
            if !n.contains(&args.len()) {
                return Err(crate::error::PolyError::Value(format!(
                    "{} takes {:?} arguments, {} given",
                    self.name,
                    n,
                    args.len()
                )));
            }
        }
        Ok(Basic::new(Head::Undefined(self.clone()), args))
    }
}

/// The functions of the core (Python's `DefinedFunction` subclasses).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Function {
    Exp,
    Log,
    LambertW,
    Re,
    Im,
    Conjugate,
    Sign,
    Abs,
    Sin,
    Cos,
    Tan,
    Cot,
    Sec,
    Csc,
    Sinc,
    Sinh,
    Cosh,
    Tanh,
    Coth,
    Sech,
    Csch,
    Asin,
    Acos,
    Atan,
    Acot,
    Asec,
    Acsc,
    Asinh,
    Acosh,
    Atanh,
    Acoth,
    Asech,
    Acsch,
    Arg,
    Atan2,
    ExpPolar,
    PolarLift,
    PeriodicArgument,
    PrincipalBranch,
    Max,
    Min,
    Floor,
    Ceiling,
    Frac,
    DiracDelta,
    Heaviside,
    Factorial,
    Binomial,
    RisingFactorial,
    FallingFactorial,
    Subfactorial,
    Factorial2,
    Gamma,
    LogGamma,
    PolyGamma,
    SingularityFunction,
    Ynm,
    Legendre,
    ChebyshevT,
    ChebyshevU,
    Hermite,
    Laguerre,
    AssocLaguerre,
    Jacobi,
    Gegenbauer,
    AssocLegendre,
    HermiteProb,
    AppellF1,
    /// `QPochhammer(a, q, k)`, the q-Pochhammer symbol (`concrete/qhyper.rs`).
    QPochhammer,
    /// `Coeff(p, x, n)`, the coefficient of a polynomial (`series/formal.rs`).
    Coeff,
    BesselJ,
    BesselY,
    BesselI,
    BesselK,
    Hankel1,
    Hankel2,
    BesselIs,
    BesselKs,
    AiryAis,
    AiryBis,
    SphericalJ,
    SphericalY,
    SphericalHankel1,
    SphericalHankel2,
    AiryAi,
    AiryBi,
    AiryAiPrime,
    AiryBiPrime,
    MarcumQ,
    HyperRepPower1,
    HyperRepPower2,
    HyperRepLog1,
    HyperRepAtanh,
    HyperRepAsin1,
    HyperRepAsin2,
    HyperRepSqrts1,
    HyperRepSqrts2,
    HyperRepLog2,
    HyperRepCosasin,
    HyperRepSinasin,
    EllipticK,
    EllipticF,
    EllipticE,
    EllipticPi,
    MathieuS,
    MathieuC,
    MathieuSPrime,
    MathieuCPrime,
    Znm,
    LowerGamma,
    UpperGamma,
    MultiGamma,
    DiGamma,
    TriGamma,
    Zeta,
    DirichletEta,
    PolyLog,
    LerchPhi,
    RiemannXi,
    Stieltjes,
    /// `Mod(p, q)` (`core.mod`).
    Mod,
    Rem,
    Transpose,
    Adjoint,
    KroneckerDelta,
    LeviCivita,
    Catalan,
    Fibonacci,
    Lucas,
    Harmonic,
    Bernoulli,
    Euler,
    Bell,
    Genocchi,
    Partition,
    Totient,
    ReducedTotient,
    DivisorSigma,
    UDivisorSigma,
    PrimeNu,
    PrimeOmega,
    Mobius,
    PrimePi,
    LegendreSymbol,
    JacobiSymbol,
    KroneckerSymbol,
    Tribonacci,
    Motzkin,
    Andre,
    Beta,
    BetaInc,
    BetaIncRegularized,
    Erf,
    Erfc,
    Erfi,
    Erfinv,
    Erfcinv,
    Erf2,
    Erf2inv,
    Expint,
    Ei,
    Si,
    Ci,
    Shi,
    Chi,
    LogIntegral,
    OffsetLogIntegral,
    FresnelS,
    FresnelC,
    /// SymPy's helper `_erfs(z) = (1 - erf(z))*exp(z**2)` (Gruntz).
    Erfs,
    /// SymPy's helper `_eis(z) = exp(-z)*Ei(z)` (Gruntz).
    Eis,
    /// The helpers `_lerchs`, `_uppergammas`, `_gammashift`, `_gammatail`, `_struvetail`,
    /// `_confluenttail` of the tractable forms (`functions/special/tractable.rs`).
    LerchTail,
    UpperGammaTail,
    IncompleteGammaShifted,
    IncompleteGammaTail,
    StruveTail,
    ConfluentTail,
    /// The Struve, Anger and Weber functions (`functions/special/struve.rs`).
    StruveH,
    StruveL,
    AngerJ,
    WeberE,
    /// The Lommel functions (`functions/special/lommel.rs`).
    LommelS1,
    LommelS2,
    /// The Kelvin functions `ber`, `bei`, `ker`, `kei` (`functions/special/kelvin.rs`).
    KelvinBer,
    KelvinBei,
    KelvinKer,
    KelvinKei,
    /// The Whittaker functions (`functions/special/whittaker.rs`).
    WhittakerM,
    WhittakerW,
    /// The parabolic cylinder functions (`functions/special/parabolic_cylinder.rs`).
    ParabolicCylinderD,
    ParabolicCylinderV,
    /// The Wright and the Mittag-Leffler function (`functions/special/foxh.rs`).
    WrightPhi,
    MittagLeffler,
}

impl Function {
    /// The printed name, SymPy's (`function_name`).
    pub fn name(self) -> &'static str {
        match self {
            Function::Exp => "exp",
            Function::Log => "log",
            Function::LambertW => "LambertW",
            Function::Re => "re",
            Function::Im => "im",
            Function::Conjugate => "conjugate",
            Function::Sign => "sign",
            Function::Abs => "Abs",
            Function::Sin => "sin",
            Function::Cos => "cos",
            Function::Tan => "tan",
            Function::Cot => "cot",
            Function::Sec => "sec",
            Function::Csc => "csc",
            Function::Sinc => "sinc",
            Function::Sinh => "sinh",
            Function::Cosh => "cosh",
            Function::Tanh => "tanh",
            Function::Coth => "coth",
            Function::Sech => "sech",
            Function::Csch => "csch",
            Function::Asin => "asin",
            Function::Acos => "acos",
            Function::Atan => "atan",
            Function::Acot => "acot",
            Function::Asec => "asec",
            Function::Acsc => "acsc",
            Function::Asinh => "asinh",
            Function::Acosh => "acosh",
            Function::Atanh => "atanh",
            Function::Acoth => "acoth",
            Function::Asech => "asech",
            Function::Acsch => "acsch",
            Function::Arg => "arg",
            Function::ExpPolar => "exp_polar",
            Function::PolarLift => "polar_lift",
            Function::PeriodicArgument => "periodic_argument",
            Function::PrincipalBranch => "principal_branch",
            Function::Atan2 => "atan2",
            Function::Max => "Max",
            Function::Min => "Min",
            Function::Floor => "floor",
            Function::Ceiling => "ceiling",
            Function::Frac => "frac",
            Function::DiracDelta => "DiracDelta",
            Function::Heaviside => "Heaviside",
            Function::Factorial => "factorial",
            Function::Binomial => "binomial",
            Function::RisingFactorial => "RisingFactorial",
            Function::FallingFactorial => "FallingFactorial",
            Function::Subfactorial => "subfactorial",
            Function::Factorial2 => "factorial2",
            Function::Gamma => "gamma",
            Function::LogGamma => "loggamma",
            Function::PolyGamma => "polygamma",
            Function::SingularityFunction => "SingularityFunction",
            Function::Ynm => "Ynm",
            Function::Legendre => "legendre",
            Function::ChebyshevT => "chebyshevt",
            Function::ChebyshevU => "chebyshevu",
            Function::Hermite => "hermite",
            Function::Laguerre => "laguerre",
            Function::AssocLaguerre => "assoc_laguerre",
            Function::Jacobi => "jacobi",
            Function::Gegenbauer => "gegenbauer",
            Function::AssocLegendre => "assoc_legendre",
            Function::HermiteProb => "hermite_prob",
            Function::AppellF1 => "appellf1",
            Function::QPochhammer => "QPochhammer",
            Function::Coeff => "Coeff",
            Function::BesselJ => "besselj",
            Function::BesselY => "bessely",
            Function::BesselI => "besseli",
            Function::BesselK => "besselk",
            Function::Hankel1 => "hankel1",
            Function::Hankel2 => "hankel2",
            Function::BesselIs => "_besseli",
            Function::Erfs => "_erfs",
            Function::Eis => "_eis",
            Function::LerchTail => "_lerchs",
            Function::UpperGammaTail => "_uppergammas",
            Function::IncompleteGammaShifted => "_gammashift",
            Function::IncompleteGammaTail => "_gammatail",
            Function::StruveTail => "_struvetail",
            Function::ConfluentTail => "_confluenttail",
            Function::AiryAis => "_airyais",
            Function::AiryBis => "_airybis",
            Function::BesselKs => "_besselk",
            Function::SphericalJ => "jn",
            Function::SphericalY => "yn",
            Function::SphericalHankel1 => "hn1",
            Function::SphericalHankel2 => "hn2",
            Function::AiryAi => "airyai",
            Function::AiryBi => "airybi",
            Function::AiryAiPrime => "airyaiprime",
            Function::AiryBiPrime => "airybiprime",
            Function::MarcumQ => "marcumq",
            Function::HyperRepPower1 => "HyperRep_power1",
            Function::HyperRepPower2 => "HyperRep_power2",
            Function::HyperRepLog1 => "HyperRep_log1",
            Function::HyperRepAtanh => "HyperRep_atanh",
            Function::HyperRepAsin1 => "HyperRep_asin1",
            Function::HyperRepAsin2 => "HyperRep_asin2",
            Function::HyperRepSqrts1 => "HyperRep_sqrts1",
            Function::HyperRepSqrts2 => "HyperRep_sqrts2",
            Function::HyperRepLog2 => "HyperRep_log2",
            Function::HyperRepCosasin => "HyperRep_cosasin",
            Function::HyperRepSinasin => "HyperRep_sinasin",
            Function::EllipticK => "elliptic_k",
            Function::EllipticF => "elliptic_f",
            Function::EllipticE => "elliptic_e",
            Function::EllipticPi => "elliptic_pi",
            Function::MathieuS => "mathieus",
            Function::MathieuC => "mathieuc",
            Function::MathieuSPrime => "mathieusprime",
            Function::MathieuCPrime => "mathieucprime",
            Function::Znm => "Znm",
            Function::LowerGamma => "lowergamma",
            Function::UpperGamma => "uppergamma",
            Function::MultiGamma => "multigamma",
            Function::DiGamma => "digamma",
            Function::TriGamma => "trigamma",
            Function::Zeta => "zeta",
            Function::DirichletEta => "dirichlet_eta",
            Function::PolyLog => "polylog",
            Function::LerchPhi => "lerchphi",
            Function::RiemannXi => "riemann_xi",
            Function::Stieltjes => "stieltjes",
            Function::Mod => "Mod",
            Function::Rem => "Rem",
            Function::Transpose => "transpose",
            Function::Adjoint => "adjoint",
            Function::KroneckerDelta => "KroneckerDelta",
            Function::LeviCivita => "LeviCivita",
            Function::Catalan => "catalan",
            Function::Fibonacci => "fibonacci",
            Function::Lucas => "lucas",
            Function::Harmonic => "harmonic",
            Function::Bernoulli => "bernoulli",
            Function::Euler => "euler",
            Function::Bell => "bell",
            Function::Genocchi => "genocchi",
            Function::Partition => "partition",
            Function::Totient => "totient",
            Function::ReducedTotient => "reduced_totient",
            Function::DivisorSigma => "divisor_sigma",
            Function::UDivisorSigma => "udivisor_sigma",
            Function::PrimeNu => "primenu",
            Function::PrimeOmega => "primeomega",
            Function::Mobius => "mobius",
            Function::PrimePi => "primepi",
            Function::LegendreSymbol => "legendre_symbol",
            Function::JacobiSymbol => "jacobi_symbol",
            Function::KroneckerSymbol => "kronecker_symbol",
            Function::Tribonacci => "tribonacci",
            Function::Motzkin => "motzkin",
            Function::Andre => "andre",
            Function::Beta => "beta",
            Function::BetaInc => "betainc",
            Function::BetaIncRegularized => "betainc_regularized",
            Function::Erf => "erf",
            Function::Erfc => "erfc",
            Function::Erfi => "erfi",
            Function::Erfinv => "erfinv",
            Function::Erfcinv => "erfcinv",
            Function::Erf2 => "erf2",
            Function::Erf2inv => "erf2inv",
            Function::Expint => "expint",
            Function::Ei => "Ei",
            Function::Si => "Si",
            Function::Ci => "Ci",
            Function::Shi => "Shi",
            Function::Chi => "Chi",
            Function::LogIntegral => "li",
            Function::OffsetLogIntegral => "Li",
            Function::FresnelS => "fresnels",
            Function::FresnelC => "fresnelc",
            Function::StruveH => "struveh",
            Function::StruveL => "struvel",
            Function::AngerJ => "angerj",
            Function::WeberE => "webere",
            Function::LommelS1 => "lommels1",
            Function::LommelS2 => "lommels2",
            Function::KelvinBer => "ber",
            Function::KelvinBei => "bei",
            Function::KelvinKer => "ker",
            Function::KelvinKei => "kei",
            Function::WhittakerM => "whitm",
            Function::WhittakerW => "whitw",
            Function::ParabolicCylinderD => "pcfd",
            Function::ParabolicCylinderV => "pcfv",
            Function::WrightPhi => "wright_phi",
            Function::MittagLeffler => "mittag_leffler",
        }
    }

    /// The name of the Python class.
    pub fn class_name(self) -> &'static str {
        match self {
            Function::Exp => "Exp",
            Function::Log => "Log",
            Function::LambertW => "LambertW",
            Function::Re => "Re",
            Function::Im => "Im",
            Function::Conjugate => "Conjugate",
            Function::Sign => "Sign",
            Function::Abs => "Abs",
            Function::Sin => "Sin",
            Function::Cos => "Cos",
            Function::Tan => "Tan",
            Function::Cot => "Cot",
            Function::Sec => "Sec",
            Function::Csc => "Csc",
            Function::Sinc => "Sinc",
            Function::Sinh => "Sinh",
            Function::Cosh => "Cosh",
            Function::Tanh => "Tanh",
            Function::Coth => "Coth",
            Function::Sech => "Sech",
            Function::Csch => "Csch",
            Function::Asin => "Asin",
            Function::Acos => "Acos",
            Function::Atan => "Atan",
            Function::Acot => "Acot",
            Function::Asec => "Asec",
            Function::Acsc => "Acsc",
            Function::Asinh => "Asinh",
            Function::Acosh => "Acosh",
            Function::Atanh => "Atanh",
            Function::Acoth => "Acoth",
            Function::Asech => "Asech",
            Function::Acsch => "Acsch",
            Function::Arg => "Arg",
            Function::ExpPolar => "ExpPolar",
            Function::PolarLift => "PolarLift",
            Function::PeriodicArgument => "PeriodicArgument",
            Function::PrincipalBranch => "PrincipalBranch",
            Function::Atan2 => "Atan2",
            Function::Max => "Max",
            Function::Min => "Min",
            Function::Floor => "Floor",
            Function::Ceiling => "Ceiling",
            Function::Frac => "Frac",
            Function::DiracDelta => "DiracDelta",
            Function::Heaviside => "Heaviside",
            Function::Factorial => "Factorial",
            Function::Binomial => "Binomial",
            Function::RisingFactorial => "RisingFactorial",
            Function::FallingFactorial => "FallingFactorial",
            Function::Subfactorial => "Subfactorial",
            Function::Factorial2 => "Factorial2",
            Function::Gamma => "Gamma",
            Function::LogGamma => "LogGamma",
            Function::PolyGamma => "PolyGamma",
            Function::SingularityFunction => "SingularityFunctionNode",
            Function::Ynm => "YnmNode",
            Function::Legendre => "Legendre",
            Function::ChebyshevT => "ChebyshevT",
            Function::ChebyshevU => "ChebyshevU",
            Function::Hermite => "Hermite",
            Function::Laguerre => "Laguerre",
            Function::AssocLaguerre => "AssocLaguerre",
            Function::Jacobi => "Jacobi",
            Function::Gegenbauer => "Gegenbauer",
            Function::AssocLegendre => "AssocLegendre",
            Function::HermiteProb => "HermiteProb",
            Function::AppellF1 => "AppellF1",
            Function::QPochhammer => "QPochhammer",
            Function::Coeff => "Coeff",
            Function::BesselJ => "BesselJ",
            Function::BesselY => "BesselY",
            Function::BesselI => "BesselI",
            Function::BesselK => "BesselK",
            Function::Hankel1 => "Hankel1",
            Function::Hankel2 => "Hankel2",
            Function::BesselIs => "BesselIs",
            Function::Erfs => "Erfs",
            Function::Eis => "Eis",
            Function::LerchTail => "LerchTail",
            Function::UpperGammaTail => "UpperGammaTail",
            Function::IncompleteGammaShifted => "IncompleteGammaShifted",
            Function::IncompleteGammaTail => "IncompleteGammaTail",
            Function::StruveTail => "StruveTail",
            Function::ConfluentTail => "ConfluentTail",
            Function::AiryAis => "AiryAis",
            Function::AiryBis => "AiryBis",
            Function::BesselKs => "BesselKs",
            Function::SphericalJ => "SphericalJ",
            Function::SphericalY => "SphericalY",
            Function::SphericalHankel1 => "SphericalHankel1",
            Function::SphericalHankel2 => "SphericalHankel2",
            Function::AiryAi => "AiryAi",
            Function::AiryBi => "AiryBi",
            Function::AiryAiPrime => "AiryAiPrime",
            Function::AiryBiPrime => "AiryBiPrime",
            Function::MarcumQ => "MarcumQ",
            Function::HyperRepPower1 => "HyperRep_power1",
            Function::HyperRepPower2 => "HyperRep_power2",
            Function::HyperRepLog1 => "HyperRep_log1",
            Function::HyperRepAtanh => "HyperRep_atanh",
            Function::HyperRepAsin1 => "HyperRep_asin1",
            Function::HyperRepAsin2 => "HyperRep_asin2",
            Function::HyperRepSqrts1 => "HyperRep_sqrts1",
            Function::HyperRepSqrts2 => "HyperRep_sqrts2",
            Function::HyperRepLog2 => "HyperRep_log2",
            Function::HyperRepCosasin => "HyperRep_cosasin",
            Function::HyperRepSinasin => "HyperRep_sinasin",
            Function::EllipticK => "EllipticK",
            Function::EllipticF => "EllipticF",
            Function::EllipticE => "EllipticE",
            Function::EllipticPi => "EllipticPi",
            Function::MathieuS => "MathieuS",
            Function::MathieuC => "MathieuC",
            Function::MathieuSPrime => "MathieuSPrime",
            Function::MathieuCPrime => "MathieuCPrime",
            Function::Znm => "ZnmNode",
            Function::LowerGamma => "LowerGamma",
            Function::UpperGamma => "UpperGamma",
            Function::MultiGamma => "MultiGamma",
            Function::DiGamma => "DiGamma",
            Function::TriGamma => "TriGamma",
            Function::Zeta => "Zeta",
            Function::DirichletEta => "DirichletEta",
            Function::PolyLog => "PolyLog",
            Function::LerchPhi => "LerchPhi",
            Function::RiemannXi => "RiemannXi",
            Function::Stieltjes => "Stieltjes",
            Function::Rem => "Rem",
            Function::Transpose => "Transpose",
            Function::Adjoint => "Adjoint",
            Function::Mod => "Mod",
            Function::KroneckerDelta => "KroneckerDeltaNode",
            Function::LeviCivita => "LeviCivitaNode",
            Function::Catalan => "Catalan",
            Function::Fibonacci => "Fibonacci",
            Function::Lucas => "Lucas",
            Function::Harmonic => "Harmonic",
            Function::Bernoulli => "Bernoulli",
            Function::Euler => "Euler",
            Function::Bell => "Bell",
            Function::Genocchi => "Genocchi",
            Function::Partition => "Partition",
            Function::Totient => "Totient",
            Function::ReducedTotient => "ReducedTotient",
            Function::DivisorSigma => "DivisorSigma",
            Function::UDivisorSigma => "UDivisorSigma",
            Function::PrimeNu => "PrimeNu",
            Function::PrimeOmega => "PrimeOmega",
            Function::Mobius => "Mobius",
            Function::PrimePi => "PrimePi",
            Function::LegendreSymbol => "LegendreSymbol",
            Function::JacobiSymbol => "JacobiSymbol",
            Function::KroneckerSymbol => "KroneckerSymbol",
            Function::Tribonacci => "Tribonacci",
            Function::Motzkin => "Motzkin",
            Function::Andre => "Andre",
            Function::Beta => "Beta",
            Function::BetaInc => "BetaInc",
            Function::BetaIncRegularized => "BetaIncRegularized",
            Function::Erf => "Erf",
            Function::Erfc => "Erfc",
            Function::Erfi => "Erfi",
            Function::Erfinv => "Erfinv",
            Function::Erfcinv => "Erfcinv",
            Function::Erf2 => "Erf2",
            Function::Erf2inv => "Erf2inv",
            Function::Expint => "Expint",
            Function::Ei => "EiNode",
            Function::Si => "SiNode",
            Function::Ci => "CiNode",
            Function::Shi => "ShiNode",
            Function::Chi => "ChiNode",
            Function::LogIntegral => "LiNode",
            Function::OffsetLogIntegral => "OffsetLiNode",
            Function::FresnelS => "FresnelS",
            Function::FresnelC => "FresnelC",
            Function::StruveH => "StruveH",
            Function::StruveL => "StruveL",
            Function::AngerJ => "AngerJ",
            Function::WeberE => "WeberE",
            Function::LommelS1 => "LommelS1",
            Function::LommelS2 => "LommelS2",
            Function::KelvinBer => "KelvinBer",
            Function::KelvinBei => "KelvinBei",
            Function::KelvinKer => "KelvinKer",
            Function::KelvinKei => "KelvinKei",
            Function::WhittakerM => "WhittakerM",
            Function::WhittakerW => "WhittakerW",
            Function::ParabolicCylinderD => "ParabolicCylinderD",
            Function::ParabolicCylinderV => "ParabolicCylinderV",
            Function::WrightPhi => "WrightPhi",
            Function::MittagLeffler => "MittagLeffler",
        }
    }

    /// The rank of the function in the sort key (`_FUNCTION_RANKS`).
    pub fn rank(self) -> i64 {
        match self {
            Function::Exp => 10,
            Function::Log => 11,
            Function::Conjugate => 40,
            Function::Re => 41,
            Function::Im => 42,
            Function::Arg => 43,
            Function::Atan2 | Function::Max | Function::Min | Function::LambertW => 10000,
            Function::ExpPolar | Function::PolarLift | Function::PeriodicArgument | Function::PrincipalBranch => 10000,
            Function::Floor | Function::Ceiling | Function::Frac => 10000,
            Function::DiracDelta | Function::Heaviside => 10000,
            Function::QPochhammer | Function::Coeff => 10000,
            Function::Factorial
            | Function::Binomial
            | Function::RisingFactorial
            | Function::FallingFactorial
            | Function::Subfactorial
            | Function::Factorial2 => 10000,
            Function::Zeta
            | Function::DirichletEta
            | Function::PolyLog
            | Function::LerchPhi
            | Function::RiemannXi
            | Function::Stieltjes
            | Function::Mod
            | Function::Rem
            | Function::Transpose
            | Function::Adjoint
            | Function::KroneckerDelta
            | Function::LeviCivita
            | Function::Catalan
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
            | Function::Andre
            | Function::Beta
            | Function::BetaInc
            | Function::BetaIncRegularized
            | Function::Erf
            | Function::Erfc
            | Function::Erfi
            | Function::Erfinv
            | Function::Erfcinv
            | Function::Erf2
            | Function::Erf2inv
            | Function::Expint
            | Function::Ei
            | Function::Si
            | Function::Ci
            | Function::Shi
            | Function::Chi
            | Function::LogIntegral
            | Function::OffsetLogIntegral
            | Function::FresnelS
            | Function::FresnelC
            | Function::Gamma
            | Function::LogGamma
            | Function::PolyGamma
            | Function::SingularityFunction
            | Function::Ynm
            | Function::Legendre
            | Function::ChebyshevT
            | Function::ChebyshevU
            | Function::Hermite
            | Function::Laguerre
            | Function::AssocLaguerre
            | Function::Jacobi
            | Function::Gegenbauer
            | Function::AssocLegendre
            | Function::HermiteProb
            | Function::AppellF1
            | Function::BesselJ
            | Function::BesselY
            | Function::BesselI
            | Function::BesselK
            | Function::Hankel1
            | Function::Hankel2
            | Function::BesselIs
            | Function::BesselKs
            | Function::Erfs
            | Function::Eis
            | Function::LerchTail
            | Function::UpperGammaTail
            | Function::IncompleteGammaShifted
            | Function::IncompleteGammaTail
            | Function::StruveTail
            | Function::ConfluentTail
            | Function::AiryAis
            | Function::AiryBis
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
            | Function::HyperRepSinasin
            | Function::EllipticK
            | Function::EllipticF
            | Function::EllipticE
            | Function::EllipticPi
            | Function::MathieuS
            | Function::MathieuC
            | Function::MathieuSPrime
            | Function::MathieuCPrime
            | Function::Znm
            | Function::LowerGamma
            | Function::UpperGamma
            | Function::MultiGamma
            | Function::DiGamma
            | Function::TriGamma => 10000,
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
            | Function::MittagLeffler => 10000,
            Function::Sin => 20,
            Function::Cos => 21,
            Function::Tan => 22,
            Function::Cot => 23,
            Function::Sinh => 30,
            Function::Cosh => 31,
            Function::Tanh => 32,
            Function::Coth => 33,
            Function::Sign
            | Function::Abs
            | Function::Sec
            | Function::Csc
            | Function::Sinc
            | Function::Sech
            | Function::Csch => 10000,
            Function::Asin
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
            | Function::Acsch => 10000,
        }
    }
}

/// The data of a `WildFunction`: its name and the accepted numbers of
/// arguments (`None`: any).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WildFunctionData {
    pub name: String,
    pub nargs: Option<Vec<usize>>,
}

impl WildFunctionData {
    pub fn new(name: &str, nargs: Option<Vec<usize>>) -> WildFunctionData {
        let nargs: Option<Vec<usize>> = nargs.map(|mut n| {
            n.sort_unstable();
            n.dedup();
            n
        });
        WildFunctionData {
            name: name.to_string(),
            nargs,
        }
    }

    /// Whether an application with `count` arguments may be matched (`accepts`).
    pub fn accepts(&self, count: usize) -> bool {
        match &self.nargs {
            None => true,
            Some(n) => n.contains(&count),
        }
    }
}

/// The classes of `sympy_extras.series` which are nodes of the core; the
/// rules of these nodes are in [`crate::series::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SeriesClass {
    /// The sequence without terms.
    EmptySequence,
    /// `SeqFormula(formula, (variable, start, stop))`.
    SeqFormula,
    /// `SeqPer(periodical, (variable, start, stop))`.
    SeqPer,
    /// `RecursiveSeq(recurrence, y(n), n, initial, start)`.
    RecursiveSeq,
    SeqAdd,
    SeqMul,
    /// `FourierSeries(function, limits, (a0, an, bn))`.
    FourierSeries,
    FiniteFourierSeries,
    /// `FormalPowerSeries(function, x, x0, dir, (ak, xk, ind))`.
    FormalPowerSeries,
    FormalPowerSeriesProduct,
    FormalPowerSeriesCompose,
    FormalPowerSeriesInverse,
}

impl SeriesClass {
    /// The name of the Python class.
    pub fn name(self) -> &'static str {
        match self {
            SeriesClass::EmptySequence => "EmptySequence",
            SeriesClass::SeqFormula => "SeqFormula",
            SeriesClass::SeqPer => "SeqPer",
            SeriesClass::RecursiveSeq => "RecursiveSeq",
            SeriesClass::SeqAdd => "SeqAdd",
            SeriesClass::SeqMul => "SeqMul",
            SeriesClass::FourierSeries => "FourierSeries",
            SeriesClass::FiniteFourierSeries => "FiniteFourierSeries",
            SeriesClass::FormalPowerSeries => "FormalPowerSeries",
            SeriesClass::FormalPowerSeriesProduct => "FormalPowerSeriesProduct",
            SeriesClass::FormalPowerSeriesCompose => "FormalPowerSeriesCompose",
            SeriesClass::FormalPowerSeriesInverse => "FormalPowerSeriesInverse",
        }
    }

    /// The class of a name.
    pub fn from_name(name: &str) -> Option<SeriesClass> {
        [
            SeriesClass::EmptySequence,
            SeriesClass::SeqFormula,
            SeriesClass::SeqPer,
            SeriesClass::RecursiveSeq,
            SeriesClass::SeqAdd,
            SeriesClass::SeqMul,
            SeriesClass::FourierSeries,
            SeriesClass::FiniteFourierSeries,
            SeriesClass::FormalPowerSeries,
            SeriesClass::FormalPowerSeriesProduct,
            SeriesClass::FormalPowerSeriesCompose,
            SeriesClass::FormalPowerSeriesInverse,
        ]
        .into_iter()
        .find(|c| c.name() == name)
    }

    /// Whether it is a sequence (`SeqBase`).
    pub fn is_sequence(self) -> bool {
        matches!(
            self,
            SeriesClass::EmptySequence
                | SeriesClass::SeqFormula
                | SeriesClass::SeqPer
                | SeriesClass::RecursiveSeq
                | SeriesClass::SeqAdd
                | SeriesClass::SeqMul
        )
    }

    /// Whether it is an expression (`SeriesBase`, an `Expr`).
    pub fn is_expr(self) -> bool {
        !self.is_sequence()
    }
}

impl Head {
    /// The name of the Python class (`type(e).__name__`).
    pub fn class_name(&self) -> &'static str {
        match self {
            Head::Rational {
                integer_class: true, ..
            } => "Integer",
            Head::Rational {
                integer_class: false, ..
            } => "Rational",
            Head::Float { .. } => "Float",
            Head::WildFunction(_) => "WildFunction",
            Head::Infinity => "Infinity",
            Head::NegativeInfinity => "NegativeInfinity",
            Head::ComplexInfinity => "ComplexInfinity",
            Head::NaN => "NaN",
            Head::Pi => "Pi",
            Head::Exp1 => "Exp1",
            Head::EulerGamma => "EulerGammaType",
            Head::Catalan => "CatalanType",
            Head::GoldenRatio => "GoldenRatioType",
            Head::TribonacciConstant => "TribonacciConstantType",
            Head::ImaginaryUnit => "ImaginaryUnit",
            Head::Symbol(_) => "Symbol",
            Head::Dummy(_, _) => "Dummy",
            Head::Wild(_) => "Wild",
            Head::Add => "Add",
            Head::Mul => "Mul",
            Head::Pow => "Pow",
            Head::Function(f) => f.class_name(),
            Head::Undefined(_) => "AppliedUndef",
            Head::Tuple => "Tuple",
            Head::Dict => "Dict",
            Head::Lambda => "Lambda",
            Head::AlgebraicNumber => "AlgebraicNumber",
            Head::Derivative => "Derivative",
            Head::Subs => "Subs",
            Head::IndexedRoot => "IndexedRoot",
            Head::RootSum => "RootSum",
            Head::Order => "Order",
            Head::Limit => "Limit",
            Head::Sum => "Sum",
            Head::Integral => "Integral",
            Head::NonElementaryIntegral => "NonElementaryIntegral",
            Head::IntegralByRanges => "IntegralByRanges",
            Head::Product => "Product",
            Head::TranscendentalRoot => "TranscendentalRoot",
            Head::BooleanTrue => "BooleanTrue",
            Head::BooleanFalse => "BooleanFalse",
            Head::And => "And",
            Head::Or => "Or",
            Head::Not => "Not",
            Head::Xor => "Xor",
            Head::Implies => "Implies",
            Head::Equivalent => "Equivalent",
            Head::Ite => "ITE",
            Head::Relational(op) => op.class_name(),
            Head::EmptySet => "EmptySetClass",
            Head::UniversalSet => "UniversalSetClass",
            Head::Reals => "RealsClass",
            Head::Interval => "Interval",
            Head::FiniteSet => "FiniteSet",
            Head::Union => "Union",
            Head::Intersection => "Intersection",
            Head::Complement => "Complement",
            Head::Contains => "Contains",
            Head::ProductSet => "ProductSet",
            Head::PointSet => "PointSet",
            Head::ConditionSet => "ConditionSet",
            Head::AccumBounds => "AccumBounds",
            Head::Piecewise => "Piecewise",
            Head::ExprCondPair => "ExprCondPair",
            Head::Hyper => "Hyper",
            Head::MeijerG => "MeijerG",
            Head::FoxH => "FoxH",
            Head::ForAll => "ForAll",
            Head::SetOfSets => "SetOfSets",
            Head::ComplexRootOf(_) => "ComplexRootOf",
            Head::Naturals => "NaturalsClass",
            Head::Naturals0 => "Naturals0Class",
            Head::Integers => "IntegersClass",
            Head::Rationals => "RationalsClass",
            Head::Complexes => "ComplexesClass",
            Head::ImageSet => "ImageSet",
            Head::PowerSet => "PowerSet",
            Head::Exists => "Exists",
            Head::Predicate(_) => "Predicate",
            Head::AppliedPredicate => "AppliedPredicate",
            Head::Series(c) => c.name(),
        }
    }

    /// The name of the class in SymPy's `compare` order (`_compare_name`).
    fn compare_name(&self) -> &'static str {
        match self {
            Head::Rational { value, .. } => {
                if value.is_int() {
                    if value.is_zero() {
                        "Zero"
                    } else if value.is_one() {
                        "One"
                    } else if *value == -Rat::ONE {
                        "NegativeOne"
                    } else {
                        "Integer"
                    }
                } else if *value == rat(1, 2) {
                    "Half"
                } else {
                    "Rational"
                }
            }
            Head::EulerGamma => "EulerGamma",
            Head::Catalan => "Catalan",
            Head::GoldenRatio => "GoldenRatio",
            Head::TribonacciConstant => "TribonacciConstant",
            Head::Function(f) => f.name(),
            Head::Relational(op) => op.sympy_name(),
            Head::Hyper => "hyper",
            Head::MeijerG => "meijerg",
            Head::FoxH => "foxh",
            Head::Undefined(u) => {
                // the compare name is the function's name, a String: leaked
                // once per distinct name so that the key stays 'static
                intern(&u.sort_name())
            }
            Head::Predicate(p) => intern(&crate::core::assume::class_name_of(&p.name)),
            other => other.class_name(),
        }
    }

    /// Whether the class is an atom (no arguments).
    pub fn is_atom(&self) -> bool {
        !matches!(
            self,
            Head::Add
                | Head::Mul
                | Head::Pow
                | Head::Function(_)
                | Head::Undefined(_)
                | Head::Tuple
                | Head::Dict
                | Head::Lambda
                | Head::AlgebraicNumber
                | Head::Derivative
                | Head::Subs
                | Head::IndexedRoot
                | Head::RootSum
                | Head::Order
                | Head::Limit
                | Head::Sum
                | Head::Product
                | Head::Integral
                | Head::NonElementaryIntegral
                | Head::IntegralByRanges
                | Head::TranscendentalRoot
                | Head::And
                | Head::Or
                | Head::Not
                | Head::Xor
                | Head::Implies
                | Head::Equivalent
                | Head::Ite
                | Head::Relational(_)
                | Head::Interval
                | Head::FiniteSet
                | Head::Union
                | Head::Intersection
                | Head::Complement
                | Head::Contains
                | Head::ProductSet
                | Head::PointSet
                | Head::ConditionSet
                | Head::AccumBounds
                | Head::Piecewise
                | Head::ExprCondPair
                | Head::Hyper
                | Head::MeijerG
                | Head::FoxH
                | Head::ForAll
                | Head::Exists
                | Head::SetOfSets
                | Head::PowerSet
                | Head::Series(_)
                | Head::AppliedPredicate
                | Head::ComplexRootOf(_)
                | Head::ImageSet
        )
    }

    /// Whether two nodes are equal for the same set of arguments in any
    /// order (`LatticeOp`, and the hashable content of `Xor` and
    /// `Equivalent`).
    pub fn args_are_a_set(&self) -> bool {
        matches!(self, Head::And | Head::Or | Head::Xor | Head::Equivalent)
    }

    /// Whether the two heads are the same function or class (Python's
    /// `a.func == b.func` on the nodes).
    pub fn same_head(&self, other: &Head) -> bool {
        self.same(other)
    }

    fn same(&self, other: &Head) -> bool {
        match (self, other) {
            // a Rational equals the Integer of the same value
            (Head::Rational { value: a, .. }, Head::Rational { value: b, .. }) => a == b,
            // the precision is not compared (SymPy's Float.__eq__)
            (Head::Float { value: a, .. }, Head::Float { value: b, .. }) => a == b,
            (Head::Symbol(a), Head::Symbol(b)) => a.name == b.name && a.assumptions == b.assumptions,
            (Head::Dummy(a, i), Head::Dummy(b, j)) => i == j && a.name == b.name,
            (Head::Wild(a), Head::Wild(b)) => a.same(b),
            (Head::WildFunction(a), Head::WildFunction(b)) => a == b,
            (Head::Function(a), Head::Function(b)) => a == b,
            (Head::Series(a), Head::Series(b)) => a == b,
            (Head::Undefined(a), Head::Undefined(b)) => a == b,
            (Head::Relational(a), Head::Relational(b)) => a == b,
            (Head::Predicate(a), Head::Predicate(b)) => a == b,
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }

    fn hash_into<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Head::Relational(op) => op.hash(state),
            Head::Predicate(p) => p.hash(state),
            Head::Rational { value, .. } | Head::Float { value, .. } => {
                value.numerator().hash(state);
                value.denominator().hash(state);
            }
            Head::Symbol(s) => {
                s.name.hash(state);
                s.assumptions.hash(state);
            }
            Head::Dummy(s, index) => {
                s.name.hash(state);
                index.hash(state);
            }
            Head::WildFunction(w) => w.hash(state),
            Head::Wild(w) => {
                w.symbol.name.hash(state);
                w.symbol.assumptions.hash(state);
            }
            Head::Function(f) => f.hash(state),
            Head::Series(c) => c.hash(state),
            Head::Undefined(u) => u.hash(state),
            _ => {}
        }
    }
}

/// An expression written with the assumptions of its symbols, for the
/// `compare` key of a `Wild` (the place of Python's `srepr`).
fn shown_exactly(e: &Basic) -> String {
    let named = |class: &str, s: &super::symbol::SymbolData| -> String {
        let given: String = s
            .given
            .iter()
            .map(|(p, v)| format!(", {}={}", p.name(), if *v { "True" } else { "False" }))
            .collect();
        format!("{}('{}'{})", class, s.name, given)
    };
    match e.head() {
        Head::Symbol(s) => named("Symbol", s),
        Head::Dummy(s, index) => format!("{}#{}", named("Dummy", s), index),
        _ if e.args().is_empty() => format!("{}({})", e.class_name(), e),
        _ => {
            let args: Vec<String> = e.args().iter().map(shown_exactly).collect();
            format!("{}({})", e.class_name(), args.join(", "))
        }
    }
}

/// A `'static` copy of a name (the names of the undefined functions in
/// the `compare` keys), interned.
fn intern(name: &str) -> &'static str {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut names = NAMES
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .expect("the name table");
    if let Some(found) = names.get(name) {
        return found;
    }
    let leaked: &'static str = Box::leak(name.to_string().into_boxed_str());
    names.insert(leaked);
    leaked
}

/// A node: its head and its arguments, with the hash and the `compare` key
/// computed once.
pub struct Node {
    head: Head,
    args: Vec<Basic>,
    hash: u64,
    compare_key: OnceLock<CompareKey>,
    /// (Python's `_sort_key_cache`)
    sort_key: OnceLock<SortKey>,
    facts: OnceLock<Facts>,
    /// the facts of the structure of a numerical function whose sign has
    /// not been looked for yet (Python's `_facts_cache` marked with
    /// `NUMERIC_PENDING`)
    pending_facts: OnceLock<Facts>,
}

/// A shared immutable node of the expression tree (Python's `Basic`).
#[derive(Clone)]
pub struct Basic(Arc<Node>);

/// The expression of `Subs(expr, Tuple(variables), Tuple(points))` with the
/// bound variables renamed `_0`, `_1`, ... by their position (with their
/// given assumptions; more underscores when the expression has another
/// symbol of such a name), and the points (`_canonical_body`,
/// `Subs._hashable_content`): `Subs(f(x), x, 1) == Subs(f(y), y, 1)`.
fn subs_canonical(args: &[Basic]) -> (Basic, Basic) {
    let (expr, variables) = (&args[0], args[1].args());
    let given = |v: &Basic| -> Vec<(crate::core::assumptions::Predicate, bool)> {
        match v.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.given.clone(),
            Head::Wild(w) => w.symbol.given.clone(),
            _ => Vec::new(),
        }
    };
    let name = |v: &Basic| -> Option<String> {
        match v.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => Some(d.name.clone()),
            Head::Wild(w) => Some(w.symbol.name.clone()),
            _ => None,
        }
    };
    let taken: std::collections::HashSet<String> = expr
        .preorder()
        .iter()
        .filter(|s| s.is_symbol() && !variables.contains(s))
        .filter_map(name)
        .collect();
    let mut prefix: String = "_".to_string();
    while (0..variables.len()).any(|i| taken.contains(&format!("{}{}", prefix, i))) {
        prefix.push('_');
    }
    let mut renaming: HashMap<Basic, Basic> = HashMap::new();
    for (i, v) in variables.iter().enumerate() {
        if !renaming.contains_key(v) {
            let renamed: Basic = crate::core::Symbol::new(&format!("{}{}", prefix, i), &given(v)).0;
            renaming.insert(v.clone(), renamed);
        }
    }
    (expr.xreplace(&renaming), args[2].clone())
}

impl Basic {
    /// The node of `head` with `args`, unevaluated.
    pub fn new(head: Head, args: Vec<Basic>) -> Basic {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        head.hash_into(&mut hasher);
        if let Head::ComplexRootOf(data) = &head {
            // the variable is bound: the polynomial is its coefficients
            for c in &data.coefficients {
                c.numerator().hash(&mut hasher);
                c.denominator().hash(&mut hasher);
            }
            for c in &data.ground {
                c.0.hash.hash(&mut hasher);
            }
            if let Some(k) = args.get(1) {
                k.0.hash.hash(&mut hasher);
            }
        } else if matches!(head, Head::Subs) && args.len() == 3 {
            // the bound variables are renamed by position (Subs._hashable_content)
            let (body, point) = subs_canonical(&args);
            body.0.hash.hash(&mut hasher);
            point.0.hash.hash(&mut hasher);
        } else if head.args_are_a_set() {
            // And, Or, Xor, Equivalent: equal for the same set of arguments
            let mut hashes: Vec<u64> = args.iter().map(|a| a.0.hash).collect();
            hashes.sort_unstable();
            hashes.dedup();
            hashes.hash(&mut hasher);
        } else {
            for a in &args {
                a.0.hash.hash(&mut hasher);
            }
        }
        let mut hash: u64 = hasher.finish();
        if matches!(head, Head::Reals) {
            // Reals equals Interval(-oo, oo, True, True), with its hash
            hash = crate::sets::sets::whole_line().0.hash;
        }
        Basic(Arc::new(Node {
            head,
            args,
            hash,
            compare_key: OnceLock::new(),
            sort_key: OnceLock::new(),
            facts: OnceLock::new(),
            pending_facts: OnceLock::new(),
        }))
    }

    /// An atom.
    pub fn atom(head: Head) -> Basic {
        Basic::new(head, Vec::new())
    }

    pub fn head(&self) -> &Head {
        &self.0.head
    }

    /// The arguments.
    pub fn args(&self) -> &[Basic] {
        &self.0.args
    }

    /// The node with `args` in place of its arguments, unevaluated
    /// (`self.func(*args)`).
    pub fn rebuild(&self, args: Vec<Basic>) -> Basic {
        if args.is_empty() && self.0.args.is_empty() {
            return self.clone();
        }
        Basic::new(self.0.head.clone(), args)
    }

    /// The name of the Python class.
    pub fn class_name(&self) -> &'static str {
        self.0.head.class_name()
    }

    pub fn is_atom(&self) -> bool {
        self.0.args.is_empty() && self.0.head.is_atom()
    }

    pub fn ptr_eq(&self, other: &Basic) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    // -- the class flags of SymPy

    pub fn is_number_class(&self) -> bool {
        matches!(
            self.0.head,
            Head::Rational { .. }
                | Head::Float { .. }
                | Head::Infinity
                | Head::NegativeInfinity
                | Head::ComplexInfinity
                | Head::NaN
        )
    }

    pub fn is_float(&self) -> bool {
        matches!(self.0.head, Head::Float { .. })
    }

    /// The exact value of a rational or a float (`exact_value`).
    pub fn exact_value(&self) -> Option<&Rat> {
        match &self.0.head {
            Head::Rational { value, .. } | Head::Float { value, .. } => Some(value),
            _ => None,
        }
    }

    /// The precision in bits of a float.
    pub fn float_precision(&self) -> Option<u32> {
        match &self.0.head {
            Head::Float { prec, .. } => Some(*prec),
            _ => None,
        }
    }

    pub fn is_rational_class(&self) -> bool {
        matches!(self.0.head, Head::Rational { .. })
    }

    /// Whether the node is an integer (`Rational(2, 1)` is one).
    pub fn is_integer_value(&self) -> bool {
        matches!(&self.0.head, Head::Rational { value, .. } if value.is_int())
    }

    pub fn is_symbol(&self) -> bool {
        matches!(self.0.head, Head::Symbol(_) | Head::Dummy(_, _) | Head::Wild(_))
    }

    pub fn is_add(&self) -> bool {
        matches!(self.0.head, Head::Add)
    }

    pub fn is_mul(&self) -> bool {
        matches!(self.0.head, Head::Mul)
    }

    /// Whether the node is the applied function `f`.
    pub fn is_function(&self, f: Function) -> bool {
        matches!(self.0.head, Head::Function(g) if g == f)
    }

    pub fn is_pow(&self) -> bool {
        matches!(self.0.head, Head::Pow)
    }

    /// The value of a rational.
    pub fn as_rational(&self) -> Option<&Rat> {
        match &self.0.head {
            Head::Rational { value, .. } => Some(value),
            _ => None,
        }
    }

    /// The assumptions of a symbol (with their consequences).
    pub fn symbol_facts(&self) -> Option<&Facts> {
        match &self.0.head {
            Head::Symbol(s) | Head::Dummy(s, _) => Some(&s.assumptions),
            Head::Wild(w) => Some(&w.symbol.assumptions),
            _ => None,
        }
    }

    /// The closed facts of the node, computed once by `compute` (Python's
    /// `_facts_cache`).
    pub fn cached_facts(&self, compute: impl FnOnce() -> Facts) -> &Facts {
        self.0.facts.get_or_init(compute)
    }

    /// The closed facts of the node if they have been computed.
    pub fn known_facts(&self) -> Option<&Facts> {
        self.0.facts.get()
    }

    /// The facts of the structure of a numerical function, computed once
    /// by `compute`, before the sign of its value is looked for (Python's
    /// `_facts_cache` marked with `NUMERIC_PENDING`).
    pub fn cached_pending_facts(&self, compute: impl FnOnce() -> Facts) -> &Facts {
        self.0.pending_facts.get_or_init(compute)
    }

    /// The facts of the structure if they have been computed.
    pub fn known_pending_facts(&self) -> Option<&Facts> {
        self.0.pending_facts.get()
    }

    // -- ordering

    fn compare_content(&self) -> Vec<CompareItem> {
        match &self.0.head {
            Head::Rational { value, .. } => {
                vec![
                    CompareItem::Int(value.numerator().clone()),
                    CompareItem::Int(denom(value)),
                ]
            }
            Head::Float { value, prec } => {
                // SymPy compares the sign, the mantissa and the exponent:
                // the negative floats sort after the positive ones
                vec![
                    CompareItem::Int(Int::from(rat_is_negative(value) as u8)),
                    CompareItem::Rat(if rat_is_negative(value) {
                        -value.clone()
                    } else {
                        value.clone()
                    }),
                    CompareItem::Int(Int::from(*prec)),
                ]
            }
            Head::Symbol(s) => s.compare_content(),
            Head::Dummy(s, index) => {
                let mut content: Vec<CompareItem> = s.compare_content();
                content.push(CompareItem::Int(Int::from(*index)));
                content
            }
            Head::Subs if self.0.args.len() == 3 => {
                let (body, point) = subs_canonical(&self.0.args);
                vec![
                    CompareItem::Key(body.compare_key().clone()),
                    CompareItem::Key(point.compare_key().clone()),
                ]
            }
            Head::Wild(w) => {
                // SymPy adds the exclusions and the properties: two wilds which
                // are not equal are not tied (their sum depended on the order)
                let mut content: Vec<CompareItem> = w.symbol.compare_content();
                let exclusions: Vec<String> = w.exclude.iter().map(shown_exactly).collect();
                let properties: Vec<String> = w
                    .properties
                    .iter()
                    .map(|p| format!("{:x}", Arc::as_ptr(p) as *const () as usize))
                    .collect();
                content.push(CompareItem::Str(exclusions.join("\0")));
                content.push(CompareItem::Str(properties.join("\0")));
                content
            }
            _ => self
                .0
                .args
                .iter()
                .map(|a| CompareItem::Key(a.compare_key().clone()))
                .collect(),
        }
    }

    /// The key of SymPy's `compare` order, computed once per node.
    pub fn compare_key(&self) -> &CompareKey {
        self.0
            .compare_key
            .get_or_init(|| compare_key(self.0.head.compare_name(), self.compare_content()))
    }

    /// The canonical sort key of the node when it has been computed
    /// ([`super::sorting::sort_key`]).
    pub(super) fn known_sort_key(&self) -> Option<&SortKey> {
        self.0.sort_key.get()
    }

    /// Keeps the sort key of the node (set and not initialised in place: the
    /// computation may ask for the key of the same node).
    pub(super) fn keep_sort_key(&self, key: &SortKey) {
        let _ = self.0.sort_key.set(key.clone());
    }

    /// `-1`, `0` or `1` as `self` sorts before, with, or after `other` in the
    /// order of the arguments of sums and products.
    pub fn compare(&self, other: &Basic) -> i32 {
        if self.ptr_eq(other) {
            return 0;
        }
        match self.compare_key().cmp(other.compare_key()) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }

    // -- traversal

    /// The nodes in preorder (the node, then its arguments in order).
    pub fn preorder(&self) -> Vec<Basic> {
        let mut result: Vec<Basic> = Vec::new();
        let mut stack: Vec<Basic> = vec![self.clone()];
        while let Some(node) = stack.pop() {
            for a in node.args().iter().rev() {
                stack.push(a.clone());
            }
            result.push(node);
        }
        result
    }

    /// The number of nodes of the tree.
    pub fn count_nodes(&self) -> usize {
        1 + self.0.args.iter().map(|a| a.count_nodes()).sum::<usize>()
    }

    /// The atoms of the tree (`atoms()`), or the nodes satisfying `filter`.
    pub fn atoms(&self, filter: Option<&dyn Fn(&Basic) -> bool>) -> Vec<Basic> {
        let mut seen: std::collections::HashSet<Basic> = std::collections::HashSet::new();
        let mut result: Vec<Basic> = Vec::new();
        for node in self.preorder() {
            let keep: bool = match filter {
                Some(f) => f(&node),
                None => node.args().is_empty(),
            };
            if keep && seen.insert(node.clone()) {
                result.push(node);
            }
        }
        result
    }

    /// The symbols of the tree (`free_symbols`; nothing binds symbols yet).
    pub fn free_symbols(&self) -> BTreeSet<Basic> {
        match &self.0.head {
            Head::ForAll | Head::Exists => crate::assumptions::quantifiers::quantifier_free_symbols(self),
            // a number: the variable of the polynomial is bound
            Head::ComplexRootOf(_) => BTreeSet::new(),
            Head::ImageSet => crate::sets::fancysets::image_set_free_symbols(self),
            Head::Limit => crate::core::limits::free_symbols(self),
            Head::Sum | Head::Product => crate::concrete::expr_with_limits::free_symbols(self),
            Head::Integral | Head::NonElementaryIntegral => crate::integrals::integral::free_symbols(self),
            Head::IntegralByRanges => crate::integrals::regions::free_symbols(self),
            Head::TranscendentalRoot | Head::AlgebraicNumber => BTreeSet::new(),
            Head::Lambda => crate::core::lambda::free_symbols(self),
            Head::RootSum => crate::polys::rootoftools::free_symbols(self),
            Head::Series(_) => crate::series::nodes::free_symbols(self),
            Head::Subs => {
                // the variables are bound
                let variables: BTreeSet<Basic> = self.0.args[1].args().iter().cloned().collect();
                let mut result: BTreeSet<Basic> = self.0.args[0]
                    .free_symbols()
                    .into_iter()
                    .filter(|s| !variables.contains(s))
                    .collect();
                for p in self.0.args[2].args() {
                    result.extend(p.free_symbols());
                }
                result
            }
            Head::IndexedRoot => {
                // the variable is bound
                let variable: &Basic = &self.0.args[1];
                self.0.args[0]
                    .free_symbols()
                    .into_iter()
                    .filter(|s| s != variable)
                    .collect()
            }
            Head::ConditionSet => crate::sets::conditionset::condition_set_free_symbols(self),
            _ if self.is_symbol() => std::iter::once(self.clone()).collect(),
            _ => {
                let mut result: BTreeSet<Basic> = BTreeSet::new();
                for a in &self.0.args {
                    result.extend(a.free_symbols());
                }
                result
            }
        }
    }

    /// Whether the tree contains `pattern` as a subtree.
    pub fn has(&self, pattern: &Basic) -> bool {
        self.preorder().iter().any(|n| n == pattern)
    }

    /// The tree with the subtrees in `rules` replaced, purely structurally
    /// (the rebuilt nodes are not evaluated); the largest subtrees first.
    pub fn xreplace(&self, rules: &HashMap<Basic, Basic>) -> Basic {
        if let Some(value) = rules.get(self) {
            return value.clone();
        }
        if self.0.args.is_empty() || matches!(self.0.head, Head::ComplexRootOf(_)) {
            return self.clone();
        }
        if matches!(self.0.head, Head::RootSum) {
            return crate::polys::rootoftools::xreplace_plain(self, rules);
        }
        if matches!(self.0.head, Head::TranscendentalRoot) {
            return crate::solvers::isolation::bound_replaced(self, rules).unwrap_or_else(|_| {
                crate::timeout::check_infallible();
                self.clone()
            });
        }
        let args: Vec<Basic> = self.0.args.iter().map(|a| a.xreplace(rules)).collect();
        if args.iter().zip(&self.0.args).all(|(a, b)| a.ptr_eq(b)) {
            return self.clone();
        }
        match self.0.head {
            // the constructors which bring their arguments to one form
            Head::Dict => super::containers::rebuild_dict(&args).unwrap_or_else(|_| self.rebuild(args)),
            Head::AlgebraicNumber => super::algebraic_number::of_args(&args).unwrap_or_else(|_| {
                crate::timeout::check_infallible();
                self.rebuild(args)
            }),
            _ => self.rebuild(args),
        }
    }
}

impl PartialEq for Basic {
    fn eq(&self, other: &Basic) -> bool {
        if Arc::ptr_eq(&self.0, &other.0) {
            return true;
        }
        if self.0.hash != other.0.hash {
            return false;
        }
        if !self.0.head.same(&other.0.head) {
            // Reals and Interval(-oo, oo, True, True)
            let whole = |x: &Basic| matches!(x.head(), Head::Reals) || crate::sets::sets::is_whole_line(x);
            return matches!(self.head(), Head::Reals | Head::Interval)
                && matches!(other.head(), Head::Reals | Head::Interval)
                && whole(self)
                && whole(other);
        }
        if let (Head::ComplexRootOf(a), Head::ComplexRootOf(b)) = (&self.0.head, &other.0.head) {
            return a.coefficients == b.coefficients && a.ground == b.ground && self.0.args[1] == other.0.args[1];
        }
        if matches!(self.0.head, Head::Subs) && self.0.args.len() == 3 && other.0.args.len() == 3 {
            // the name of a bound variable is not part of the value
            return subs_canonical(&self.0.args) == subs_canonical(&other.0.args);
        }
        if self.0.head.args_are_a_set() {
            let unique = |args: &[Basic]| -> Vec<Basic> {
                let mut out: Vec<Basic> = Vec::new();
                for a in args {
                    if !out.contains(a) {
                        out.push(a.clone());
                    }
                }
                out
            };
            let (a, b) = (unique(&self.0.args), unique(&other.0.args));
            return a.len() == b.len() && a.iter().all(|x| b.contains(x));
        }
        self.0.args == other.0.args
    }
}

impl Eq for Basic {}

impl Hash for Basic {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash.hash(state);
    }
}

/// The `compare` order (for sets of nodes; equal nodes compare equal).
impl PartialOrd for Basic {
    fn partial_cmp(&self, other: &Basic) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Basic {
    fn cmp(&self, other: &Basic) -> std::cmp::Ordering {
        if self == other {
            return std::cmp::Ordering::Equal;
        }
        self.compare_key()
            .cmp(other.compare_key())
            .then_with(|| self.0.hash.cmp(&other.0.hash))
    }
}

impl fmt::Debug for Basic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The printed form of the atoms (Python's `str`); a compound node prints
/// as `Class(arg, ...)` until the printer is ported.
impl fmt::Display for Basic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0.head {
            Head::Rational { value, .. } => {
                if value.is_int() {
                    write!(f, "{}", value.numerator())
                } else {
                    write!(f, "{}/{}", value.numerator(), denom(value))
                }
            }
            Head::Infinity => write!(f, "oo"),
            Head::NegativeInfinity => write!(f, "-oo"),
            Head::ComplexInfinity => write!(f, "zoo"),
            Head::NaN => write!(f, "nan"),
            Head::WildFunction(w) => write!(f, "{}_", w.name),
            Head::Float { value, prec } => write!(f, "{}", super::float::float_str(value, *prec)),
            Head::Pi => write!(f, "pi"),
            Head::Exp1 => write!(f, "E"),
            Head::EulerGamma => write!(f, "EulerGamma"),
            Head::Catalan => write!(f, "Catalan"),
            Head::GoldenRatio => write!(f, "GoldenRatio"),
            Head::TribonacciConstant => write!(f, "TribonacciConstant"),
            Head::ImaginaryUnit => write!(f, "I"),
            Head::Symbol(s) => write!(f, "{}", s.name),
            Head::Dummy(s, _) => write!(f, "_{}", s.name),
            Head::Wild(w) => write!(f, "{}_", w.symbol.name),
            // Python's str: the printer
            _ => write!(f, "{}", super::printing::sstr(self)),
        }
    }
}
