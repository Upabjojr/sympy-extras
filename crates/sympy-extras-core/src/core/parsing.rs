//! The parser of `sympify` for strings, ported from
//! `sympy_extras.core.parsing`: arithmetic expressions in Python's syntax
//! as SymPy's `parse_expr` reads them with its standard transformations
//! (integers, the constants, the functions by SymPy's names, symbols and
//! undefined functions; `+ - * / **` with `**` right associative and
//! binding tighter than a unary sign; parentheses and calls), and
//! `Piecewise((e1, c1), (e2, c2), ...)`. [`parse_boolean`] reads the Boolean
//! formulas: the connectives `~`, `&`, `^`, `|` as the printers write them,
//! one comparison `<`, `<=`, `>`, `>=`, the constants `true` and `false` and
//! the calls `And`, `Or`, `Not`, `Xor`, `Implies`, `Equivalent`, `ITE`, `Eq`,
//! `Ne`, `Lt`, `Le`, `Gt`, `Ge`; the conditions of a `Piecewise` too.
//!
//! `Integral`, `Sum`, `Product`, `Limit` and `Derivative` take SymPy's
//! argument forms (tuples and lists of limits, the direction of a limit).
//!
//! An imaginary literal is one number (`2j` is `2*I`, so that `1/2j` is
//! `-I/2`), and so is a repeated decimal (`0.[3]` is `1/3`). `%` is `Mod` and
//! `//` the floor of the quotient. Python's builtin functions are symbols as
//! names and, called, what `parse_expr` makes of them (`abs(x)` is `Abs(x)`,
//! `max`, `min`, `pow(x, y)`) or outside the grammar (`round(x)`). A call may
//! say `evaluate=True` or `evaluate=False`, which decides for that call.
//! Without evaluation a chain `x + y + z` or `x*y/z` is one `Add` or `Mul`,
//! and a group in parentheses stays one term.
//!
//! `transpose`, `adjoint`, `Rem`, `rem` and `real_root`, which have no node in
//! the Rust core, are `NotImplemented`. Outside the grammar:
//! `ParseUnsupported`, a `Value` error.

use std::sync::Arc;

use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::is_expr;
use crate::core::logic::{self, is_boolean};
use crate::core::symbol::Symbol;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{rat_from_parts, Int, Rat};

/// Python's builtin functions, which SymPy's `parse_expr` puts in its
/// namespace: called, they are not undefined functions of those names
/// (`abs(x)` is `Abs(x)`; sympy/sympy#32051 PS26); as names alone they are
/// symbols (`_PYTHON_BUILTINS`).
const PYTHON_BUILTINS: &[&str] = &[
    "abs",
    "aiter",
    "all",
    "anext",
    "any",
    "ascii",
    "bin",
    "breakpoint",
    "callable",
    "chr",
    "compile",
    "delattr",
    "dir",
    "divmod",
    "eval",
    "exec",
    "format",
    "getattr",
    "globals",
    "hasattr",
    "hash",
    "hex",
    "id",
    "input",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "locals",
    "max",
    "min",
    "next",
    "oct",
    "open",
    "ord",
    "pow",
    "print",
    "repr",
    "round",
    "setattr",
    "sorted",
    "sum",
    "vars",
];

/// The deepest nesting: about where Python's recursion limit stops the
/// parser of the Python (five calls for a parenthesis, one for a sign), a
/// `RecursionError` which `sympify` reports as "too deeply nested".
const MAX_DEPTH: usize = 900;

/// The function heads with SymPy's names.
const FUNCTIONS: &[(Function, &str)] = &[
    (Function::Exp, "exp"),
    (Function::Log, "log"),
    (Function::Re, "re"),
    (Function::Im, "im"),
    (Function::Conjugate, "conjugate"),
    (Function::Sign, "sign"),
    (Function::Abs, "Abs"),
    (Function::Sin, "sin"),
    (Function::Cos, "cos"),
    (Function::Tan, "tan"),
    (Function::Cot, "cot"),
    (Function::Sec, "sec"),
    (Function::Csc, "csc"),
    (Function::Sinc, "sinc"),
    (Function::Sinh, "sinh"),
    (Function::Cosh, "cosh"),
    (Function::Tanh, "tanh"),
    (Function::Coth, "coth"),
    (Function::Sech, "sech"),
    (Function::Csch, "csch"),
    (Function::Asin, "asin"),
    (Function::Acos, "acos"),
    (Function::Atan, "atan"),
    (Function::Acot, "acot"),
    (Function::Asec, "asec"),
    (Function::Acsc, "acsc"),
    (Function::Asinh, "asinh"),
    (Function::Acosh, "acosh"),
    (Function::Atanh, "atanh"),
    (Function::Acoth, "acoth"),
    (Function::Asech, "asech"),
    (Function::Acsch, "acsch"),
    (Function::Arg, "arg"),
    (Function::ExpPolar, "exp_polar"),
    (Function::PolarLift, "polar_lift"),
    (Function::PeriodicArgument, "periodic_argument"),
    (Function::PrincipalBranch, "principal_branch"),
    (Function::HyperRepPower1, "HyperRep_power1"),
    (Function::HyperRepPower2, "HyperRep_power2"),
    (Function::HyperRepLog1, "HyperRep_log1"),
    (Function::HyperRepAtanh, "HyperRep_atanh"),
    (Function::HyperRepAsin1, "HyperRep_asin1"),
    (Function::HyperRepAsin2, "HyperRep_asin2"),
    (Function::HyperRepSqrts1, "HyperRep_sqrts1"),
    (Function::HyperRepSqrts2, "HyperRep_sqrts2"),
    (Function::HyperRepLog2, "HyperRep_log2"),
    (Function::HyperRepCosasin, "HyperRep_cosasin"),
    (Function::HyperRepSinasin, "HyperRep_sinasin"),
    (Function::Atan2, "atan2"),
    (Function::Max, "Max"),
    (Function::Min, "Min"),
    (Function::Floor, "floor"),
    (Function::Ceiling, "ceiling"),
    (Function::Frac, "frac"),
    (Function::DiracDelta, "DiracDelta"),
    (Function::Heaviside, "Heaviside"),
    (Function::Factorial, "factorial"),
    (Function::Binomial, "binomial"),
    (Function::RisingFactorial, "RisingFactorial"),
    (Function::FallingFactorial, "FallingFactorial"),
    (Function::Subfactorial, "subfactorial"),
    (Function::Factorial2, "factorial2"),
    (Function::Gamma, "gamma"),
    (Function::LogGamma, "loggamma"),
    (Function::PolyGamma, "polygamma"),
    (Function::SingularityFunction, "SingularityFunction"),
    (Function::Ynm, "Ynm"),
    (Function::Legendre, "legendre"),
    (Function::ChebyshevT, "chebyshevt"),
    (Function::ChebyshevU, "chebyshevu"),
    (Function::Hermite, "hermite"),
    (Function::Laguerre, "laguerre"),
    (Function::AssocLaguerre, "assoc_laguerre"),
    (Function::Jacobi, "jacobi"),
    (Function::Gegenbauer, "gegenbauer"),
    (Function::AssocLegendre, "assoc_legendre"),
    (Function::HermiteProb, "hermite_prob"),
    (Function::AppellF1, "appellf1"),
    (Function::BesselJ, "besselj"),
    (Function::BesselY, "bessely"),
    (Function::BesselI, "besseli"),
    (Function::BesselK, "besselk"),
    (Function::Hankel1, "hankel1"),
    (Function::Hankel2, "hankel2"),
    (Function::BesselIs, "_besseli"),
    (Function::BesselKs, "_besselk"),
    (Function::Erfs, "_erfs"),
    (Function::Eis, "_eis"),
    (Function::AiryAis, "_airyais"),
    (Function::AiryBis, "_airybis"),
    (Function::SphericalJ, "jn"),
    (Function::SphericalY, "yn"),
    (Function::SphericalHankel1, "hn1"),
    (Function::SphericalHankel2, "hn2"),
    (Function::AiryAi, "airyai"),
    (Function::AiryBi, "airybi"),
    (Function::AiryAiPrime, "airyaiprime"),
    (Function::AiryBiPrime, "airybiprime"),
    (Function::MarcumQ, "marcumq"),
    (Function::EllipticK, "elliptic_k"),
    (Function::EllipticF, "elliptic_f"),
    (Function::EllipticE, "elliptic_e"),
    (Function::EllipticPi, "elliptic_pi"),
    (Function::MathieuS, "mathieus"),
    (Function::MathieuC, "mathieuc"),
    (Function::MathieuSPrime, "mathieusprime"),
    (Function::MathieuCPrime, "mathieucprime"),
    (Function::Znm, "Znm"),
    (Function::LowerGamma, "lowergamma"),
    (Function::UpperGamma, "uppergamma"),
    (Function::MultiGamma, "multigamma"),
    (Function::DiGamma, "digamma"),
    (Function::TriGamma, "trigamma"),
    (Function::Zeta, "zeta"),
    (Function::DirichletEta, "dirichlet_eta"),
    (Function::PolyLog, "polylog"),
    (Function::LerchPhi, "lerchphi"),
    (Function::RiemannXi, "riemann_xi"),
    (Function::Stieltjes, "stieltjes"),
    (Function::KroneckerDelta, "KroneckerDelta"),
    (Function::LeviCivita, "LeviCivita"),
    (Function::Catalan, "catalan"),
    (Function::Fibonacci, "fibonacci"),
    (Function::Lucas, "lucas"),
    (Function::Harmonic, "harmonic"),
    (Function::Bernoulli, "bernoulli"),
    (Function::Euler, "euler"),
    (Function::Bell, "bell"),
    (Function::Genocchi, "genocchi"),
    (Function::Partition, "partition"),
    (Function::Totient, "totient"),
    (Function::ReducedTotient, "reduced_totient"),
    (Function::DivisorSigma, "divisor_sigma"),
    (Function::UDivisorSigma, "udivisor_sigma"),
    (Function::PrimeNu, "primenu"),
    (Function::PrimeOmega, "primeomega"),
    (Function::Mobius, "mobius"),
    (Function::PrimePi, "primepi"),
    (Function::LegendreSymbol, "legendre_symbol"),
    (Function::JacobiSymbol, "jacobi_symbol"),
    (Function::KroneckerSymbol, "kronecker_symbol"),
    (Function::Tribonacci, "tribonacci"),
    (Function::Motzkin, "motzkin"),
    (Function::Andre, "andre"),
    (Function::Beta, "beta"),
    (Function::BetaInc, "betainc"),
    (Function::BetaIncRegularized, "betainc_regularized"),
    (Function::Erf, "erf"),
    (Function::Erfc, "erfc"),
    (Function::Erfi, "erfi"),
    (Function::Erfinv, "erfinv"),
    (Function::Erfcinv, "erfcinv"),
    (Function::Erf2, "erf2"),
    (Function::Erf2inv, "erf2inv"),
    (Function::Expint, "expint"),
    (Function::LambertW, "LambertW"),
    (Function::Ei, "Ei"),
    (Function::Si, "Si"),
    (Function::Ci, "Ci"),
    (Function::Shi, "Shi"),
    (Function::Chi, "Chi"),
    (Function::LogIntegral, "li"),
    (Function::OffsetLogIntegral, "Li"),
    (Function::FresnelS, "fresnels"),
    (Function::FresnelC, "fresnelc"),
    (Function::StruveH, "struveh"),
    (Function::StruveL, "struvel"),
    (Function::AngerJ, "angerj"),
    (Function::WeberE, "webere"),
    (Function::LommelS1, "lommels1"),
    (Function::LommelS2, "lommels2"),
    (Function::KelvinBer, "ber"),
    (Function::KelvinBei, "bei"),
    (Function::KelvinKer, "ker"),
    (Function::KelvinKei, "kei"),
    (Function::WhittakerM, "whitm"),
    (Function::WhittakerW, "whitw"),
    (Function::ParabolicCylinderD, "pcfd"),
    (Function::ParabolicCylinderV, "pcfv"),
    (Function::WrightPhi, "wright_phi"),
    (Function::MittagLeffler, "mittag_leffler"),
];

/// The function head of a SymPy name.
pub fn function_named(name: &str) -> Option<Function> {
    FUNCTIONS.iter().find(|(_, n)| *n == name).map(|(f, _)| *f)
}

fn unsupported(message: String) -> PolyError {
    PolyError::Value(format!("ParseUnsupported: {}", message))
}

/// The errors of an order of differentiation which is not a nonnegative
/// integer (`_check_order`).
fn check_order(n: &Basic) -> PolyResult<()> {
    use crate::core::assumptions::Predicate;
    if n.is_number_class() {
        if !crate::core::expr::is_integer_class(n) {
            return Err(PolyError::Type(format!(
                "the order of differentiation {} is not an integer",
                n
            )));
        }
        if crate::core::expr::is_true(n, Predicate::negative) {
            return Err(PolyError::Value(
                "order of differentiation must be nonnegative".to_string(),
            ));
        }
        return Ok(());
    }
    if crate::core::expr::is_false(n, Predicate::integer)
        || crate::core::expr::is_true(n, Predicate::negative)
        || n.free_symbols().is_empty()
    {
        return Err(PolyError::Value(format!(
            "order of differentiation must be a nonnegative integer, got {}",
            n
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Number(String),
    Name(String),
    /// the text between the quotes
    Str(String),
    Op(String),
    End,
}

/// The place of the closing quote of the string which starts at `i` (no
/// backslash in it), if one does.
fn quoted(chars: &[char], i: usize) -> Option<usize> {
    let quote: char = chars[i];
    if quote != '\'' && quote != '"' {
        return None;
    }
    let end: usize = (i + 1..chars.len()).find(|k| chars[*k] == quote || chars[*k] == '\\')?;
    (chars[end] == quote).then_some(end)
}

/// The end of the repeated decimal `pre.post[repetend]` which starts at `i`,
/// if one does.
fn repeated_decimal(chars: &[char], i: usize) -> Option<usize> {
    let digits = |mut k: usize| -> usize {
        while k < chars.len() && chars[k].is_ascii_digit() {
            k += 1;
        }
        k
    };
    let point: usize = digits(i);
    if chars.get(point) != Some(&'.') {
        return None;
    }
    let bracket: usize = digits(point + 1);
    if chars.get(bracket) != Some(&'[') {
        return None;
    }
    let end: usize = digits(bracket + 1);
    (end > bracket + 1 && chars.get(end) == Some(&']')).then_some(end + 1)
}

fn tokens(text: &str) -> PolyResult<Vec<Token>> {
    let chars: Vec<char> = text.trim_end().chars().collect();
    let mut out: Vec<Token> = Vec::new();
    let mut i: usize = 0;
    let digits = |chars: &[char], mut k: usize| -> usize {
        while k < chars.len() && chars[k].is_ascii_digit() {
            k += 1;
        }
        k
    };
    // an exponent [eE][-+]?\d+ at k, its end or None
    let exponent = |chars: &[char], k: usize| -> Option<usize> {
        if k < chars.len() && (chars[k] == 'e' || chars[k] == 'E') {
            let mut m: usize = k + 1;
            if m < chars.len() && (chars[m] == '-' || chars[m] == '+') {
                m += 1;
            }
            let end: usize = digits(chars, m);
            if end > m {
                return Some(end);
            }
        }
        None
    };
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let c: char = chars[i];
        if let Some(end) = repeated_decimal(&chars, i) {
            out.push(Token::Number(chars[i..end].iter().collect()));
            i = end;
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) {
            let start: usize = i;
            let mut k: usize = digits(&chars, i);
            if k < chars.len() && chars[k] == '.' {
                k = digits(&chars, k + 1);
                if let Some(e) = exponent(&chars, k) {
                    k = e;
                }
            } else if let Some(e) = exponent(&chars, k) {
                k = e;
            }
            if k < chars.len() && matches!(chars[k], 'j' | 'J') {
                // an imaginary literal is one number (1/2j is 1/(2*I), sympy/sympy#32051 PS1)
                k += 1;
            }
            out.push(Token::Number(chars[start..k].iter().collect()));
            i = k;
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start: usize = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Token::Name(chars[start..i].iter().collect()));
        } else if let Some(end) = quoted(&chars, i) {
            out.push(Token::Str(chars[i + 1..end].iter().collect()));
            i = end + 1;
        } else if c == '*' && i + 1 < chars.len() && chars[i + 1] == '*' {
            out.push(Token::Op("**".to_string()));
            i += 2;
        } else if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            out.push(Token::Op("//".to_string()));
            i += 2;
        } else if (c == '<' || c == '>') && i + 1 < chars.len() && chars[i + 1] == '=' {
            out.push(Token::Op(chars[i..i + 2].iter().collect()));
            i += 2;
        } else if "-+*/%(),=[]<>&|^~".contains(c) {
            out.push(Token::Op(c.to_string()));
            i += 1;
        } else {
            return Err(unsupported(format!("cannot parse {:?} at {}", text, i)));
        }
    }
    out.push(Token::End);
    Ok(out)
}

fn is_unsupported(error: &PolyError) -> bool {
    matches!(error, PolyError::Value(message) if message.starts_with("ParseUnsupported"))
}

/// The constants of the Boolean formulas (`_TRUTH_NAMES`).
const TRUTH_NAMES: &[&str] = &["true", "True", "false", "False"];

/// The calls of the Boolean formulas (`_BOOLEAN_CALLS`).
const BOOLEAN_CALLS: &[&str] = &[
    "And",
    "Or",
    "Not",
    "Xor",
    "Implies",
    "Equivalent",
    "ITE",
    "Eq",
    "Ne",
    "Lt",
    "Le",
    "Gt",
    "Ge",
];

/// The relation of a comparison operator (`_COMPARISONS`).
fn comparison_of(token: &Token) -> Option<RelOp> {
    match token {
        Token::Op(o) => match o.as_str() {
            "<" => Some(RelOp::Lt),
            "<=" => Some(RelOp::Le),
            ">" => Some(RelOp::Gt),
            ">=" => Some(RelOp::Ge),
            _ => None,
        },
        _ => None,
    }
}

/// The relation of the call of that name.
fn relation_named(name: &str) -> Option<RelOp> {
    Some(match name {
        "Eq" => RelOp::Eq,
        "Ne" => RelOp::Ne,
        "Lt" => RelOp::Lt,
        "Le" => RelOp::Le,
        "Gt" => RelOp::Gt,
        "Ge" => RelOp::Ge,
        _ => return None,
    })
}

/// Whether the node is a formula: a Boolean, or a symbol, which is a Boolean
/// variable too (`isinstance(e, Boolean)`).
fn is_formula(e: &Basic) -> bool {
    e.is_symbol() || is_boolean(e)
}

/// The unevaluated nodes read with SymPy's argument forms (`_NODE_NAMES`).
const NODE_NAMES: &[&str] = &["Integral", "Sum", "Product", "Limit", "Derivative"];

/// An argument of `Integral`, `Sum`, `Product`, `Limit` or `Derivative`: an
/// expression (one item), a tuple or a list of expressions (`grouped`), or a
/// string (the direction of a `Limit`), with the name of its keyword if it
/// has one (`_Argument`).
#[derive(Debug, Clone)]
struct Argument {
    items: Vec<Basic>,
    grouped: bool,
    string: Option<String>,
    keyword: Option<String>,
}

impl Argument {
    /// A single expression without a keyword.
    fn plain(&self) -> bool {
        !self.grouped && self.string.is_none() && self.keyword.is_none()
    }
}

struct Parser<'a> {
    tokens: Vec<Token>,
    position: usize,
    evaluate: bool,
    text: &'a str,
    /// the nesting so far, at most `MAX_DEPTH`
    depth: usize,
}

fn op(s: &str) -> Token {
    Token::Op(s.to_string())
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Token {
        &self.tokens[self.position]
    }

    fn take(&mut self) -> Token {
        let t: Token = self.tokens[self.position].clone();
        self.position += 1;
        t
    }

    /// `parse` `weight` deeper in the nesting.
    fn deeper(&mut self, weight: usize, parse: fn(&mut Parser<'a>) -> PolyResult<Basic>) -> PolyResult<Basic> {
        if self.depth + weight > MAX_DEPTH {
            return Err(unsupported("too deeply nested".to_string()));
        }
        self.depth += weight;
        let found: PolyResult<Basic> = parse(self);
        self.depth -= weight;
        found
    }

    fn expect(&mut self, s: &str) -> PolyResult<()> {
        if self.take() != op(s) {
            return Err(unsupported(format!("expected {:?} in {:?}", s, self.text)));
        }
        Ok(())
    }

    fn parse(&mut self) -> PolyResult<Basic> {
        let e: Basic = self.sum()?;
        if *self.peek() != Token::End {
            return Err(unsupported(format!("unexpected {:?} in {:?}", self.peek(), self.text)));
        }
        Ok(e)
    }

    fn sum(&mut self) -> PolyResult<Basic> {
        let mut terms: Vec<Basic> = vec![self.product()?];
        while *self.peek() == op("+") || *self.peek() == op("-") {
            let plus: bool = self.take() == op("+");
            let right: Basic = self.product()?;
            terms.push(if plus { right } else { self.negate(&right)? });
        }
        self.add(terms)
    }

    fn product(&mut self) -> PolyResult<Basic> {
        let mut factors: Vec<Basic> = vec![self.unary()?];
        while ["*", "/", "%", "//"].iter().any(|o| *self.peek() == op(o)) {
            let operator: Token = self.take();
            let right: Basic = self.unary()?;
            if operator == op("*") {
                factors.push(right);
            } else if operator == op("/") {
                factors.push(self.pow(&right, &Basic::int(-1))?);
            } else {
                // % and // bind as * and / do, from the left: x*y % z is (x*y) % z; their operands are read as
                // the rest (without evaluation (x + x) % y is Mod(x + x, y), sympy/sympy#32051 PS11)
                let left: Basic = self.mul(std::mem::take(&mut factors))?;
                factors.push(if operator == op("%") {
                    self.modulo(&left, &right)?
                } else {
                    self.floor_quotient(&left, &right)?
                });
            }
        }
        self.mul(factors)
    }

    fn unary(&mut self) -> PolyResult<Basic> {
        self.deeper(1, Parser::signed)
    }

    fn signed(&mut self) -> PolyResult<Basic> {
        if *self.peek() == op("-") {
            self.take();
            let a: Basic = self.unary()?;
            return self.negate(&a);
        }
        if *self.peek() == op("+") {
            self.take();
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> PolyResult<Basic> {
        let base: Basic = self.deeper(4, Parser::call)?;
        if *self.peek() == op("**") {
            self.take();
            let exponent: Basic = self.unary()?;
            return self.pow(&base, &exponent);
        }
        Ok(base)
    }

    fn call(&mut self) -> PolyResult<Basic> {
        match self.take() {
            Token::Number(text) => self.number(&text),
            Token::Op(o) if o == "(" => {
                // Python's tuples: `()`, `(a,)`, `(a, b)` (the parameters of
                // a printed hyper); `(a)` is `a`
                if *self.peek() == op(")") {
                    self.take();
                    return Ok(Basic::new(Head::Tuple, Vec::new()));
                }
                let e: Basic = self.sum()?;
                if *self.peek() != op(",") {
                    self.expect(")")?;
                    return Ok(e);
                }
                let mut items: Vec<Basic> = vec![e];
                while *self.peek() == op(",") {
                    self.take();
                    if *self.peek() == op(")") {
                        break;
                    }
                    items.push(self.sum()?);
                }
                self.expect(")")?;
                Ok(Basic::new(Head::Tuple, items))
            }
            Token::Name(name) => {
                if name == "Piecewise" && *self.peek() == op("(") {
                    return self.piecewise();
                }
                if *self.peek() == op("(") && NODE_NAMES.contains(&name.as_str()) {
                    self.take();
                    let mut arguments: Vec<Argument> = Vec::new();
                    if *self.peek() != op(")") {
                        arguments.push(self.argument()?);
                        while *self.peek() == op(",") {
                            self.take();
                            arguments.push(self.argument()?);
                        }
                    }
                    self.expect(")")?;
                    // what the constructors refuse (a limit at a point depending on
                    // the variable, a negative order, ...)
                    return match self.node(&name, &arguments) {
                        Err(error) if is_unsupported(&error) => Err(error),
                        Err(PolyError::NotImplemented(m)) if !m.starts_with("not ported") => {
                            Err(unsupported(format!("{} in {:?}", m, self.text)))
                        }
                        other => self.refused(other),
                    };
                }
                if *self.peek() == op("(") {
                    self.take();
                    let mut args: Vec<Basic> = Vec::new();
                    let mut evaluate: Option<bool> = None;
                    if *self.peek() != op(")") {
                        loop {
                            if *self.peek() == Token::Name("evaluate".to_string())
                                && self.tokens.get(self.position + 1) == Some(&op("="))
                            {
                                evaluate = Some(self.evaluate_keyword()?);
                            } else if evaluate.is_some() {
                                return Err(unsupported(format!("an argument after evaluate= in {:?}", self.text)));
                            } else {
                                args.push(self.sum()?);
                            }
                            if *self.peek() != op(",") {
                                break;
                            }
                            self.take();
                        }
                    }
                    self.expect(")")?;
                    // the caller's choice for that call
                    let outer: bool = self.evaluate;
                    self.evaluate = evaluate.unwrap_or(outer);
                    let found: PolyResult<Basic> = self.function(&name, args, evaluate.is_some());
                    self.evaluate = outer;
                    return found;
                }
                if crate::core::foreign_names::is_sympy_constant(&name) && !is_native_constant(&name) {
                    // true, Reals: not symbols of that name
                    return Err(unsupported(format!("{} in {:?}", name, self.text)));
                }
                Ok(named(&name))
            }
            other => Err(unsupported(format!("unexpected {:?} in {:?}", other, self.text))),
        }
    }

    /// The value of `evaluate=True` or `evaluate=False` in a call (`sin(0,
    /// evaluate=False)` is the node, also without evaluation;
    /// sympy/sympy#32051 PS17).
    fn evaluate_keyword(&mut self) -> PolyResult<bool> {
        self.take();
        self.take();
        match self.take() {
            Token::Name(value) if value == "True" || value == "False" => Ok(value == "True"),
            other => Err(unsupported(format!("evaluate={:?} in {:?}", other, self.text))),
        }
    }

    // -- the arguments of Integral, Sum, Product, Limit and Derivative

    fn argument(&mut self) -> PolyResult<Argument> {
        let mut keyword: Option<String> = None;
        if let Token::Name(name) = self.peek().clone() {
            if self.tokens.get(self.position + 1) == Some(&op("=")) {
                keyword = Some(name);
                self.take();
                self.take();
            }
        }
        if let Token::Str(text) = self.peek().clone() {
            self.take();
            return Ok(Argument {
                items: Vec::new(),
                grouped: false,
                string: Some(text),
                keyword,
            });
        }
        if *self.peek() == op("(") || *self.peek() == op("[") {
            if let Some(items) = self.group()? {
                return Ok(Argument {
                    items,
                    grouped: true,
                    string: None,
                    keyword,
                });
            }
        }
        Ok(Argument {
            items: vec![self.sum()?],
            grouped: false,
            string: None,
            keyword,
        })
    }

    /// The items of a tuple or of a list which is a whole argument; `None`,
    /// with nothing consumed, for a parenthesised expression (`group`).
    fn group(&mut self) -> PolyResult<Option<Vec<Basic>>> {
        let start: usize = self.position;
        let list: bool = self.take() == op("[");
        let close: &str = if list { "]" } else { ")" };
        let mut items: Vec<Basic> = Vec::new();
        let mut commas: usize = 0;
        while *self.peek() != op(close) {
            items.push(self.sum()?);
            if *self.peek() != op(",") {
                break;
            }
            self.take();
            commas += 1;
        }
        self.expect(close)?;
        let whole: bool = *self.peek() == op(",") || *self.peek() == op(")");
        if whole && (commas > 0 || list) {
            return Ok(Some(items));
        }
        self.position = start;
        Ok(None)
    }

    fn node(&self, name: &str, arguments: &[Argument]) -> PolyResult<Basic> {
        let (expr, rest): (&Basic, &[Argument]) = match arguments.split_first() {
            Some((first, rest)) if first.plain() => (&first.items[0], rest),
            _ => return Err(unsupported(format!("{}(...) in {:?}", name, self.text))),
        };
        if name == "Limit" {
            return self.limit_node(expr, rest);
        }
        if rest.iter().any(|a| a.string.is_some() || a.keyword.is_some()) {
            return Err(unsupported(format!("{}(...) in {:?}", name, self.text)));
        }
        match name {
            "Integral" => self.integral_node(expr, rest),
            "Derivative" => self.derivative_node(expr, rest),
            _ => self.sum_node(name, expr, rest),
        }
    }

    fn the_symbol(&self, e: &Basic) -> PolyResult<Basic> {
        if !e.is_symbol() {
            return Err(unsupported(format!("{} is not a symbol in {:?}", e, self.text)));
        }
        Ok(e.clone())
    }

    /// SymPy's: without variables, the only free symbol of the expression.
    fn the_free_symbol(&self, e: &Basic) -> PolyResult<Basic> {
        let mut free = e.free_symbols().into_iter();
        match (free.next(), free.next()) {
            (Some(x), None) => Ok(x),
            _ => Err(unsupported(format!(
                "the variable of {} is not given in {:?}",
                e, self.text
            ))),
        }
    }

    fn limit_node(&self, expr: &Basic, rest: &[Argument]) -> PolyResult<Basic> {
        let mut direction: &str = "+";
        let mut given: &[Argument] = rest;
        if let [_, _, last] = rest {
            if let Some(text) = &last.string {
                if matches!(last.keyword.as_deref(), None | Some("dir")) {
                    direction = text;
                    given = &rest[..2];
                }
            }
        }
        match given {
            [variable, point] if variable.plain() && point.plain() => {
                crate::core::limits::limit_node(expr, &self.the_symbol(&variable.items[0])?, &point.items[0], direction)
            }
            _ => Err(unsupported(format!("Limit(...) in {:?}", self.text))),
        }
    }

    fn integral_node(&self, expr: &Basic, rest: &[Argument]) -> PolyResult<Basic> {
        use crate::integrals::integral::integral;
        if rest.is_empty() {
            return integral(expr, &self.the_free_symbol(expr)?, None);
        }
        let mut result: Basic = expr.clone();
        for a in rest {
            // SymPy's Integral(f, x, y) integrates over x first: the nested
            // integrals (the native node has one variable)
            result = match a.items.as_slice() {
                [x] => integral(&result, &self.the_symbol(x)?, None)?,
                [x, low, high] => integral(&result, &self.the_symbol(x)?, Some((low, high)))?,
                [x, point] => {
                    // (x, a), the antiderivative at a: the substitution in the
                    // indefinite integral (the native node has not this form)
                    let variable: Basic = self.the_symbol(x)?;
                    let inner: Basic = integral(&result, &variable, None)?;
                    crate::core::function::subs_node(&inner, vec![variable], vec![point.clone()])
                }
                items => {
                    return Err(unsupported(format!(
                        "the limit {} of an integral in {:?}",
                        crate::core::function::tuple(items.to_vec()),
                        self.text
                    )))
                }
            };
        }
        Ok(result)
    }

    fn sum_node(&self, name: &str, expr: &Basic, rest: &[Argument]) -> PolyResult<Basic> {
        use crate::concrete::expr_with_limits::{node, product_, sum_};
        let mut triples: Vec<(Basic, Basic, Basic)> = Vec::new();
        for a in rest {
            match a.items.as_slice() {
                [k, low, high] if a.grouped => triples.push((self.the_symbol(k)?, low.clone(), high.clone())),
                _ => {
                    return Err(unsupported(format!(
                        "{} requires values for lower and upper bounds in {:?}",
                        name, self.text
                    )))
                }
            }
        }
        if triples.is_empty() {
            return Err(unsupported(format!("{} requires limits in {:?}", name, self.text)));
        }
        let head: Head = if name == "Sum" { Head::Sum } else { Head::Product };
        if !self.evaluate {
            return node(head, expr, &triples);
        }
        let limits: Vec<Basic> = triples
            .into_iter()
            .map(|(k, a, b)| crate::core::function::tuple(vec![k, a, b]))
            .collect();
        if name == "Sum" {
            sum_(expr, &limits)
        } else {
            product_(expr, &limits)
        }
    }

    fn derivative_node(&self, expr: &Basic, rest: &[Argument]) -> PolyResult<Basic> {
        let mut counts: Vec<(Basic, Basic)> = Vec::new();
        let mut after_symbol: bool = false;
        for a in rest {
            if a.grouped {
                let [x, order] = a.items.as_slice() else {
                    return Err(unsupported(format!(
                        "the variable {} of a derivative in {:?}",
                        crate::core::function::tuple(a.items.clone()),
                        self.text
                    )));
                };
                // (x, 2), or a symbolic order (x, n)
                counts.push((self.the_symbol(x)?, order.clone()));
                after_symbol = false;
            } else if crate::core::expr::is_integer_class(&a.items[0]) {
                match counts.last_mut() {
                    Some(last) if after_symbol => last.1 = a.items[0].clone(),
                    _ => {
                        return Err(unsupported(format!(
                            "the order {} must follow a variable in {:?}",
                            a.items[0], self.text
                        )))
                    }
                }
                after_symbol = false;
            } else {
                counts.push((self.the_symbol(&a.items[0])?, Basic::one()));
                after_symbol = true;
            }
        }
        if rest.is_empty() {
            counts.push((self.the_free_symbol(expr)?, Basic::one()));
        }
        for (_, order) in &counts {
            check_order(order).map_err(|e| unsupported(e.to_string()))?;
        }
        let mut inner: Basic = expr.clone();
        if self.evaluate {
            // SymPy's constructor: the orders 0 dropped, the derivative of a
            // derivative merged
            counts.retain(|(_, n)| *n != Basic::zero());
            if matches!(expr.head(), Head::Derivative) {
                let mut orders: Vec<(Basic, Basic)> = crate::core::function::derivative_orders(expr);
                orders.append(&mut counts);
                counts = orders;
                inner = expr.args()[0].clone();
            }
            if counts.is_empty() {
                return Ok(inner);
            }
        }
        // (an order which is not a nonnegative integer is refused)
        self.refused(crate::core::function::derivative_node_orders(&inner, &counts))
    }

    // -- Piecewise: pairs of an expression and a Boolean formula

    /// `to_boolean(e)`: `ParseUnsupported` for what is no formula.
    fn to_boolean(&self, e: Basic) -> PolyResult<Basic> {
        if is_formula(&e) {
            Ok(e)
        } else {
            Err(unsupported(format!(
                "expecting bool or Boolean, not `{}`. in {:?}",
                e, self.text
            )))
        }
    }

    /// `Piecewise((e1, c1), (e2, c2), ...)` as `str` prints it
    /// (`piecewise_node`).
    fn piecewise(&mut self) -> PolyResult<Basic> {
        use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise, piecewise_node};
        self.expect("(")?;
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        loop {
            self.expect("(")?;
            let e: Basic = self.sum()?;
            self.expect(",")?;
            let found: Basic = self.comparison()?;
            pairs.push((e, self.to_boolean(found)?));
            self.expect(")")?;
            if *self.peek() != op(",") {
                break;
            }
            self.take();
        }
        self.expect(")")?;
        if !self.evaluate {
            return Ok(piecewise_node(
                pairs.iter().map(|(e, c)| expr_cond_pair(e, c)).collect(),
            ));
        }
        self.refused(piecewise(&pairs))
    }

    /// The result, a type or value error as `ParseUnsupported`.
    fn refused(&self, result: PolyResult<Basic>) -> PolyResult<Basic> {
        match result {
            Err(PolyError::Type(m) | PolyError::Value(m)) => Err(unsupported(format!("{} in {:?}", m, self.text))),
            other => other,
        }
    }

    // -- the Boolean formulas (`_BooleanParser`)

    /// The Boolean formulas above the expressions, with Python's precedence of
    /// the operators: one comparison `<`, `<=`, `>`, `>=` of two expressions,
    /// then `|`, then `^`, then `&`, then `~`; a formula in parentheses, the
    /// constants and the calls of the connectives and of the relations are
    /// operands. A symbol is a Boolean variable where an operator asks for one.
    fn formula(&mut self) -> PolyResult<Basic> {
        let found: Basic = self.comparison()?;
        if *self.peek() != Token::End {
            return Err(unsupported(format!("unexpected {:?} in {:?}", self.peek(), self.text)));
        }
        if !is_formula(&found) {
            // an expression alone is read by the parser of the expressions
            return Err(unsupported(format!("no Boolean formula in {:?}", self.text)));
        }
        Ok(found)
    }

    fn connective(&self, name: &str, items: Vec<Basic>) -> PolyResult<Basic> {
        // (what is no Boolean: 2 ^ 3, which SymPy refuses too)
        let operands: Vec<Basic> = items
            .into_iter()
            .map(|e| self.to_boolean(e))
            .collect::<PolyResult<_>>()?;
        if !self.evaluate {
            let head: Head = match name {
                "Not" => Head::Not,
                "And" => Head::And,
                "Or" => Head::Or,
                _ => Head::Xor,
            };
            return Ok(Basic::new(head, operands));
        }
        Ok(match name {
            "Not" => logic::not_(&operands[0]),
            "And" => logic::and_(&operands),
            "Or" => logic::or_(&operands),
            _ => logic::xor(&operands),
        })
    }

    fn chain(
        &mut self,
        operator: &str,
        name: &str,
        operand: fn(&mut Parser<'a>) -> PolyResult<Basic>,
    ) -> PolyResult<Basic> {
        let mut items: Vec<Basic> = vec![operand(self)?];
        while *self.peek() == op(operator) {
            self.take();
            items.push(operand(self)?);
        }
        if items.len() == 1 {
            Ok(items.remove(0))
        } else {
            self.connective(name, items)
        }
    }

    fn disjunction(&mut self) -> PolyResult<Basic> {
        self.chain("|", "Or", Parser::exclusive)
    }

    fn exclusive(&mut self) -> PolyResult<Basic> {
        self.chain("^", "Xor", Parser::conjunction)
    }

    fn conjunction(&mut self) -> PolyResult<Basic> {
        self.chain("&", "And", Parser::negation)
    }

    fn negation(&mut self) -> PolyResult<Basic> {
        if *self.peek() == op("~") {
            self.take();
            let inner: Basic = self.deeper(1, Parser::negation)?;
            return self.connective("Not", vec![inner]);
        }
        self.operand()
    }

    /// A formula, or the comparison of two expressions: the comparisons bind
    /// less than the connectives in Python (`x < y & z` compares `x` with
    /// `y & z`, which SymPy refuses too), so that a relation under a connective
    /// is in parentheses, as it is printed.
    fn comparison(&mut self) -> PolyResult<Basic> {
        let left: Basic = self.disjunction()?;
        let Some(relation) = comparison_of(self.peek()) else {
            return Ok(left);
        };
        self.take();
        let right: Basic = self.disjunction()?;
        if !is_expr(&left) || !is_expr(&right) || comparison_of(self.peek()).is_some() {
            // a formula compared, or a chain of comparisons
            return Err(unsupported(format!("a comparison in {:?}", self.text)));
        }
        self.relation(relation, &left, &right)
    }

    fn relation(&self, relation: RelOp, left: &Basic, right: &Basic) -> PolyResult<Basic> {
        use crate::core::relational as r;
        if !self.evaluate {
            return Ok(r::rel(relation, left, right));
        }
        // (an order of numbers which are not real: I < 1)
        self.refused(match relation {
            RelOp::Eq => r::eq(left, right),
            RelOp::Ne => r::ne(left, right),
            RelOp::Lt => r::lt(left, right),
            RelOp::Le => r::le(left, right),
            RelOp::Gt => r::gt(left, right),
            RelOp::Ge => r::ge(left, right),
        })
    }

    fn operand(&mut self) -> PolyResult<Basic> {
        let called: bool = self.tokens.get(self.position + 1) == Some(&op("("));
        if let Token::Name(name) = self.peek().clone() {
            if TRUTH_NAMES.contains(&name.as_str()) && !called {
                self.take();
                return Ok(logic::boolean(name == "true" || name == "True"));
            }
            if BOOLEAN_CALLS.contains(&name.as_str()) && called {
                self.take();
                self.take();
                let mut arguments: Vec<Basic> = Vec::new();
                if *self.peek() != op(")") {
                    arguments.push(self.deeper(5, Parser::comparison)?);
                    while *self.peek() == op(",") {
                        self.take();
                        arguments.push(self.deeper(5, Parser::comparison)?);
                    }
                }
                self.expect(")")?;
                return self.called(&name, arguments);
            }
        }
        if *self.peek() == op("(") {
            // a formula in parentheses; an expression in parentheses is a factor of a larger one
            let start: usize = self.position;
            self.take();
            let inner: Option<Basic> = match self
                .deeper(5, Parser::comparison)
                .and_then(|e| self.expect(")").map(|()| e))
            {
                Ok(e) => Some(e),
                Err(error) if is_unsupported(&error) => None,
                Err(error) => return Err(error),
            };
            if let Some(inner) = inner.filter(is_formula) {
                if ["+", "-", "*", "/", "**"].iter().any(|o| *self.peek() == op(o)) {
                    return Err(unsupported(format!("arithmetic on a formula in {:?}", self.text)));
                }
                return Ok(inner);
            }
            self.position = start;
        }
        self.sum()
    }

    fn called(&self, name: &str, arguments: Vec<Basic>) -> PolyResult<Basic> {
        if matches!(name, "And" | "Or" | "Xor") || (name == "Not" && arguments.len() == 1) {
            return self.connective(name, arguments);
        }
        if let (Some(relation), [left, right]) = (relation_named(name), arguments.as_slice()) {
            if is_expr(left) && is_expr(right) {
                return self.relation(relation, left, right);
            }
        }
        let operands: Vec<Basic> = arguments
            .into_iter()
            .map(|e| self.to_boolean(e))
            .collect::<PolyResult<_>>()?;
        match (name, operands.as_slice()) {
            ("Implies", [a, b]) if self.evaluate => Ok(logic::implies(a, b)),
            ("Implies", [_, _]) => Ok(Basic::new(Head::Implies, operands)),
            ("ITE", [c, a, b]) if self.evaluate => Ok(logic::ite(c, a, b)),
            ("ITE", [_, _, _]) => Ok(Basic::new(Head::Ite, operands)),
            ("Equivalent", [_, ..]) if self.evaluate => Ok(logic::equivalent(&operands)),
            ("Equivalent", [_, ..]) => Ok(Basic::new(Head::Equivalent, operands)),
            _ => Err(unsupported(format!("{}(...) in {:?}", name, self.text))),
        }
    }

    /// The function `name` at `args`: `ParseUnsupported` for a wrong number of
    /// arguments (`sin(x, 2)`, issue #78); `keyword`: the call says
    /// `evaluate=`, which only SymPy's functions take.
    fn function(&self, name: &str, args: Vec<Basic>, keyword: bool) -> PolyResult<Basic> {
        let name: &str = if PYTHON_BUILTINS.contains(&name) {
            if keyword {
                return Err(unsupported(format!("{}(..., evaluate=...) in {:?}", name, self.text)));
            }
            match (name, args.as_slice()) {
                ("pow", [a, b]) => return self.pow(a, b),
                ("abs", _) => "Abs",
                ("max", _) => "Max",
                ("min", _) => "Min",
                // round(x), len(x), sum(x), id(x): Python's functions, not undefined functions named so
                // (sympy/sympy#32051 PS26)
                _ => return Err(unsupported(format!("{}(...) in {:?}", name, self.text))),
            }
        } else {
            name
        };
        if keyword && matches!(name, "Rational" | "Integer") {
            return Err(unsupported(format!("{} of {:?} in {:?}", name, args, self.text)));
        }
        // the callables of any number of arguments (`*args`): the TypeError or
        // the ValueError is raised inside them, and escapes
        const ANY_NUMBER: [&str; 14] = [
            "Abs",
            "RisingFactorial",
            "FallingFactorial",
            "Rem",
            "_erfs",
            "DiracDelta",
            "Heaviside",
            "LambertW",
            "Id",
            "_besseli",
            "_besselk",
            "_eis",
            "_airyais",
            "_airybis",
        ];
        let given: usize = args.len();
        self.function_at(name, args, keyword).map_err(|error| {
            if crate::functions::is_wrong_number_of_arguments(&error) && !ANY_NUMBER.contains(&name) {
                self.wrong_number(name, given)
            } else {
                error
            }
        })
    }

    fn wrong_number(&self, name: &str, given: usize) -> PolyError {
        unsupported(format!("{} with {} arguments in {:?}", name, given, self.text))
    }

    fn no_expression(&self) -> PolyError {
        unsupported(format!("{:?} is not an expression", self.text))
    }

    fn function_at(&self, name: &str, args: Vec<Basic>, keyword: bool) -> PolyResult<Basic> {
        if name == "Rational" || name == "Integer" {
            let bound: usize = if name == "Rational" { 2 } else { 1 };
            let integers: Option<Vec<Int>> = args
                .iter()
                .map(|a| a.as_rational().filter(|v| v.is_int()).map(|v| v.numerator().clone()))
                .collect();
            let Some(values) = integers.filter(|v| !v.is_empty() && v.len() <= bound) else {
                return Err(unsupported(format!("{} of {:?} in {:?}", name, args, self.text)));
            };
            let q: Int = values.get(1).cloned().unwrap_or(Int::ONE);
            return crate::core::mul::div(&Basic::integer(values[0].clone()), &Basic::integer(q));
        }
        let arity = |n: usize| -> PolyResult<()> {
            if args.len() == n {
                Ok(())
            } else {
                Err(crate::functions::wrong_number_of_arguments(name, (n, n), args.len()))
            }
        };
        if name == "Mod" && args.len() == 2 {
            // Mod is an application of the core, not a defined function:
            // without this it would be read as an undefined function
            return self.modulo(&args[0], &args[1]);
        }
        if !self.evaluate {
            // the roots are functions which build powers: unevaluated ones here
            let unevaluated = |exponent: Basic| Basic::new(Head::Pow, vec![args[0].clone(), exponent]);
            if name == "sqrt" && args.len() == 1 {
                return Ok(unevaluated(Basic::half()));
            }
            if name == "cbrt" && args.len() == 1 {
                return Ok(unevaluated(crate::core::mul::div(&Basic::one(), &Basic::int(3))?));
            }
            if name == "root" && args.len() == 2 {
                if let Some(k) = args[1].as_rational().filter(|v| v.is_int() && !v.is_zero()) {
                    let q: Basic = Basic::integer(k.numerator().clone());
                    return Ok(unevaluated(crate::core::mul::div(&Basic::one(), &q)?));
                }
            }
        }
        // Python's order: the class itself without evaluation, then the plain
        // callables (also without evaluation), then the class's `apply`
        if !self.evaluate && !(name == "log" && args.len() == 2) {
            if let Some(f) = function_named(name) {
                if crate::functions::is_node_arity(f, args.len()) {
                    return Ok(Basic::new(Head::Function(f), args));
                }
            }
        }
        {
            match name {
                "sqrt" => {
                    arity(1)?;
                    return crate::core::power::pow(&args[0], &Basic::half());
                }
                "cbrt" => {
                    arity(1)?;
                    return crate::core::power::pow(&args[0], &crate::core::mul::div(&Basic::one(), &Basic::int(3))?);
                }
                "root" => {
                    if args.len() != 2 && args.len() != 3 {
                        return Err(crate::functions::wrong_number_of_arguments(name, (2, 3), args.len()));
                    }
                    let exponent: Basic = crate::core::mul::div(&Basic::one(), &args[1])?;
                    let principal: Basic = crate::core::power::pow(&args[0], &exponent)?;
                    if args.len() == 3 && args[2] != Basic::zero() {
                        let twice: Basic = crate::core::mul::mul(&[Basic::int(2), args[2].clone()])?;
                        let unit: Basic =
                            crate::core::power::pow(&Basic::negative_one(), &crate::core::mul::div(&twice, &args[1])?)?;
                        return crate::core::mul::mul(&[principal, unit]);
                    }
                    return Ok(principal);
                }
                "log" | "ln" if args.len() == 2 => {
                    return crate::functions::elementary::exponential::log_base(&args[0], &args[1])
                }
                "ln" => {
                    arity(1)?;
                    return crate::functions::elementary::exponential::log(&args[0]);
                }
                _ => {}
            }
        }
        if name == "hyper" && args.len() == 3 && args[..2].iter().all(|a| matches!(a.head(), Head::Tuple)) {
            // hyper(ap, bq, z), as sstr prints it
            let (ap, bq) = (args[0].args(), args[1].args());
            if !self.evaluate {
                return Ok(crate::functions::special::hyper::hyper_node(
                    ap.to_vec(),
                    bq.to_vec(),
                    args[2].clone(),
                ));
            }
            return crate::functions::special::hyper::hyper(ap, bq, &args[2]);
        }
        if let Some(f) = function_named(name) {
            return crate::functions::apply_function(f, &args);
        }
        if let Some(result) = self.plain(name, &args)? {
            return Ok(result);
        }
        if keyword || crate::core::foreign_names::is_sympy_callable(name) {
            // Eq(x, y), Derivative(f(x), x), O(x), S(1): a class or a function
            // of SymPy which this parser has not, no undefined function
            return Err(unsupported(format!("{}(...) in {:?}", name, self.text)));
        }
        Arc::new(UndefinedFunction::new(name, None, &[])).apply(args)
    }

    /// The plain callables of `sympy_extras.functions` (`_function_of`), `None`
    /// for another name.
    fn plain(&self, name: &str, args: &[Basic]) -> PolyResult<Option<Basic>> {
        use crate::functions::elementary::{complexes, miscellaneous, piecewise, polar};
        use crate::functions::special::{delta_functions, polynomials, spherical_harmonics};
        let wrong =
            |low: usize, high: usize| crate::functions::wrong_number_of_arguments(name, (low, high), args.len());
        let of = |f: Function| crate::functions::apply_function(f, args);
        Ok(Some(match (name, args) {
            ("abs_", _) => of(Function::Abs)?,
            ("lambertw", _) => of(Function::LambertW)?,
            ("heaviside", _) => of(Function::Heaviside)?,
            ("Eijk", _) => of(Function::LeviCivita)?,
            ("max_", _) => miscellaneous::max_(args)?,
            ("min_", _) => miscellaneous::min_(args)?,
            ("ff", [x, k]) => crate::functions::combinatorial::factorials::ff(x, k)?,
            ("rf", [x, k]) => crate::functions::combinatorial::factorials::rf(x, k)?,
            ("E1", [z]) => crate::functions::apply_function(Function::Expint, &[Basic::one(), z.clone()])?,
            ("dirac_delta", [x]) => delta_functions::dirac_delta(x, None)?,
            ("dirac_delta", [x, k]) => delta_functions::dirac_delta(x, Some(k))?,
            ("Id", [x]) => x.clone(),
            ("Ynm_c", [n, m, theta, phi]) => spherical_harmonics::ynm_c(n, m, theta, phi)?,
            ("chebyshevt_root", [n, k]) => polynomials::chebyshevt_root(n, k)?,
            ("chebyshevu_root", [n, k]) => polynomials::chebyshevu_root(n, k)?,
            ("jacobi_normalized", [n, a, b, x]) => polynomials::jacobi_normalized(n, a, b, x)?,
            ("piecewise_fold", [e]) => piecewise::piecewise_fold(e, None)?,
            ("unbranched_argument", [z]) => polar::unbranched_argument(z)?,
            ("unpolarify", [e]) => polar::unpolarify(e, false)?,
            ("pcfu", [a, z]) => crate::functions::special::parabolic_cylinder::pcfu(a, z)?,
            ("pcfu", _) => return Err(wrong(2, 2)),
            ("to_foxh", [e]) => crate::functions::special::foxh::to_foxh(e)?,
            ("to_foxh", _) => return Err(wrong(1, 1)),
            // (the pair of polarify is no expression)
            ("polarify", [_]) => return Err(self.no_expression()),
            ("E1" | "Id" | "piecewise_fold" | "polarify" | "unbranched_argument" | "unpolarify", _) => {
                return Err(wrong(1, 1))
            }
            ("ff" | "rf" | "chebyshevt_root" | "chebyshevu_root", _) => return Err(wrong(2, 2)),
            ("dirac_delta", _) => return Err(wrong(1, 2)),
            ("Ynm_c" | "jacobi_normalized", _) => return Err(wrong(4, 4)),
            ("identity_function", []) => return Err(self.no_expression()),
            ("identity_function", _) => return Err(self.wrong_number(name, args.len())),
            // the list of zeros is no expression
            ("jn_zeros", [n, k] | [n, k, _]) if n.as_rational().is_some() && k.as_rational().is_some() => {
                let negative = |e: &Basic| e.as_rational().is_some_and(|v| v.to_int().value() < Int::ZERO);
                let some: bool = k.as_rational().is_some_and(|v| v.to_int().value() > Int::ZERO);
                return Err(if some && negative(n) {
                    crate::error::value_error("v cannot be negative".to_string())
                } else {
                    self.no_expression()
                });
            }
            ("ExprCondPair", [_, c]) if c.is_symbol() => return Err(self.no_expression()),
            // these take sequences or give no expression: the call of
            // expressions is a TypeError
            (
                "hyper" | "Hyper" | "meijerg" | "MeijerG" | "foxh" | "FoxH" | "Piecewise" | "piecewise"
                | "ExprCondPair" | "bspline_basis" | "bspline_basis_set" | "jn_zeros",
                _,
            ) => {
                let accepted: bool = match name {
                    "hyper" | "Hyper" | "bspline_basis_set" => args.len() == 3,
                    "meijerg" | "MeijerG" | "foxh" | "FoxH" => args.len() == 5,
                    "bspline_basis" => args.len() == 4,
                    "ExprCondPair" => args.len() == 2,
                    "jn_zeros" => args.len() == 2 || args.len() == 3,
                    _ => true,
                };
                if !accepted {
                    return Err(self.wrong_number(name, args.len()));
                }
                return Err(PolyError::Type(format!(
                    "{} does not take the expressions of {:?}",
                    name, self.text
                )));
            }
            ("transpose", [x]) if !self.evaluate => {
                Basic::new(Head::Function(super::basic::Function::Transpose), vec![x.clone()])
            }
            ("adjoint", [x]) if !self.evaluate => {
                Basic::new(Head::Function(super::basic::Function::Adjoint), vec![x.clone()])
            }
            ("Rem", [p, q]) if !self.evaluate => {
                Basic::new(Head::Function(super::basic::Function::Rem), vec![p.clone(), q.clone()])
            }
            ("transpose", [x]) => complexes::transpose(x)?,
            ("adjoint", [x]) => complexes::adjoint(x)?,
            ("Rem" | "rem", [p, q]) => miscellaneous::rem(p, q)?,
            ("real_root", [x]) => miscellaneous::real_root(x, None)?,
            ("real_root", [x, n]) => miscellaneous::real_root(x, Some(n))?,
            ("transpose" | "adjoint", _) => return Err(wrong(1, 1)),
            ("Rem", _) => {
                return Err(crate::error::value_error(if args.len() > 2 {
                    "too many values to unpack (expected 2)".to_string()
                } else {
                    format!("not enough values to unpack (expected 2, got {})", args.len())
                }))
            }
            ("rem", _) => return Err(wrong(2, 2)),
            ("real_root", _) => return Err(wrong(1, 2)),
            _ => return Ok(None),
        }))
    }

    /// The sum of `terms`; without evaluation one node for a chain `x + y + z`
    /// (as SymPy's `parse_expr` builds it: binary nodes nested 500 deep made
    /// the printer recurse too deep, sympy/sympy#32051 PS16), a group in
    /// parentheses stays one term.
    fn add(&self, terms: Vec<Basic>) -> PolyResult<Basic> {
        self.joined(terms, Head::Add, crate::core::add::add)
    }

    /// The product of `factors`, as `add` for the sums.
    fn mul(&self, factors: Vec<Basic>) -> PolyResult<Basic> {
        self.joined(factors, Head::Mul, crate::core::mul::mul)
    }

    fn joined(
        &self,
        mut items: Vec<Basic>,
        head: Head,
        evaluated: fn(&[Basic]) -> PolyResult<Basic>,
    ) -> PolyResult<Basic> {
        if items.len() == 1 {
            return Ok(items.remove(0));
        }
        if !self.evaluate {
            return Ok(Basic::new(head, items));
        }
        let mut rest = items.into_iter();
        let mut e: Basic = rest.next().expect("an item");
        for item in rest {
            e = evaluated(&[e, item])?;
        }
        Ok(e)
    }

    fn modulo(&self, a: &Basic, b: &Basic) -> PolyResult<Basic> {
        if !self.evaluate {
            return Ok(Basic::new(Head::Function(Function::Mod), vec![a.clone(), b.clone()]));
        }
        match crate::core::modulo::modulo(a, b) {
            // Mod(x, 0), x % 0: Python's error, which escaped sympify
            Err(PolyError::ZeroDivision(_)) => Err(unsupported(format!("modulo by zero in {:?}", self.text))),
            other => other,
        }
    }

    /// `a // b`: the floor of the quotient, as SymPy's `Expr.__floordiv__`.
    fn floor_quotient(&self, a: &Basic, b: &Basic) -> PolyResult<Basic> {
        let quotient: Basic = self.mul(vec![a.clone(), self.pow(b, &Basic::int(-1))?])?;
        if self.evaluate {
            crate::functions::apply_function(Function::Floor, &[quotient])
        } else {
            Ok(Basic::new(Head::Function(Function::Floor), vec![quotient]))
        }
    }

    fn number(&self, text: &str) -> PolyResult<Basic> {
        if let Some(real) = text.strip_suffix(['j', 'J']) {
            // one number, 2*I as parse_expr writes it: 1/2j is 1/(2*I) = -I/2 and 2j**2 is -4
            // (sympy/sympy#32051 PS1: SymPy read 1/2*I and 2*I**2)
            return self.mul(vec![number(real)?, Basic::imaginary_unit()]);
        }
        number(text)
    }

    fn negate(&self, a: &Basic) -> PolyResult<Basic> {
        if !self.evaluate && a.is_number_class() {
            return crate::core::mul::neg(a);
        }
        self.mul(vec![Basic::negative_one(), a.clone()])
    }

    fn pow(&self, a: &Basic, b: &Basic) -> PolyResult<Basic> {
        if self.evaluate {
            crate::core::power::pow(a, b)
        } else {
            Ok(Basic::new(Head::Pow, vec![a.clone(), b.clone()]))
        }
    }
}

/// A repeated decimal `pre.post[repetend]`, an exact number: `0.[3]` is 1/3,
/// `1.5[0]` is 3/2 (SymPy raised a `TypeError` for a repetend of zeros,
/// sympy/sympy#32051 PS15), one number also without evaluation (PS31).
fn repeated(text: &str) -> Option<Basic> {
    let (decimal, repetend) = text.strip_suffix(']')?.split_once('[')?;
    let (pre, post) = decimal.split_once('.')?;
    let integer = |digits: &str| -> Option<Int> {
        if digits.is_empty() {
            Some(Int::ZERO)
        } else {
            digits.parse::<Int>().ok()
        }
    };
    let ten: Int = Int::from(10);
    let scale: Int = ten.pow(post.len());
    let nines: Int = ten.pow(repetend.len()) - Int::ONE;
    let value: Rat = rat_from_parts(integer(pre)? * &scale + integer(post)?, scale.clone())
        + rat_from_parts(integer(repetend)?, scale * nines);
    Some(Basic::from_rational(value))
}

fn number(text: &str) -> PolyResult<Basic> {
    if text.ends_with(']') {
        return repeated(text).ok_or_else(|| unsupported(text.to_string()));
    }
    if text.chars().all(|c| c.is_ascii_digit()) {
        return Ok(Basic::integer(
            text.parse::<Int>().map_err(|_| unsupported(text.to_string()))?,
        ));
    }
    crate::core::sympify::float_from_str(text)
}

fn is_native_constant(text: &str) -> bool {
    matches!(
        text,
        "pi" | "E" | "I" | "oo" | "zoo" | "nan" | "EulerGamma" | "Catalan" | "GoldenRatio" | "TribonacciConstant"
    )
}

fn named(text: &str) -> Basic {
    match text {
        "pi" => Basic::pi(),
        "E" => Basic::e(),
        "I" => Basic::imaginary_unit(),
        "oo" => Basic::oo(),
        "zoo" => Basic::zoo(),
        "nan" => Basic::nan(),
        "EulerGamma" => Basic::euler_gamma(),
        "Catalan" => Basic::catalan(),
        "GoldenRatio" => Basic::golden_ratio(),
        "TribonacciConstant" => Basic::tribonacci_constant(),
        _ => Symbol::new(text, &[]).0,
    }
}

/// The expression of `text` (`parse`): `ParseUnsupported` (a `Value`
/// error) outside the grammar.
pub fn parse(text: &str, evaluate: bool) -> PolyResult<Basic> {
    let e: Basic = Parser {
        tokens: tokens(text)?,
        position: 0,
        evaluate,
        text,
        depth: 0,
    }
    .parse()?;
    if matches!(e.head(), Head::Tuple) {
        // (the tuples are read as the parameters of a printed hyper only)
        return Err(unsupported(format!("expected ')' in {:?}", text)));
    }
    Ok(e)
}

/// The Boolean formula of `text` (`parse_boolean`): the connectives `~`, `&`,
/// `^`, `|` as the printers write them, comparisons, the constants and the
/// calls of the connectives and of the relations (`ParseUnsupported` outside
/// the grammar, and for an expression which is no formula). `^` is the
/// exclusive or, as SymPy's `parse_expr` reads it.
pub fn parse_boolean(text: &str, evaluate: bool) -> PolyResult<Basic> {
    Parser {
        tokens: tokens(text)?,
        position: 0,
        evaluate,
        text,
        depth: 0,
    }
    .formula()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;

    #[test]
    fn hyper_with_tuples() {
        // sstr prints hyper((1, n/2 + 1/2), (n/2 + 3/2,), z): parse failed
        // with `expected ")"` (no tuples), so a printed hyper could not be
        // read back
        for text in [
            "hyper((1, n/2 + 1/2), (n/2 + 3/2,), z**2)",
            "hyper((), (3/2,), -z)",
            "x*hyper((1/4, -p), (5/4,), -b*x**4)",
        ] {
            let e = parse(text, true).unwrap();
            assert_eq!(parse(&sstr(&e), true).unwrap(), e, "{text}");
            assert!(e.preorder().iter().any(|n| matches!(n.head(), Head::Hyper)), "{text}");
        }
        // a piecewise expression and an ITE as they are printed
        for text in [
            "Piecewise((x, x > 0), (-x, True))",
            "Piecewise((1, (x < 1) & (x > 0)), (y, y >= x))",
        ] {
            let e = parse(text, true).unwrap();
            assert!(matches!(e.head(), Head::Piecewise), "{text}");
            assert_eq!(parse(&sstr(&e), true).unwrap(), e, "{text}");
        }
        let e = parse_boolean("ITE(x > 0, y > 1, y < 0)", true).unwrap();
        assert!(matches!(e.head(), Head::Ite));
        assert_eq!(parse_boolean(&sstr(&e), true).unwrap(), e);
        // the nodes with limits, and the decimal numbers
        let shown = |text: &str| parse(text, true).unwrap().to_string();
        assert_eq!(shown("Integral(x**2, (x, 0, 1))"), "Integral(x**2, (x, 0, 1))");
        assert_eq!(
            shown("Integral(x*y, x, (y, 0, 1))"),
            "Integral(Integral(x*y, x), (y, 0, 1))"
        );
        assert_eq!(shown("Derivative(f(x), x, 2)"), "Derivative(f(x), (x, 2))");
        assert_eq!(shown("Limit(1/x, x, 0, dir='-')"), "Limit(1/x, x, 0, dir='-')");
        assert!(is_unsupported(&parse("Sum(x, x)", true).unwrap_err()));
        assert_eq!(shown("2/3 + 0.5"), "1.16666666666667");
        assert_eq!(shown("Acos(x)"), "Acos(x)");
        // a parenthesised expression is no tuple
        assert_eq!(parse("(x + 1)*2", true).unwrap(), parse("2*x + 2", true).unwrap());
    }

    /// sympy/sympy#32051.
    #[test]
    fn numbers_operators_and_builtins() {
        let shown = |text: &str| parse(text, true).unwrap().to_string();
        for (text, expected) in [
            ("1/2j", "-I/2"),
            ("2j**2", "-4"),
            ("0.[3]", "1/3"),
            ("1.2[34]", "611/495"),
            (".[1]", "1/9"),
            ("2.[9]", "3"),
            ("1.5[0]", "3/2"),
            ("7 // 2 // 2", "1"),
            ("-7 % 3", "2"),
            ("7 % 4 * 2", "6"),
            ("7.5 % 2", "1.50000000000000"),
            ("-7 % 1.5", "0.500000000000000"),
            ("x % 0.5", "Mod(x, 0.5)"),
            ("abs(x)", "Abs(x)"),
            ("max(1, 2) + pow(x, 2)", "x**2 + 2"),
            ("sin(0, evaluate=False)", "sin(0)"),
        ] {
            assert_eq!(shown(text), expected, "{text}");
        }
        let kept = |text: &str| parse(text, false).unwrap();
        assert_eq!(kept("(x + x) % y").to_string(), "Mod(x + x, y)");
        assert_eq!(kept("sin(0, evaluate=True)"), Basic::zero());
        assert_eq!(kept("x + y - x").args().len(), 3);
        assert_eq!(kept("x + (y + x)").args().len(), 2);
        assert_eq!(kept(&vec!["x"; 500].join("*")).args().len(), 500);
        for text in [
            "x % 0",
            "round(x)",
            "pow(x, 2, 3)",
            "sin(evaluate=False, x)",
            "sin(x, evaluate=1)",
            "abs(x, evaluate=False)",
            "Rational(1, 2, evaluate=False)",
            "1\n2",
        ] {
            assert!(is_unsupported(&parse(text, true).unwrap_err()), "{text}");
        }
        let nested = |n: usize| format!("{}x{}", "(".repeat(n), ")".repeat(n));
        assert!(parse(&nested(100), true).is_ok());
        assert!(is_unsupported(&parse(&nested(100_000), true).unwrap_err()));
        assert!(is_unsupported(&parse_boolean(&nested(400), true).unwrap_err()));
        assert!(is_unsupported(
            &parse(&format!("{}x", "-".repeat(100_000)), true).unwrap_err()
        ));
    }
}
