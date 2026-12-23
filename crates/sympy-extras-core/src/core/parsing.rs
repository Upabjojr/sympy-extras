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
//! Decimal numbers need `Float`, which the Rust core does not have
//! (`NotImplemented`); the plain callables of `sympy_extras.functions`
//! which are no function head (`meijerg`, `piecewise_fold`, ...) are
//! `NotImplemented` too, except `sqrt`, `cbrt`, `root`, `ln` and the
//! two-argument `log`. Outside the grammar: `ParseUnsupported`, a `Value`
//! error.

use std::sync::Arc;

use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::is_expr;
use crate::core::logic::{self, is_boolean};
use crate::core::symbol::Symbol;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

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
];

/// The function head of a SymPy name.
pub fn function_named(name: &str) -> Option<Function> {
    FUNCTIONS.iter().find(|(_, n)| *n == name).map(|(f, _)| *f)
}

fn unsupported(message: String) -> PolyError {
    PolyError::Value(format!("ParseUnsupported: {}", message))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Number(String),
    Name(String),
    Op(String),
    End,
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
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) {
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
            out.push(Token::Number(chars[start..k].iter().collect()));
            i = k;
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start: usize = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Token::Name(chars[start..i].iter().collect()));
        } else if c == '*' && i + 1 < chars.len() && chars[i + 1] == '*' {
            out.push(Token::Op("**".to_string()));
            i += 2;
        } else if (c == '<' || c == '>') && i + 1 < chars.len() && chars[i + 1] == '=' {
            out.push(Token::Op(chars[i..i + 2].iter().collect()));
            i += 2;
        } else if "-+*/(),<>&|^~".contains(c) {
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

struct Parser<'a> {
    tokens: Vec<Token>,
    position: usize,
    evaluate: bool,
    text: &'a str,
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
        let mut e: Basic = self.product()?;
        while *self.peek() == op("+") || *self.peek() == op("-") {
            let plus: bool = self.take() == op("+");
            let right: Basic = self.product()?;
            let right: Basic = if plus { right } else { self.negate(&right)? };
            e = self.add(&e, &right)?;
        }
        Ok(e)
    }

    fn product(&mut self) -> PolyResult<Basic> {
        let mut e: Basic = self.unary()?;
        while *self.peek() == op("*") || *self.peek() == op("/") {
            let times: bool = self.take() == op("*");
            let right: Basic = self.unary()?;
            let right: Basic = if times {
                right
            } else {
                self.pow(&right, &Basic::int(-1))?
            };
            e = self.mul(&e, &right)?;
        }
        Ok(e)
    }

    fn unary(&mut self) -> PolyResult<Basic> {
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
        let base: Basic = self.call()?;
        if *self.peek() == op("**") {
            self.take();
            let exponent: Basic = self.unary()?;
            return self.pow(&base, &exponent);
        }
        Ok(base)
    }

    fn call(&mut self) -> PolyResult<Basic> {
        match self.take() {
            Token::Number(text) => number(&text),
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
                if *self.peek() == op("(") {
                    self.take();
                    let mut args: Vec<Basic> = Vec::new();
                    if *self.peek() != op(")") {
                        args.push(self.sum()?);
                        while *self.peek() == op(",") {
                            self.take();
                            args.push(self.sum()?);
                        }
                    }
                    self.expect(")")?;
                    return self.function(&name, args);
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
            let inner: Basic = self.negation()?;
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
                    arguments.push(self.comparison()?);
                    while *self.peek() == op(",") {
                        self.take();
                        arguments.push(self.comparison()?);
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
            let inner: Option<Basic> = match self.comparison().and_then(|e| self.expect(")").map(|()| e)) {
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

    fn function(&self, name: &str, args: Vec<Basic>) -> PolyResult<Basic> {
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
                Err(PolyError::Value(format!(
                    "{}() takes {} arguments ({} given)",
                    name,
                    n,
                    args.len()
                )))
            }
        };
        if name == "Mod" && args.len() == 2 {
            // Mod is an application of the core, not a defined function:
            // without this it would be read as an undefined function
            if self.evaluate {
                return crate::core::modulo::modulo(&args[0], &args[1]);
            }
            return Ok(Basic::new(Head::Function(Function::Mod), args));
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
                if !args.is_empty() {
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
                        return Err(PolyError::Value(format!(
                            "root() takes 2 or 3 arguments ({} given)",
                            args.len()
                        )));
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
            if args.is_empty() {
                return Err(PolyError::Value(format!("{}() takes arguments", name)));
            }
            return crate::functions::apply_function(f, &args);
        }
        if PLAIN.contains(&name) {
            return Err(PolyError::NotImplemented(format!(
                "the function {} in the Rust parser",
                name
            )));
        }
        if crate::core::foreign_names::is_sympy_callable(name) {
            // Eq(x, y), Derivative(f(x), x), O(x), S(1): a class or a function
            // of SymPy which this parser has not, no undefined function
            return Err(unsupported(format!("{}(...) in {:?}", name, self.text)));
        }
        Arc::new(UndefinedFunction::new(name, None, &[])).apply(args)
    }

    fn add(&self, a: &Basic, b: &Basic) -> PolyResult<Basic> {
        if self.evaluate {
            crate::core::add::add(&[a.clone(), b.clone()])
        } else {
            Ok(Basic::new(Head::Add, vec![a.clone(), b.clone()]))
        }
    }

    fn mul(&self, a: &Basic, b: &Basic) -> PolyResult<Basic> {
        if self.evaluate {
            crate::core::mul::mul(&[a.clone(), b.clone()])
        } else {
            Ok(Basic::new(Head::Mul, vec![a.clone(), b.clone()]))
        }
    }

    fn negate(&self, a: &Basic) -> PolyResult<Basic> {
        if !self.evaluate && a.is_number_class() {
            return crate::core::mul::neg(a);
        }
        self.mul(&Basic::negative_one(), a)
    }

    fn pow(&self, a: &Basic, b: &Basic) -> PolyResult<Basic> {
        if self.evaluate {
            crate::core::power::pow(a, b)
        } else {
            Ok(Basic::new(Head::Pow, vec![a.clone(), b.clone()]))
        }
    }
}

/// The names of `sympy_extras.functions` (plain callables and function
/// classes) without a function head in the Rust core (not ported in the
/// parser).
const PLAIN: &[&str] = &[
    "Acos",
    "Acosh",
    "Acot",
    "Acoth",
    "Acsc",
    "Acsch",
    "Adjoint",
    "AiryAi",
    "AiryAiPrime",
    "AiryBi",
    "AiryBiPrime",
    "Andre",
    "AppellF1",
    "Arg",
    "Asec",
    "Asech",
    "Asin",
    "Asinh",
    "AssocLaguerre",
    "AssocLegendre",
    "Atan",
    "Atan2",
    "Atanh",
    "Bell",
    "Bernoulli",
    "BesselI",
    "BesselJ",
    "BesselK",
    "BesselY",
    "Beta",
    "BetaInc",
    "BetaIncRegularized",
    "Binomial",
    "Catalan",
    "Ceiling",
    "ChebyshevT",
    "ChebyshevU",
    "ChiNode",
    "CiNode",
    "Conjugate",
    "Cos",
    "Cosh",
    "Cot",
    "Coth",
    "Csc",
    "Csch",
    "DiGamma",
    "DirichletEta",
    "DivisorSigma",
    "E1",
    "EiNode",
    "Eijk",
    "EllipticE",
    "EllipticF",
    "EllipticK",
    "EllipticPi",
    "Erf",
    "Erf2",
    "Erf2inv",
    "Erfc",
    "Erfcinv",
    "Erfi",
    "Erfinv",
    "Euler",
    "Exp",
    "ExpPolar",
    "Expint",
    "ExprCondPair",
    "Factorial",
    "Factorial2",
    "Fibonacci",
    "Floor",
    "Frac",
    "FresnelC",
    "FresnelS",
    "Gamma",
    "Gegenbauer",
    "Genocchi",
    "Hankel1",
    "Hankel2",
    "Harmonic",
    "Hermite",
    "HermiteProb",
    "Hyper",
    "Id",
    "Im",
    "Jacobi",
    "JacobiSymbol",
    "KroneckerDeltaNode",
    "KroneckerSymbol",
    "Laguerre",
    "LambertW",
    "Legendre",
    "LegendreSymbol",
    "LerchPhi",
    "LeviCivitaNode",
    "LiNode",
    "Log",
    "LogGamma",
    "LowerGamma",
    "Lucas",
    "MarcumQ",
    "MathieuC",
    "MathieuCPrime",
    "MathieuS",
    "MathieuSPrime",
    "MeijerG",
    "Mobius",
    "Motzkin",
    "MultiGamma",
    "OffsetLiNode",
    "Partition",
    "PeriodicArgument",
    "Piecewise",
    "PolarLift",
    "PolyGamma",
    "PolyLog",
    "PrimeNu",
    "PrimeOmega",
    "PrimePi",
    "PrincipalBranch",
    "Re",
    "ReducedTotient",
    "Rem",
    "RiemannXi",
    "Sec",
    "Sech",
    "ShiNode",
    "SiNode",
    "Sign",
    "Sin",
    "Sinc",
    "SingularityFunctionNode",
    "Sinh",
    "SphericalHankel1",
    "SphericalHankel2",
    "SphericalJ",
    "SphericalY",
    "Stieltjes",
    "Subfactorial",
    "Tan",
    "Tanh",
    "Totient",
    "Transpose",
    "TriGamma",
    "Tribonacci",
    "UDivisorSigma",
    "UpperGamma",
    "YnmNode",
    "Ynm_c",
    "Zeta",
    "ZnmNode",
    "abs_",
    "adjoint",
    "bspline_basis",
    "bspline_basis_set",
    "chebyshevt_root",
    "chebyshevu_root",
    "dirac_delta",
    "exp_polar",
    "ff",
    "heaviside",
    "hyper",
    "identity_function",
    "jacobi_normalized",
    "jn_zeros",
    "lambertw",
    "max_",
    "meijerg",
    "min_",
    "periodic_argument",
    "piecewise",
    "piecewise_fold",
    "polar_lift",
    "polarify",
    "principal_branch",
    "real_root",
    "rem",
    "rf",
    "sinc",
    "transpose",
    "unbranched_argument",
    "unpolarify",
];

fn number(text: &str) -> PolyResult<Basic> {
    if text.chars().all(|c| c.is_ascii_digit()) {
        return Ok(Basic::integer(
            text.parse::<Int>().map_err(|_| unsupported(text.to_string()))?,
        ));
    }
    Err(PolyError::NotImplemented(format!(
        "the Float {} (no Float in the Rust core)",
        text
    )))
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
    Parser {
        tokens: tokens(text)?,
        position: 0,
        evaluate,
        text,
    }
    .parse()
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
        // a parenthesised expression is no tuple
        assert_eq!(parse("(x + 1)*2", true).unwrap(), parse("2*x + 2", true).unwrap());
    }
}
