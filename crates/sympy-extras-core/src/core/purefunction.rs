//! Port of `sympy_extras/core/purefunction.py`: functions of one variable
//! written without the variable: `f'`, `(f + g)'`, `f' + g`, `f∘g`.
//!
//! A [`PureFunction`] is a function as a value, as Mathematica's
//! `Derivative[1][f]` or `f'` is. Undefined functions, the functions of the
//! library (`sin`, `exp`), `Lambda` of one variable and constants are pure
//! functions; so are their sums, products, quotients and powers (taken
//! pointwise), their compositions and their derivatives ([`d`]).
//!
//! The variable is hidden: a pure function keeps its value at a private dummy
//! symbol, so that its arithmetic, its derivatives (the product rule, the chain
//! rule, `sin' = cos`) and its canonical form are those of the expressions, and
//! two pure functions are equal when their values at the dummy are. It is never
//! free in the result of [`PureFunction::call`], which puts the argument in its
//! place (at a number, `D(f)(2)` is the `Subs` of SymPy, where a dummy is
//! bound), nor in the printed form, which is point-free (`f' + g'`, `cos`,
//! `f'∘g*g'`).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use super::basic::{Basic, Function, Head, UndefinedFunction};
use super::function::{derivative_node, derivative_orders, diff, has_symbolic_order};
use super::subs::subs;
use super::symbol::{Dummy, Symbol};
use crate::error::{value_error, PolyError, PolyResult};
use crate::integrals::expression::ex;

/// The variable of every pure function: private, so that it never meets a
/// variable of the user (the values are put in its place by `subs`).
fn slot() -> &'static Basic {
    static SLOT: OnceLock<Basic> = OnceLock::new();
    SLOT.get_or_init(|| Dummy::new("xi", &[]).0)
}

/// The slot of a function of several arguments in the printed form,
/// `besselj(2, ·)`.
const PLACEHOLDER: &str = "·";
/// The printed name of the identity function.
const IDENTITY: &str = "id";

/// What [`pure`] turns into a pure function (Python's `FunctionLike`).
pub enum FunctionLike<'a> {
    Pure(&'a PureFunction),
    /// an undefined function
    Undefined(&'a Arc<UndefinedFunction>),
    /// a function of the library
    Library(Function),
    /// a `Lambda` of one variable, or another expression: a constant
    Expression(&'a Basic),
    /// any callable on expressions
    Callable(&'a dyn Fn(&Basic) -> PolyResult<Basic>),
}

/// A function of one variable as a value; see the module. Build them with
/// [`pure`], [`d`] and the methods.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PureFunction {
    body: Basic,
}

impl PureFunction {
    /// The value at the private variable.
    pub fn body(&self) -> &Basic {
        &self.body
    }

    /// The function `x -> expr`.
    pub fn from_expr(expr: &Basic, x: &Basic) -> PolyResult<PureFunction> {
        Ok(PureFunction {
            body: subs(expr, x, slot())?,
        })
    }

    /// The pure function of a `Lambda` of one variable.
    pub fn from_lambda(function: &Basic) -> PolyResult<PureFunction> {
        match super::lambda::variables(function) {
            [x] => PureFunction::from_expr(super::lambda::body(function), x),
            variables => Err(PolyError::Type(format!(
                "a pure function has one variable, {} has {}",
                function,
                variables.len()
            ))),
        }
    }

    /// The value at `value`: `D(f)(x)` is `Derivative(f(x), x)`, `D(f)(2)` is
    /// `Subs(Derivative(f(_x), _x), _x, 2)` (`__call__`, `at`).
    pub fn call(&self, value: &Basic) -> PolyResult<Basic> {
        subs(&self.body, slot(), value)
    }

    /// The function as `Lambda(x, self(x))` (`x` a new dummy by default).
    pub fn as_lambda(&self, x: Option<&Basic>) -> PolyResult<Basic> {
        let variable: Basic = x.cloned().unwrap_or_else(|| Dummy::new("x", &[]).0);
        let value: Basic = self.call(&variable)?;
        super::lambda::lambda(std::slice::from_ref(&variable), &value)
    }

    /// The parameters (the variable is not one).
    pub fn free_symbols(&self) -> BTreeSet<Basic> {
        self.body.free_symbols().into_iter().filter(|s| s != slot()).collect()
    }

    // --- arithmetic, pointwise ---

    pub fn add(&self, other: &PureFunction) -> PolyResult<PureFunction> {
        let body: Basic = (ex(&self.body) + &other.body).get()?;
        Ok(PureFunction { body })
    }

    pub fn sub(&self, other: &PureFunction) -> PolyResult<PureFunction> {
        let body: Basic = (ex(&self.body) + ex(-1) * &other.body).get()?;
        Ok(PureFunction { body })
    }

    pub fn neg(&self) -> PolyResult<PureFunction> {
        let body: Basic = (ex(-1) * &self.body).get()?;
        Ok(PureFunction { body })
    }

    pub fn mul(&self, other: &PureFunction) -> PolyResult<PureFunction> {
        let body: Basic = (ex(&self.body) * &other.body).get()?;
        Ok(PureFunction { body })
    }

    pub fn div(&self, other: &PureFunction) -> PolyResult<PureFunction> {
        let body: Basic = (ex(&self.body) / &other.body).get()?;
        Ok(PureFunction { body })
    }

    pub fn pow(&self, other: &PureFunction) -> PolyResult<PureFunction> {
        let body: Basic = ex(&self.body).pow(&other.body).get()?;
        Ok(PureFunction { body })
    }

    /// The composition `self∘other`: `(f @ g)(x) = f(g(x))` (`__matmul__`).
    pub fn compose(&self, other: &PureFunction) -> PolyResult<PureFunction> {
        Ok(PureFunction {
            body: self.call(&other.body)?,
        })
    }

    // --- calculus ---

    /// The `n`-th derivative (see [`d`]).
    pub fn diff(&self, n: i64, evaluate: bool) -> PolyResult<PureFunction> {
        let order: u64 =
            u64::try_from(n).map_err(|_| value_error(format!("the order of a derivative is not negative: {}", n)))?;
        if order == 0 {
            return Ok(self.clone());
        }
        let counts: [(Basic, u64); 1] = [(slot().clone(), order)];
        let body: Basic = if evaluate {
            diff(&self.body, &counts)?
        } else {
            derivative_node(&self.body, &counts)
        };
        Ok(PureFunction { body })
    }

    /// The unevaluated derivatives evaluated: `(f + g)'` is `f' + g'`.
    pub fn doit(&self) -> PolyResult<PureFunction> {
        Ok(PureFunction {
            body: super::function::doit(&self.body)?,
        })
    }

    // --- printing ---

    /// The point-free form, a `Lambda` where there is none (`__str__`).
    pub fn text(&self) -> PolyResult<String> {
        if let Some(found) = point_free(&self.body, slot())? {
            return Ok(found);
        }
        let names: Vec<String> = self.free_symbols().iter().map(|s| s.to_string()).collect();
        let variable: Basic = match ["x", "t", "u", "s"].iter().find(|n| !names.iter().any(|m| m == *n)) {
            Some(name) => Symbol::new(name, &[]).0,
            None => Dummy::new("x", &[]).0,
        };
        Ok(self.as_lambda(Some(&variable))?.to_string())
    }
}

/// `f` as a pure function: an undefined function, a function of the library
/// (`sin`), a `Lambda` of one variable, a callable on expressions, or a constant
/// (the constant function).
pub fn pure(f: &FunctionLike) -> PolyResult<PureFunction> {
    let refused = |name: &str| PolyError::Type(format!("{} does not take one argument", name));
    let body: Basic = match f {
        FunctionLike::Pure(f) => return Ok((*f).clone()),
        FunctionLike::Expression(e) if matches!(e.head(), Head::Lambda) => return PureFunction::from_lambda(e),
        FunctionLike::Expression(e) => (*e).clone(),
        FunctionLike::Undefined(f) => {
            if f.nargs.as_ref().is_some_and(|n| !n.contains(&1)) {
                return Err(refused(&f.name));
            }
            f.apply(vec![slot().clone()])?
        }
        FunctionLike::Library(f) => {
            if crate::functions::arity(*f).is_some_and(|(least, most)| least > 1 || most < 1) {
                return Err(refused(&format!("{:?}", f)));
            }
            crate::functions::apply_function(*f, std::slice::from_ref(slot()))?
        }
        FunctionLike::Callable(f) => f(slot())?,
    };
    Ok(PureFunction { body })
}

/// The `n`-th derivative of the function `f`, without its variable: `D(f)` is
/// `f'`, `D(f + g)` is `f' + g'`, `D(sin)` is `cos`. Without `evaluate` the
/// derivative stays unevaluated, `(f + g)'`, until [`PureFunction::doit`]
/// (Python's `D`).
pub fn d(f: &FunctionLike, n: i64, evaluate: bool) -> PolyResult<PureFunction> {
    pure(f)?.diff(n, evaluate)
}

// --- the point-free printed form ---

/// `s` in parentheses unless it is one operand: no space or sign outside
/// parentheses (`f`, `f'`, `f'∘g`, `(f + g)'`, `besselj(2, ·)`) (`_wrapped`).
fn wrapped(s: &str) -> String {
    let mut depth: i64 = 0;
    for c in s.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ' ' | '+' | '-' | '*' | '/' if depth == 0 => return format!("({})", s),
            _ => {}
        }
    }
    s.to_string()
}

/// `name` with `n` primes: `f'`, `f''`, `f'''`, `f^(4)` (`_primes`).
fn primes(name: &str, n: &Basic) -> String {
    match (1..=3).find(|k| *n == Basic::int(*k)) {
        Some(k) => format!("{}{}", name, "'".repeat(k as usize)),
        None => format!("{}^({})", name, n),
    }
}

/// The point-free form of `slot -> e`, `None` when a part of it has none
/// (`_point_free`).
fn point_free(e: &Basic, slot: &Basic) -> PolyResult<Option<String>> {
    Ok(display(e, slot)?.map(|shown| shown.to_string()))
}

/// `e` with each function applied to the variable replaced by a symbol named
/// after the function, so that the printer writes the sums, products and
/// powers: `f(xi) + Derivative(g(xi), xi)` is shown as `f + g'` (`_display`).
fn display(e: &Basic, slot: &Basic) -> PolyResult<Option<Basic>> {
    if e == slot {
        return Ok(Some(Symbol::new(IDENTITY, &[]).0));
    }
    if !e.has(slot) {
        return Ok(Some(e.clone()));
    }
    if e.is_add() || e.is_mul() || e.is_pow() {
        let mut parts: Vec<Basic> = Vec::new();
        for a in e.args() {
            match display(a, slot)? {
                Some(shown) => parts.push(shown),
                None => return Ok(None),
            }
        }
        let shown: Basic = if e.is_add() {
            super::add::add(&parts)?
        } else if e.is_mul() {
            super::mul::mul(&parts)?
        } else {
            super::power::pow(&parts[0], &parts[1])?
        };
        return Ok(Some(shown));
    }
    Ok(name(e, slot)?.map(|name| Symbol::new(&name, &[]).0))
}

/// The point-free name of a function node of `slot -> e`: `f`, `sin`, `f'`, `(f +
/// g)'`, `f'∘g`, `besselj(2, ·)` (`_name`).
fn name(e: &Basic, slot: &Basic) -> PolyResult<Option<String>> {
    match e.head() {
        Head::Derivative => {
            let orders: Vec<(Basic, Basic)> = derivative_orders(e);
            if has_symbolic_order(e) && orders.iter().any(|(_, n)| n.has(slot)) {
                return Ok(None);
            }
            let [(v, n)] = orders.as_slice() else { return Ok(None) };
            if v != slot {
                return Ok(None);
            }
            Ok(point_free(&e.args()[0], slot)?.map(|inner| primes(&wrapped(&inner), n)))
        }
        Head::Subs => {
            let (expr, variables, points) = (&e.args()[0], e.args()[1].args(), e.args()[2].args());
            let ([v], [point]) = (variables, points) else {
                return Ok(None);
            };
            if v != slot && expr.has(slot) {
                return Ok(None);
            }
            let (Some(outer), Some(inner)) = (point_free(expr, v)?, point_free(point, slot)?) else {
                return Ok(None);
            };
            Ok(Some(if point == slot {
                outer
            } else {
                format!("{}∘{}", wrapped(&outer), wrapped(&inner))
            }))
        }
        Head::Undefined(_) | Head::Function(_) => {
            let holding: Vec<&Basic> = e.args().iter().filter(|a| a.has(slot)).collect();
            let [argument] = holding.as_slice() else {
                return Ok(None);
            };
            let argument: &Basic = argument;
            let placeholder: Basic = Symbol::new(PLACEHOLDER, &[]).0;
            let mut written: String = e
                .xreplace(&HashMap::from([(argument.clone(), placeholder)]))
                .to_string();
            if e.args().len() == 1 {
                if let Some(bare) = written.strip_suffix(&format!("({})", PLACEHOLDER)) {
                    written = bare.to_string();
                }
            }
            if argument == slot {
                return Ok(Some(written));
            }
            Ok(point_free(argument, slot)?.map(|inner| format!("{}∘{}", written, wrapped(&inner))))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn undefined(name: &str) -> PureFunction {
        pure(&FunctionLike::Undefined(&Arc::new(UndefinedFunction::new(
            name,
            None,
            &[],
        ))))
        .unwrap()
    }

    fn text(f: PolyResult<PureFunction>) -> String {
        f.unwrap().text().unwrap()
    }

    #[test]
    fn derivatives_without_a_variable() {
        let (f, g) = (undefined("f"), undefined("g"));
        let sum: PureFunction = f.add(&g).unwrap();
        assert_eq!(text(f.diff(1, true)), "f'");
        assert_eq!(text(f.diff(5, true)), "f^(5)");
        assert_eq!(text(sum.diff(1, true)), "f' + g'");
        let kept: PureFunction = sum.diff(1, false).unwrap();
        assert_eq!(kept.text().unwrap(), "(f + g)'");
        assert_eq!(kept.doit().unwrap(), sum.diff(1, true).unwrap());
        assert_eq!(text(f.mul(&g).unwrap().diff(1, true)), "f*g' + f'*g");
        assert_eq!(text(f.compose(&g).unwrap().diff(1, true)), "f'∘g*g'");
        assert_eq!(text(d(&FunctionLike::Library(Function::Sin), 1, true)), "cos");
        assert!(f.diff(-1, true).is_err());
    }

    #[test]
    fn placeholders_and_constants() {
        let two: Basic = Basic::int(2);
        let bessel =
            |t: &Basic| crate::functions::special::bessel::bessel(Function::BesselJ, &[two.clone(), t.clone()]);
        assert_eq!(text(pure(&FunctionLike::Callable(&bessel))), "besselj(2, ·)");
        assert_eq!(text(pure(&FunctionLike::Expression(&two))), "2");
        assert!(pure(&FunctionLike::Library(Function::BesselJ)).is_err());
    }
}
