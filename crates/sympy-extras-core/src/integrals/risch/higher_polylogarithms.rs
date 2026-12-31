//! Port of `sympy_extras/integrals/risch/higher_polylogarithms.py`.
//!
//! Antiderivatives in classical polylogarithms of any weight: logarithms, `polylog(k, g)`
//! for `k >= 2` and rational functions `g`.
//!
//! # The class
//!
//! The integrand `f` is a polynomial in logarithms, inverse tangents and inverse hyperbolic
//! tangents of rational functions of `x` and in polylogarithms `polylog(k, h)` of rational
//! functions `h`, with rational functions of `x` as coefficients (`log(x)*log(1 - x)/x`,
//! `atan(x)*log(x)/x`, `polylog(2, x)/(1 - x)`). Its antiderivative, when one is found, is a
//! polynomial in logarithms and polylogarithms of rational functions, with rational
//! coefficients on its elementary part and constant coefficients on the rest.
//!
//! # The algorithm
//!
//! 1. **Hermite reduction by weight.** Give the logarithms and the inverse tangents the
//!    weight 1 and `polylog(k, h)` the weight `k`; the derivative of a monomial of weight `s`
//!    is a rational function times monomials of weight `s - 1` (`polylog(k, h)' == polylog(k -
//!    1, h)*h'/h`, `polylog(2, h)' == -log(1 - h)*h'/h`) plus the derivative of its
//!    coefficient. From the highest weight down, the coefficient `h_m` of each monomial
//!    `T**m` is split by Hermite's reduction (\[Bronstein\] Section 2.2) into `R' + B`, `B`
//!    proper with a square-free denominator; `R*T**m` goes into the elementary part `w` and
//!    its derivative is taken off the lower weights. What remains, `f - w'`, is
//!    `Sum(T**m*B_m)` with every `B_m` a combination of `1/(x - beta)` with constant
//!    coefficients: a *pure* integrand, whose antiderivative has the weight of `T**m` plus
//!    one.
//!
//! 2. **The pure part in a free differential ring.** Over the splitting field of the
//!    denominators and of the arguments, the roots `beta` (the *letters*) and the point at
//!    infinity give the candidate arguments of the polylogarithms: the cross-ratios `g ==
//!    (x - a)*(b - c)/((x - c)*(b - a))` for distinct points `a, b, c` (`g` is 0 at `a`, 1 at
//!    `b` and infinite at `c`; one of them may be the point at infinity), so that `g` and `1 -
//!    g` are products of powers of the letters. The generators of the ring are the
//!    logarithms of the integrand (the inverse tangents written as logarithms: `atan(z) ==
//!    I*(log(1 - I*z) - log(1 + I*z))/2`, an identity of the principal branches), one
//!    logarithm for each letter, the logarithms `log(1 - g)`, *as these very nodes*, and
//!    `polylog(k, g)`; each has a derivative which is a generator of weight one less times a
//!    combination `Sum(n_beta/(x - beta))` with integer multiplicities. An antiderivative of
//!    the pure part is sought as a combination with constant coefficients of the monomials
//!    of the ring (`polylog(k, g)` times logarithms, products of logarithms, products of two
//!    polylogarithms when the integrand has one), equal to the integrand in the ring: a
//!    linear system whose matrix has integer entries and whose right-hand side holds the
//!    residues, solved over the rationals for each coordinate of the residues (weight by
//!    weight: the derivation lowers the weight by exactly one, so the systems of the weights
//!    are independent).
//!
//! The identity holds in the ring, whose generators are treated as independent, and the ring
//! maps to functions by values that satisfy every rule of its derivation: `log(A)' == A'/A`
//! for any branch, and the polylogarithms satisfy theirs with the *principal* `log(1 - g)`,
//! the very node of the ring. No identity between the values of different logarithms
//! (`log(x/(x + 1)) == log(x) - log(x + 1)`, true on part of the plane only) is used, so an
//! antiderivative found is one at every point where its functions are analytic: no branch is
//! chosen. Each answer is checked numerically besides (its derivative at complex points of
//! both half planes and at the real points where the integrand is real), and refused when
//! the check fails.
//!
//! # What is not decided
//!
//! For weight 2 (elementary functions and dilogarithms) Baddoura's theorem makes
//! [`super::polylogarithms::dilog_integrate`] a decision procedure. For the weights 3 and
//! more no Liouville theorem is known over towers of logarithms: Hebisch \[Hebisch\] proves
//! one for the dilogarithm and, for polylogarithms of higher order, only the descent through
//! exponential extensions (his Theorem 3.1), and Goncharov's criteria on the symbol decide
//! the expressibility of a *pure* function by classical polylogarithms modulo products, not
//! that of an integral by elementary functions and polylogarithms. So this module only finds
//! antiderivatives: `None` means that none was found among its candidates (a function which
//! needs a multiple polylogarithm, an argument which is not a cross-ratio of the letters, an
//! identity between polylogarithms which the free ring does not see), never that none
//! exists.
//!
//! This module is original code (no part of it is ported from SymPy).
//!
//! # References
//!
//! - \[Bronstein\] M. Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd
//!   edition, Springer, 2005: Section 2.2 (Hermite reduction), Chapter 5 (primitive
//!   monomials).
//! - \[Lewin\] L. Lewin, *Polylogarithms and associated functions*, North-Holland, 1981:
//!   chapters 1, 6 and 7 (the derivatives and the functional equations of the
//!   polylogarithms).
//! - \[Hebisch\] W. Hebisch, "Integration in terms of polylogarithm", arXiv:1810.05865
//!   (2019): Theorems 3.1 to 3.3.
//! - \[DGR\] C. Duhr, H. Gangl, J. R. Rhodes, "From polygons and symbols to polylogarithmic
//!   functions", JHEP 10 (2012) 075: the cross-ratios of the letters as the arguments of the
//!   classical polylogarithms of a fit.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::super::manualintegrate::{a2, cancel, d2, diff, expand, f1, int, log, m2, ng, p2, rational, s2};
use super::logderivative::integer_of;
use super::polylogarithms::{
    accumulate, hermite, is_polynomial, is_rational_function, linear_factors, logarithms, number, parameter_values,
    polynomial_failure, polynomial_roots,
};
use super::risch::is_fn;
use crate::core::basic::{Basic, Function};
use crate::core::evalf::{numeric_value, parts, Complex};
use crate::core::expr::{as_coeff_mul, factors_of, is_expr, terms_of};
use crate::core::function::count_ops;
use crate::core::printing::could_extract_minus_sign;
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::functions::special::zeta_functions::polylog;
use crate::numbers::Rat;
use crate::orderedmap::OrderedMap;
use crate::polys::polytools::Poly;
use crate::simplify::radsimp::fraction;

type R = PolyResult<Basic>;

/// An exponent vector of the generators, as sorted pairs (index, exponent).
type Monomial = Vec<(usize, i64)>;

/// The multiplicities of the letters in a rational function, as sorted pairs (letter,
/// multiplicity).
type Vector = Vec<(usize, i64)>;

/// A polynomial in the functions or in the generators.
type Coefficients = OrderedMap<Monomial, Basic>;

/// The functions of the integrand which are logarithms of rational functions
/// (`_LOGARITHMIC`).
const LOGARITHMIC: [Function; 5] = [
    Function::Log,
    Function::Atan,
    Function::Acot,
    Function::Atanh,
    Function::Acoth,
];

/// The most unknowns of one linear system (beyond it the integrand is refused)
/// (`_MAX_COLUMNS`).
const MAX_COLUMNS: usize = 6000;

/// The most letters (roots of the denominators and of the arguments) (`_MAX_LETTERS`).
const MAX_LETTERS: usize = 7;

/// An answer with more terms than this is shortened by dropping unknowns, in at most
/// [`MAX_TRIALS`] trials (`_SHORT`).
const SHORT: usize = 4;
const MAX_TRIALS: usize = 60;

/// The highest weight of an antiderivative sought (`_MAX_WEIGHT`).
const MAX_WEIGHT: i64 = 6;

/// The ranks of the chains: below the first, the polylogarithms of the integrand, of its
/// arguments and of the real polynomials `(x - a)/(b - a)`; below the second, those of real
/// cross-ratios (`_REAL_POLYNOMIAL`, `_REAL`).
const REAL_POLYNOMIAL: i64 = 1000;
const REAL: i64 = 4000;

/// The bits of the numerical check, and its tolerance relative to the integrand
/// (`_PRECISION`, `_TOLERANCE`).
const PRECISION: usize = 120;
const TOLERANCE: f64 = 1e-25;

fn zero() -> Basic {
    Basic::zero()
}

fn one() -> Basic {
    Basic::one()
}

fn imag() -> Basic {
    Basic::imaginary_unit()
}

fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}

fn is_polylog(e: &Basic) -> bool {
    is_fn(e, &[Function::PolyLog])
}

fn has_functions(e: &Basic) -> bool {
    e.preorder().iter().any(|n| is_fn(n, &LOGARITHMIC) || is_polylog(n))
}

/// The result of [`higher_polylog_integrate`]: `antiderivative` (`None` when none was
/// found), its `weight` (the highest weight of its terms) and the `reason` (what failed, or
/// `found`) (`HigherPolylogResult`).
#[derive(Clone, Debug, PartialEq)]
pub struct HigherPolylogResult {
    pub antiderivative: Option<Basic>,
    pub weight: Option<i64>,
    pub reason: String,
}

/// The integrand is not in the class of the module, or a root is not found (the message says
/// why; `_OutOfScope`), or an error of the computation.
enum Refusal {
    OutOfScope(String),
    Error(PolyError),
}

impl From<PolyError> for Refusal {
    fn from(error: PolyError) -> Refusal {
        Refusal::Error(error)
    }
}

type Scoped<T> = Result<T, Refusal>;

fn out_of_scope<T>(message: String) -> Scoped<T> {
    Err(Refusal::OutOfScope(message))
}

/// A `KeyError` of the Python.
fn missing(what: String) -> Refusal {
    Refusal::Error(PolyError::Index(what))
}

// ---------------------------------------------------------------------
// the integrand as a polynomial in its functions

/// A function of the integrand: `node`, its `weight`, the dummy standing for it, and its
/// derivative as pairs (monomial of the functions, rational function) (`_Function`).
struct IntegrandFunction {
    node: Basic,
    weight: i64,
    symbol: Basic,
    derivative: Vec<(Monomial, Basic)>,
}

/// `_argument`.
fn argument(node: &Basic) -> Scoped<Basic> {
    match node.args().last() {
        Some(a) if is_expr(a) => Ok(a.clone()),
        _ => out_of_scope(format!("the argument of {} is not an expression", node)),
    }
}

/// `_rational_argument`.
fn rational_argument(a: &Basic, x: &Basic) -> bool {
    is_rational_function(a, x) && !has_functions(a)
}

/// `p/q + r/s*I`.
fn complex_point(p: i64, q: i64, r: i64, s: i64) -> R {
    a2(&rational(p, q), &m2(&rational(r, s), &imag())?)
}

/// The points at which two rational functions are compared before an exact comparison
/// (`_PROBES`).
const PROBES: [(i64, i64, i64, i64); 2] = [(7, 13, 3, 11), (-17, 19, 5, 23)];

/// The value as a pair of floats.
fn floats(z: &Complex) -> (f64, f64) {
    let (a, b) = parts(z);
    (a.to_f64().value(), b.to_f64().value())
}

fn size(z: (f64, f64)) -> f64 {
    z.0.hypot(z.1)
}

/// Whether the rational functions `a` and `b` are equal: different when their values differ
/// at a probe point, else compared exactly (`_same`).
fn same(a: &Basic, b: &Basic) -> PolyResult<bool> {
    if a == b {
        return Ok(true);
    }
    let difference: Basic = s2(a, b)?;
    let symbols: BTreeSet<Basic> = difference.free_symbols();
    for (p, q, r, s) in PROBES {
        let point: Basic = complex_point(p, q, r, s)?;
        let rule: HashMap<Basic, Basic> = symbols.iter().map(|v| (v.clone(), point.clone())).collect();
        let (Some(u), Some(v)) = (
            numeric_value(&a.xreplace(&rule), 80),
            numeric_value(&b.xreplace(&rule), 80),
        ) else {
            break;
        };
        let bound: f64 = 1e-15 * (1.0 + size(floats(&u)) + size(floats(&v)));
        if size(floats(&(u - v))) > bound {
            return Ok(false);
        }
    }
    match expand(&difference).and_then(|e| number(&cancel(&e)?)) {
        Ok(value) => Ok(is_zero(&value)),
        Err(error) if polynomial_failure(&error) || matches!(error, PolyError::ZeroDivision(_)) => Ok(false),
        Err(error) => Err(error),
    }
}

/// `polylog(1, h)` written `-log(1 - h)`, the argument cancelled with `cancelled`
/// (`_without_order_one`, `_without_polylog_one`).
fn without_order_one(f: &Basic, cancelled: bool) -> Scoped<Basic> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in f.preorder() {
        if is_polylog(&node) && node.args()[0] == one() {
            let mut complement: Basic = s2(&one(), &argument(&node)?)?;
            if cancelled {
                complement = cancel(&complement)?;
            }
            let value: Basic = ng(&log(&complement)?)?;
            rule.insert(node, value);
        }
    }
    Ok(if rule.is_empty() { f.clone() } else { f.xreplace(&rule) })
}

/// `_order`.
fn order(node: &Basic) -> Scoped<i64> {
    match integer_of(&node.args()[0]).and_then(|k| i64::try_from(&k).ok()) {
        Some(k) if k >= 2 => Ok(k),
        _ => out_of_scope(format!("the order of {} is not an integer at least 2", node)),
    }
}

/// `nodes.append(node)` when it is new.
fn push_new(nodes: &mut Vec<Basic>, node: Basic) {
    if !nodes.contains(&node) {
        nodes.push(node);
    }
}

/// The index of the logarithm of `one` among the nodes.
fn logarithm_of(nodes: &[Basic], one: &Basic) -> Scoped<Option<usize>> {
    for (j, n) in nodes.iter().enumerate() {
        if is_fn(n, &[Function::Log]) && same(&argument(n)?, one)? {
            return Ok(Some(j));
        }
    }
    Ok(None)
}

/// The logarithms, inverse tangents and polylogarithms of `f`, with the lower
/// polylogarithms and the logarithms `log(1 - h)` their derivatives need (`_functions`).
fn functions_of(f: &Basic, x: &Basic) -> Scoped<Vec<IntegrandFunction>> {
    let mut nodes: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        let logarithmic: bool = is_fn(&node, &LOGARITHMIC);
        if !(logarithmic || is_polylog(&node)) || !node.has(x) {
            continue;
        }
        if !logarithmic {
            order(&node)?;
        }
        if !rational_argument(&argument(&node)?, x) {
            let kind: &str = if logarithmic { "function" } else { "polylogarithm" };
            return out_of_scope(format!("{} is not a {} of a rational function of {}", node, kind, x));
        }
        push_new(&mut nodes, node);
    }
    // the closure: polylog(k, h) needs polylog(k - 1, h), ..., log(1 - h)
    let mut i: usize = 0;
    while i < nodes.len() {
        crate::timeout::check()?;
        let node: Basic = nodes[i].clone();
        if is_polylog(&node) {
            let (k, h) = (order(&node)?, argument(&node)?);
            if k > 2 {
                push_new(&mut nodes, polylog(&int(k - 1), &h)?);
            } else {
                let complement: Basic = cancel(&s2(&one(), &h)?)?;
                if logarithm_of(&nodes, &complement)?.is_none() {
                    push_new(&mut nodes, log(&complement)?);
                }
            }
        }
        i += 1;
    }
    let mut functions: Vec<IntegrandFunction> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        let symbol: Basic = Dummy::new(&format!("polylog_weight_{}", i), &[]).0;
        if is_polylog(node) {
            let (k, h) = (order(node)?, argument(node)?);
            let rate: Basic = cancel(&d2(&diff(&h, x)?, &h)?)?;
            let derivative: (Monomial, Basic) = if k > 2 {
                let below: Basic = polylog(&int(k - 1), &h)?;
                let Some(lower) = nodes.iter().position(|n| *n == below) else {
                    return out_of_scope(format!("the function {} is missing", below));
                };
                (vec![(lower, 1)], rate)
            } else {
                let complement: Basic = cancel(&s2(&one(), &h)?)?;
                let Some(lower) = logarithm_of(&nodes, &complement)? else {
                    return out_of_scope(format!("the function log({}) is missing", complement));
                };
                (vec![(lower, 1)], ng(&rate)?)
            };
            functions.push(IntegrandFunction {
                node: node.clone(),
                weight: k,
                symbol,
                derivative: vec![derivative],
            });
        } else {
            let eta: Basic = cancel(&diff(node, x)?)?;
            if !is_rational_function(&eta, x) {
                return out_of_scope(format!("the derivative of {} is not rational", node));
            }
            functions.push(IntegrandFunction {
                node: node.clone(),
                weight: 1,
                symbol,
                derivative: vec![(Vec::new(), eta)],
            });
        }
    }
    Ok(functions)
}

/// `f` as a polynomial in the functions with rational coefficients (`_polynomial`).
fn polynomial(f: &Basic, x: &Basic, functions: &[IntegrandFunction]) -> Scoped<Coefficients> {
    let rule: HashMap<Basic, Basic> = functions.iter().map(|g| (g.node.clone(), g.symbol.clone())).collect();
    let replaced: Basic = f.xreplace(&rule);
    let symbols: Vec<Basic> = functions.iter().map(|g| g.symbol.clone()).collect();
    if has_functions(&replaced) || !is_polynomial(&replaced, &symbols) {
        return out_of_scope("the integrand is not a polynomial in its functions".to_string());
    }
    let p: Poly = match expand(&replaced).and_then(|e| Poly::new(&e, &symbols)) {
        Ok(p) => p,
        Err(error) if polynomial_failure(&error) => {
            return out_of_scope(format!(
                "the integrand is not a polynomial in its functions ({})",
                error
            ))
        }
        Err(error) => return Err(Refusal::Error(error)),
    };
    let mut found: Coefficients = OrderedMap::new();
    for (exponents, coefficient) in p.terms()? {
        let c: Basic = cancel(&coefficient)?;
        if !is_rational_function(&c, x) {
            return out_of_scope(format!("the coefficient {} is not a rational function of {}", c, x));
        }
        if !is_zero(&c) {
            let monomial: Monomial = exponents
                .iter()
                .enumerate()
                .filter(|(_, e)| **e != 0)
                .map(|(i, e)| (i, i64::from(*e)))
                .collect();
            found.insert(monomial, c);
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------
// monomials

/// `_weight`.
fn weight_of(m: &[(usize, i64)], weights: &[i64]) -> i64 {
    m.iter().map(|(i, e)| weights[*i] * e).sum()
}

/// `_times`.
fn times(m: &[(usize, i64)], i: usize, e: i64) -> Monomial {
    let mut exponents: BTreeMap<usize, i64> = m.iter().copied().collect();
    *exponents.entry(i).or_insert(0) += e;
    exponents.into_iter().filter(|(_, k)| *k != 0).collect()
}

/// `_monomial_expr`.
fn monomial_expr(m: &[(usize, i64)], nodes: &[Basic]) -> R {
    let mut total: Basic = one();
    for (i, e) in m {
        total = m2(&total, &p2(&nodes[*i], &int(*e))?)?;
    }
    Ok(total)
}

/// The coefficient of the monomial, zero without one.
fn coefficient_of(p: &Coefficients, m: &Monomial) -> Basic {
    p.get(m).cloned().unwrap_or_else(zero)
}

// ---------------------------------------------------------------------
// 1. Hermite reduction by weight

/// `f == w' + Sum(T**m*B_m)`: the coefficients of `w` and the `B_m` (proper, square-free
/// denominators), monomial by monomial from the highest weight down (module documentation)
/// (`_reduce`).
fn reduce(f: &Coefficients, functions: &[IntegrandFunction], x: &Basic) -> PolyResult<(Coefficients, Coefficients)> {
    let weights: Vec<i64> = functions.iter().map(|g| g.weight).collect();
    let mut remaining: Coefficients = f.clone();
    let mut w: Coefficients = OrderedMap::new();
    let mut pure: Coefficients = OrderedMap::new();
    while let Some(top) = remaining.keys().map(|m| weight_of(m, &weights)).max() {
        let level: Vec<Monomial> = remaining
            .keys()
            .filter(|m| weight_of(m, &weights) == top)
            .cloned()
            .collect();
        for m in level {
            crate::timeout::check()?;
            let Some(h) = remaining.remove(&m) else { continue };
            let (r, b) = hermite(&h, x)?;
            if !is_zero(&b) {
                pure.insert(m.clone(), b);
            }
            if is_zero(&r) {
                continue;
            }
            let total: Basic = cancel(&a2(&coefficient_of(&w, &m), &r)?)?;
            w.insert(m.clone(), total);
            // take R*D(T**m) off the lower weights
            for (i, e) in &m {
                let rest: Monomial = times(&m, *i, -1);
                for (lower, rate) in &functions[*i].derivative {
                    let mut target: Monomial = rest.clone();
                    for (j, k) in lower {
                        target = times(&target, *j, *k);
                    }
                    let taken: Basic = m2(&m2(&int(*e), &r)?, rate)?;
                    let value: Basic = cancel(&s2(&coefficient_of(&remaining, &target), &taken)?)?;
                    if is_zero(&value) {
                        remaining.remove(&target);
                    } else {
                        remaining.insert(target, value);
                    }
                }
            }
        }
    }
    Ok((w, pure))
}

// ---------------------------------------------------------------------
// 2. the free differential ring of the pure part

/// A generator of the ring: its `node`, `weight`, the derivative `sign*lower*Sum(n_beta/(x -
/// beta))` (`lower` the index of a generator, `None` for a logarithm) and whether it is a
/// logarithm of the integrand or of a letter (`core`) (`_Generator`).
struct Generator {
    node: Basic,
    weight: i64,
    lower: Option<usize>,
    sign: i64,
    vector: Vector,
    core: bool,
}

/// The letters (roots) found so far, identified exactly (`_Alphabet`).
struct Alphabet {
    roots: Vec<Basic>,
}

/// The sorted pairs without the zeros.
fn sorted_vector(found: BTreeMap<usize, i64>) -> Vector {
    found.into_iter().filter(|(_, e)| *e != 0).collect()
}

impl Alphabet {
    /// The index of the root among the letters found.
    fn known(&self, beta: &Basic) -> PolyResult<Option<usize>> {
        for (i, r) in self.roots.iter().enumerate() {
            if same(r, beta)? {
                return Ok(Some(i));
            }
        }
        Ok(None)
    }

    /// `letter`.
    fn letter(&mut self, beta: &Basic) -> Scoped<usize> {
        if let Some(i) = self.known(beta)? {
            return Ok(i);
        }
        if self.roots.len() >= MAX_LETTERS {
            return out_of_scope(format!("more than {} letters", MAX_LETTERS));
        }
        self.roots.push(beta.clone());
        Ok(self.roots.len() - 1)
    }

    /// The multiplicities of the letters in the rational function `A` (negative for its
    /// poles) (`vector`).
    fn vector(&mut self, a: &Basic, x: &Basic) -> Scoped<Vector> {
        let Some(factors) = linear_factors(a, x)? else {
            return out_of_scope(format!("the roots of {} are not found in radicals", a));
        };
        let mut found: BTreeMap<usize, i64> = BTreeMap::new();
        for (alpha, e) in factors {
            *found.entry(self.letter(&alpha)?).or_insert(0) += e;
        }
        Ok(sorted_vector(found))
    }

    /// The multiplicities of the letters in `A`, `None` when `A` has a root or a pole which is
    /// not a letter (`vector_within`).
    fn vector_within(&self, a: &Basic, x: &Basic) -> PolyResult<Option<Vector>> {
        let Some(factors) = linear_factors(a, x)? else {
            return Ok(None);
        };
        let mut found: BTreeMap<usize, i64> = BTreeMap::new();
        for (alpha, e) in factors {
            let Some(i) = self.known(&alpha)? else {
                return Ok(None);
            };
            *found.entry(i).or_insert(0) += e;
        }
        Ok(Some(sorted_vector(found)))
    }

    /// The residues of `B` (proper, square-free denominator) at its poles, by letter
    /// (`residues`).
    fn residues(&mut self, b: &Basic, x: &Basic) -> Scoped<OrderedMap<usize, Basic>> {
        let (numerator, denominator) = fraction(&cancel(b)?)?;
        let Some(poles) = polynomial_roots(&denominator, x)? else {
            return out_of_scope(format!("the roots of {} are not found in radicals", denominator));
        };
        let derivative: Basic = diff(&denominator, x)?;
        let mut found: OrderedMap<usize, Basic> = OrderedMap::new();
        for (beta, _) in poles {
            let at = |e: &Basic| super::polylogarithms::at_point(e, x, &beta);
            let residue: Basic = number(&d2(&at(&numerator), &at(&derivative))?)?;
            if !is_zero(&residue) {
                let i: usize = self.letter(&beta)?;
                let old: Basic = found.get(&i).cloned().unwrap_or_else(zero);
                found.insert(i, number(&a2(&old, &residue)?)?);
            }
        }
        Ok(found)
    }
}

/// A chain of polylogarithms: the argument `g`, the indices of `polylog(k, g)` by `k`
/// (`log(1 - g)` at 1), the multiplicities of the letters in `g` and the rank of simplicity
/// (lower first).
struct Chain {
    argument: Basic,
    members: BTreeMap<i64, usize>,
    vector: Vector,
    rank: i64,
}

/// The generators of the free ring, with the indices of the logarithms and of the
/// polylogarithm chains by argument (`_Ring`).
struct Ring {
    x: Basic,
    alphabet: Alphabet,
    generators: Vec<Generator>,
    chains: Vec<Chain>,
}

impl Ring {
    fn new(x: &Basic) -> Ring {
        Ring {
            x: x.clone(),
            alphabet: Alphabet { roots: Vec::new() },
            generators: Vec::new(),
            chains: Vec::new(),
        }
    }

    /// The index of the generator `log(A)` (`node` when given; the multiplicities of the
    /// letters in `A` when known), added when it is new (`logarithm`).
    fn logarithm(&mut self, a: &Basic, core: bool, node: Option<&Basic>, vector: Option<Vector>) -> Scoped<usize> {
        for i in 0..self.generators.len() {
            let g: &Generator = &self.generators[i];
            if g.lower.is_none()
                && is_fn(&g.node, &[Function::Log])
                && vector.as_ref().map_or(true, |v| *v == g.vector)
                && same(&argument(&g.node)?, a)?
            {
                if core {
                    self.generators[i].core = true;
                }
                return Ok(i);
            }
        }
        let vector: Vector = match vector {
            Some(vector) => vector,
            None => self.alphabet.vector(a, &self.x)?,
        };
        if vector.is_empty() {
            return out_of_scope(format!("log({}) is a constant", a));
        }
        let node: Basic = match node {
            Some(node) => node.clone(),
            None => log(a)?,
        };
        self.generators.push(Generator {
            node,
            weight: 1,
            lower: None,
            sign: 1,
            vector,
            core,
        });
        Ok(self.generators.len() - 1)
    }

    /// The index of the chain of `polylog(k, g)`, `2 <= k <= top` (with `nodes` for those of
    /// the integrand), extended to `top`; `vector` the multiplicities of the letters in `g`
    /// and `complement` the form of `1 - g` with its multiplicities, when known; `rank` its
    /// rank of simplicity (the lower kept for a chain met again) (`chain`).
    fn chain(
        &mut self,
        g: &Basic,
        top: i64,
        nodes: &BTreeMap<i64, Basic>,
        vector: Option<Vector>,
        complement: Option<(Basic, Vector)>,
        rank: i64,
    ) -> Scoped<usize> {
        for index in 0..self.chains.len() {
            let known: &Chain = &self.chains[index];
            if vector.as_ref().map_or(true, |v| *v == known.vector) && same(&known.argument, g)? {
                self.extend(index, top, nodes)?;
                self.chains[index].rank = self.chains[index].rank.min(rank);
                return Ok(index);
            }
        }
        let log_one: usize = match complement {
            None => self.logarithm(&cancel(&s2(&one(), g)?)?, false, None, None)?,
            Some((e, vector)) => self.logarithm(&e, false, None, Some(vector))?,
        };
        let vector: Vector = match vector {
            Some(vector) => vector,
            None => self.alphabet.vector(g, &self.x)?,
        };
        if vector.is_empty() {
            return out_of_scope(format!("{} is a constant", g));
        }
        self.chains.push(Chain {
            argument: g.clone(),
            members: BTreeMap::from([(1, log_one)]),
            vector,
            rank,
        });
        let index: usize = self.chains.len() - 1;
        self.extend(index, top, nodes)?;
        Ok(index)
    }

    /// `_extend`.
    fn extend(&mut self, index: usize, top: i64, nodes: &BTreeMap<i64, Basic>) -> PolyResult<()> {
        let chain: &mut Chain = &mut self.chains[index];
        for k in 2..=top {
            if chain.members.contains_key(&k) {
                continue;
            }
            let node: Basic = match nodes.get(&k) {
                Some(node) => node.clone(),
                None => polylog(&int(k), &chain.argument)?,
            };
            self.generators.push(Generator {
                node,
                weight: k,
                lower: chain.members.get(&(k - 1)).copied(),
                sign: if k == 2 { -1 } else { 1 },
                vector: chain.vector.clone(),
                core: false,
            });
            chain.members.insert(k, self.generators.len() - 1);
        }
        Ok(())
    }

    /// The derivative of a monomial: (monomial, letter, integer coefficient) triples
    /// (`derivative`).
    fn derivative(&self, m: &[(usize, i64)]) -> Vec<(Monomial, usize, i64)> {
        let mut found: Vec<(Monomial, usize, i64)> = Vec::new();
        for (i, e) in m {
            let g: &Generator = &self.generators[*i];
            let mut rest: Monomial = times(m, *i, -1);
            if let Some(lower) = g.lower {
                rest = times(&rest, lower, 1);
            }
            for (letter, n) in &g.vector {
                found.push((rest.clone(), *letter, e * g.sign * n));
            }
        }
        found
    }
}

/// A candidate argument: `g`, `1 - g`, the multiplicities of the letters in both, and a rank
/// of simplicity (lower first) (`CrossRatio`).
struct CrossRatio {
    g: Basic,
    one: Basic,
    vector: Vector,
    one_vector: Vector,
    rank: i64,
}

/// The multiplicities of the finite letters among `pairs` (`_vector`).
fn finite_letters(pairs: [(Option<usize>, i64); 2]) -> Vector {
    let mut found: BTreeMap<usize, i64> = BTreeMap::new();
    for (letter, n) in pairs {
        if let Some(letter) = letter {
            *found.entry(letter).or_insert(0) += n;
        }
    }
    sorted_vector(found)
}

/// The cross-ratios `g` of `x` and three distinct points among the letters and the point at
/// infinity (`None`): `g` is 0 at `a`, 1 at `b`, infinite at `c`, `dlog(g) == e_a - e_c`,
/// `dlog(1 - g) == e_b - e_c`; the polynomials `(x - a)/(b - a)` first (`_cross_ratios`).
fn cross_ratios(roots: &[Basic], x: &Basic) -> PolyResult<Vec<CrossRatio>> {
    let mut points: Vec<Option<usize>> = (0..roots.len()).map(Some).collect();
    points.push(None);
    let quotient = |p: &Basic, q: &Basic| number(&d2(p, q)?);
    let mut found: Vec<CrossRatio> = Vec::new();
    for ia in &points {
        for ib in &points {
            for ic in &points {
                if ia == ib || ia == ic || ib == ic {
                    continue;
                }
                crate::timeout::check()?;
                let root = |i: &Option<usize>| i.map(|i| &roots[i]);
                let (g, complement, rank): (Basic, Basic, i64) = match (root(ia), root(ib), root(ic)) {
                    (Some(a), Some(b), None) => {
                        let scale: Basic = quotient(&one(), &s2(b, a)?)?;
                        (m2(&s2(x, a)?, &scale)?, m2(&s2(b, x)?, &scale)?, 0)
                    }
                    (None, Some(b), Some(c)) => {
                        let below: Basic = s2(x, c)?;
                        (d2(&number(&s2(b, c)?)?, &below)?, d2(&s2(x, b)?, &below)?, 1)
                    }
                    (Some(a), None, Some(c)) => {
                        let below: Basic = s2(x, c)?;
                        (d2(&s2(x, a)?, &below)?, d2(&number(&s2(a, c)?)?, &below)?, 2)
                    }
                    (Some(a), Some(b), Some(c)) => {
                        let below: Basic = s2(x, c)?;
                        let first: Basic = m2(&s2(x, a)?, &quotient(&s2(b, c)?, &s2(b, a)?)?)?;
                        let second: Basic = m2(&s2(x, b)?, &quotient(&s2(a, c)?, &s2(a, b)?)?)?;
                        (d2(&first, &below)?, d2(&second, &below)?, 3)
                    }
                    _ => continue,
                };
                let (g, complement) = (cancel(&g)?, cancel(&complement)?);
                let complex: i64 = if g.has(&imag()) { REAL } else { 0 };
                let rank: i64 = complex + 1000 * rank + count_ops(&g)?;
                found.push(CrossRatio {
                    g,
                    one: complement,
                    vector: finite_letters([(*ia, 1), (*ic, -1)]),
                    one_vector: finite_letters([(*ib, 1), (*ic, -1)]),
                    rank,
                });
            }
        }
    }
    found.sort_by_key(|candidate| candidate.rank);
    Ok(found)
}

// ---------------------------------------------------------------------
// the linear algebra over the rationals

/// A coordinate of a right-hand side: the rational coefficient of an irrational number (`1`,
/// `I`, `sqrt(2)`, ...) (`Coordinates`).
type Coordinates = BTreeMap<Basic, Rat>;

/// A row of a sparse system.
type Row = BTreeMap<usize, Rat>;

/// `row[j] += value`, without a zero entry.
fn add_entry<K: Ord>(row: &mut BTreeMap<K, Rat>, j: K, value: Rat) {
    let total: Rat = match row.get(&j) {
        Some(old) => old + value,
        None => value,
    };
    if total.is_zero() {
        row.remove(&j);
    } else {
        row.insert(j, total);
    }
}

/// `e` as rational coefficients of irrational numbers, `None` when a coefficient is not
/// rational (`_coordinates`).
fn coordinates(e: &Basic) -> PolyResult<Option<Coordinates>> {
    let mut found: Coordinates = BTreeMap::new();
    for term in terms_of(&expand(e)?) {
        if is_zero(&term) {
            continue;
        }
        let (c, rest) = as_coeff_mul(&term);
        let Some(value) = c.as_rational() else {
            return Ok(None);
        };
        add_entry(&mut found, rest, value.clone());
    }
    Ok(Some(found))
}

/// A solution of the sparse system (the free unknowns zero, the pivots taken in the order of
/// the columns, so that the solution uses the first columns it can; the unknowns `excluded`
/// zero), `None` when there is none (`_solve`).
fn solve(
    rows: &[Row],
    rhs: &[Coordinates],
    columns: usize,
    excluded: &HashSet<usize>,
) -> PolyResult<Option<BTreeMap<usize, Coordinates>>> {
    let mut rows: Vec<Row> = rows.to_vec();
    let mut rhs: Vec<Coordinates> = rhs.to_vec();
    let mut places: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); columns];
    for (i, row) in rows.iter().enumerate() {
        for j in row.keys() {
            places[*j].insert(i);
        }
    }
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    let mut used: Vec<bool> = vec![false; rows.len()];
    for column in 0..columns {
        if excluded.contains(&column) {
            continue;
        }
        let candidates = places[column].iter().copied().filter(|i| !used[*i]);
        let Some(p) = candidates.min_by_key(|i| (rows[*i].len(), *i)) else {
            continue;
        };
        crate::timeout::check()?;
        used[p] = true;
        pivots.push((column, p));
        let inverse: Rat = Rat::ONE / &rows[p][&column];
        let pivot_row: Row = rows[p].iter().map(|(j, v)| (*j, v * &inverse)).collect();
        let pivot_rhs: Coordinates = rhs[p].iter().map(|(k, v)| (k.clone(), v * &inverse)).collect();
        let others: Vec<usize> = places[column].iter().copied().filter(|i| *i != p).collect();
        for i in others {
            let factor: Rat = rows[i][&column].clone();
            for (j, v) in &pivot_row {
                add_entry(&mut rows[i], *j, -(&factor * v));
                if rows[i].contains_key(j) {
                    places[*j].insert(i);
                } else {
                    places[*j].remove(&i);
                }
            }
            for (k, v) in &pivot_rhs {
                add_entry(&mut rhs[i], k.clone(), -(&factor * v));
            }
        }
        rows[p] = pivot_row;
        rhs[p] = pivot_rhs;
    }
    if rhs.iter().zip(&used).any(|(b, used)| !used && !b.is_empty()) {
        return Ok(None);
    }
    Ok(Some(
        pivots
            .into_iter()
            .filter(|(_, p)| !rhs[*p].is_empty())
            .map(|(column, p)| (column, rhs[p].clone()))
            .collect(),
    ))
}

// ---------------------------------------------------------------------
// the ansatz

/// The monomials of the degree in the generators `indices` (`_combinations`).
fn combinations(indices: &[usize], degree: i64) -> Vec<Monomial> {
    if degree <= 0 {
        return vec![Vec::new()];
    }
    let mut found: Vec<Monomial> = Vec::new();
    for (position, i) in indices.iter().enumerate() {
        for rest in combinations(&indices[position..], degree - 1) {
            found.push(times(&rest, *i, 1));
        }
    }
    found
}

/// The monomials of an ansatz, each once, in the order found.
#[derive(Default)]
struct Columns {
    found: Vec<Monomial>,
    seen: HashSet<Monomial>,
}

impl Columns {
    fn put(&mut self, m: Monomial) {
        if self.seen.insert(m.clone()) {
            self.found.push(m);
        }
    }
}

/// The monomials of the ansatz of one weight, in the order of preference: polylogarithms of
/// the highest order first, the arguments in the order of the chains, then products of
/// logarithms (those of the integrand and of the letters first, then those with one of the
/// logarithms `extras`) (`_columns`).
fn columns_of(
    ring: &Ring,
    weight: i64,
    chains: &[usize],
    integrand_chains: &[usize],
    extras: &[usize],
) -> PolyResult<Vec<Monomial>> {
    let core: Vec<usize> = ring
        .generators
        .iter()
        .enumerate()
        .filter(|(_, g)| g.lower.is_none() && g.core)
        .map(|(i, _)| i)
        .collect();
    let mut columns: Columns = Columns::default();
    for k in (2..=weight).rev() {
        for c in chains {
            let Some(member) = ring.chains[*c].members.get(&k) else {
                continue;
            };
            for m in combinations(&core, weight - k) {
                columns.put(times(&m, *member, 1));
            }
        }
    }
    if weight >= 4 {
        for h in integrand_chains {
            for c in chains {
                crate::timeout::check()?;
                for k in 2..weight - 1 {
                    for j in 2..=weight - k {
                        let members = (ring.chains[*h].members.get(&k), ring.chains[*c].members.get(&j));
                        let (Some(first), Some(second)) = members else {
                            continue;
                        };
                        for m in combinations(&core, weight - k - j) {
                            columns.put(times(&times(&m, *first, 1), *second, 1));
                        }
                    }
                }
            }
        }
    }
    for m in combinations(&core, weight) {
        columns.put(m);
    }
    for e in extras {
        for m in combinations(&core, weight - 1) {
            columns.put(times(&m, *e, 1));
        }
    }
    Ok(columns.found)
}

/// The stages of the ansatz: the chains up to a rank, with or without the logarithms `log(1
/// - g)` which are not logarithms of the integrand or of the letters (the smaller ansatz
/// first, for a shorter answer) (`Stage`).
type Stage = (Vec<usize>, Vec<usize>);

/// `_stages`.
fn stages_of(ring: &Ring) -> Vec<Stage> {
    let mut order: Vec<usize> = (0..ring.chains.len()).collect();
    order.sort_by_key(|c| (ring.chains[*c].rank, *c));
    let mut stages: Vec<Stage> = Vec::new();
    for bound in [Some(REAL_POLYNOMIAL), Some(REAL), None] {
        let chains: Vec<usize> = order
            .iter()
            .copied()
            .filter(|c| bound.map_or(true, |bound| ring.chains[*c].rank < bound))
            .collect();
        let mut extras: Vec<usize> = Vec::new();
        for c in &chains {
            let i: usize = ring.chains[*c].members[&1];
            if !ring.generators[i].core && !extras.contains(&i) {
                extras.push(i);
            }
        }
        for stage in [(chains.clone(), Vec::new()), (chains, extras)] {
            if !stages.contains(&stage) && (!stage.1.is_empty() || !stages.iter().any(|s| s.0 == stage.0)) {
                stages.push(stage);
            }
        }
    }
    stages
}

/// The coefficients of `m/(x - beta)` by monomial and letter.
type Target = OrderedMap<(Monomial, usize), Basic>;

/// A combination of the monomials of `weight` whose derivative is `Sum(target[m, beta]*m/(x -
/// beta))` (`m` of weight `weight - 1`), `None` when there is none in the ansatz: the stages
/// in turn (`_solve_weight`).
fn solve_weight(
    ring: &Ring,
    weight: i64,
    target: &Target,
    stages: &[Stage],
    integrand_chains: &[usize],
) -> Scoped<Option<Basic>> {
    for (chains, extras) in stages {
        let found: Option<Basic> = solve_stage(ring, weight, target, chains, integrand_chains, extras)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

/// [`solve_weight`] with the chains `chains` and the logarithms `extras` (`_solve_stage`).
fn solve_stage(
    ring: &Ring,
    weight: i64,
    target: &Target,
    chains: &[usize],
    integrand_chains: &[usize],
    extras: &[usize],
) -> Scoped<Option<Basic>> {
    let columns: Vec<Monomial> = columns_of(ring, weight, chains, integrand_chains, extras)?;
    if columns.len() > MAX_COLUMNS {
        return out_of_scope(format!("{} unknowns at the weight {}", columns.len(), weight));
    }
    let mut index: HashMap<(Monomial, usize), usize> = HashMap::new();
    let mut rows: Vec<Row> = Vec::new();
    for (j, b) in columns.iter().enumerate() {
        crate::timeout::check()?;
        for (m, letter, n) in ring.derivative(b) {
            let place: usize = *index.entry((m, letter)).or_insert_with(|| {
                rows.push(Row::new());
                rows.len() - 1
            });
            add_entry(&mut rows[place], j, crate::numbers::rat(n, 1));
        }
    }
    let mut rhs: Vec<Coordinates> = vec![Coordinates::new(); rows.len()];
    for (key, residue) in target.iter() {
        let Some(coordinates) = coordinates(residue)? else {
            return out_of_scope(format!(
                "the residue {} has a coefficient which is not a number",
                residue
            ));
        };
        if coordinates.is_empty() {
            continue;
        }
        let Some(place) = index.get(key) else {
            return Ok(None);
        };
        rhs[*place] = coordinates;
    }
    let mut excluded: HashSet<usize> = HashSet::new();
    let Some(mut solution) = solve(&rows, &rhs, columns.len(), &excluded)? else {
        return Ok(None);
    };
    // a shorter answer: the columns used dropped one at a time, the last
    // first, while a solution without them is no longer
    let mut trials: usize = 0;
    let first: Vec<usize> = solution.keys().rev().copied().collect();
    for j in first {
        if solution.len() <= SHORT || trials >= MAX_TRIALS {
            break;
        }
        if !solution.contains_key(&j) {
            continue;
        }
        trials += 1;
        excluded.insert(j);
        match solve(&rows, &rhs, columns.len(), &excluded)? {
            Some(shorter) if shorter.len() <= solution.len() => solution = shorter,
            _ => {
                excluded.remove(&j);
            }
        }
    }
    let mut total: Basic = zero();
    let nodes: Vec<Basic> = ring.generators.iter().map(|g| g.node.clone()).collect();
    for (j, coordinates) in &solution {
        let mut coefficient: Basic = zero();
        for (number, q) in coordinates {
            coefficient = a2(&coefficient, &m2(&Basic::from_rational(q.clone()), number)?)?;
        }
        total = a2(&total, &m2(&coefficient, &monomial_expr(&columns[*j], &nodes)?)?)?;
    }
    Ok(Some(total))
}

// ---------------------------------------------------------------------
// real forms and the numerical check

/// `e == r + I*s` with `r, s` free of `I` (`_split_i`).
fn split_i(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let r: Basic = super::polylogarithms::at_point(e, &imag(), &zero());
    let s: Basic = cancel(&expand(&d2(&s2(e, &r)?, &imag())?)?)?;
    if r.has(&imag()) || s.has(&imag()) {
        return Ok(None);
    }
    Ok(Some((cancel(&r)?, s)))
}

/// `(X, true)` for the canonical sign of `X`, `(-X, false)` for the other one.
fn signed(x: Basic) -> PolyResult<(Basic, bool)> {
    if could_extract_minus_sign(&x) {
        return Ok((cancel(&ng(&x)?)?, false));
    }
    Ok((x, true))
}

/// `(X, plus)` for `z == I*X` (`plus`) or `z == -I*X` with `X` free of `I`
/// (`_imaginary_argument`).
fn imaginary_argument(z: &Basic) -> PolyResult<Option<(Basic, bool)>> {
    if !is_expr(z) {
        return Ok(None);
    }
    match split_i(z)? {
        Some((re, im)) if is_zero(&re) && !is_zero(&im) => signed(im).map(Some),
        _ => Ok(None),
    }
}

/// The logarithm or the polylogarithm of a conjugate argument in a term: the order of the
/// polylogarithm (`None` for a logarithm), `X` and the sign.
type Conjugate = (Option<i64>, Basic, bool);

/// The factor as `polylog(n, +-I*X)` or `log(1 -+ I*X)`.
fn conjugate_factor(factor: &Basic) -> PolyResult<Option<Conjugate>> {
    if is_polylog(factor) {
        let Some(n) = integer_of(&factor.args()[0]).and_then(|n| i64::try_from(&n).ok()) else {
            return Ok(None);
        };
        return Ok(imaginary_argument(&factor.args()[1])?.map(|(x, plus)| (Some(n), x, plus)));
    }
    if is_fn(factor, &[Function::Log]) {
        if let Some((re, im)) = split_i(&factor.args()[0])? {
            if re == one() && !is_zero(&im) {
                let (x, plus) = signed(cancel(&ng(&im)?)?)?;
                return Ok(Some((None, x, plus)));
            }
        }
    }
    Ok(None)
}

/// The pairs `c1*R*polylog(n, I*X) + c2*R*polylog(n, -I*X)` of `F` as `(c1 +
/// c2)*2**(-n)*R*polylog(n, -X**2) + (c1 - c2)/2*R*(polylog(n, I*X) - polylog(n, -I*X))`
/// (`polylog(n, z) + polylog(n, -z) == 2**(1 - n)*polylog(n, z**2)`, an identity on the plane
/// cut along the real half lines beyond 1 and -1, which `I*X` does not reach), and `c1*R*log(1
/// - I*X) + c2*R*log(1 + I*X)` as `(c1 + c2)/2*R*log(1 + X**2) - I*(c1 - c2)*R*atan(X)` for a
/// real `X` (the identities of `polylogarithms::real_forms`) (`real_forms`).
pub fn real_forms(f: &Basic) -> R {
    let mut pairs: OrderedMap<(Option<i64>, Basic, Basic), (Basic, Basic)> = OrderedMap::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(f)?) {
        let mut coefficient: Basic = one();
        let mut others: Basic = one();
        let mut key: Option<Conjugate> = None;
        for factor in factors_of(&term) {
            if !factor.preorder().iter().any(Basic::is_symbol) {
                coefficient = m2(&coefficient, &factor)?;
                continue;
            }
            if key.is_none() {
                key = conjugate_factor(&factor)?;
                if key.is_some() {
                    continue;
                }
            }
            others = m2(&others, &factor)?;
        }
        match key {
            Some((n, x, first)) => accumulate(&mut pairs, (n, x, others), first, &coefficient)?,
            None => rest.push(term),
        }
    }
    let i: Basic = imag();
    let mut total: Basic = if rest.is_empty() {
        zero()
    } else {
        crate::core::add::raw_add(rest)
    };
    for ((n, x, r), (c1, c2)) in pairs.iter() {
        let square: Basic = p2(x, &int(2))?;
        let term = |c: &Basic, f: Basic| -> R { m2(&m2(c, r)?, &f) };
        if let Some(n) = n {
            let n: Basic = int(*n);
            let k: Basic = number(&d2(&s2(c1, c2)?, &int(2))?)?;
            let even: Basic = number(&d2(&a2(c1, c2)?, &p2(&int(2), &n)?)?)?;
            total = a2(&total, &term(&even, polylog(&n, &ng(&square)?)?)?)?;
            total = a2(&total, &term(&k, polylog(&n, &m2(&i, x)?)?)?)?;
            total = s2(&total, &term(&k, polylog(&n, &m2(&ng(&i)?, x)?)?)?)?;
        } else {
            // c1 multiplies log(1 - I*X), c2 log(1 + I*X)
            let even: Basic = number(&d2(&a2(c1, c2)?, &int(2))?)?;
            let odd: Basic = number(&m2(&i, &s2(c1, c2)?)?)?;
            total = a2(&total, &term(&even, log(&a2(&one(), &square)?)?)?)?;
            total = s2(&total, &term(&odd, f1(Function::Atan, x)?)?)?;
        }
    }
    Ok(total)
}

/// The points of the check: complex ones of both half planes (`_COMPLEX_POINTS`).
const COMPLEX_POINTS: [(i64, i64, i64, i64); 4] = [(3, 7, 5, 9), (-5, 6, -2, 7), (4, 3, -3, 5), (-2, 5, 7, 4)];

/// The real points of the check (`_REAL_POINTS`).
const REAL_POINTS: [(i64, i64); 7] = [(-13, 4), (-5, 7), (-1, 3), (3, 11), (7, 12), (7, 5), (29, 6)];

/// `_value`.
fn value(e: &Basic, values: &HashMap<Basic, Basic>) -> Option<(f64, f64)> {
    numeric_value(&e.xreplace(values), PRECISION).map(|z| floats(&z))
}

/// Whether `F' - f` vanishes at two complex points at least and at every real point where `f`
/// is real (the derivative by the core, `polylog(1, u)` written `-log(1 - u)`), for two
/// choices of the values of the parameters when there are some (`_checked`).
fn checked(big_f: &Basic, f: &Basic, x: &Basic) -> Scoped<bool> {
    let difference: Basic = s2(&without_order_one(&diff(big_f, x)?, false)?, f)?;
    let both: Basic = a2(big_f, f)?;
    let parameters: bool = both.free_symbols().iter().any(|s| s != x);
    let choices: &[i64] = if parameters { &[0, 1] } else { &[0] };
    for choice in choices {
        let values: HashMap<Basic, Basic> = parameter_values(&both, x, *choice).into_iter().collect();
        let at_point = |point: Basic| -> HashMap<Basic, Basic> {
            let mut at: HashMap<Basic, Basic> = values.clone();
            at.insert(x.clone(), point);
            at
        };
        let mut complex: usize = 0;
        for (p, q, r, s) in COMPLEX_POINTS {
            crate::timeout::check()?;
            let at: HashMap<Basic, Basic> = at_point(complex_point(p, q, r, s)?);
            let (Some(left), Some(scale)) = (value(&difference, &at), value(f, &at)) else {
                continue;
            };
            if size(left) > TOLERANCE * (1.0 + size(scale)) {
                return Ok(false);
            }
            complex += 1;
        }
        if complex < 2 {
            return Ok(false);
        }
        for (p, q) in REAL_POINTS {
            crate::timeout::check()?;
            let at: HashMap<Basic, Basic> = at_point(rational(p, q));
            let Some(scale) = value(f, &at) else { continue };
            let bound: f64 = TOLERANCE * (1.0 + size(scale));
            if scale.1.abs() > bound {
                continue;
            }
            match value(&difference, &at) {
                Some(left) if size(left) <= bound => {}
                _ => return Ok(false),
            }
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------
// the algorithm

/// `_integrate`.
fn integrate(f: &Basic, x: &Basic) -> Scoped<HigherPolylogResult> {
    if f.has(&imag()) || f.preorder().iter().any(Basic::is_float) {
        return out_of_scope("complex or floating-point coefficients are not handled".to_string());
    }
    let f: Basic = without_order_one(f, true)?;
    let functions: Vec<IntegrandFunction> = functions_of(&f, x)?;
    if functions.is_empty() {
        return out_of_scope(format!("no logarithm or polylogarithm of {}", x));
    }
    let coefficients: Coefficients = polynomial(&f, x, &functions)?;
    let (w, pure) = reduce(&coefficients, &functions, x)?;
    let nodes: Vec<Basic> = functions.iter().map(|g| g.node.clone()).collect();
    let mut elementary: Basic = zero();
    for (m, r) in w.iter() {
        elementary = a2(&elementary, &m2(r, &monomial_expr(m, &nodes)?)?)?;
    }
    let weights: Vec<i64> = functions.iter().map(|g| g.weight).collect();
    let top: i64 = pure.keys().map(|m| weight_of(m, &weights)).max().unwrap_or(0) + 1;
    if top > MAX_WEIGHT {
        return out_of_scope(format!("the weight {} is beyond {}", top, MAX_WEIGHT));
    }
    let Some(pure_part) = pure_antiderivative(&pure, &functions, x, top)? else {
        return out_of_scope("no combination of the candidate polylogarithms".to_string());
    };
    let big_f: Basic = a2(&elementary, &pure_part)?;
    let found = |antiderivative: Basic| {
        Ok(HigherPolylogResult {
            antiderivative: Some(antiderivative),
            weight: Some(top),
            reason: "found".to_string(),
        })
    };
    if big_f.has(&imag()) {
        let real: Basic = real_forms(&big_f)?;
        if checked(&real, &f, x)? {
            return found(real);
        }
    }
    if !checked(&big_f, &f, x)? {
        return out_of_scope("the antiderivative found did not pass the numerical check".to_string());
    }
    found(big_f)
}

/// An antiderivative of `Sum(T**m*B_m)` in the free ring (module documentation), `None` when
/// the ansatz has none (`_pure_antiderivative`).
fn pure_antiderivative(
    pure: &Coefficients,
    functions: &[IntegrandFunction],
    x: &Basic,
    top: i64,
) -> Scoped<Option<Basic>> {
    if pure.is_empty() {
        return Ok(Some(zero()));
    }
    let mut ring: Ring = Ring::new(x);
    // the functions of the integrand as polynomials in the generators
    let mut images: Vec<Coefficients> = Vec::new();
    let mut core_logs: Vec<usize> = Vec::new();
    let mut integrand_chains: Vec<usize> = Vec::new();
    for g in functions.iter().filter(|g| !is_polylog(&g.node)) {
        let mut image: Coefficients = OrderedMap::new();
        for (sigma, a) in logarithms(&g.node, &argument(&g.node)?)? {
            let node: Option<&Basic> = is_fn(&g.node, &[Function::Log]).then_some(&g.node);
            let i: usize = ring.logarithm(&a, true, node, None)?;
            if !core_logs.contains(&i) {
                core_logs.push(i);
            }
            let key: Monomial = vec![(i, 1)];
            let total: Basic = number(&a2(&coefficient_of(&image, &key), &sigma)?)?;
            image.insert(key, total);
        }
        images.push(image);
    }
    let mut chain_of: Vec<usize> = Vec::new();
    for g in functions.iter().filter(|g| is_polylog(&g.node)) {
        let h: Basic = argument(&g.node)?;
        let mut nodes: BTreeMap<i64, Basic> = BTreeMap::new();
        for n in functions.iter().filter(|n| is_polylog(&n.node)) {
            if same(&argument(&n.node)?, &h)? {
                nodes.insert(order(&n.node)?, n.node.clone());
            }
        }
        let c: usize = ring.chain(&h, top, &nodes, None, None, -2)?;
        chain_of.push(c);
        if !integrand_chains.contains(&c) {
            integrand_chains.push(c);
        }
    }
    // images of the polylogarithms of the integrand
    let mut full_images: Vec<Coefficients> = Vec::new();
    let mut log_images = images.into_iter();
    let mut chain_indices = chain_of.into_iter();
    for g in functions {
        let image: Option<Coefficients> = if is_polylog(&g.node) {
            // (a polylogarithm of a weight above the one of the pure part has no
            // member in its chain: the Python raises KeyError there too)
            let k: i64 = order(&g.node)?;
            let member = chain_indices.next().and_then(|c| ring.chains[c].members.get(&k));
            member.map(|i| OrderedMap::from_iter([(vec![(*i, 1)], one())]))
        } else {
            log_images.next()
        };
        full_images.push(image.ok_or_else(|| missing(format!("the generator of {}", g.node)))?);
    }
    // the residues of the pure part, which add their letters
    let mut residues: Vec<(&Monomial, OrderedMap<usize, Basic>)> = Vec::new();
    for (m, b) in pure.iter() {
        residues.push((m, ring.alphabet.residues(b, x)?));
    }
    // a logarithm for each letter (log(x) at 0, log(1 - x/beta) elsewhere)
    for i in 0..ring.alphabet.roots.len() {
        let single: Vector = vec![(i, 1)];
        if ring.generators.iter().any(|g| g.lower.is_none() && g.vector == single) {
            continue;
        }
        let beta: Basic = ring.alphabet.roots[i].clone();
        let a: Basic = if is_zero(&beta) {
            x.clone()
        } else {
            let scaled: Basic = m2(x, &number(&d2(&one(), &beta)?)?)?;
            cancel(&s2(&one(), &scaled)?)?
        };
        ring.logarithm(&a, true, None, None)?;
    }
    // the candidate arguments: the arguments A of the logarithms of the
    // integrand, 1 - A and 1/A when they and 1 - g are products of letters
    // (polylog(3, 1 + x**2) for log(1 + x**2)**2/x), then the cross-ratios
    let none: BTreeMap<i64, Basic> = BTreeMap::new();
    for i in core_logs {
        let a: Basic = argument(&ring.generators[i].node)?;
        let candidates: [Basic; 3] = [a.clone(), cancel(&s2(&one(), &a)?)?, cancel(&d2(&one(), &a)?)?];
        for g in candidates {
            if !g.has(x) {
                continue;
            }
            let complement: Basic = cancel(&s2(&one(), &g)?)?;
            let vector: Option<Vector> = ring.alphabet.vector_within(&g, x)?;
            let one_vector: Option<Vector> = ring.alphabet.vector_within(&complement, x)?;
            if let (Some(vector), Some(one_vector)) = (vector, one_vector) {
                if !vector.is_empty() && !one_vector.is_empty() {
                    ring.chain(&g, top, &none, Some(vector), Some((complement, one_vector)), -1)?;
                }
            }
        }
    }
    for candidate in cross_ratios(&ring.alphabet.roots, x)? {
        crate::timeout::check()?;
        ring.chain(
            &candidate.g,
            top,
            &none,
            Some(candidate.vector),
            Some((candidate.one, candidate.one_vector)),
            candidate.rank,
        )?;
    }
    if ring.alphabet.roots.len() > MAX_LETTERS {
        return out_of_scope(format!("more than {} letters", MAX_LETTERS));
    }
    let stages: Vec<Stage> = stages_of(&ring);
    // the right-hand sides by weight
    let generator_weights: Vec<i64> = ring.generators.iter().map(|g| g.weight).collect();
    let mut targets: BTreeMap<i64, Target> = BTreeMap::new();
    for (m, by_letter) in &residues {
        let mut expanded: Coefficients = OrderedMap::from_iter([(Vec::new(), one())]);
        for (i, e) in m.iter() {
            for _ in 0..*e {
                crate::timeout::check()?;
                let mut product: Coefficients = OrderedMap::new();
                for (a, ca) in expanded.iter() {
                    for (b, cb) in full_images[*i].iter() {
                        let mut key: Monomial = a.clone();
                        for (j, k) in b {
                            key = times(&key, *j, *k);
                        }
                        let total: Basic = a2(&coefficient_of(&product, &key), &m2(ca, cb)?)?;
                        product.insert(key, total);
                    }
                }
                expanded = product;
            }
        }
        for (monomial, factor) in expanded.iter() {
            let weight: i64 = weight_of(monomial, &generator_weights) + 1;
            let target: &mut Target = targets.entry(weight).or_default();
            for (letter, residue) in by_letter.iter() {
                let key: (Monomial, usize) = (monomial.clone(), *letter);
                let old: Basic = target.get(&key).cloned().unwrap_or_else(zero);
                target.insert(key, number(&a2(&old, &m2(factor, residue)?)?)?);
            }
        }
    }
    let mut total: Basic = zero();
    for (weight, target) in &targets {
        let target: Target = target
            .iter()
            .filter(|(_, v)| !is_zero(v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if target.is_empty() {
            continue;
        }
        let Some(found) = solve_weight(&ring, *weight, &target, &stages, &integrand_chains)? else {
            return Ok(None);
        };
        total = a2(&total, &found)?;
    }
    Ok(Some(total))
}

/// An antiderivative of `f` in logarithms and classical polylogarithms of rational functions
/// (module documentation), with its weight; `antiderivative` is `None` when none is found
/// among the candidates, which proves nothing (`higher_polylog_integrate`).
///
/// `f` is a polynomial in logarithms, inverse tangents, inverse hyperbolic tangents and
/// polylogarithms of rational functions of `x`, with rational functions of `x` (rational
/// coefficients) as coefficients. `log(x)**2*log(1 - x)/x` has the weight 4 and the
/// antiderivative `-log(x)**2*polylog(2, x) + 2*log(x)*polylog(3, x) - 2*polylog(4, x)`.
pub fn higher_polylog_integrate(f: &Basic, x: &Basic) -> PolyResult<HigherPolylogResult> {
    match integrate(f, x) {
        Ok(found) => Ok(found),
        Err(Refusal::OutOfScope(reason)) => Ok(HigherPolylogResult {
            antiderivative: None,
            weight: None,
            reason,
        }),
        Err(Refusal::Error(error)) => Err(error),
    }
}

/// The antiderivative of [`higher_polylog_integrate`], `None` when none is found:
/// `-log(x)*polylog(2, -x) + polylog(3, -x)` for `log(x)*log(1 + x)/x`
/// (`higher_polylog_antiderivative`).
pub fn higher_polylog_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(higher_polylog_integrate(f, x)?.antiderivative)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    #[test]
    fn monomials_of_the_ansatz() {
        assert_eq!(times(&[(0, 1), (2, 1)], 2, -1), vec![(0, 1)]);
        assert_eq!(times(&[(2, 1)], 0, 2), vec![(0, 2), (2, 1)]);
        assert_eq!(
            combinations(&[1, 3], 2),
            vec![vec![(1, 2)], vec![(1, 1), (3, 1)], vec![(3, 2)]]
        );
        assert_eq!(combinations(&[], 0), vec![Vec::new()]);
        assert!(combinations(&[], 1).is_empty());
    }

    #[test]
    fn sparse_systems() {
        // u0 + u1 == 1, u1 + u2 == sqrt(2): the first columns first
        let row = |v: &[(usize, i64)]| -> Row { v.iter().map(|(j, c)| (*j, rat(*c, 1))).collect() };
        let rows: Vec<Row> = vec![row(&[(0, 1), (1, 1)]), row(&[(1, 1), (2, 1)])];
        let unit = |e: &str| Coordinates::from([(parse(e), Rat::ONE)]);
        let rhs: Vec<Coordinates> = vec![unit("1"), unit("sqrt(2)")];
        let found = solve(&rows, &rhs, 3, &HashSet::new()).unwrap().unwrap();
        assert_eq!(found.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(found[&1], unit("sqrt(2)"));
        let without = solve(&rows, &rhs, 3, &HashSet::from([1])).unwrap().unwrap();
        assert_eq!(without.keys().copied().collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(solve(&rows, &rhs, 3, &HashSet::from([0, 1])).unwrap(), None);
    }

    #[test]
    fn higher_weights() {
        for (f, answer) in [
            ("log(x)*log(1 - x)/x", "-log(x)*polylog(2, x) + polylog(3, x)"),
            ("polylog(2, x)/x", "polylog(3, x)"),
            ("log(x)*log(1 + x)/x", "-log(x)*polylog(2, -x) + polylog(3, -x)"),
        ] {
            assert_eq!(
                higher_polylog_antiderivative(&parse(f), &parse("x")).unwrap(),
                Some(parse(answer)),
                "{}",
                f
            );
        }
    }
}
