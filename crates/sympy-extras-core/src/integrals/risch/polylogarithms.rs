//! Port of `sympy_extras/integrals/risch/polylogarithms.py`.
//!
//! Integration in elementary functions and dilogarithms over a tower of
//! logarithms of rational functions: Baddoura's theorem as a decision
//! procedure.
//!
//! # The theorem
//!
//! Let `F` be a differential field of characteristic zero and `E` a
//! *transcendental dilogarithmic-elementary* extension of `F` with the same
//! constants: a tower of exponentials, logarithms and dilogarithms
//! `Li2(g)` (`Li2(g)' == -log(1 - g)*g'/g`, with `log(1 - g)` in the
//! field below), none of them algebraic over the field below.  Baddoura
//! [Baddoura] proved that an antiderivative in `E` of an element of `F`
//! has the form `w + Sum(c_i*D(g_i)) + Sum(s_j*log(v_j))`; Kaur and
//! Srinivasan [KS] (Theorem 1.1) made it a criterion: `f` in `F` has an
//! antiderivative in such an `E` if and only if
//!
//! ```text
//! f = \sum_i r_i \frac{g_i'}{g_i} + w', \qquad
//! r_i' = c_i \frac{(1 - g_i)'}{1 - g_i} + \sum_j c_{ij} \frac{g_j'}{g_j}
//! ```
//!
//! with `r_i, w` in `F`, `g_i` in `F \ {0, 1}` and constants `c_i`,
//! `c_ij == c_ji`; the antiderivative is then `w - Sum(c_i*Li2(g_i)) +
//! Sum(c_ij*log(g_i)*log(g_j))/2 + Sum(e_i*log(g_i))`.
//!
//! # The tower handled here
//!
//! `F == C(x)(t_1, ..., t_n)` where every `t_k` is a logarithm
//! `log(a_k)`, an arc-tangent `atan(b_k)`, `acot(b_k)`, or an inverse
//! hyperbolic tangent `atanh(b_k)`, `acoth(b_k)` of a rational function
//! of `x` (so that `eta_k == t_k'` is a rational function with simple
//! poles, vanishing at infinity: a combination of logarithmic derivatives
//! over the algebraic closure `C` of the coefficients), the `eta_k`
//! linearly independent (then the `t_k` are algebraically independent and
//! add no constant, by the theorem of Kolchin and Ostrowski), and an integrand
//! `f` *polynomial* in the `t_k`.  Then, with `V0` the space of the
//! rational functions with simple poles which vanish at infinity:
//!
//! 1. every `r_i` of the criterion is `Sum(d_ik*t_k) + e_i` with constants
//!    `d_ik, e_i` (`r_i'` is a sum of logarithmic derivatives: it has no
//!    pole at a polynomial of positive degree in the `t_k`, none of which
//!    divides its derivative, so `r_i` is a polynomial whose derivative lies
//!    in `C(x)`, and the `t_k` are independent);
//! 2. `w` is a polynomial in the `t_k` (a pole of order `m` of `w` at
//!    an irreducible polynomial `p` would give `w'` a pole of order `m +
//!    1`, which `f` and the `r_i*g_i'/g_i` do not have) and `Sum(r_i*g_i'/g_i)`
//!    is `Sum(t_k*G_k) + G_0` with `G_k, G_0` in `V0` (an irreducible
//!    factor of positive degree of a `g_i` must divide an affine form with
//!    constant coefficients);
//! 3. conversely every `t_k*G_k` with `G_k` in `V0` has an
//!    antiderivative in logarithms and dilogarithms over `C` (partial
//!    fractions and `Li2`, below).
//!
//! So `f` has an antiderivative in elementary functions and dilogarithms if
//! and only if there is a polynomial `w` in the `t_k` with `f - w'` of
//! degree at most 1 in the `t_k`, with coefficients in `V0` (those of
//! degree 1) and `C(x)` (degree 0, which every rational function is, up to a
//! derivative).  With `d` the degree of `f`, `w` has degree at most `d
//! + 1`, its coefficients of degree `d + 1` are constants, and for every
//! monomial `T**m` of degree `s >= 2` the coefficient of `w'`
//!
//! ```text
//! w_m' + \sum_k (m_k + 1)\, w_{m + e_k}\, \eta_k = f_m
//! ```
//!
//! must hold exactly: `f_m - Sum((m_k + 1)*w_{m + e_k}*eta_k)` must have a
//! rational antiderivative, that is no residue.  The `w` of degree `s +
//! 1` are known up to constants, and the residues are linear in them:
//! degree by degree from `d` down to 2 a linear system over the field of the
//! coefficients decides whether the constants exist (`dilog_integrate`
//! says which degree fails: the integral then needs a polylogarithm of
//! higher order, `Li3(x)` for `log(1 - x)**2/x`).  The coefficients of
//! degree 1 and 0 are Hermite reductions: the simple parts are the `G_k`
//! and `G_0`.
//!
//! # The weight-one part
//!
//! `Integral(t_k*G_k)` is written by partial fractions of `G_k` over the
//! field of the coefficients, `t_k` as a combination of logarithms
//! (`atan(b) == I*(log(1 - I*b) - log(1 + I*b))/2`, `atanh(b) ==
//! (log(1 + b) - log(1 - b))/2`, `acot(b) == atan(1/b)`, `acoth(b) ==
//! atanh(1/b)`, identities of the principal branches) and, for a logarithm
//! `log(A)` and a part `lambda*g'/g` of `G_k`:
//!
//! * `log(c)*Integral(G) - lambda*Li2(1 - A/c)` when `A - c` is a
//!   constant multiple of a power of `g` for a positive constant `c`
//!   (`-Li2(-x**2)/2` for `log(x**2 + 1)/x`, `log(A) == log(c) +
//!   log(A/c)` exactly for `c > 0`);
//! * for a pole `beta` and a linear `A` with `c == A(beta)`:
//!   `log(A)**2/2` (`c == 0`), `log(c)*log(x - beta) - Li2(1 - A/c)`
//!   (`c > 0`), `log(A)*log(1 - A/c) + Li2(A/c)` (otherwise);
//! * otherwise by parts with the linear factors `(x - alpha)**e` of `A`:
//!   `log(A)*log(x - beta) - Sum(e*Integral(log(x - beta)/(x - alpha)))`.
//!
//! Each of these is an identity between derivatives at every point where the
//! functions are analytic (`Li2(u)' == -log(1 - u)*u'/u` with the same
//! principal `log(1 - u)` as the formula's): no branch is chosen.  The
//! logarithms `log(1 - I*X)` and `log(1 + I*X)` of the arc-tangents are
//! put back together as `log(1 + X**2)` and `atan(X)` and the
//! dilogarithms `Li2(I*X) + Li2(-I*X)` as `Li2(-X**2)/2` (identities of
//! the principal branches on the whole plane).  Every answer is checked
//! numerically (its derivative at real points of both signs and at complex
//! points) before it is returned.
//!
//! Behaviour decisions (also in `docs/conventions.md`): an answer is
//! returned only when the roots it needs are found in radicals (degree 2,
//! binomials); otherwise `dilog_integrate` says that an antiderivative
//! *exists* (`expressible == True`) without giving it.  A proof that none
//! exists is given only for rational coefficients: with parameters, radicals
//! or other constants (`pi`, `log(2)`) the linear system is solved over a
//! field where they are independent indeterminates (a relation between
//! radicals may be missed), and its verdict is only generic; such inputs are
//! `expressible == None` when the system fails.  The proof is the theorem above, for *transcendental*
//! extensions (Hebisch [Hebisch] extends Baddoura's principle to algebraic
//! ones, with arguments algebraic over `F`, which this module does not
//! decide).  The integrand must be a polynomial in the functions; logarithms
//! of logarithms, exponentials and radicals are refused (`None`).
//!
//! This module is original code (no part of it is ported from SymPy).
//!
//! # References
//!
//! - [Baddoura] J. Baddoura, "Integration in finite terms with elementary
//!   functions and dilogarithms", J. Symbolic Comput. 41 (2006), 909-942
//!   (and his MIT thesis, 1994): the structure theorem, p. 933.
//! - [KS] Y. Kaur, V. R. Srinivasan, "Integration in finite terms:
//!   dilogarithmic integrals", arXiv:2104.12504 (2021), Theorem 1.1 (the
//!   criterion used here, and Theorem 3.3 for a model of the proofs).
//! - [Hebisch] W. Hebisch, "Integration in terms of polylogarithm",
//!   arXiv:1810.05865 (2019), Theorem 3.3 (algebraic extensions).
//! - [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
//!   Functions*, 2nd edition, Springer, 2005: Section 5.3 (Hermite
//!   reduction), Theorem 5.1.1 and Lemma 4.4.2 (primitive monomials, normal
//!   polynomials and the orders of the poles of a derivative).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};

use super::super::manualintegrate::{a2, cancel, d2, diff, expand, f1, int, log, m2, ng, p2, rational, s2};
use super::logderivative::integer_of;
use super::rationaltools::{polynomial_part, ratint_ratpart, Integrand};
use super::risch::is_fn;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is, polynomial_like, terms_of, PolynomialKind};
use crate::core::printing::could_extract_minus_sign;
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{PolyError, PolyResult};
use crate::orderedmap::OrderedMap;
use crate::polys::polytools::{factor_list, Poly};
use crate::simplify::radsimp::{fraction, radsimp};

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// An exponent vector of a monomial in the functions `t_k`.
type Monomial = Vec<u32>;

/// The functions of the tower: logarithms and inverse tangents of rational functions
/// (`_FUNCTIONS`).
const FUNCTIONS: [Function; 5] = [
    Function::Log,
    Function::Atan,
    Function::Acot,
    Function::Atanh,
    Function::Acoth,
];

/// The largest number of operations of a root written out in radicals (`_MAX_ROOT_OPS`).
const MAX_ROOT_OPS: i64 = 40;

/// The tolerance of the numerical check, relative to the size of the integrand
/// (`_TOLERANCE`).
const TOLERANCE: f64 = 1e-9;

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

fn positive(e: &Basic) -> bool {
    is(e, Predicate::positive) == Some(true)
}

fn atan(e: &Basic) -> R {
    f1(Function::Atan, e)
}

/// `Li2(z)`.
fn li2(z: &Basic) -> R {
    crate::functions::special::zeta_functions::polylog(&int(2), z)
}

/// `e.xreplace({old: new})`: structural, without evaluation.
pub(super) fn at_point(e: &Basic, old: &Basic, new: &Basic) -> Basic {
    let rule: HashMap<Basic, Basic> = HashMap::from([(old.clone(), new.clone())]);
    e.xreplace(&rule)
}

pub(super) fn is_rational_function(e: &Basic, x: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true)
}

pub(super) fn is_polynomial(e: &Basic, symbols: &[Basic]) -> bool {
    polynomial_like(e, symbols, PolynomialKind::Polynomial) == Some(true)
}

fn poly_in(e: &Basic, x: &Basic) -> PolyResult<Poly> {
    Poly::new(e, std::slice::from_ref(x))
}

/// Whether the Python catches the error by `except (BasePolynomialError, ValueError,
/// TypeError)`.
pub(super) fn polynomial_failure(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) | PolyError::Value(_) | PolyError::Type(_)
    )
}

/// `NotImplementedError` of the Python; a gap of the port is none.
fn not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// The decision of [`dilog_integrate`] (`DilogDecision`).
///
/// `expressible` is `true` when `f` has an antiderivative in elementary functions and
/// dilogarithms (`antiderivative` is one, or `None` when the roots it needs are not
/// written out), `false` when it is proved that it has none (`reason` names the theorem
/// and the obstruction), `None` when the integrand is outside the class decided here
/// (`reason` says why).
#[derive(Clone, Debug, PartialEq)]
pub struct DilogDecision {
    pub antiderivative: Option<Basic>,
    pub expressible: Option<bool>,
    pub reason: String,
}

impl DilogDecision {
    fn new(antiderivative: Option<Basic>, expressible: Option<bool>, reason: String) -> DilogDecision {
        DilogDecision {
            antiderivative,
            expressible,
            reason,
        }
    }
}

/// Why the tower was not built: the integrand is not in the class of the module (the
/// message says why; `_OutOfScope`), or an error of the computation.
enum Refusal {
    OutOfScope(String),
    Error(PolyError),
}

impl From<PolyError> for Refusal {
    fn from(error: PolyError) -> Refusal {
        Refusal::Error(error)
    }
}

/// A function `t` of the tower: its node in the integrand, the dummy standing for it, its
/// derivative (a rational function of `x`) and its expression `Sum(sigma*log(A))` as
/// logarithms (`_Generator`).
struct Generator {
    node: Basic,
    symbol: Basic,
    derivative: Basic,
    logarithms: Vec<(Basic, Basic)>,
}

/// `f == w' + Sum(t_k*G_k) + G_0`: `w` by the coefficients of its monomials (rational
/// functions), the simple parts `G_k` and `G_0` (`_Reduction`).
struct Reduction {
    w: OrderedMap<Monomial, Basic>,
    weights: Vec<Basic>,
    remainder: Basic,
}

/// No polynomial `w` exists: the coefficients of the degree `level` of `w'` cannot all be
/// derivatives of rational functions (`_Obstruction`).
struct Obstruction {
    level: u32,
    monomials: Vec<Monomial>,
}

/// The outcome of [`reduce`].
enum Reduced {
    Reduction(Reduction),
    Obstruction(Obstruction),
}

// ---------------------------------------------------------------------
// the tower

/// `node` as `Sum(sigma*log(A))`: identities of the principal branches (`atan(z) ==
/// I*(log(1 - I*z) - log(1 + I*z))/2`, `atanh(z) == (log(1 + z) - log(1 - z))/2`, `acot(z)
/// == atan(1/z)`, `acoth(z) == atanh(1/z)`) (`_logarithms`).
pub(super) fn logarithms(node: &Basic, a: &Basic) -> PolyResult<Vec<(Basic, Basic)>> {
    if is_fn(node, &[Function::Log]) {
        return Ok(vec![(one(), a.clone())]);
    }
    if is_fn(node, &[Function::Atan, Function::Acot]) {
        let b: Basic = if is_fn(node, &[Function::Atan]) {
            a.clone()
        } else {
            d2(&one(), a)?
        };
        let ib: Basic = m2(&imag(), &b)?;
        return Ok(vec![
            (d2(&imag(), &int(2))?, cancel(&s2(&one(), &ib)?)?),
            (d2(&ng(&imag())?, &int(2))?, cancel(&a2(&one(), &ib)?)?),
        ]);
    }
    let b: Basic = if is_fn(node, &[Function::Atanh]) {
        a.clone()
    } else {
        d2(&one(), a)?
    };
    Ok(vec![
        (rational(1, 2), cancel(&a2(&one(), &b)?)?),
        (rational(-1, 2), cancel(&s2(&one(), &b)?)?),
    ])
}

/// The functions of the tower in `f`, in a fixed order (`_generators`).
fn generators(f: &Basic, x: &Basic) -> Result<Vec<Generator>, Refusal> {
    let mut nodes: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        if is_fn(&node, &FUNCTIONS) && node.has(x) && !nodes.contains(&node) {
            nodes.push(node);
        }
    }
    let mut found: Vec<Generator> = Vec::new();
    for (index, node) in nodes.into_iter().enumerate() {
        let a: Basic = node.args()[0].clone();
        if !is_rational_function(&a, x) || a.preorder().iter().any(|n| is_fn(n, &FUNCTIONS)) {
            return Err(Refusal::OutOfScope(format!(
                "{} is not a function of a rational function of {}",
                node, x
            )));
        }
        let derivative: Basic = cancel(&diff(&node, x)?)?;
        if !is_rational_function(&derivative, x) {
            return Err(Refusal::OutOfScope(format!(
                "the derivative of {} is not rational",
                node
            )));
        }
        let logarithms: Vec<(Basic, Basic)> = logarithms(&node, &a)?;
        found.push(Generator {
            node,
            symbol: Dummy::new(&format!("t{}", index), &[]).0,
            derivative,
            logarithms,
        });
    }
    Ok(found)
}

/// The nodes of the generators, for the messages.
fn nodes_text(generators: &[Generator]) -> String {
    let nodes: Vec<String> = generators.iter().map(|g| g.node.to_string()).collect();
    nodes.join(", ")
}

/// `f` as a polynomial in the dummies of the generators, with rational functions of `x`
/// as coefficients (`_polynomial`).
fn polynomial(f: &Basic, x: &Basic, generators: &[Generator]) -> Result<OrderedMap<Monomial, Basic>, Refusal> {
    let rule: HashMap<Basic, Basic> = generators.iter().map(|g| (g.node.clone(), g.symbol.clone())).collect();
    let replaced: Basic = f.xreplace(&rule);
    let symbols: Vec<Basic> = generators.iter().map(|g| g.symbol.clone()).collect();
    if !is_polynomial(&replaced, &symbols) {
        return Err(Refusal::OutOfScope(format!(
            "the integrand is not a polynomial in {}",
            nodes_text(generators)
        )));
    }
    let p: Poly = match expand(&replaced).and_then(|e| Poly::new(&e, &symbols)) {
        Ok(p) => p,
        Err(error) if polynomial_failure(&error) => {
            return Err(Refusal::OutOfScope(format!(
                "the integrand is not a polynomial in the functions ({})",
                error
            )))
        }
        Err(error) => return Err(Refusal::Error(error)),
    };
    let mut coefficients: OrderedMap<Monomial, Basic> = OrderedMap::new();
    for (monomial, coefficient) in p.terms()? {
        let c: Basic = cancel(&coefficient)?;
        if !is_rational_function(&c, x) {
            return Err(Refusal::OutOfScope(format!(
                "the coefficient {} is not a rational function of {}",
                c, x
            )));
        }
        if !is_zero(&c) {
            coefficients.insert(monomial.to_vec(), c);
        }
    }
    Ok(coefficients)
}

/// Whether `e` is a rational function of `x` with rational coefficients: a linear system
/// over `QQ(x)` is solved exactly by `cancel`, which may miss a relation between radicals
/// (a pivot which is zero), so only these systems give proofs (`_rational`).
fn has_rational_coefficients(e: &Basic, x: &Basic) -> bool {
    e.preorder().iter().all(|node| {
        node.is_rational_class()
            || node == x
            || node.is_add()
            || node.is_mul()
            || (node.is_pow() && integer_of(&node.args()[1]).is_some())
    })
}

// ---------------------------------------------------------------------
// rational functions over the field of the coefficients

/// `h == R' + B`: `R` rational, `B` proper with a square-free denominator (Hermite's
/// reduction, Bronstein 2.2, the polynomial part integrated) (`_hermite`).
pub(super) fn hermite(h: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let h: Basic = cancel(h)?;
    if is_zero(&h) {
        return Ok((zero(), zero()));
    }
    let (numerator, denominator) = fraction(&h)?;
    let (integral, remainder) = polynomial_part(&numerator, &denominator, x)?;
    if !denominator.has(x) || is_zero(&remainder) {
        return Ok((integral, zero()));
    }
    let (a, b) = ratint_ratpart(&remainder, &denominator, x)?;
    Ok((cancel(&a2(&integral, &a)?)?, cancel(&b)?))
}

/// The coefficient lists (lowest degree first) of the numerators of the `fs` over a
/// common denominator (`_common_numerators`).
fn common_numerators(fs: &[Basic], x: &Basic) -> PolyResult<Vec<Vec<Basic>>> {
    let pairs: Vec<(Basic, Basic)> = fs.iter().map(|f| fraction(&cancel(f)?)).collect::<PolyResult<_>>()?;
    let mut denominator: Poly = poly_in(&one(), x)?;
    for (_, d) in &pairs {
        denominator = denominator.lcm(&poly_in(d, x)?)?;
    }
    let common: Basic = denominator.as_expr()?;
    let mut numerators: Vec<Vec<Basic>> = Vec::new();
    for (n, d) in &pairs {
        let mut coefficients: Vec<Basic> = poly_in(&cancel(&d2(&m2(n, &common)?, d)?)?, x)?.all_coeffs()?;
        coefficients.reverse();
        numerators.push(coefficients);
    }
    Ok(numerators)
}

/// `cancel(a - factor*b)` entry by entry.
fn eliminated(a: &[Basic], factor: &Basic, b: &[Basic]) -> PolyResult<Vec<Basic>> {
    a.iter().zip(b).map(|(c, p)| cancel(&s2(c, &m2(factor, p)?)?)).collect()
}

/// A solution of `Sum(rows[i][j]*u_j) == rhs[i]` over the field of the coefficients (the
/// free unknowns 0), `None` when there is none (`_solve`).
fn solve(rows: &[Vec<Basic>], rhs: &[Basic], unknowns: usize) -> PolyResult<Option<Vec<Basic>>> {
    let mut matrix: Vec<Vec<Basic>> = Vec::new();
    for (row, b) in rows.iter().zip(rhs) {
        matrix.push(row.iter().chain([b]).map(cancel).collect::<PolyResult<_>>()?);
    }
    let mut pivots: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    for column in 0..unknowns {
        crate::timeout::check()?;
        let Some(pivot) = (r..matrix.len()).find(|i| !is_zero(&matrix[*i][column])) else {
            continue;
        };
        matrix.swap(r, pivot);
        let lead: Basic = matrix[r][column].clone();
        let reduced: Vec<Basic> = matrix[r]
            .iter()
            .map(|c| cancel(&d2(c, &lead)?))
            .collect::<PolyResult<_>>()?;
        for (i, row) in matrix.iter_mut().enumerate() {
            if i != r && !is_zero(&row[column]) {
                let factor: Basic = row[column].clone();
                *row = eliminated(row, &factor, &reduced)?;
            }
        }
        matrix[r] = reduced;
        pivots.push(column);
        r += 1;
    }
    if matrix[r..].iter().any(|row| !is_zero(&row[unknowns])) {
        return Ok(None);
    }
    let mut solution: Vec<Basic> = vec![zero(); unknowns];
    for (row, column) in matrix.iter().zip(pivots) {
        solution[column] = row[unknowns].clone();
    }
    Ok(Some(solution))
}

/// Whether the rational functions are linearly independent over the constants
/// (`_independent`).
fn independent(derivatives: &[Basic], x: &Basic) -> PolyResult<bool> {
    let numerators: Vec<Vec<Basic>> = common_numerators(derivatives, x)?;
    let size: usize = numerators.iter().map(Vec::len).max().unwrap_or(0);
    // the vectors of coefficients, reduced one after the other against the earlier ones:
    // a vector reduced to zero is a combination of them
    let mut basis: Vec<(usize, Vec<Basic>)> = Vec::new();
    for mut n in numerators {
        n.resize(size, zero());
        let mut vector: Vec<Basic> = n.iter().map(cancel).collect::<PolyResult<_>>()?;
        for (column, reduced) in &basis {
            if !is_zero(&vector[*column]) {
                let factor: Basic = cancel(&d2(&vector[*column], &reduced[*column])?)?;
                vector = eliminated(&vector, &factor, reduced)?;
            }
        }
        let Some(pivot) = vector.iter().position(|c| !is_zero(c)) else {
            return Ok(false);
        };
        basis.push((pivot, vector));
    }
    Ok(true)
}

// ---------------------------------------------------------------------
// the reduction of the polynomial part

/// The exponent vectors of `n` variables of total degree `degree` (`_monomials`).
fn monomials(n: usize, degree: u32) -> Vec<Monomial> {
    if n == 1 {
        return vec![vec![degree]];
    }
    let mut found: Vec<Monomial> = Vec::new();
    for first in (0..=degree).rev() {
        for rest in monomials(n - 1, degree - first) {
            let mut m: Monomial = vec![first];
            m.extend(rest);
            found.push(m);
        }
    }
    found
}

/// `_shifted`.
fn shifted(m: &Monomial, k: usize) -> Monomial {
    let mut out: Monomial = m.clone();
    out[k] += 1;
    out
}

/// The coefficient of the monomial, zero without one.
fn coefficient_of(f: &OrderedMap<Monomial, Basic>, m: &Monomial) -> Basic {
    f.get(m).cloned().unwrap_or_else(zero)
}

/// `f_m - Sum((m_k + 1)*w_{m + e_k}*eta_k)`.
fn residual(
    f: &OrderedMap<Monomial, Basic>,
    w: &OrderedMap<Monomial, Basic>,
    m: &Monomial,
    derivatives: &[Basic],
) -> R {
    let mut h: Basic = coefficient_of(f, m);
    for (k, eta) in derivatives.iter().enumerate() {
        let scaled: Basic = m2(&int(i64::from(m[k]) + 1), &coefficient_of(w, &shifted(m, k)))?;
        h = s2(&h, &m2(&scaled, eta)?)?;
    }
    Ok(h)
}

/// The polynomial `w` of the module documentation, degree by degree from the top, or the
/// degree at which the constants of integration have no value (`_reduce`).
fn reduce(f: &OrderedMap<Monomial, Basic>, derivatives: &[Basic], x: &Basic) -> PolyResult<Reduced> {
    let n: usize = derivatives.len();
    let d: u32 = f.keys().map(|m| m.iter().sum()).max().unwrap_or(0);
    let mut w: OrderedMap<Monomial, Basic> = OrderedMap::new();
    for s in (2..=d).rev() {
        let upper: Vec<Monomial> = monomials(n, s + 1);
        let index: BTreeMap<&Monomial, usize> = upper.iter().enumerate().map(|(i, m)| (m, i)).collect();
        let mut rows: Vec<Vec<Basic>> = Vec::new();
        let mut rhs: Vec<Basic> = Vec::new();
        let mut rational_parts: Vec<(Monomial, Basic)> = Vec::new();
        for m in monomials(n, s) {
            crate::timeout::check()?;
            let (r, b) = hermite(&residual(f, &w, &m, derivatives)?, x)?;
            // B - Sum((m_k + 1)*nu_{m + e_k}*eta_k) == 0, coefficient by coefficient
            let mut all: Vec<Basic> = vec![b];
            all.extend(derivatives.iter().cloned());
            let numerators: Vec<Vec<Basic>> = common_numerators(&all, x)?;
            let size: usize = numerators.iter().map(Vec::len).max().unwrap_or(0);
            for j in 0..size {
                let mut row: Vec<Basic> = vec![zero(); upper.len()];
                for (k, coefficients) in numerators[1..].iter().enumerate() {
                    if let Some(c) = coefficients.get(j) {
                        let place: usize = index[&shifted(&m, k)];
                        row[place] = a2(&row[place], &m2(&int(i64::from(m[k]) + 1), c)?)?;
                    }
                }
                rows.push(row);
                rhs.push(numerators[0].get(j).cloned().unwrap_or_else(zero));
            }
            rational_parts.push((m, r));
        }
        let Some(solution) = solve(&rows, &rhs, upper.len())? else {
            return Ok(Reduced::Obstruction(Obstruction {
                level: s,
                monomials: monomials(n, s),
            }));
        };
        for (m, value) in upper.iter().zip(&solution) {
            if !is_zero(value) {
                let total: Basic = cancel(&a2(&coefficient_of(&w, m), value)?)?;
                w.insert(m.clone(), total);
            }
        }
        for (m, r) in rational_parts {
            if !is_zero(&r) {
                w.insert(m, r);
            }
        }
    }
    let mut weights: Vec<Basic> = Vec::new();
    for k in 0..n {
        let m: Monomial = shifted(&vec![0; n], k);
        let (r, b) = hermite(&residual(f, &w, &m, derivatives)?, x)?;
        if !is_zero(&r) {
            w.insert(m, r);
        }
        weights.push(b);
    }
    let zeroth: Monomial = vec![0; n];
    let mut h: Basic = coefficient_of(f, &zeroth);
    for (k, eta) in derivatives.iter().enumerate() {
        h = s2(&h, &m2(&coefficient_of(&w, &shifted(&zeroth, k)), eta)?)?;
    }
    let (r, remainder) = hermite(&h, x)?;
    if !is_zero(&r) {
        w.insert(zeroth, r);
    }
    Ok(Reduced::Reduction(Reduction { w, weights, remainder }))
}

// ---------------------------------------------------------------------
// the weight-one part: Integral(log(A)*G) for G with simple poles

/// An algebraic number in a simpler form (`_number`).
pub(super) fn number(c: &Basic) -> R {
    let mut c: Basic = expand(c)?;
    if c.preorder().iter().any(Basic::is_pow) {
        c = expand(&radsimp(&c, true, 4)?)?;
    }
    cancel(&c)
}

/// `_at`.
fn at(e: &Basic, x: &Basic, point: &Basic) -> R {
    number(&at_point(e, x, point))
}

/// `e` with `I` replaced by a dummy (the polynomials of the core have no domain of
/// Gaussian numbers), and the dummy (`_without_i`).
fn without_i(e: &Basic) -> (Basic, Basic) {
    let i: Basic = Dummy::new("i", &[]).0;
    (at_point(e, &imag(), &i), i)
}

/// The degree in `x` of a polynomial whose coefficients may have `I`; `None` for a
/// non-polynomial (`_degree`).
fn degree(e: &Basic, x: &Basic) -> PolyResult<Option<i64>> {
    let (plain, _) = without_i(&cancel(e)?);
    if !is_polynomial(&plain, std::slice::from_ref(x)) {
        return Ok(None);
    }
    match expand(&plain).and_then(|p| poly_in(&p, x)?.degree(0)) {
        Ok(n) => Ok(Some(n)),
        Err(error) if polynomial_failure(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The roots of the square-free polynomial `q` written in radicals, `None` when they are
/// not found or too large (`_roots`).
fn roots(q: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let p: Poly = match poly_in(q, x) {
        Ok(p) => p,
        Err(error) if polynomial_failure(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    let n: i64 = p.degree(0)?;
    if n == 1 {
        let coefficients: Vec<Basic> = p.all_coeffs()?;
        return Ok(Some(vec![cancel(&d2(&ng(&coefficients[1])?, &coefficients[0])?)?]));
    }
    let gens: &[Basic] = std::slice::from_ref(x);
    let found = match crate::polys::polyroots::roots(&p.as_expr()?, gens, true, true, None) {
        Ok(found) => found,
        Err(error) if polynomial_failure(&error) || not_implemented(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    if found.values().sum::<usize>() as i64 != n {
        return Ok(None);
    }
    let values: Vec<Basic> = found.keys().map(number).collect::<PolyResult<_>>()?;
    for r in &values {
        if crate::core::function::count_ops(r)? > MAX_ROOT_OPS {
            return Ok(None);
        }
    }
    Ok(Some(values))
}

/// The roots of the polynomial `P` (whose coefficients may have `I`) with their
/// multiplicities, `None` when one is not found: a polynomial with `I` through the real
/// `P*conjugate(P)`, whose roots are tried (`_polynomial_roots`).
pub(super) fn polynomial_roots(p: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, i64)>>> {
    if !p.has(x) {
        return Ok(Some(Vec::new()));
    }
    let complex: bool = p.has(&imag());
    let mut found: Vec<(Basic, i64)> = Vec::new();
    let plain: Basic = if complex {
        expand(&m2(p, &at_point(p, &imag(), &ng(&imag())?))?)?
    } else {
        p.clone()
    };
    let (_, factors) = factor_list(&plain, std::slice::from_ref(x))?;
    for (factor, power) in factors {
        if !factor.has(x) {
            continue;
        }
        let Some(multiplicity) = integer_of(&power).and_then(|k| i64::try_from(&k).ok()) else {
            continue;
        };
        let Some(values) = roots(&factor, x)? else {
            return Ok(None);
        };
        for alpha in values {
            if !complex {
                found.push((alpha, multiplicity));
                continue;
            }
            let mut order: i64 = 0;
            let mut derivative: Basic = p.clone();
            while is_zero(&at(&derivative, x, &alpha)?) {
                crate::timeout::check()?;
                order += 1;
                derivative = diff(&derivative, x)?;
            }
            if order != 0 {
                found.push((alpha, order));
            }
        }
    }
    Ok(Some(found))
}

/// The roots `alpha` of `A` and its poles with their orders `e` (negative for poles): `A
/// == lambda*Product((x - alpha)**e)`; `None` when a root is not found
/// (`_linear_factors`).
pub(super) fn linear_factors(a: &Basic, x: &Basic) -> PolyResult<Option<Vec<(Basic, i64)>>> {
    let (numerator, denominator) = fraction(&cancel(a)?)?;
    let zeros: Option<Vec<(Basic, i64)>> = polynomial_roots(&numerator, x)?;
    let poles: Option<Vec<(Basic, i64)>> = polynomial_roots(&denominator, x)?;
    let (Some(mut all), Some(poles)) = (zeros, poles) else {
        return Ok(None);
    };
    all.extend(poles.into_iter().map(|(alpha, e)| (alpha, -e)));
    Ok(Some(all))
}

/// `k*x + m` with the numbers simplified (`_affine`).
fn affine(k: &Basic, m: &Basic, x: &Basic) -> R {
    a2(&m2(&number(k)?, x)?, &number(m)?)
}

/// `Integral(log(x - beta)/(x - alpha), x)` (by the identity of [`pole`], `L == x - beta`
/// linear) (`_integral_log_linear`).
fn integral_log_linear(beta: &Basic, alpha: &Basic, x: &Basic) -> R {
    let logarithm: Basic = log(&s2(x, beta)?)?;
    let distance: Basic = s2(alpha, beta)?;
    if is_zero(&number(&distance)?) {
        return d2(&p2(&logarithm, &int(2))?, &int(2));
    }
    let k: Basic = number(&d2(&one(), &distance)?)?;
    let u: Basic = affine(&k, &m2(&ng(beta)?, &k)?, x)?;
    let rest: Basic = affine(&ng(&k)?, &a2(&one(), &m2(beta, &k)?)?, x)?;
    a2(&m2(&logarithm, &log(&rest)?)?, &li2(&u)?)
}

/// `Integral(log(A)/(x - beta), x)`, an identity of derivatives at every point where the
/// functions are analytic; `None` when `A` is not linear and its roots are not found
/// (`_pole`).
fn pole(a: &Basic, beta: &Basic, x: &Basic) -> OptR {
    let c: Basic = at(a, x, beta)?;
    let n: Option<i64> = degree(a, x)?;
    let distance: Basic = s2(x, beta)?;
    if n == Some(1) {
        if is_zero(&c) {
            return Ok(Some(d2(&p2(&log(a)?, &int(2))?, &int(2))?));
        }
        let slope: Basic = number(&diff(a, x)?)?;
        let constant: Basic = at(a, x, &zero())?;
        // 1 - A/c
        let complement: Basic = affine(&d2(&ng(&slope)?, &c)?, &s2(&one(), &d2(&constant, &c)?)?, x)?;
        if positive(&c) {
            // log(A) == log(c) + log(A/c) for c > 0, and Li2(1 - A/c)' == -log(A/c)/(x -
            // beta)
            return Ok(Some(s2(&m2(&log(&c)?, &log(&distance)?)?, &li2(&complement)?)?));
        }
        // L == A, u == A/c, 1 - u == -(A - c)/c: the first and the last terms of the
        // derivative cancel, the middle one is log(A)/(x - beta)
        let ratio: Basic = affine(&d2(&slope, &c)?, &d2(&constant, &c)?, x)?;
        return Ok(Some(a2(&m2(&log(a)?, &log(&complement)?)?, &li2(&ratio)?)?));
    }
    if let Some(n) = n {
        if !is_zero(&c) && positive(&c) {
            // A - c == kappa*(x - beta)**n: log(c)*log(x - beta) - Li2(1 - A/c)/n
            let left: Basic = m2(&diff(a, x)?, &distance)?;
            if is_zero(&cancel(&s2(&left, &m2(&int(n), &s2(a, &c)?)?)?)?) {
                let argument: Basic = cancel(&s2(&one(), &d2(a, &c)?)?)?;
                let product: Basic = m2(&log(&c)?, &log(&distance)?)?;
                return Ok(Some(s2(&product, &d2(&li2(&argument)?, &int(n))?)?));
            }
        }
    }
    let Some(factors) = linear_factors(a, x)? else {
        return Ok(None);
    };
    // by parts: log(A)*log(x - beta) - Sum(e*Integral(log(x - beta)/(x - alpha)))
    let mut total: Basic = m2(&log(a)?, &log(&distance)?)?;
    for (alpha, e) in factors {
        total = s2(&total, &m2(&int(e), &integral_log_linear(beta, &alpha, x)?)?)?;
    }
    Ok(Some(total))
}

/// The finite value of the rational function `A` at infinity, `None` when it has a pole
/// there (`_at_infinity`).
fn at_infinity(a: &Basic, x: &Basic) -> OptR {
    let (numerator, denominator) = fraction(&cancel(a)?)?;
    let (Some(p), Some(q)) = (degree(&numerator, x)?, degree(&denominator, x)?) else {
        return Ok(None);
    };
    if p > q {
        return Ok(None);
    }
    if p < q {
        return Ok(Some(zero()));
    }
    let ratio: Basic = d2(&leading(&numerator, x, p)?, &leading(&denominator, x, q)?)?;
    Ok(Some(number(&ratio)?))
}

/// The coefficient of `x**degree` in the polynomial `P` (`_leading`).
fn leading(p: &Basic, x: &Basic, degree: i64) -> R {
    let mut total: Basic = p.clone();
    for _ in 0..degree {
        total = diff(&total, x)?;
    }
    for k in 2..=degree {
        total = d2(&total, &int(k))?;
    }
    number(&total)
}

/// `ratint(f, x)`.
fn ratint(f: &Basic, x: &Basic) -> R {
    super::rationaltools::ratint(&Integrand::of(f)?, x, &Symbol::new("t", &[]).0, None)
}

/// `Integral(log(A)*numerator/q, x)` for an irreducible `q` when `numerator/q ==
/// lambda*(A - c)'/(A - c)` with a positive constant `c`: the integral is
/// `log(c)*Integral(numerator/q) - lambda*Li2(1 - A/c)`, as `Li2(1 - A/c)' ==
/// -log(A/c)*(A - c)'/(A - c)` and `log(A) == log(c) + log(A/c)`. The candidates for `c`
/// are the value of `A` at the roots of `q` (when it is one constant) and at infinity
/// (`_orbit`).
fn orbit(a: &Basic, numerator: &Basic, q: &Basic, x: &Basic) -> OptR {
    let mut candidates: Vec<Basic> = Vec::new();
    if degree(q, x)? == Some(1) {
        if let Some(beta) = roots(q, x)? {
            let denominator: Basic = fraction(&cancel(a)?)?.1;
            if !is_zero(&at(&denominator, x, &beta[0])?) {
                candidates.push(at(a, x, &beta[0])?);
            }
        }
    } else if degree(a, x)?.is_some() {
        let (plain, i) = without_i(&cancel(a)?);
        let divided: R = expand(&plain).and_then(|p| poly_in(&p, x)?.rem(&poly_in(q, x)?)?.as_expr());
        let remainder: Basic = match divided {
            Ok(remainder) => remainder,
            Err(error) if polynomial_failure(&error) => x.clone(),
            Err(error) => return Err(error),
        };
        if !remainder.has(x) {
            candidates.push(at(&remainder, &i, &imag())?);
        }
    }
    candidates.extend(at_infinity(a, x)?);
    let g: Basic = cancel(&d2(numerator, q)?)?;
    let da: Basic = diff(a, x)?;
    for c in candidates {
        if is_zero(&c) || !positive(&c) {
            continue;
        }
        let ratio: Basic = cancel(&d2(&m2(&g, &s2(a, &c)?)?, &da)?)?;
        if ratio.has(x) {
            continue;
        }
        let argument: Basic = cancel(&s2(&one(), &d2(a, &c)?)?)?;
        return Ok(Some(s2(
            &m2(&log(&c)?, &ratint(&g, x)?)?,
            &m2(&ratio, &li2(&argument)?)?,
        )?));
    }
    Ok(None)
}

/// `Integral(log(A)*G, x)` for `G` with simple poles, vanishing at infinity; `None` when a
/// root is not found (`_weight_one`).
fn weight_one(a: &Basic, g: &Basic, x: &Basic) -> OptR {
    let Some(terms) = crate::integrals::logarithmic::partial_fraction_terms(g, x)? else {
        return Ok(None);
    };
    let mut total: Basic = zero();
    for (numerator, q, k) in terms {
        crate::timeout::check()?;
        if k != 1 {
            return Ok(None);
        }
        if let Some(nice) = orbit(a, &numerator, &q, x)? {
            total = a2(&total, &nice)?;
            continue;
        }
        let Some(betas) = roots(&q, x)? else {
            return Ok(None);
        };
        let dq: Basic = diff(&q, x)?;
        for beta in betas {
            let residue: Basic = number(&d2(&at_point(&numerator, x, &beta), &at_point(&dq, x, &beta))?)?;
            let Some(piece) = pole(a, &beta, x)? else {
                return Ok(None);
            };
            total = a2(&total, &m2(&residue, &piece)?)?;
        }
    }
    Ok(Some(total))
}

// ---------------------------------------------------------------------
// real forms

/// `e == r + I*s` with `r, s` free of `I` (`e` linear in `I`) (`_split_i`).
fn split_i(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let r: Basic = at_point(e, &imag(), &zero());
    let s: Basic = cancel(&d2(&s2(e, &r)?, &imag())?)?;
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

/// `coefficient` added to the first (`first`) or the second number of the pair at `key`.
pub(super) fn accumulate<K: std::hash::Hash + Eq + Clone>(
    pairs: &mut OrderedMap<K, (Basic, Basic)>,
    key: K,
    first: bool,
    coefficient: &Basic,
) -> PolyResult<()> {
    let (mut c1, mut c2) = pairs.get(&key).cloned().unwrap_or_else(|| (zero(), zero()));
    if first {
        c1 = a2(&c1, coefficient)?;
    } else {
        c2 = a2(&c2, coefficient)?;
    }
    pairs.insert(key, (c1, c2));
    Ok(())
}

/// `c1*R*log(1 - I*X) + c2*R*log(1 + I*X)` as `(c1 + c2)/2*R*log(1 + X**2) - I*(c1 -
/// c2)*R*atan(X)` and `c1*Li2(I*X) + c2*Li2(-I*X)` as `(c1 + c2)/4*Li2(-X**2) + (c1 -
/// c2)/2*(Li2(I*X) - Li2(-I*X))`: identities of the principal branches at every point (the
/// arguments of `1 - I*X` and `1 + I*X` add up to one in `(-pi, pi)`, and `Li2(z) + Li2(-z)
/// == Li2(z**2)/2` off the cuts of the three, a connected set) (`_real_forms`).
fn real_forms(f: &Basic) -> R {
    let mut logs: OrderedMap<(Basic, Basic), (Basic, Basic)> = OrderedMap::new();
    let mut dilogs: OrderedMap<Basic, (Basic, Basic)> = OrderedMap::new();
    let mut rest: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(f)?) {
        let mut coefficient: Basic = one();
        let mut others: Basic = one();
        let mut logarithm: Option<(Basic, bool)> = None;
        let mut dilogarithm: Option<(Basic, bool)> = None;
        for factor in factors_of(&term) {
            if factor.is_number_class() || matches!(factor.head(), Head::ImaginaryUnit) {
                coefficient = m2(&coefficient, &factor)?;
                continue;
            }
            let none_yet: bool = logarithm.is_none() && dilogarithm.is_none();
            if none_yet && is_fn(&factor, &[Function::Log]) {
                if let Some((re, im)) = split_i(&factor.args()[0])? {
                    if re == one() && !is_zero(&im) {
                        logarithm = Some(signed(cancel(&ng(&im)?)?)?);
                        continue;
                    }
                }
            }
            if none_yet && is_fn(&factor, &[Function::PolyLog]) && factor.args()[0] == int(2) {
                if let Some((re, im)) = split_i(&factor.args()[1])? {
                    if is_zero(&re) && !is_zero(&im) {
                        dilogarithm = Some(signed(im)?);
                        continue;
                    }
                }
            }
            others = m2(&others, &factor)?;
        }
        match (logarithm, dilogarithm) {
            (Some((x, first)), None) => accumulate(&mut logs, (x, others), first, &coefficient)?,
            (None, Some((x, first))) if others == one() => accumulate(&mut dilogs, x, first, &coefficient)?,
            _ => rest.push(term),
        }
    }
    let i: Basic = imag();
    let mut total: Basic = crate::core::add::raw_add(rest);
    for ((x, r), (c1, c2)) in logs.iter() {
        // c1 multiplies log(1 - I*X), c2 log(1 + I*X)
        let even: Basic = m2(&cancel(&d2(&a2(c1, c2)?, &int(2))?)?, r)?;
        let odd: Basic = m2(&cancel(&m2(&i, &s2(c1, c2)?)?)?, r)?;
        total = a2(&total, &m2(&even, &log(&a2(&one(), &p2(x, &int(2))?)?)?)?)?;
        total = s2(&total, &m2(&odd, &atan(x)?)?)?;
    }
    for (x, (c1, c2)) in dilogs.iter() {
        // c1 multiplies Li2(I*X), c2 Li2(-I*X)
        let k: Basic = cancel(&d2(&s2(c1, c2)?, &int(2))?)?;
        let even: Basic = cancel(&d2(&a2(c1, c2)?, &int(4))?)?;
        total = a2(&total, &m2(&even, &li2(&ng(&p2(x, &int(2))?)?)?)?)?;
        total = a2(&total, &m2(&k, &li2(&m2(&i, x)?)?)?)?;
        total = s2(&total, &m2(&k, &li2(&m2(&ng(&i)?, x)?)?)?)?;
    }
    Ok(total)
}

// ---------------------------------------------------------------------
// the numerical check

/// The points of the numerical check: real ones of both signs first, then complex ones, as
/// the real and the imaginary part (`_POINTS`).
const POINTS: [((i64, i64), (i64, i64)); 8] = [
    ((7, 5), (0, 1)),
    ((-13, 4), (0, 1)),
    ((3, 11), (0, 1)),
    ((-5, 7), (0, 1)),
    ((29, 6), (0, 1)),
    ((2, 3), (5, 7)),
    ((-3, 4), (1, 3)),
    ((1, 5), (-9, 4)),
];

/// The name of a symbol.
pub(super) fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

/// Values of the parameters of `e` (its symbols but `x`) for the numerical check, of the
/// sign their assumptions give (`_parameter_values`).
pub(super) fn parameter_values(e: &Basic, x: &Basic, choice: i64) -> Vec<(Basic, Basic)> {
    let mut symbols: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s != x).collect();
    symbols.sort_by_cached_key(symbol_name);
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for (index, symbol) in symbols.into_iter().enumerate() {
        let index: i64 = index as i64;
        let (p, q) = (5 + 2 * index + choice, 7 + 3 * index);
        let holds = |predicate: Predicate| is(&symbol, predicate) == Some(true);
        let plus: bool =
            !holds(Predicate::negative) && (holds(Predicate::positive) || holds(Predicate::nonnegative) || choice == 0);
        values.push((symbol, rational(if plus { p } else { -p }, q)));
    }
    values
}

/// Whether `F' - f` vanishes at the points where it has a reliable value: two real points
/// (of both signs when they have values) and a complex one, for one choice of the values
/// of the parameters, two when there are parameters (`_checked`).
fn checked(big_f: &Basic, f: &Basic, x: &Basic) -> PolyResult<bool> {
    let difference: Basic = s2(&diff(big_f, x)?, f)?;
    let both: Basic = a2(big_f, f)?;
    let parameters: bool = both.free_symbols().iter().any(|s| s != x);
    let choices: &[i64] = if parameters { &[0, 1] } else { &[0] };
    for choice in choices {
        let values: Vec<(Basic, Basic)> = parameter_values(&both, x, *choice);
        let (mut real, mut complex): (usize, usize) = (0, 0);
        for ((a, b), (c, d)) in POINTS {
            crate::timeout::check()?;
            let is_real: bool = c == 0;
            if (!is_real && complex >= 1) || (is_real && real >= 2) {
                continue;
            }
            let point: Basic = a2(&rational(a, b), &m2(&rational(c, d), &imag())?)?;
            let mut at: Vec<(Basic, Basic)> = values.clone();
            at.push((x.clone(), point));
            let value: Option<(f64, f64)> = crate::numeric::reliable_complex(&difference, 15, &at);
            let scale: Option<(f64, f64)> = crate::numeric::reliable_complex(f, 15, &at);
            let (Some(value), Some(scale)) = (value, scale) else {
                continue;
            };
            if value.0.hypot(value.1) > TOLERANCE * (1.0 + scale.0.hypot(scale.1)) {
                return Ok(false);
            }
            if is_real {
                real += 1;
            } else {
                complex += 1;
            }
        }
        if real == 0 || complex == 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------
// the decision

/// The product of the powers of the functions (`_power`).
fn power(generators: &[Generator], m: &Monomial) -> R {
    let mut total: Basic = one();
    for (g, e) in generators.iter().zip(m) {
        if *e != 0 {
            total = m2(&total, &p2(&g.node, &int(i64::from(*e)))?)?;
        }
    }
    Ok(total)
}

/// `_obstruction_reason`.
fn obstruction_reason(obstruction: &Obstruction, generators: &[Generator], degree: u32) -> PolyResult<String> {
    let level: u32 = obstruction.level;
    let mut names: Vec<String> = Vec::new();
    for m in &obstruction.monomials {
        names.push(power(generators, m)?.to_string());
    }
    Ok(format!(
        "no antiderivative in elementary functions and dilogarithms (Baddoura 2006; Kaur and Srinivasan, Theorem \
         1.1, for transcendental dilogarithmic-elementary extensions): over the tower of {} it would be w plus the \
         integral of a polynomial of degree at most 1 in them with coefficients with simple poles, w a polynomial of \
         degree at most {} in them; the coefficients of {} in w' must be derivatives of rational functions, and no \
         choice of the constants of degree {} of w makes their residues vanish (the rest has weight {}, as the \
         polylogarithm of order {})",
        nodes_text(generators),
        degree + 1,
        names.join(", "),
        level + 1,
        level + 1,
        level + 1
    ))
}

/// Decide whether `f` has an antiderivative in elementary functions and dilogarithms, and
/// give one when it has (`dilog_integrate`).
///
/// `f` must be a polynomial in logarithms, arc-tangents and inverse hyperbolic tangents of
/// rational functions of `x` (`log(x)`, `atan(x**2 + 1)`, `atanh(1/x)`), with rational
/// functions of `x` as coefficients; other integrands give `expressible == None`. The
/// algorithm and the theorem behind it are in the module documentation. `log(x)/(x**2 -
/// 1)` has the antiderivative `-log(x)*log(x + 1)/2 - polylog(2, -x)/2 - polylog(2, 1 -
/// x)/2`, `log(x)*log(1 - x)/x` has none.
pub fn dilog_integrate(f: &Basic, x: &Basic) -> PolyResult<DilogDecision> {
    let decision = |antiderivative: Option<Basic>, expressible: Option<bool>, reason: &str| {
        Ok(DilogDecision::new(antiderivative, expressible, reason.to_string()))
    };
    let generators: Vec<Generator> = match generators(f, x) {
        Ok(generators) => generators,
        Err(Refusal::OutOfScope(reason)) => return decision(None, None, &reason),
        Err(Refusal::Error(error)) => return Err(error),
    };
    if generators.is_empty() {
        let reason: String = format!("no logarithm or inverse tangent of {}", x);
        return decision(None, None, &reason);
    }
    if f.has(&imag()) || f.preorder().iter().any(Basic::is_float) {
        return decision(None, None, "complex or floating-point coefficients are not handled");
    }
    let coefficients: OrderedMap<Monomial, Basic> = match polynomial(f, x, &generators) {
        Ok(coefficients) => coefficients,
        Err(Refusal::OutOfScope(reason)) => return decision(None, None, &reason),
        Err(Refusal::Error(error)) => return Err(error),
    };
    if coefficients.is_empty() {
        return decision(Some(zero()), Some(true), "the integrand is zero");
    }
    let derivatives: Vec<Basic> = generators.iter().map(|g| g.derivative.clone()).collect();
    if !independent(&derivatives, x)? {
        let reason: String = format!(
            "the functions {} are not algebraically independent",
            nodes_text(&generators)
        );
        return decision(None, None, &reason);
    }
    let reduced: Reduction = match reduce(&coefficients, &derivatives, x)? {
        Reduced::Reduction(reduced) => reduced,
        Reduced::Obstruction(obstruction) => {
            let degree: u32 = coefficients.keys().map(|m| m.iter().sum()).max().unwrap_or(0);
            let reason: String = obstruction_reason(&obstruction, &generators, degree)?;
            if coefficients.values().all(|c| has_rational_coefficients(c, x))
                && generators
                    .iter()
                    .all(|g| has_rational_coefficients(&g.node.args()[0], x))
            {
                return decision(None, Some(false), &reason);
            }
            let generic: String = format!("for generic values of the parameters or constants: {}", reason);
            return decision(None, None, &generic);
        }
    };
    let mut total: Basic = zero();
    for (m, coefficient) in reduced.w.iter() {
        total = a2(&total, &m2(coefficient, &power(&generators, m)?)?)?;
    }
    for (g, weight) in generators.iter().zip(&reduced.weights) {
        if is_zero(weight) {
            continue;
        }
        for (sigma, a) in &g.logarithms {
            let Some(piece) = weight_one(a, weight, x)? else {
                return decision(
                    None,
                    Some(true),
                    "an antiderivative exists (the integrand reduces to degree 1 in the functions), but the roots of a \
                     denominator are not written in radicals",
                );
            };
            total = a2(&total, &m2(sigma, &piece)?)?;
        }
    }
    if !is_zero(&reduced.remainder) {
        total = a2(&total, &ratint(&reduced.remainder, x)?)?;
    }
    if total.has(&imag()) {
        let real: Basic = real_forms(&total)?;
        if checked(&real, f, x)? {
            return decision(Some(real), Some(true), "found");
        }
    }
    if !checked(&total, f, x)? {
        return decision(None, None, "the antiderivative found did not pass the numerical check");
    }
    decision(Some(total), Some(true), "found")
}

/// An antiderivative of `f` in elementary functions and dilogarithms, `None` when there is
/// none or it is not found (see [`dilog_integrate`], which tells these apart): `-Li2(-x)`
/// for `log(1 + x)/x`, none for `log(1 - x)**2/x` (`dilog_antiderivative`).
pub fn dilog_antiderivative(f: &Basic, x: &Basic) -> OptR {
    Ok(dilog_integrate(f, x)?.antiderivative)
}

/// The result of [`polylog_integrate`]: an `antiderivative` in logarithms and
/// polylogarithms (`None` when none is found) and its `weight`; `dilogarithmic` is the
/// verdict of [`dilog_integrate`] (`false` proves that no antiderivative in elementary
/// functions and dilogarithms exists, so that one found has the weight 3 at least); `reason`
/// says what was found or what failed (`PolylogDecision`).
#[derive(Clone, Debug, PartialEq)]
pub struct PolylogDecision {
    pub antiderivative: Option<Basic>,
    pub weight: Option<i64>,
    pub dilogarithmic: Option<bool>,
    pub reason: String,
}

/// An antiderivative of `f` in elementary functions and polylogarithms: Baddoura's decision
/// procedure for the dilogarithms ([`dilog_integrate`]) first, then, when it proves that the
/// weight 2 is not enough or the integrand is outside its class (polylogarithms in the
/// integrand), the search of [`super::higher_polylogarithms::higher_polylog_integrate`] among
/// the polylogarithms of any order of the cross-ratios of the letters (`polylog_integrate`).
///
/// No verdict is given beyond the weight 2: no Liouville theorem for the polylogarithms of
/// order 3 and more is known over towers of logarithms (Hebisch, arXiv:1810.05865, proves one
/// for the dilogarithm and only the descent through exponentials for the higher orders), so
/// an integrand with `dilogarithmic == Some(false)` and no antiderivative found is left
/// undecided (see `docs/conventions.md`). `log(x)*log(1 - x)/x` has the weight 3 and the
/// antiderivative `-log(x)*polylog(2, x) + polylog(3, x)`.
pub fn polylog_integrate(f: &Basic, x: &Basic) -> PolyResult<PolylogDecision> {
    let decision: DilogDecision = dilog_integrate(f, x)?;
    if let Some(found) = decision.antiderivative {
        let polylogarithms: bool = found.preorder().iter().any(|n| is_fn(n, &[Function::PolyLog]));
        return Ok(PolylogDecision {
            antiderivative: Some(found),
            weight: Some(if polylogarithms { 2 } else { 1 }),
            dilogarithmic: Some(true),
            reason: decision.reason,
        });
    }
    if decision.expressible == Some(true) {
        return Ok(PolylogDecision {
            antiderivative: None,
            weight: None,
            dilogarithmic: Some(true),
            reason: decision.reason,
        });
    }
    let higher = super::higher_polylogarithms::higher_polylog_integrate(f, x)?;
    if higher.antiderivative.is_some() {
        return Ok(PolylogDecision {
            antiderivative: higher.antiderivative,
            weight: higher.weight,
            dilogarithmic: decision.expressible,
            reason: higher.reason,
        });
    }
    Ok(PolylogDecision {
        antiderivative: None,
        weight: None,
        dilogarithmic: decision.expressible,
        reason: format!("{}; {}", decision.reason, higher.reason),
    })
}

/// The antiderivative of [`polylog_integrate`], `None` when none is found:
/// `-log(x)**2*polylog(2, x) + 2*log(x)*polylog(3, x) - 2*polylog(4, x)` for
/// `log(x)**2*log(1 - x)/x` (`polylog_antiderivative`).
pub fn polylog_antiderivative(f: &Basic, x: &Basic) -> OptR {
    Ok(polylog_integrate(f, x)?.antiderivative)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    #[test]
    fn exponent_vectors() {
        assert_eq!(monomials(2, 2), vec![vec![2, 0], vec![1, 1], vec![0, 2]]);
        assert_eq!(monomials(1, 3), vec![vec![3]]);
        assert_eq!(shifted(&vec![1, 0], 1), vec![1, 1]);
    }

    #[test]
    fn linear_systems() {
        let row = |a: &str, b: &str| vec![parse(a), parse(b)];
        let rows: Vec<Vec<Basic>> = vec![row("1", "a"), row("2", "2*a")];
        let solved = |b: &str| solve(&rows, &[parse("3"), parse(b)], 2).unwrap();
        assert_eq!(solved("6"), Some(vec![parse("3"), parse("0")]));
        assert_eq!(solved("7"), None);
    }

    #[test]
    fn dilogarithms() {
        for (f, answer) in [
            ("log(x)/(1 - x)", "polylog(2, 1 - x)"),
            ("log(x**2 + 1)/x", "-polylog(2, -x**2)/2"),
            ("log(x)**2/x", "log(x)**3/3"),
        ] {
            assert_eq!(
                dilog_antiderivative(&parse(f), &parse("x")).unwrap(),
                Some(parse(answer)),
                "{}",
                f
            );
        }
        let refused: DilogDecision = dilog_integrate(&parse("log(1 - x)**2/x"), &parse("x")).unwrap();
        assert_eq!(refused.expressible, Some(false));
    }
}
