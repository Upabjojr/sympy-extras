//! Port of `sympy_extras/integrals/trager.py`: Trager's algorithm for the
//! integrands rational in `x` and in `y = sqrt(P(x))` (the Hermite
//! reduction on the curve `w**2 = Q(x)`, the residues and the functions
//! with a given divisor), and the roots of index `n >= 3` by components on
//! the curve `y**n = P`.
//!
//! Residues of the square root which are not rational multiples of one
//! another are first treated as independent classes. When that leaves the
//! integral undecided (a class without a function within twelve multiples,
//! residues dependent over the rationals), the remainder, rational
//! coefficients, goes to the algorithm of the roots of index `n` below with
//! `n = 2` ([`square_root_as_index_two`]): Trager's general form over a basis
//! of the span of the residues, with the orders of the divisors found by their
//! reductions modulo primes, which decides the torsion. The closed forms of
//! the residues there have ten seconds (fields of degree twelve from nested
//! radicals); residues without closed forms in a field of degree at most
//! twelve are taken over the exact splitting field of the residue polynomial
//! ([`splitting_verdict`], degree at most 24), where a divisor which is not
//! torsion, or a torsion one with a nonzero differential of the first kind,
//! proves the integral nonelementary. Integrands with parameters go through
//! the Hermite reduction, and their logarithmic part through the general
//! curves.
//!
//! **The torsion test** (`y**n = P`). A divisor reduced modulo a prime `p >=
//! 3` of the field of the residues, unramified and of residue degree one,
//! where the curve and the places have good reduction, has the order of the
//! divisor when the divisor is torsion (the reduction is injective on the
//! torsion of the Jacobian: Katz 1981). That order divides the order of the
//! Jacobian over `GF(p)` and the bound of [`superelliptic`] on the torsion
//! over the field, so it is found by the linear algebra over the prime field
//! and only that order is tried over the field of the residues; two
//! reductions of different orders, a reduction of none of the possible
//! orders, or a divisor not principal at that order prove the divisor not
//! torsion and the integral not elementary. Without such a prime the divisors
//! of the bound are tried, and without a bound the multiples up to twelve: a
//! failure is then left undecided. When the number field of all the residues
//! is too large, one orbit of places may still prove the integral not
//! elementary ([`orbit_verdict`]).
//!
//! **Parameters** (`y**n = P`). The Hermite reduction runs over `QQ(a, ...)`
//! (generic values). When the norms of the residues are rational functions of
//! the parameters whose `n`-th roots become rational after `a = delta**N`, the
//! logarithmic part is found over `K(delta, ...)`, and `delta = a**(1/N)` gives
//! the antiderivative for every `a`; otherwise the verdict at values of the
//! parameters where the reduced differential specializes well decides the
//! integral when it is not elementary there ([`parametric_component`]).
//!
//! The Python module is generic over the field of the constants (`QQ`,
//! the rational functions of the parameters, a number field, both, `EX`):
//! here [`Field`] is generic over the [`Domain`] and the five cases are
//! monomorphised where Python dispatches at run time.

// References: B. M. Trager, Integration of algebraic functions, PhD thesis, MIT, 1984;
// M. Bronstein, Symbolic integration tutorial, ISSAC 1998, section 4;
// J. H. Davenport, On the integration of algebraic functions, LNCS 102, Springer, 1981.

#![allow(clippy::mutable_key_type)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::type_complexity)]
#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{PolyError, PolyResult};
use crate::integrals::curves_torsion::{
    isolated_root, square_root_torsion_bound, torsion_divisors, LARGEST_TORSION_ORDER,
};
use crate::integrals::expression::ex;
use crate::integrals::logsums;
use crate::integrals::superelliptic;
use crate::numbers::{Int, Rat};
use crate::polys::densebasic::dup_strip;
use crate::polys::domains::{
    AlgebraicField, Domain, FiniteField, FracElement, FractionField, PolynomialRing, SparseFracElement,
    SparsePolynomialRing,
};
use crate::polys::euclidtools::dup_resultant;
use crate::polys::numberfields::qqbar::{algebraic_roots, primitive_element, Algebraic};
use crate::polys::polyclasses::DensePoly;
use crate::polys::rings::PolyElement;

type R = PolyResult<Basic>;

/// An element of a number field, its coordinates on the powers of the
/// generator, highest degree first.
pub type Number = Vec<Rat>;

/// The multiples of a residue class tried (Mazur's bound for a curve of
/// genus one over the rationals).
pub const TORSION_BOUND: i64 = 12;
/// The degree beyond which the field of the constants is not built.
pub const MAX_FIELD_DEGREE: usize = 32;

static COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------
// expressions

pub(crate) fn int(n: i64) -> Basic {
    Basic::int(n)
}
pub(crate) fn add(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
pub(crate) fn mul(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
pub(crate) fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
pub(crate) fn neg(a: &Basic) -> R {
    mul(&[int(-1), a.clone()])
}
pub(crate) fn sub(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), neg(b)?])
}
pub(crate) fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pw(b, &int(-1))?])
}
pub(crate) fn sqrt(a: &Basic) -> R {
    pw(a, &Basic::half())
}
pub(crate) fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
pub(crate) fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
pub(crate) fn fraction(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::simplify::radsimp::fraction(e)
}
pub(crate) fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}

/// The errors which the Python module catches (`_FAILURES`): the
/// polynomial errors, `NotImplementedError`, `ValueError`, `TypeError`,
/// `ZeroDivisionError`, `ArithmeticError`; a part not ported yet is not
/// one of them.
pub(crate) fn is_failure(e: &PolyError) -> bool {
    match e {
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::ZeroDivision(_)
        | PolyError::Value(_)
        | PolyError::HeuristicGCDFailed(_)
        | PolyError::Arithmetic(_)
        | PolyError::Type(_)
        | PolyError::Polys(_, _) => true,
        _ => false,
    }
}

/// `Ok(None)` for the errors of [`is_failure`].
pub(crate) fn caught<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if is_failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn arithmetic_error(message: &str) -> PolyError {
    PolyError::Arithmetic(message.to_string())
}

/// A dummy of a fresh name (`_fresh`).
pub(crate) fn fresh(name: &str, real: bool, positive: bool) -> Basic {
    let label: String = format!("_trager_{}_{}", name, COUNTER.fetch_add(1, Ordering::Relaxed));
    if positive {
        return Dummy::new(&label, &[(Predicate::positive, true)]).0;
    }
    if real {
        return Dummy::new(&label, &[(Predicate::real, true)]).0;
    }
    Dummy::new(&label, &[]).0
}

/// `e` with the evaluated replacements of `rule` (`_replaced`).
pub(crate) fn replaced(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    let map: HashMap<Basic, Basic> = rule.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}

pub(crate) fn is_pow(e: &Basic) -> bool {
    matches!(e.head(), Head::Pow)
}

/// The powers in `e` (`_pows`), in the order of the tree.
pub(crate) fn pows(e: &Basic) -> Vec<Basic> {
    let mut out: Vec<Basic> = Vec::new();
    for n in e.preorder() {
        if is_pow(&n) && !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

fn exponent_rational(node: &Basic) -> Option<Rat> {
    node.args()[1].as_rational().cloned()
}

/// Whether the exponent of the power is a half integer (`_half_integer`).
pub(crate) fn half_integer(node: &Basic) -> bool {
    matches!(exponent_rational(node), Some(q) if crate::numbers::denom(&q) == Int::from(2))
}

/// The rational exponent of the power (`_exponent`).
pub(crate) fn exponent(node: &Basic) -> PolyResult<Rat> {
    exponent_rational(node).ok_or_else(|| PolyError::Type(format!("{} has no rational exponent", node)))
}

/// The free symbols (the dummies too: Python's `Dummy` is a `Symbol`)
/// sorted by name (`_symbols`).
pub(crate) fn symbols(e: &Basic) -> Vec<Basic> {
    let mut out: Vec<Basic> = e
        .free_symbols()
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_) | Head::Dummy(_, _)))
        .collect();
    out.sort_by_key(|s| s.to_string());
    out
}

pub(crate) fn is_polynomial(e: &Basic, syms: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, syms, crate::core::expr::PolynomialKind::Polynomial) == Some(true)
}

pub(crate) fn is_rational_function(e: &Basic, syms: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, syms, crate::core::expr::PolynomialKind::Rational) == Some(true)
}

fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

/// The coefficients of the powers of `y` in `e`, a polynomial in `y`
/// (`_powers_of`; `Value` when it is not one), in the order the powers
/// first appear.
pub(crate) fn powers_of(e: &Basic, y: &Basic) -> PolyResult<Vec<(i64, Basic)>> {
    let mut collected: Vec<(i64, Vec<Basic>)> = Vec::new();
    for term in crate::core::expr::terms_of(&expand(e)?) {
        let mut k: i64 = 0;
        let mut rest: Vec<Basic> = Vec::new();
        for factor in mul_args(&term) {
            if factor == *y {
                k += 1;
            } else if is_pow(&factor) && factor.args()[0] == *y {
                match factor.args()[1].as_rational() {
                    Some(q) if q.is_int() && *q >= Rat::ZERO => {
                        k += i64::try_from(crate::numbers::numer(q))
                            .map_err(|_| PolyError::Value("a large power".to_string()))?;
                    }
                    _ => return Err(PolyError::Value(format!("{} is not a polynomial in {}", e, y))),
                }
            } else if factor.has(y) {
                return Err(PolyError::Value(format!("{} is not a polynomial in {}", e, y)));
            } else {
                rest.push(factor);
            }
        }
        let product: Basic = mul(&rest)?;
        match collected.iter_mut().find(|(j, _)| *j == k) {
            Some((_, v)) => v.push(product),
            None => collected.push((k, vec![product])),
        }
    }
    collected.into_iter().map(|(k, terms)| Ok((k, add(&terms)?))).collect()
}

pub(crate) fn power_degree(p: &[(i64, Basic)]) -> i64 {
    p.iter().map(|(k, _)| *k).max().unwrap_or(0)
}

pub(crate) fn power_get(p: &[(i64, Basic)], k: i64) -> Basic {
    p.iter()
        .find(|(j, _)| *j == k)
        .map(|(_, c)| c.clone())
        .unwrap_or_else(Basic::zero)
}

// ---------------------------------------------------------------------
// the number fields of the constants

/// The algebraic number of a constant expression, the root of its minimal
/// polynomial nearest to its value, `None` when it is not one or the
/// nearest root is not isolated (`_algebraic_number`).
pub(crate) fn algebraic_number(e: &Basic) -> PolyResult<Option<Algebraic>> {
    if *e == Basic::imaginary_unit() {
        return Ok(Some(Algebraic::imaginary_unit()));
    }
    if let Some(q) = e.as_rational() {
        return Ok(Some(Algebraic::from_rational(q)));
    }
    let Some(coefficients) = caught(crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(e))? else {
        return Ok(None);
    };
    let Some(value) = crate::core::evalf::numeric_value(e, crate::numeric::dps_to_prec(30)) else {
        return Ok(None);
    };
    let (vr, vi) = crate::core::evalf::parts(&value);
    let (vr, vi): (f64, f64) = (vr.to_f64().value(), vi.to_f64().value());
    let Some(candidates_roots) = caught(algebraic_roots(&coefficients))? else {
        return Ok(None);
    };
    let mut candidates: Vec<(f64, Algebraic)> = Vec::new();
    for r in candidates_roots {
        let (a, b) = r.to_complex()?;
        candidates.push((((a - vr).powi(2) + (b - vi).powi(2)).sqrt(), r));
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let magnitude: f64 = (vr * vr + vi * vi).sqrt();
    if candidates.len() > 1 && candidates[1].0 < 1e-12 * (1.0 + magnitude) {
        return Ok(None);
    }
    Ok(Some(candidates.swap_remove(0).1))
}

fn horner(coefficients: &[Rat], point: &Number, k: &AlgebraicField) -> Number {
    let mut result: Number = k.zero();
    for c in coefficients {
        result = k.add(&k.mul(&result, point), &k.from_rational(c));
    }
    result
}

fn monic_minpoly(minpoly: &[Int]) -> Vec<Rat> {
    let lead: Rat = Rat::from(minpoly[0].clone());
    minpoly.iter().map(|c| Rat::from(c.clone()) / &lead).collect()
}

/// The number field `QQ(theta)` of the constants `generators`, `theta` a
/// primitive element (`_NumberField`).
#[derive(Debug, Clone)]
pub struct NumberField {
    pub theta: Basic,
    pub field: AlgebraicField,
    pub degree: usize,
    pub theta_expr: Basic,
    pub coordinates: Vec<(Basic, Number)>,
    pub forms: Vec<(Basic, Basic)>,
}

impl NumberField {
    /// `Arithmetic` when a generator is not an algebraic number or the
    /// field is larger than `bound`.
    pub fn new(generators: &[Basic], bound: usize) -> PolyResult<NumberField> {
        let theta: Basic = fresh("theta", false, false);
        let mut values: Vec<Algebraic> = Vec::new();
        for g in generators {
            match algebraic_number(g)? {
                Some(v) => values.push(v),
                None => return Err(arithmetic_error(&format!("{} is not an algebraic number", g))),
            }
        }
        let mut gamma: Algebraic = values[0].clone();
        let mut gamma_expr: Basic = generators[0].clone();
        let mut coordinates: Vec<Number> = vec![vec![Rat::ONE, Rat::ZERO]];
        for (g, value) in generators[1..].iter().zip(&values[1..]) {
            let (new, p, q) = primitive_element(&gamma, value)?;
            if new.degree() > bound {
                return Err(arithmetic_error("the field of the constants is too large"));
            }
            let k: AlgebraicField = AlgebraicField::new(monic_minpoly(&new.minpoly()), theta.clone())?;
            let gamma_in_new: Number = horner(&p, &k.alpha(), &k);
            coordinates = coordinates.iter().map(|c| horner(c, &gamma_in_new, &k)).collect();
            coordinates.push(horner(&q, &k.alpha(), &k));
            let mut c: i64 = 0;
            if !new.equals(&gamma)? {
                let limit: i64 = (4 * gamma.degree() * value.degree() + 2) as i64;
                let mut found: Option<i64> = None;
                for j in 1..limit {
                    let candidate: Algebraic = gamma.add(&value.mul(&Algebraic::from_rational(&Rat::from(j)))?)?;
                    if candidate.equals(&new)? {
                        found = Some(j);
                        break;
                    }
                }
                c = found.ok_or_else(|| arithmetic_error("no integer combination gives the primitive element"))?;
            }
            gamma_expr = add(&[gamma_expr, mul(&[int(c), g.clone()])?])?;
            gamma = new;
        }
        if gamma.degree() > bound {
            return Err(arithmetic_error("the field of the constants is too large"));
        }
        let minpoly: Vec<Rat> = monic_minpoly(&gamma.minpoly());
        let field: AlgebraicField = AlgebraicField::unordered(minpoly.clone(), theta.clone())?;
        let degree: usize = minpoly.len() - 1;
        let mut coords: Vec<(Basic, Number)> = Vec::new();
        let mut forms: Vec<(Basic, Basic)> = Vec::new();
        for (g, element) in generators.iter().zip(coordinates) {
            let reduced: Number = field.reduce(element);
            forms.push((g.clone(), field.to_expr(&reduced)?));
            coords.push((g.clone(), reduced));
        }
        Ok(NumberField {
            theta,
            field,
            degree,
            theta_expr: gamma_expr,
            coordinates: coords,
            forms,
        })
    }
}

// ---------------------------------------------------------------------
// the fields of the constants

/// A field of the constants with the conversions of the core expressions
/// (`_Field`).
#[derive(Debug, Clone)]
pub struct Field<D: Domain> {
    pub domain: D,
    pub number_field: Option<NumberField>,
    pub parameters: Vec<Basic>,
    pub rationals: bool,
    pub restore: Vec<(Basic, Basic)>,
}

fn plain_symbol(p: &Basic) -> Basic {
    match p.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => Symbol::new(&d.name, &[]).0,
        _ => p.clone(),
    }
}

pub(crate) fn name_of(p: &Basic) -> String {
    match p.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => p.to_string(),
    }
}

impl<D: Domain> Field<D> {
    pub fn new(domain: D, number_field: Option<NumberField>, parameters: Vec<Basic>, rationals: bool) -> Field<D> {
        let restore: Vec<(Basic, Basic)> = parameters
            .iter()
            .filter(|p| plain_symbol(p) != **p)
            .map(|p| (plain_symbol(p), p.clone()))
            .collect();
        Field {
            domain,
            number_field,
            parameters,
            rationals,
            restore,
        }
    }

    /// The element of a constant expression.
    pub fn element(&self, e: &Basic) -> PolyResult<D::Elem> {
        match &self.number_field {
            Some(f) => self.domain.from_expr(&replaced(e, &f.forms)?),
            None => self.domain.from_expr(e),
        }
    }

    /// The expression of an element.
    pub fn expr(&self, c: &D::Elem) -> R {
        let e: Basic = replaced(&self.domain.to_expr(c)?, &self.restore)?;
        match &self.number_field {
            None => Ok(e),
            Some(f) => expand(&replaced(&e, &[(f.theta.clone(), f.theta_expr.clone())])?),
        }
    }

    /// A polynomial over another field of the constants, over this one.
    pub fn poly<K: Domain>(&self, p: &DensePoly<K>) -> PolyResult<DensePoly<D>> {
        let rep: Vec<D::Elem> = p
            .rep
            .iter()
            .map(|c| self.element(&p.domain.to_expr(c)?))
            .collect::<PolyResult<_>>()?;
        Ok(DensePoly::new(&rep, self.domain.clone(), p.gen.clone()))
    }

    /// The polynomial in `x` of an expression.
    pub fn from_expr(&self, e: &Basic, x: &Basic) -> PolyResult<DensePoly<D>> {
        let coefficients: Vec<(i64, Basic)> = powers_of(e, x)?;
        let degree: i64 = power_degree(&coefficients);
        let mut rep: Vec<D::Elem> = Vec::new();
        for k in (0..=degree).rev() {
            rep.push(self.element(&power_get(&coefficients, k))?);
        }
        Ok(DensePoly::new(&rep, self.domain.clone(), Symbol(x.clone())))
    }

    /// The expression of a polynomial.
    pub fn poly_expr(&self, p: &DensePoly<D>) -> R {
        let x: &Basic = &p.gen.0;
        let n: isize = p.degree();
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in p.rep.iter().enumerate() {
            if self.domain.is_zero(c) {
                continue;
            }
            let k: isize = n - i as isize;
            let power: Basic = match k {
                0 => Basic::one(),
                1 => x.clone(),
                _ => pw(x, &int(k as i64))?,
            };
            terms.push(mul(&[self.expr(c)?, power])?);
        }
        add(&terms)
    }
}

pub type Rationals = crate::polys::domains::RationalField;
pub type Parametric = crate::polys::domains::SparseFractionField<crate::polys::domains::RationalField>;
pub type AlgebraicParametric = crate::polys::domains::SparseFractionField<AlgebraicField>;
pub type Expressions = crate::polys::domains::ExpressionDomain;

/// `QQ` (`_rationals`).
pub fn rationals() -> Field<Rationals> {
    Field::new(crate::polys::domains::QQ, None, Vec::new(), true)
}

/// `QQ(parameters)` (`_parametric`).
pub fn parametric(parameters: &[Basic]) -> Field<Parametric> {
    let names: Vec<String> = parameters.iter().map(name_of).collect();
    let ring = crate::polys::domains::SparsePolynomialRing::sympy(crate::polys::domains::QQ, names);
    Field::new(
        crate::polys::domains::SparseFractionField::new(ring),
        None,
        parameters.to_vec(),
        false,
    )
}

/// The number field (`_algebraic`).
pub fn algebraic(f: &NumberField) -> Field<AlgebraicField> {
    Field::new(f.field.clone(), Some(f.clone()), Vec::new(), false)
}

/// The number field with the parameters (`_algebraic_parametric`).
pub fn algebraic_parametric(f: &NumberField, parameters: &[Basic]) -> Field<AlgebraicParametric> {
    let names: Vec<String> = parameters.iter().map(name_of).collect();
    let ring = crate::polys::domains::SparsePolynomialRing::new(f.field.clone(), names);
    Field::new(
        crate::polys::domains::SparseFractionField::new(ring),
        Some(f.clone()),
        parameters.to_vec(),
        false,
    )
}

/// `EX` (`_expressions`).
pub fn expressions() -> Field<Expressions> {
    Field::new(crate::polys::domains::EX, None, Vec::new(), false)
}

/// The parameters of the expressions, whether `I` is among the constants
/// and whether other constants are (`_constant_kind`).
pub fn constant_kind(exprs: &[Basic], x: &Basic) -> PolyResult<(Vec<Basic>, bool, bool)> {
    let mut parameters: Vec<Basic> = Vec::new();
    for e in exprs {
        for s in symbols(e) {
            if s != *x && !parameters.contains(&s) {
                parameters.push(s);
            }
        }
    }
    parameters.sort_by_key(|s| s.to_string());
    let mut names: Vec<String> = vec![name_of(x)];
    names.extend(parameters.iter().map(name_of));
    let mut gaussian: bool = false;
    let mut parts: Vec<Basic> = Vec::new();
    for e in exprs {
        let (n, d) = fraction(&cancel(e)?)?;
        parts.push(n);
        parts.push(d);
    }
    let gaussian_field: AlgebraicField = gaussian_field();
    for e in &parts {
        match crate::polys::polyutils::dict_from_expr(e, &names, &crate::polys::domains::QQ) {
            Ok(_) => continue,
            Err(PolyError::Value(_)) => {}
            Err(err) => return Err(err),
        }
        match crate::polys::polyutils::dict_from_expr(e, &names, &gaussian_field) {
            Ok(_) => gaussian = true,
            Err(PolyError::Value(_)) => return Ok((parameters, false, true)),
            Err(err) => return Err(err),
        }
    }
    Ok((parameters, gaussian, false))
}

/// `QQ(I)` as a number field of the constants (`_gaussian`).
pub fn gaussian() -> PolyResult<NumberField> {
    NumberField::new(&[Basic::imaginary_unit()], MAX_FIELD_DEGREE)
}

fn gaussian_field() -> AlgebraicField {
    AlgebraicField::new(vec![Rat::ONE, Rat::ZERO, Rat::ONE], Basic::imaginary_unit()).expect("a monic modulus")
}

// ---------------------------------------------------------------------
// the integrand

/// The integrand `A + B y` with `y = sqrt(base)` (`_Parsed`).
#[derive(Debug, Clone)]
pub struct Parsed {
    pub base: Basic,
    pub a: Basic,
    pub b: Basic,
}

/// The depth of the recursion of [`parse`] at which it fails as the
/// Python does with its `RecursionError` (the roots of a product split
/// again by the core: `sqrt(u*Q)` for a positive `u` is
/// `sqrt(u)*sqrt(Q)`, and the Python recurses until its limit, which the
/// `attempt` of the caller catches; the Rust overflowed its stack).
const PARSE_DEPTH: usize = 200;

/// The integrand as `A + B sqrt(P)` with `P` a polynomial in `x`, `None`
/// when it is not one (`_parse`).
pub fn parse(f: &Basic, x: &Basic) -> PolyResult<Option<Parsed>> {
    parse_at(f, x, 0)
}

fn parse_at(f: &Basic, x: &Basic, depth: usize) -> PolyResult<Option<Parsed>> {
    if depth > PARSE_DEPTH {
        return Err(PolyError::Recursion(
            "maximum recursion depth exceeded in _parse".to_string(),
        ));
    }
    let mut bases: Vec<Basic> = Vec::new();
    for node in pows(f) {
        if half_integer(&node) {
            let base: &Basic = &node.args()[0];
            if !base.has(x) {
                continue;
            }
            if !is_polynomial(base, std::slice::from_ref(x)) {
                return Ok(None);
            }
            if !bases.contains(base) {
                bases.push(base.clone());
            }
        }
    }
    if bases.len() > 1 {
        bases.sort_by_key(|b| b.to_string());
        let Some(combined) = combined_roots(f, x, &bases)? else {
            return Ok(None);
        };
        return parse_at(&combined, x, depth + 1);
    }
    if bases.len() != 1 {
        return Ok(None);
    }
    let base: Basic = bases.swap_remove(0);
    let y: Basic = fresh("y", false, false);
    let to_y = |node: &Basic| -> R {
        if is_pow(node) && node.args()[0] == base && half_integer(node) {
            return pw(
                &y,
                &int(i64::try_from(crate::numbers::numer(&exponent(node)?)).unwrap_or(1)),
            );
        }
        Ok(node.clone())
    };
    let g: Basic = crate::core::traversal::bottom_up(f, &to_y, false)?;
    if !is_rational_function(&g, &[x.clone(), y.clone()]) {
        return Ok(None);
    }
    let p = match powers_of(&base, x) {
        Ok(p) => p,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if power_degree(&p) < 1 {
        return Ok(None);
    }
    let (numerator, denominator) = fraction(&cancel(&g)?)?;
    let reduced = (|| -> PolyResult<_> {
        Ok((
            reduce_modulo_curve(&numerator, &y, &base)?,
            reduce_modulo_curve(&denominator, &y, &base)?,
        ))
    })();
    let ((n0, n1), (d0, d1)) = match reduced {
        Ok(v) => v,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let norm: Basic = expand(&sub(&pw(&d0, &int(2))?, &mul(&[pw(&d1, &int(2))?, base.clone()])?)?)?;
    if norm == Basic::zero() {
        return Ok(None);
    }
    let a: Basic = cancel(&div(
        &sub(
            &mul(&[n0.clone(), d0.clone()])?,
            &mul(&[n1.clone(), d1.clone(), base.clone()])?,
        )?,
        &norm,
    )?)?;
    let b: Basic = cancel(&div(&sub(&mul(&[n1, d0])?, &mul(&[n0, d1])?)?, &norm)?)?;
    Ok(Some(Parsed { base, a, b }))
}

/// Several square roots of polynomials made one, the root of their
/// product, when every term has all or none of them (`_combined_roots`).
pub fn combined_roots(f: &Basic, x: &Basic, bases: &[Basic]) -> PolyResult<Option<Basic>> {
    let ys: Vec<Basic> = (0..bases.len())
        .map(|i| fresh(&format!("Y{}", i), false, false))
        .collect();
    let mut replacement: Vec<(Basic, Basic)> = Vec::new();
    for node in pows(f) {
        let base: &Basic = &node.args()[0];
        if let Some(i) = bases.iter().position(|b| b == base) {
            if half_integer(&node) {
                let k: i64 = i64::try_from(crate::numbers::numer(&exponent(&node)?)).unwrap_or(1);
                let m: i64 = k.rem_euclid(2);
                replacement.push((
                    node.clone(),
                    mul(&[pw(base, &int((k - m) / 2))?, pw(&ys[i], &int(m))?])?,
                ));
            }
        }
    }
    let g: Basic = replaced(f, &replacement)?;
    let mut gens: Vec<Basic> = vec![x.clone()];
    gens.extend(ys.iter().cloned());
    if !is_rational_function(&g, &gens) {
        return Ok(None);
    }
    let (numerator, denominator) = fraction(&cancel(&g)?)?;
    let y: Basic = fresh("y", false, false);
    let product: Basic = mul(bases)?;
    let mut rewritten: Vec<Basic> = Vec::new();
    for part in [numerator, denominator] {
        let Some(poly) = caught(crate::polys::polytools::Poly::new(&part, &ys))? else {
            return Ok(None);
        };
        let Some(terms) = caught(poly.terms())? else {
            return Ok(None);
        };
        let mut total: Vec<Basic> = Vec::new();
        for (monomial, coefficient) in terms {
            let parities: Vec<u32> = monomial.iter().map(|e| e % 2).collect();
            let mut factors: Vec<Basic> = Vec::new();
            for (i, e) in monomial.iter().enumerate() {
                factors.push(pw(&bases[i], &int(((e - e % 2) / 2) as i64))?);
            }
            let factor: Basic = mul(&factors)?;
            if parities.iter().all(|p| *p != 0) {
                total.push(mul(&[coefficient, factor, y.clone()])?);
            } else if parities.iter().all(|p| *p == 0) {
                total.push(mul(&[coefficient, factor])?);
            } else {
                return Ok(None);
            }
        }
        rewritten.push(add(&total)?);
    }
    Ok(Some(replaced(
        &div(&rewritten[0], &rewritten[1])?,
        &[(y, sqrt(&product)?)],
    )?))
}

/// `N` modulo `y**2 - P` as `(n0, n1)` with `N = n0 + n1 y`
/// (`_reduce_modulo_curve`).
pub fn reduce_modulo_curve(n: &Basic, y: &Basic, p: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut n0: Vec<Basic> = Vec::new();
    let mut n1: Vec<Basic> = Vec::new();
    for (k, coefficient) in powers_of(n, y)? {
        if k % 2 == 0 {
            n0.push(mul(&[coefficient, pw(p, &int(k / 2))?])?);
        } else {
            n1.push(mul(&[coefficient, pw(p, &int((k - 1) / 2))?])?);
        }
    }
    Ok((expand(&add(&n0)?)?, expand(&add(&n1)?)?))
}

/// `sqrt(P)` as `d w` with `w**2 = Q` squarefree (`_Radical`).
pub struct Radical<'a, D: Domain> {
    pub f: &'a Field<D>,
    pub x: Basic,
    pub p: DensePoly<D>,
    pub a: Basic,
    pub b: Basic,
    pub d: DensePoly<D>,
    pub q: DensePoly<D>,
    pub p_expr: Basic,
    pub d_expr: Basic,
    pub q_expr: Basic,
}

impl<'a, D: Domain> Radical<'a, D> {
    pub fn new(f: &'a Field<D>, x: &Basic, p: DensePoly<D>, a: &Basic, b: &Basic) -> PolyResult<Radical<'a, D>> {
        let (d, q) = split_square(&p)?;
        let p_expr: Basic = f.poly_expr(&p)?;
        let d_expr: Basic = f.poly_expr(&d)?;
        let q_expr: Basic = f.poly_expr(&q)?;
        Ok(Radical {
            f,
            x: x.clone(),
            p,
            a: a.clone(),
            b: b.clone(),
            d,
            q,
            p_expr,
            d_expr,
            q_expr,
        })
    }

    /// `w = sqrt(P)/d`.
    pub fn w(&self) -> R {
        div(&sqrt(&self.p_expr)?, &self.d_expr)
    }

    /// `B d Q` as `M/D` (the differential `M/(D w)`).
    pub fn algebraic_numerator(&self) -> PolyResult<(DensePoly<D>, DensePoly<D>)> {
        let e: Basic = cancel(&mul(&[self.b.clone(), self.d_expr.clone(), self.q_expr.clone()])?)?;
        let (numerator, denominator) = fraction(&e)?;
        Ok((
            self.f.from_expr(&numerator, &self.x)?,
            self.f.from_expr(&denominator, &self.x)?,
        ))
    }
}

/// `P = d**2 Q` with `Q` squarefree (`_split_square`).
pub fn split_square<D: Domain>(p: &DensePoly<D>) -> PolyResult<(DensePoly<D>, DensePoly<D>)> {
    let (content, factors) = p.sqf_list();
    let k: &D = &p.domain;
    let mut d: DensePoly<D> = p.with_rep(vec![k.one()]);
    let mut q: DensePoly<D> = p.with_rep(dup_strip(&[content], k));
    for (factor, multiplicity) in factors {
        d = d.mul(&factor.pow(multiplicity / 2))?;
        if multiplicity % 2 == 1 {
            q = q.mul(&factor)?;
        }
    }
    Ok((d, q))
}

/// `c x**j` (`_monomial`).
pub fn monomial<D: Domain>(c: D::Elem, j: usize, k: &D, x: &Symbol) -> DensePoly<D> {
    let mut rep: Vec<D::Elem> = vec![c];
    rep.extend(std::iter::repeat(k.zero()).take(j));
    DensePoly::new(&rep, k.clone(), x.clone())
}

/// What the Hermite reduction leaves (`_Reduction`): the derivatives
/// `S w/T` taken out, the remainder `r/(D w)` and the polynomial part.
#[derive(Debug, Clone)]
pub struct Reduction<D: Domain> {
    pub terms: Vec<(DensePoly<D>, DensePoly<D>)>,
    pub r: DensePoly<D>,
    pub d: DensePoly<D>,
    pub polynomial: DensePoly<D>,
}

fn one_like<D: Domain>(p: &DensePoly<D>) -> DensePoly<D> {
    p.with_rep(vec![p.domain.one()])
}

fn ground<D: Domain>(k: &D, n: i64) -> D::Elem {
    k.from_int(n)
}

/// The Hermite reduction of `M/(D w)` on `w**2 = Q` (`_hermite`).
pub fn hermite<D: Domain>(
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    q: &DensePoly<D>,
    x: &Symbol,
) -> PolyResult<Reduction<D>> {
    let mut terms: Vec<(DensePoly<D>, DensePoly<D>)> = Vec::new();
    let one: DensePoly<D> = one_like(q);
    let (mut m, mut d) = (m.clone(), d.clone());
    loop {
        crate::timeout::check()?;
        let common: DensePoly<D> = m.gcd(&d)?;
        m = m.exquo(&common)?;
        d = d.exquo(&common)?;
        let lead: D::Elem = d.LC();
        m = m.exquo_ground(&lead)?;
        d = d.monic()?;
        let Some((m2, d2, s, t)) = reduction_step(&m, &d, q, x)? else {
            break;
        };
        m = m2;
        d = d2;
        terms.push((s, t));
    }
    let (p, r1) = m.div(&d)?;
    let (s, r2) = reduce_at_infinity(&p, q, x)?;
    if !s.is_zero() {
        terms.push((s, one));
    }
    let r: DensePoly<D> = r2.mul(&d)?.add(&r1)?;
    let common: DensePoly<D> = r.gcd(&d)?;
    Ok(Reduction {
        terms,
        r: r.exquo(&common)?,
        d: d.exquo(&common)?,
        polynomial: r2,
    })
}

/// One step of the reduction at a multiple or ramified factor of `D`
/// (`_reduction_step`): `(M, D, S, T)`.
fn reduction_step<D: Domain>(
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    q: &DensePoly<D>,
    _x: &Symbol,
) -> PolyResult<Option<(DensePoly<D>, DensePoly<D>, DensePoly<D>, DensePoly<D>)>> {
    let k: &D = &q.domain;
    let (_, mut factors) = d.sqf_list();
    factors.sort_by_key(|(_, e)| std::cmp::Reverse(*e));
    for (v, e) in factors {
        let ramified: DensePoly<D> = v.gcd(q)?;
        if ramified.degree() > 0 {
            let v: DensePoly<D> = ramified;
            let u_: DensePoly<D> = d.exquo(&v.pow(e))?;
            let q_: DensePoly<D> = q.exquo(&v)?;
            let inverse_: DensePoly<D> = inverse(
                &u_.mul(&v.diff(1))?.mul(&q_)?.mul_ground(&ground(k, 1 - 2 * e as i64)),
                &v,
            )?;
            let s: DensePoly<D> = m.mul(&inverse_)?.mul_ground(&ground(k, 2)).rem(&v)?;
            let subtracted: DensePoly<D> = s
                .diff(1)
                .mul(&q_)?
                .mul(&v)?
                .mul_ground(&ground(k, 2))
                .add(&s.mul(&q.diff(1))?)?
                .sub(&s.mul(&v.diff(1))?.mul(&q_)?.mul_ground(&ground(k, 2 * e as i64)))?;
            let m_: DensePoly<D> = m.sub(&u_.mul(&subtracted)?.exquo_ground(&ground(k, 2))?)?.exquo(&v)?;
            let vk: DensePoly<D> = v.pow(e);
            return Ok(Some((m_, u_.mul(&v.pow(e - 1))?, s, vk)));
        }
        if e >= 2 {
            let u_: DensePoly<D> = d.exquo(&v.pow(e))?;
            let inverse_: DensePoly<D> =
                inverse(&u_.mul(&v.diff(1))?.mul(q)?.mul_ground(&ground(k, e as i64 - 1)), &v)?;
            let s: DensePoly<D> = m.mul(&inverse_)?.rem(&v)?.neg();
            let subtracted: DensePoly<D> = s
                .diff(1)
                .mul(q)?
                .mul(&v)?
                .mul_ground(&ground(k, 2))
                .add(&s.mul(&q.diff(1))?.mul(&v)?)?
                .sub(&s.mul(&v.diff(1))?.mul(q)?.mul_ground(&ground(k, 2 * (e as i64 - 1))))?;
            let m_: DensePoly<D> = m.sub(&u_.mul(&subtracted)?.exquo_ground(&ground(k, 2))?)?.exquo(&v)?;
            return Ok(Some((m_, u_.mul(&v.pow(e - 1))?, s, v.pow(e - 1))));
        }
    }
    Ok(None)
}

/// The polynomial part lowered below `deg Q - 1` by the derivatives of
/// `S w` (`_reduce_at_infinity`): `(S, p)`.
fn reduce_at_infinity<D: Domain>(
    p: &DensePoly<D>,
    q: &DensePoly<D>,
    x: &Symbol,
) -> PolyResult<(DensePoly<D>, DensePoly<D>)> {
    let k: &D = &q.domain;
    let mut s: DensePoly<D> = q.with_rep(Vec::new());
    let n: isize = q.degree();
    let two: D::Elem = ground(k, 2);
    let mut p: DensePoly<D> = p.clone();
    while !p.is_zero() && p.degree() >= n - 1 {
        crate::timeout::check()?;
        let j: isize = p.degree() - n + 1;
        let c: D::Elem = k.exquo(
            &k.mul(&two, &p.LC()),
            &k.mul(&q.LC(), &ground(k, 2 * j as i64 + n as i64)),
        )?;
        let mono: DensePoly<D> = monomial(c, j as usize, k, x);
        s = s.add(&mono)?;
        p = p.sub(
            &mono
                .diff(1)
                .mul(q)?
                .mul_ground(&two)
                .add(&mono.mul(&q.diff(1))?)?
                .exquo_ground(&two)?,
        )?;
    }
    Ok((s, p))
}

/// The inverse of `p` modulo `modulus` (`_inverse`; `NotInvertible` as a
/// polynomial error).
pub fn inverse<D: Domain>(p: &DensePoly<D>, modulus: &DensePoly<D>) -> PolyResult<DensePoly<D>> {
    let (s, _, h) = p.gcdex(modulus)?;
    if h.degree() != 0 {
        return Err(crate::error::polys_error(
            crate::error::PolysErrorKind::NotInvertible,
            "zero divisor".to_string(),
        ));
    }
    s.exquo_ground(&h.LC())
}

/// `Res_x(F, G0 + z**power G1)` as a polynomial in `z` (`_resultant_in`).
pub fn resultant_in<D: Domain>(
    f: &DensePoly<D>,
    g0: &DensePoly<D>,
    g1: &DensePoly<D>,
    power: usize,
    z: &Basic,
) -> DensePoly<D> {
    let k: &D = &f.domain;
    let kz: PolynomialRing<D> = PolynomialRing::new(k.clone(), &name_of(z));
    let lifted = |p: &DensePoly<D>| -> Vec<Vec<D::Elem>> {
        p.rep.iter().map(|c| dup_strip(std::slice::from_ref(c), k)).collect()
    };
    let mut zp: Vec<D::Elem> = vec![k.one()];
    zp.extend(std::iter::repeat(k.zero()).take(power));
    let shifted: Vec<Vec<D::Elem>> = lifted(g1).iter().map(|c| kz.mul(c, &zp)).collect();
    let g: Vec<Vec<D::Elem>> = dup_strip(&dense_add(&lifted(g0), &shifted, &kz), &kz);
    let f_: Vec<Vec<D::Elem>> = lifted(f);
    let resultant: Vec<D::Elem> = dup_resultant(&f_, &g, &kz);
    DensePoly::new(&resultant, k.clone(), Symbol(z.clone()))
}

/// The monic polynomial in `z` whose roots are the values of `A/B` at the
/// roots of `D` (squarefree, `B` not zero there), `Res_x(D, z*B - A)` up to a
/// constant factor: the characteristic polynomial of the multiplication by `nu
/// = A/B` in `QQ[x]/(D)`, from the traces of the powers of `nu` (those of
/// `x**i` are Newton's power sums of the roots of `D`) by Newton's identities.
/// The resultant over `QQ[z]` swells with the degrees (30 s where this takes a
/// fraction of one) (`_norm_polynomial`).
pub fn norm_polynomial(d: &QPoly, a: &QPoly, b: &QPoly, z: &Basic) -> PolyResult<QPoly> {
    let qq = crate::polys::domains::QQ;
    let gen: Symbol = Symbol(z.clone());
    if d.degree() == 0 {
        return Ok(DensePoly::new(&[Rat::ONE], qq, gen));
    }
    let d: QPoly = d.monic()?;
    let count: usize = d.degree() as usize;
    let nu: QPoly = a.mul(&inverse(&b.rem(&d)?, &d)?)?.rem(&d)?;
    // monic: x**N + e[1]*x**(N - 1) + ... + e[N]
    let e: &[Rat] = &d.rep;
    let mut sums: Vec<Rat> = vec![Rat::from(Int::from(count))];
    for i in 1..2 * count - 1 {
        let mut total: Rat = if i <= count {
            Rat::from(Int::from(i)) * &e[i]
        } else {
            Rat::ZERO
        };
        for j in 1..i.min(count + 1) {
            total += &e[j] * &sums[i - j];
        }
        sums.push(-total);
    }
    let trace = |p: &QPoly| -> Rat {
        let mut total: Rat = Rat::ZERO;
        for (c, power) in p.rep.iter().rev().zip(&sums) {
            total += c * power;
        }
        total
    };
    let mut power: QPoly = one_like(&d);
    let mut traces: Vec<Rat> = Vec::with_capacity(count);
    for _ in 0..count {
        crate::timeout::check()?;
        power = power.mul(&nu)?.rem(&d)?;
        traces.push(trace(&power));
    }
    // Newton's identities: j*e_j = sum((-1)**(i - 1)*e_(j - i)*p_i)
    let mut elementary: Vec<Rat> = vec![Rat::ONE];
    for j in 1..=count {
        let mut total: Rat = Rat::ZERO;
        for i in 1..=j {
            let term: Rat = &elementary[j - i] * &traces[i - 1];
            total = if i % 2 == 1 { total + term } else { total - term };
        }
        elementary.push(total / Rat::from(Int::from(j)));
    }
    let rep: Vec<Rat> = elementary
        .into_iter()
        .enumerate()
        .map(|(j, c)| if j % 2 == 0 { c } else { -c })
        .collect();
    Ok(DensePoly::new(&rep, qq, gen))
}

fn dense_add<D: Domain>(f: &[D::Elem], g: &[D::Elem], k: &D) -> Vec<D::Elem> {
    let n: usize = f.len().max(g.len());
    let mut f_: Vec<D::Elem> = vec![k.zero(); n - f.len()];
    f_.extend(f.iter().cloned());
    let mut g_: Vec<D::Elem> = vec![k.zero(); n - g.len()];
    g_.extend(g.iter().cloned());
    let sum: Vec<D::Elem> = f_.iter().zip(&g_).map(|(a, b)| k.add(a, b)).collect();
    dup_strip(&sum, k)
}

/// The Rothstein–Trager resultant `Res_x(D, r**2 - z**2 D'**2 Q)`
/// (`_residue_polynomial`).
pub fn residue_polynomial<D: Domain>(
    r: &DensePoly<D>,
    d: &DensePoly<D>,
    q: &DensePoly<D>,
    z: &Basic,
) -> PolyResult<DensePoly<D>> {
    Ok(resultant_in(d, &r.mul(r)?, &d.diff(1).pow(2).mul(q)?.neg(), 2, z))
}

// ---------------------------------------------------------------------
// the residues

/// The irreducible factors of the resultant as expressions in `z`
/// (`_factor_exprs`).
fn factor_exprs<D: Domain>(f: &Field<D>, r: &DensePoly<D>, z: &Basic) -> PolyResult<Vec<Basic>> {
    match r.factor_list() {
        Ok((_, factors)) => return factors.iter().map(|(g, _)| f.poly_expr(g)).collect(),
        Err(PolyError::NotImplemented(m)) if !m.starts_with(crate::error::NOT_PORTED_PREFIX) => {}
        Err(e) => return Err(e),
    }
    let (numerator, _) = fraction(&cancel(&f.poly_expr(r)?)?)?;
    match caught(crate::polys::polytools::factor_list(
        &numerator,
        std::slice::from_ref(z),
    ))? {
        Some((_, found)) => Ok(found.into_iter().map(|(e, _)| e).collect()),
        None => Ok(vec![numerator]),
    }
}

fn roots_of(e: &Basic, z: &Basic) -> PolyResult<Option<Vec<(Basic, usize)>>> {
    let found = caught(crate::polys::polyroots::roots(
        e,
        std::slice::from_ref(z),
        true,
        true,
        None,
    ))?;
    Ok(found.map(|m| m.iter().map(|(r, k)| (r.clone(), *k)).collect()))
}

/// The roots of `e` in `z` in closed form, `None` when they are not all
/// found (`_closed_roots`).
pub fn closed_roots(e: &Basic, z: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let coefficients: Vec<(i64, Basic)> = powers_of(e, z)?;
    let degree: i64 = power_degree(&coefficients);
    if let Some(found) = roots_of(e, z)? {
        let total: i64 = found.iter().map(|(_, k)| *k as i64).sum();
        if total == degree {
            return Ok(Some(found.into_iter().map(|(r, _)| r).collect()));
        }
        return Ok(None);
    }
    let mut g: i64 = 0;
    for (k, _) in &coefficients {
        g = gcd_i64(g, *k);
    }
    if g > 1 && degree > g {
        let t: Basic = fresh("t", false, false);
        let mut terms: Vec<Basic> = Vec::new();
        for (k, c) in &coefficients {
            terms.push(mul(&[c.clone(), pw(&t, &int(k / g))?])?);
        }
        let Some(inner) = closed_roots(&add(&terms)?, &t)? else {
            return Ok(None);
        };
        let mut found: Vec<Basic> = Vec::new();
        for root in inner {
            let Some(powers) = binomial_roots(&root, g, &t)? else {
                return Ok(None);
            };
            found.extend(powers);
        }
        return Ok(Some(found));
    }
    let a: Basic = power_get(&coefficients, degree);
    let b: Basic = power_get(&coefficients, degree - 1);
    if degree == 1 {
        return Ok(Some(vec![cancel(&div(&neg(&b)?, &a)?)?]));
    }
    if degree == 2 {
        let c: Basic = power_get(&coefficients, 0);
        let root: Basic = sqrt(&expand(&sub(&pw(&b, &int(2))?, &mul(&[int(4), a.clone(), c])?)?)?)?;
        let two_a: Basic = mul(&[int(2), a])?;
        return Ok(Some(vec![
            expand(&div(&sub(&neg(&b)?, &root)?, &two_a)?)?,
            expand(&div(&add(&[neg(&b)?, root])?, &two_a)?)?,
        ]));
    }
    Ok(None)
}

pub(crate) fn gcd_i64(a: i64, b: i64) -> i64 {
    if b == 0 {
        a.abs()
    } else {
        gcd_i64(b, a % b)
    }
}

/// The `n`-th roots of `value` (`_binomial_roots`).
fn binomial_roots(value: &Basic, n: i64, z: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if n == 2 {
        let root: Basic = sqrt(value)?;
        return Ok(Some(vec![neg(&root)?, root]));
    }
    let Some(unity) = roots_of(&sub(&pw(z, &int(n))?, &int(1))?, z)? else {
        return Ok(None);
    };
    if unity.iter().map(|(_, k)| *k as i64).sum::<i64>() != n {
        return Ok(None);
    }
    let principal: Basic = pw(
        value,
        &Basic::from_rational(Rat::from_parts(Int::ONE, dashu_int::UBig::from(n as u64))),
    )?;
    let mut out: Vec<Basic> = Vec::new();
    for (u, _) in unity {
        out.push(crate::core::function::expand_mul(&mul(&[u, principal.clone()])?, true)?);
    }
    Ok(Some(out))
}

/// The nonzero residues, the roots of the factors of the resultant in
/// closed form, `None` when some are not found (`_residue_values`).
fn residue_values<D: Domain>(f: &Field<D>, r: &DensePoly<D>, z: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut values: Vec<Basic> = Vec::new();
    for e in factor_exprs(f, r, z)? {
        let coefficients: Vec<(i64, Basic)> = powers_of(&e, z)?;
        let degree: i64 = power_degree(&coefficients);
        if degree == 0 {
            continue;
        }
        if degree == 1 && power_get(&coefficients, 0) == Basic::zero() {
            continue;
        }
        let Some(found) = closed_roots(&e, z)? else {
            return Ok(None);
        };
        for root in found {
            values.push(denested(&root)?);
        }
    }
    Ok(Some(values.into_iter().filter(|v| *v != Basic::zero()).collect()))
}

/// The radicals of a value with parameters denested (`_denested`).
pub(crate) fn denested(value: &Basic) -> R {
    if value.free_symbols().is_empty() {
        return Ok(value.clone());
    }
    crate::simplify::powsimp::powdenest(&crate::polys::polytools::factor(value, &[], false, true)?, true, false)
}

/// The algebraic numbers among the values: `I`, the radicals of numbers,
/// the numbers which are not rational (`_algebraic_atoms`), sorted.
pub(crate) fn algebraic_atoms(values: &[Basic]) -> Vec<Basic> {
    let mut numbers: Vec<Basic> = Vec::new();
    let i: Basic = Basic::imaginary_unit();
    for value in values {
        for node in value.preorder() {
            if !(is_pow(&node) || node == i) || !node.free_symbols().is_empty() {
                continue;
            }
            if node == i {
                if !numbers.contains(&i) {
                    numbers.push(i.clone());
                }
            } else if let Some(q) = node.args()[1].as_rational() {
                if crate::numbers::denom(q) > Int::ONE && !numbers.contains(&node) {
                    numbers.push(node.clone());
                }
            }
        }
        if value.free_symbols().is_empty() && value.as_rational().is_none() && !numbers.contains(value) {
            numbers.push(value.clone());
        }
    }
    numbers.sort_by_key(|n| n.to_string());
    numbers
}

/// The residues which are rational multiples of `rho`: the points
/// `(q, G, W)` above the roots of `G` on the branch `w = W mod G` with the
/// residue `q rho`, and the multiple at infinity (`_ResidueClass`).
#[derive(Debug, Clone)]
pub struct ResidueClass<U: Domain> {
    pub rho: Basic,
    pub finite: Vec<(Rat, DensePoly<U>, DensePoly<U>)>,
    pub q_infinity: Rat,
}

impl<U: Domain> ResidueClass<U> {
    /// The common denominator of the multiples.
    pub fn denominator(&self) -> Int {
        let mut d: Int = crate::numbers::denom(&self.q_infinity);
        for (q, _, _) in &self.finite {
            d = crate::numbers::lcm(&d, &crate::numbers::denom(q));
        }
        d
    }
}

/// The residues grouped by their rational ratios (`_classes`); `None` when
/// a residue has no point above it.
fn classes<U: Domain>(
    values: &[U::Elem],
    infinity: Option<&U::Elem>,
    l: &Field<U>,
    r: &DensePoly<U>,
    d: &DensePoly<U>,
    q: &DensePoly<U>,
) -> PolyResult<Option<Vec<ResidueClass<U>>>> {
    let k: &U = &l.domain;
    let mut representatives: Vec<U::Elem> = Vec::new();
    let mut all_values: Vec<U::Elem> = values.to_vec();
    if let Some(v) = infinity {
        all_values.push(v.clone());
    }
    for value in &all_values {
        let mut placed: bool = false;
        for representative in &representatives {
            if l.expr(&k.exquo(value, representative)?)?.as_rational().is_some() {
                placed = true;
                break;
            }
        }
        if !placed {
            representatives.push(value.clone());
        }
    }
    let dd: DensePoly<U> = d.diff(1);
    let mut out: Vec<ResidueClass<U>> = Vec::new();
    for representative in &representatives {
        let rho: Basic = l.expr(representative)?;
        let mut finite: Vec<(Rat, DensePoly<U>, DensePoly<U>)> = Vec::new();
        let mut seen: Vec<Rat> = Vec::new();
        for value in values {
            let Some(ratio) = l.expr(&k.exquo(value, representative)?)?.as_rational().cloned() else {
                continue;
            };
            let qq: Rat = if ratio < Rat::ZERO {
                -ratio.clone()
            } else {
                ratio.clone()
            };
            if seen.contains(&qq) {
                continue;
            }
            seen.push(qq.clone());
            let residue: U::Elem = if ratio > Rat::ZERO { value.clone() } else { k.neg(value) };
            let g: DensePoly<U> = d.gcd(
                &r.mul(r)?
                    .sub(&dd.pow(2).mul(q)?.mul_ground(&k.mul(&residue, &residue)))?,
            )?;
            if g.degree() == 0 {
                return Ok(None);
            }
            let w: DensePoly<U> = r.mul(&inverse(&dd.mul_ground(&residue), &g)?)?.rem(&g)?;
            finite.push((qq, g, w));
        }
        let mut q_infinity: Rat = Rat::ZERO;
        if let Some(v) = infinity {
            if let Some(ratio) = l.expr(&k.exquo(v, representative)?)?.as_rational() {
                q_infinity = ratio.clone();
            }
        }
        out.push(ResidueClass {
            rho,
            finite,
            q_infinity,
        });
    }
    Ok(Some(out))
}

/// `W` lifted from `W**2 = Q mod G` to a root modulo `G**N` by Newton's
/// iteration (`_lift`).
fn lift<D: Domain>(w: &DensePoly<D>, g: &DensePoly<D>, q: &DensePoly<D>, n: usize) -> PolyResult<DensePoly<D>> {
    let modulus: DensePoly<D> = g.pow(n);
    let two: D::Elem = ground(&q.domain, 2);
    let bits: usize = (usize::BITS - (n.saturating_sub(1)).leading_zeros()) as usize;
    let steps: usize = (bits + 1).max(1);
    let mut w: DensePoly<D> = w.clone();
    for _ in 0..steps {
        crate::timeout::check()?;
        w = w
            .add(&q.mul(&inverse(&w, &modulus)?)?)?
            .exquo_ground(&two)?
            .rem(&modulus)?;
    }
    Ok(w)
}

/// The coefficients of `sqrt(Q/lc(Q))` in `1/x` up to `order`
/// (`_series_at_infinity`).
fn series_at_infinity<D: Domain>(q: &DensePoly<D>, order: usize) -> PolyResult<Vec<D::Elem>> {
    let k: &D = &q.domain;
    let mut qs: Vec<D::Elem> = q.monic()?.rep;
    while qs.len() < order + 1 {
        qs.push(k.zero());
    }
    let mut sigma: Vec<D::Elem> = vec![k.one()];
    let two: D::Elem = ground(k, 2);
    for j in 1..=order {
        let mut total: D::Elem = if j < qs.len() { qs[j].clone() } else { k.zero() };
        for i in 1..j {
            total = k.sub(&total, &k.mul(&sigma[i], &sigma[j - i]));
        }
        sigma.push(k.exquo(&total, &two)?);
    }
    Ok(sigma)
}

/// The coefficients from the constant term up, padded to `size`
/// (`_coefficients`).
fn coefficients<D: Domain>(p: &DensePoly<D>, size: usize) -> Vec<D::Elem> {
    let mut out: Vec<D::Elem> = p.rep.iter().rev().cloned().collect();
    while out.len() < size {
        out.push(p.domain.zero());
    }
    out
}

fn floor_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

/// A function `u + v w` with the divisor `n Delta` of the class
/// (`_function_with_divisor`), `None` when there is none of the degrees
/// bounded by the divisor.
fn function_with_divisor<U: Domain>(
    cls: &ResidueClass<U>,
    n: i64,
    q: &DensePoly<U>,
    s: Option<&U::Elem>,
    x: &Symbol,
) -> PolyResult<Option<(DensePoly<U>, DensePoly<U>)>> {
    let k: &U = &q.domain;
    let deg_q: i64 = q.degree() as i64;
    let m: i64 = deg_q / 2;
    let numer = |r: &Rat| -> i64 { i64::try_from(crate::numbers::numer(r)).unwrap_or(i64::MAX) };
    let denom = |r: &Rat| -> i64 { i64::try_from(crate::numbers::denom(r)).unwrap_or(1) };
    let mut sigma: i64 = 0;
    for (qq, g, _) in &cls.finite {
        sigma += floor_div(numer(qq) * n, denom(qq)) * g.degree() as i64;
    }
    // Python's int() of a fraction: towards zero
    let q_inf: i64 = (numer(&cls.q_infinity) * n) / denom(&cls.q_infinity);
    let (du, dv, e_plus, e_minus): (i64, i64, i64, i64) = if deg_q % 2 == 1 {
        (sigma, sigma - m - 1, sigma, sigma)
    } else {
        let (e_plus, e_minus) = (sigma - q_inf, sigma + q_inf);
        let e: i64 = e_plus.max(e_minus);
        (e, e - m, e_plus, e_minus)
    };
    if du < 0 {
        return Ok(None);
    }
    let (nu, nv): (usize, usize) = ((du + 1) as usize, (dv + 1).max(0) as usize);
    let unknowns: usize = nu + nv;
    let mut rows: Vec<Vec<U::Elem>> = Vec::new();
    for (qq, g, w) in &cls.finite {
        let big_n: usize = floor_div(2 * numer(qq) * n, denom(qq)) as usize;
        let modulus: DensePoly<U> = g.pow(big_n);
        let w_n: DensePoly<U> = lift(w, g, q, big_n)?;
        let size: usize = modulus.degree() as usize;
        let mut columns: Vec<Vec<U::Elem>> = Vec::new();
        for i in 0..nu {
            columns.push(coefficients(&monomial(k.one(), i, k, x).rem(&modulus)?, size));
        }
        for i in 0..nv {
            columns.push(coefficients(
                &monomial(k.one(), i, k, x).mul(&w_n)?.rem(&modulus)?,
                size,
            ));
        }
        for j in 0..size {
            rows.push(columns.iter().map(|c| c[j].clone()).collect());
        }
    }
    if deg_q % 2 == 0 && q_inf != 0 {
        let Some(s) = s else {
            return Ok(None);
        };
        let order: i64 = (nv as i64 - 1 + m - e_plus.min(e_minus) - 1).max(0);
        let sigma_series: Vec<U::Elem> = series_at_infinity(q, order as usize)?;
        for (sign, bound) in [(k.one(), e_plus), (k.neg(&k.one()), e_minus)] {
            for j in bound + 1..=du {
                let mut row: Vec<U::Elem> = (0..nu as i64)
                    .map(|i| if i == j { k.one() } else { k.zero() })
                    .collect();
                for kk in 0..nv as i64 {
                    let index: i64 = kk + m - j;
                    let value: U::Elem = if index >= 0 && (index as usize) < sigma_series.len() {
                        sigma_series[index as usize].clone()
                    } else {
                        k.zero()
                    };
                    row.push(k.mul(&k.mul(&sign, s), &value));
                }
                rows.push(row);
            }
        }
    }
    let vector: Vec<U::Elem> = if rows.is_empty() {
        let mut v: Vec<U::Elem> = vec![k.one()];
        v.extend(std::iter::repeat(k.zero()).take(unknowns - 1));
        v
    } else {
        let space: Vec<Vec<U::Elem>> = k.nullspace(&rows, unknowns)?;
        if space.is_empty() {
            return Ok(None);
        }
        space.into_iter().next().expect("a vector")
    };
    let u_rep: Vec<U::Elem> = vector[..nu].iter().rev().cloned().collect();
    let v_rep: Vec<U::Elem> = vector[nu..nu + nv].iter().rev().cloned().collect();
    let u: DensePoly<U> = DensePoly::new(&u_rep, k.clone(), x.clone());
    let v: DensePoly<U> = DensePoly::new(&v_rep, k.clone(), x.clone());
    if u.is_zero() && v.is_zero() {
        return Ok(None);
    }
    let norm: DensePoly<U> = u.mul(&u)?.sub(&v.mul(&v)?.mul(q)?)?;
    let mut expected: DensePoly<U> = one_like(q);
    for (qq, g, _) in &cls.finite {
        expected = expected.mul(&g.pow(floor_div(2 * numer(qq) * n, denom(qq)) as usize))?;
    }
    if norm.is_zero() || norm.degree() != expected.degree() || !norm.sub(&expected.mul_ground(&norm.LC()))?.is_zero() {
        return Ok(None);
    }
    Ok(Some((u, v)))
}

// ---------------------------------------------------------------------
// the elements a0 + a1 w of the function field

/// `a0 + a1 w` with `w**2 = Q` (`_Pair`).
#[derive(Debug, Clone)]
pub struct Pair {
    pub a0: Basic,
    pub a1: Basic,
    pub q: Basic,
    pub x: Basic,
}

impl Pair {
    pub fn new(a0: Basic, a1: Basic, q: &Basic, x: &Basic) -> Pair {
        Pair {
            a0,
            a1,
            q: q.clone(),
            x: x.clone(),
        }
    }

    pub fn mul(&self, other: &Pair) -> PolyResult<Pair> {
        let a0: Basic = cancel(&add(&[
            mul(&[self.a0.clone(), other.a0.clone()])?,
            mul(&[self.a1.clone(), other.a1.clone(), self.q.clone()])?,
        ])?)?;
        let a1: Basic = cancel(&add(&[
            mul(&[self.a0.clone(), other.a1.clone()])?,
            mul(&[self.a1.clone(), other.a0.clone()])?,
        ])?)?;
        Ok(Pair::new(a0, a1, &self.q, &self.x))
    }

    pub fn sub(&self, other: &Pair) -> PolyResult<Pair> {
        Ok(Pair::new(
            cancel(&sub(&self.a0, &other.a0)?)?,
            cancel(&sub(&self.a1, &other.a1)?)?,
            &self.q,
            &self.x,
        ))
    }

    pub fn scaled(&self, c: &Basic) -> PolyResult<Pair> {
        Ok(Pair::new(
            cancel(&mul(&[c.clone(), self.a0.clone()])?)?,
            cancel(&mul(&[c.clone(), self.a1.clone()])?)?,
            &self.q,
            &self.x,
        ))
    }

    pub fn derivative(&self) -> PolyResult<Pair> {
        let a1: Basic = cancel(&add(&[
            diff(&self.a1, &self.x)?,
            div(
                &mul(&[self.a1.clone(), diff(&self.q, &self.x)?])?,
                &mul(&[int(2), self.q.clone()])?,
            )?,
        ])?)?;
        Ok(Pair::new(cancel(&diff(&self.a0, &self.x)?)?, a1, &self.q, &self.x))
    }

    pub fn inverse(&self) -> PolyResult<Pair> {
        let norm: Basic = cancel(&sub(
            &pw(&self.a0, &int(2))?,
            &mul(&[pw(&self.a1, &int(2))?, self.q.clone()])?,
        )?)?;
        Ok(Pair::new(
            cancel(&div(&self.a0, &norm)?)?,
            cancel(&div(&neg(&self.a1)?, &norm)?)?,
            &self.q,
            &self.x,
        ))
    }

    pub fn logarithmic_derivative(&self) -> PolyResult<Pair> {
        self.derivative()?.mul(&self.inverse()?)
    }

    pub fn is_zero(&self) -> bool {
        self.a0 == Basic::zero() && self.a1 == Basic::zero()
    }
}

/// `coefficient*log((u + v*w)/denominator)`, a logarithm of the logarithmic
/// part: `(u + v*w)*(u - v*w)` is a constant times `denominator**2`
/// (`_LogarithmTerm`).
#[derive(Debug, Clone)]
pub struct LogarithmTerm {
    pub coefficient: Basic,
    pub u: Basic,
    pub v: Basic,
    pub w: Basic,
    pub denominator: Basic,
    /// The terms given as an expression (Python's subclass
    /// `_ExpressionTerm`), see [`LogarithmTerm::expression`].
    pub value: Option<Basic>,
}

impl LogarithmTerm {
    /// Logarithmic terms given as an expression: a sum over the roots of a
    /// polynomial (`logsums::logarithm_sum`) or the real form of logarithms
    /// with complex coefficients ([`real_logarithms_of`]). To the code which
    /// joins the logarithms of the algebraic and rational parts, a logarithm
    /// without denominator and without `w` (`v = 0`), which it leaves alone
    /// (`_ExpressionTerm`).
    fn expression(value: Basic, w: &Basic) -> LogarithmTerm {
        LogarithmTerm {
            coefficient: Basic::one(),
            u: Basic::one(),
            v: Basic::zero(),
            w: w.clone(),
            denominator: Basic::one(),
            value: Some(value),
        }
    }

    pub fn expr(&self) -> R {
        if let Some(value) = &self.value {
            return Ok(value.clone());
        }
        let argument: Basic = ((ex(&self.u) + ex(&self.v) * &self.w) / &self.denominator).get()?;
        mul(&[self.coefficient.clone(), log(&argument)?])
    }

    /// The term with the coefficient, the sign of `v` and the denominator
    /// given.
    fn with(&self, coefficient: &Basic, v: Basic, denominator: Basic) -> LogarithmTerm {
        LogarithmTerm {
            coefficient: coefficient.clone(),
            u: self.u.clone(),
            v,
            w: self.w.clone(),
            denominator,
            value: None,
        }
    }
}

fn is_log(e: &Basic) -> bool {
    e.is_function(Function::Log)
}

fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}

/// `(c, a)` with `term == c*log(a)` and `c` free of `x` (`_logarithm_of`).
fn logarithm_of(term: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    if is_log(term) {
        return Ok(Some((Basic::one(), term.args()[0].clone())));
    }
    if !term.is_mul() || term.args().iter().filter(|f| is_log(f)).count() != 1 {
        return Ok(None);
    }
    let mut argument: Option<Basic> = None;
    let mut others: Vec<Basic> = Vec::new();
    for factor in term.args() {
        if is_log(factor) {
            argument = Some(factor.args()[0].clone());
        } else {
            others.push(factor.clone());
        }
    }
    let coefficient: Basic = mul(&others)?;
    if coefficient.has(x) {
        return Ok(None);
    }
    Ok(argument.map(|a| (coefficient, a)))
}

/// `p/q` when `q` divides the polynomial `p` in `x`
/// (`_polynomial_quotient`).
fn polynomial_quotient(p: &Basic, q: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let quotient: Basic = cancel(&div(p, q)?)?;
    let (numerator, denominator) = fraction(&quotient)?;
    if denominator.has(x) || !is_polynomial(&numerator, std::slice::from_ref(x)) {
        return Ok(None);
    }
    Ok(Some(quotient))
}

/// `term` and the logarithm `candidate` of the rational part joined into
/// logarithms without the denominator of `term`, or `None` (`_joined`).
///
/// `c*log(N/d)` changes its imaginary part by `c*I*pi` where `d` changes
/// sign and `N = u + v*w` does not, and `c*log(d*r)` of the rational part
/// where `d*r` does: the two jumps need not cancel although the integrand is
/// continuous there. `c*log(N/d) + c*log(d*r)` is `c*log(N) + c*log(r)` and
/// `c*log(N/d) - c*log(d*r)` is `-c*log(N') - c*log(r)` up to constants, with
/// `N' = u - v*w` and `N*N'/d**2` constant; `c*log(N/d) + c*log(p)` with `p`
/// dividing `d` is `c*log(N/(d/p))`.
fn joined(term: &LogarithmTerm, candidate: &Basic, x: &Basic) -> PolyResult<Option<(LogarithmTerm, Basic)>> {
    let Some((c, argument)) = logarithm_of(candidate, x)? else {
        return Ok(None);
    };
    if !argument.has(x) || !is_polynomial(&argument, std::slice::from_ref(x)) {
        return Ok(None);
    }
    let left = |rest: &Basic| -> R {
        if rest.has(x) {
            mul(&[c.clone(), log(rest)?])
        } else {
            Ok(Basic::zero())
        }
    };
    let ratio: Basic = cancel(&div(&c, &term.coefficient)?)?;
    if ratio == Basic::one() {
        if let Some(rest) = polynomial_quotient(&argument, &term.denominator, x)? {
            return Ok(Some((term.with(&c, term.v.clone(), Basic::one()), left(&rest)?)));
        }
        if let Some(remaining) = polynomial_quotient(&term.denominator, &argument, x)? {
            return Ok(Some((term.with(&c, term.v.clone(), remaining), Basic::zero())));
        }
        return Ok(None);
    }
    if ratio == int(-1) {
        let Some(rest) = polynomial_quotient(&argument, &term.denominator, x)? else {
            return Ok(None);
        };
        let difference: Basic = expand(&(ex(&term.u).pow(2) - ex(&term.v).pow(2) * ex(&term.w).pow(2)).get()?)?;
        let norm: Basic = cancel(&(ex(difference) / ex(&term.denominator).pow(2)).get()?)?;
        if norm.has(x) || norm == Basic::zero() {
            return Ok(None);
        }
        return Ok(Some((term.with(&c, neg(&term.v)?, Basic::one()), left(&rest)?)));
    }
    Ok(None)
}

/// The integral `rational` of the rational part and the logarithms `logs`
/// of the algebraic part, a logarithm with a denominator joined with the
/// logarithm of the rational part which compensates it ([`joined`]), so that
/// the sum jumps only where the integrand does; the logarithms of the
/// rational part left over are in the expression (`_joined_logarithms`).
fn joined_logarithms(rational: &Basic, logs: &[LogarithmTerm], x: &Basic) -> PolyResult<(Basic, Vec<LogarithmTerm>)> {
    let mut terms: Vec<Basic> = crate::core::expr::terms_of(rational);
    let mut found_terms: Vec<LogarithmTerm> = Vec::new();
    let mut changed: bool = false;
    for term in logs {
        let mut found: Option<LogarithmTerm> = None;
        if term.denominator.has(x) {
            for candidate in terms.iter_mut() {
                if let Some((logarithm, rest)) = joined(term, candidate, x)? {
                    *candidate = rest;
                    changed = true;
                    found = Some(logarithm);
                    break;
                }
            }
        }
        found_terms.push(found.unwrap_or_else(|| term.clone()));
    }
    let rational: Basic = if changed { add(&terms)? } else { rational.clone() };
    Ok((rational, found_terms))
}

/// What the integration of `A + B sqrt(P)` found (`_Result`): the
/// rational part, the terms `S w/T` of the Hermite reduction, the
/// logarithms, the remainder not integrated, and whether it is proved not
/// elementary (`None` when undecided).
#[derive(Debug, Clone)]
pub struct IntegrationResult {
    pub x: Basic,
    pub p: Basic,
    pub d: Basic,
    pub q: Basic,
    pub rational_part: Basic,
    pub rational_logs: Basic,
    pub terms: Vec<(Basic, Basic)>,
    pub logs: Vec<LogarithmTerm>,
    pub remainder: Pair,
    pub nonelementary: Option<bool>,
    pub generators: Vec<Basic>,
}

impl IntegrationResult {
    pub fn w(&self) -> R {
        div(&sqrt(&self.p)?, &self.d)
    }

    pub fn exact_part(&self) -> R {
        self.exact_with(&self.rational_part)
    }

    /// `rational + sum(S*w/T)`.
    fn exact_with(&self, rational: &Basic) -> R {
        let w: Basic = self.w()?;
        let mut parts: Vec<Basic> = vec![rational.clone()];
        for (s, t) in &self.terms {
            parts.push(div(&mul(&[s.clone(), w.clone()])?, t)?);
        }
        add(&parts)
    }

    pub fn elementary(&self) -> R {
        let (rational, logs) = joined_logarithms(&self.rational_part, &self.logs, &self.x)?;
        let mut parts: Vec<Basic> = vec![self.exact_with(&rational)?, self.rational_logs.clone()];
        for term in &logs {
            parts.push(term.expr()?);
        }
        add(&parts)
    }

    pub fn remainder_expr(&self) -> R {
        add(&[
            self.remainder.a0.clone(),
            div(
                &mul(&[
                    cancel(&mul(&[self.remainder.a1.clone(), self.q.clone()])?)?,
                    self.d.clone(),
                ])?,
                &sqrt(&self.p)?,
            )?,
        ])
    }
}

pub(crate) fn ratint_expr(f: &Basic, x: &Basic) -> R {
    let symbol: Basic = Symbol::new("t", &[]).0;
    let integrand = crate::integrals::risch::rationaltools::Integrand::of(f)?;
    crate::integrals::risch::rationaltools::ratint(&integrand, x, &symbol, None)
}

/// The integral of `A + B sqrt(P)`, `None` when the integrand is not one
/// (`_integrate`).
pub fn integrate(f: &Basic, x: &Basic, logarithms: bool) -> PolyResult<Option<IntegrationResult>> {
    let Some(parsed) = parse(f, x)? else {
        return Ok(None);
    };
    let (an, ad) = fraction(&parsed.a)?;
    let (bn, bd) = fraction(&parsed.b)?;
    let exprs: Vec<Basic> = vec![parsed.base.clone(), an, ad, bn, bd];
    let (parameters, is_gaussian, constants) = constant_kind(&exprs, x)?;
    let result: IntegrationResult = if constants {
        integrate_over(&expressions(), &parsed, x, logarithms)?
    } else if is_gaussian {
        let g: NumberField = gaussian()?;
        if !parameters.is_empty() {
            integrate_over(&algebraic_parametric(&g, &parameters), &parsed, x, logarithms)?
        } else {
            integrate_over(&algebraic(&g), &parsed, x, logarithms)?
        }
    } else if !parameters.is_empty() {
        integrate_over(&parametric(&parameters), &parsed, x, logarithms)?
    } else {
        integrate_over(&rationals(), &parsed, x, logarithms)?
    };
    Ok(Some(result))
}

/// The integration over the field of the constants (`_integrate_over`).
fn integrate_over<D: Domain>(
    f: &Field<D>,
    parsed: &Parsed,
    x: &Basic,
    logarithms: bool,
) -> PolyResult<IntegrationResult> {
    let xs: Symbol = Symbol(x.clone());
    let radical: Radical<D> = Radical::new(f, x, f.from_expr(&parsed.base, x)?, &parsed.a, &parsed.b)?;
    let q: &DensePoly<D> = &radical.q;
    let a: &Basic = &radical.a;
    let (numerator, denominator) = fraction(&cancel(a)?)?;
    let (rational_part, rational_logs): (Basic, Basic) = if *a == Basic::zero() {
        (Basic::zero(), Basic::zero())
    } else if logarithms {
        (ratint_expr(a, x)?, Basic::zero())
    } else {
        let (p, qq) = (f.from_expr(&numerator, x)?, f.from_expr(&denominator, x)?);
        let (quotient, rest) = p.div(&qq)?;
        let (part, logs) =
            crate::integrals::risch::rationaltools::ratint_ratpart(&f.poly_expr(&rest)?, &f.poly_expr(&qq)?, x)?;
        (add(&[part, f.poly_expr(&quotient.integrate(1)?)?])?, logs)
    };
    if q.degree() == 0 {
        let constant: Basic = sqrt(&radical.q_expr)?;
        let g: Basic = mul(&[radical.b.clone(), radical.d_expr.clone(), constant.clone()])?;
        let extra: Basic = if logarithms { ratint_expr(&g, x)? } else { Basic::zero() };
        // (w/sqrt(c) = sqrt(P)/(d*sqrt(c)), +1 or -1 on each component and constant there for complex x
        // too; sign(d), the same for real x, made -sign(x)/x the antiderivative of 1/(x*sqrt(x**2)), wrong
        // off the real line: sympy/sympy#30236)
        let orientation: Basic = if radical.d.degree() >= 1 {
            div(
                &sqrt(&radical.p_expr)?,
                &mul(&[radical.d_expr.clone(), constant.clone()])?,
            )?
        } else {
            Basic::one()
        };
        let a0: Basic = if logarithms {
            Basic::zero()
        } else {
            mul(&[g, orientation.clone()])?
        };
        let remainder: Pair = Pair::new(a0, Basic::zero(), &radical.q_expr, x);
        return Ok(IntegrationResult {
            x: x.clone(),
            p: radical.p_expr.clone(),
            d: radical.d_expr.clone(),
            q: radical.q_expr.clone(),
            rational_part: add(&[rational_part, mul(&[orientation, extra])?])?,
            rational_logs,
            terms: Vec::new(),
            logs: Vec::new(),
            remainder,
            nonelementary: Some(false),
            generators: Vec::new(),
        });
    }
    let (m, d) = radical.algebraic_numerator()?;
    let reduction: Reduction<D> = hermite(&m, &d, q, &xs)?;
    let mut terms: Vec<(Basic, Basic)> = Vec::new();
    for (s, t) in &reduction.terms {
        terms.push((f.poly_expr(s)?, f.poly_expr(t)?));
    }
    let q_expr: Basic = radical.q_expr.clone();
    let remainder: Pair = Pair::new(
        Basic::zero(),
        cancel(&div(
            &f.poly_expr(&reduction.r)?,
            &mul(&[f.poly_expr(&reduction.d)?, q_expr.clone()])?,
        )?)?,
        &q_expr,
        x,
    );
    let half: isize = q.degree() / 2;
    let done = |terms: Vec<(Basic, Basic)>,
                logs: Vec<LogarithmTerm>,
                remainder: Pair,
                verdict: Option<bool>,
                generators: Vec<Basic>| {
        IntegrationResult {
            x: x.clone(),
            p: radical.p_expr.clone(),
            d: radical.d_expr.clone(),
            q: q_expr.clone(),
            rational_part: rational_part.clone(),
            rational_logs: rational_logs.clone(),
            terms,
            logs,
            remainder,
            nonelementary: verdict,
            generators,
        }
    };
    if reduction.polynomial.degree() >= half && half >= 1 {
        return Ok(done(terms, Vec::new(), remainder, Some(true), Vec::new()));
    }
    if !logarithms || reduction.r.is_zero() {
        let verdict: Option<bool> = if reduction.r.is_zero() { Some(false) } else { None };
        return Ok(done(terms, Vec::new(), remainder, verdict, Vec::new()));
    }
    let w: Basic = radical.w()?;
    let (mut logs, mut remainder, mut verdict, generators) = logarithmic_part(f, &reduction, q, x, remainder, &w)?;
    if verdict.is_none() && f.rationals && !remainder.is_zero() {
        // undecided: the remainder as the differential of index two on
        // w**2 == Q, where the torsion of the residue divisors is decided by
        // their reductions modulo primes (logarithms_index_n)
        let q_rational: QPoly = rationals().poly(q)?;
        let found = crate::timeout::attempt_within(Some(FIELD_SECONDS * 15.0), || {
            square_root_as_index_two(&remainder, &q_rational, x, &w)
        })?;
        match found {
            Some((Some(value), _)) => {
                logs.push(LogarithmTerm::expression(value, &w));
                remainder = Pair::new(Basic::zero(), Basic::zero(), &q_expr, x);
                verdict = Some(false);
            }
            Some((None, Some(true))) => verdict = Some(true),
            _ => {}
        }
    }
    Ok(done(terms, logs, remainder, verdict, generators))
}

/// The logarithmic part of the reduced differential `a1*w dx` (`remainder`,
/// simple poles at the finite points, `w**2 == Q` squarefree over the
/// rationals) by the algorithm of the roots of index `n` with `n = 2`
/// ([`logarithms_index_n`]): over a basis of the span of the residues over the
/// rationals, each divisor `D_j` is proved torsion or not by its reductions
/// modulo primes of the field of the residues (their orders, found by the
/// linear algebra or by the arithmetic of the divisor classes over `GF(p)`,
/// are those of `D_j` when it is torsion: Katz), without the bound of twelve
/// multiples of the square-root path. `(logs, Some(false))` with the
/// logarithms in `w`, `(None, Some(true))` when the integral is proved not
/// elementary, `(None, None)` when it stays undecided
/// (`_square_root_as_index_two`).
fn square_root_as_index_two(
    remainder: &Pair,
    q: &QPoly,
    x: &Basic,
    w: &Basic,
) -> PolyResult<(Option<Basic>, Option<bool>)> {
    let Some((terms, m, d)) = hermite_index_n(&remainder.a1, q, 2, 1, x, &rationals())? else {
        // a pole of order two or more at infinity which no function of the
        // curve removes (Trager)
        return Ok((None, Some(true)));
    };
    let q_expr: Basic = q.to_expr()?;
    let y: Basic = sqrt(&q_expr)?;
    let mut parts: Vec<Basic> = Vec::new();
    for (s, t) in &terms {
        parts.push(mul(&[div(&s.to_expr()?, &t.to_expr()?)?, y.clone()])?);
    }
    let exact: Basic = add(&parts)?;
    let found: Basic = if m.is_zero() {
        exact
    } else {
        let (logs, verdict) = logarithms_index_n(&m, &d, q, 2, 1, x)?;
        let Some(logs) = logs else {
            return Ok((None, verdict));
        };
        add(&[exact, logs])?
    };
    Ok((Some(in_the_radical(&found, &q_expr, w)?), Some(false)))
}

/// `e` with the powers `Q**(j/2)` written in `w`, `w**2 == Q` (`Q**(j/2) =
/// Q**((j - 1)/2)*w` for odd `j`) (`_in_the_radical`).
fn in_the_radical(e: &Basic, q: &Basic, w: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in pows(e) {
        if node.args()[0] == *q && half_integer(&node) {
            let whole: Rat = exponent(&node)? - crate::numbers::rat(1, 2);
            let value: Basic = mul(&[pw(q, &Basic::from_rational(whole))?, w.clone()])?;
            rule.push((node, value));
        }
    }
    replaced(e, &rule)
}

/// The logarithms, the remainder, the verdict and the generators of the
/// residues when undecided (`_Logs`).
pub type Logs = (Vec<LogarithmTerm>, Pair, Option<bool>, Vec<Basic>);

/// The logarithmic terms of the classes of residues whose divisors are
/// torsion, the remainder `h - sum(dlog)`, the decision, and the residues
/// algebraic over the parameters when they left it undecided
/// (`_logarithmic_part`).
///
/// Over the rationals, the residues of the irreducible factors of the residue
/// polynomial which `logsums::written_explicitly` does not write explicitly
/// (degree three or more, by default) are summed over ([`sums_over_roots`]);
/// the others are written with their closed forms.
fn logarithmic_part<D: Domain>(
    f: &Field<D>,
    reduction: &Reduction<D>,
    q: &DensePoly<D>,
    x: &Basic,
    remainder: Pair,
    w: &Basic,
) -> PolyResult<Logs> {
    let (r, d) = (&reduction.r, &reduction.d);
    let z: Basic = fresh("z", false, false);
    let mut big_r: DensePoly<D> = residue_polynomial(r, d, q, &z)?;
    let mut remainder: Pair = remainder;
    let mut sums: Vec<LogarithmTerm> = Vec::new();
    let mut sums_undecided: bool = false;
    if f.rationals && logsums::rootsum_choice() != Some(false) {
        let field: Field<Rationals> = rationals();
        let found = sums_over_roots(
            &field.poly(&big_r)?,
            &field.poly(r)?,
            &field.poly(d)?,
            &field.poly(q)?,
            x,
            w,
            &remainder.q,
        )?;
        if let Some((explicit, terms, contribution, undecided)) = found {
            big_r = f.poly(&explicit)?;
            sums = terms;
            sums_undecided = undecided;
            remainder = remainder.sub(&contribution)?;
        }
    }
    let (mut logs, remainder, mut decision, generators) = if f.rationals {
        // the closed forms of the residues can be slow (fields of degree 12
        // from nested radicals, expressions expanded in their generator):
        // beyond the budget the integral is left undecided here, and decided
        // by the reductions of the divisors over the splitting field of the
        // residues (square_root_as_index_two)
        let closed = crate::timeout::attempt_within(Some(FIELD_SECONDS * 5.0), || {
            explicit_logarithms(f, reduction, q, x, remainder.clone(), w, &big_r, &z)
        })?;
        closed.unwrap_or_else(|| (Vec::new(), remainder, None, Vec::new()))
    } else {
        explicit_logarithms(f, reduction, q, x, remainder, w, &big_r, &z)?
    };
    if f.rationals && logs.iter().any(has_imaginary_unit) {
        logs = real_logarithms_of(logs, &rationals().poly(q)?, w, x)?;
    }
    if sums_undecided && decision == Some(true) {
        // a class of the sums without a function found: not a proof
        decision = None;
    }
    sums.extend(logs);
    Ok((sums, remainder, decision, generators))
}

/// Whether `I` appears in the parts of the logarithm.
fn has_imaginary_unit(term: &LogarithmTerm) -> bool {
    let i: Basic = Basic::imaginary_unit();
    [&term.coefficient, &term.u, &term.v, &term.denominator]
        .iter()
        .any(|part| part.has(&i))
}

/// Whether a real or an imaginary part was not separated in `e` (`I`, `re`,
/// `im` left).
fn has_complex_parts(e: &Basic) -> bool {
    e.has(&Basic::imaginary_unit())
        || e.preorder()
            .iter()
            .any(|n| matches!(n.head(), Head::Function(Function::Re | Function::Im)))
}

/// The real and imaginary parts of `e` (`Expr.as_real_imag`).
fn real_imag(e: &Basic) -> PolyResult<(Basic, Basic)> {
    Ok(crate::functions::elementary::complexes::as_real_imag(e, true, None)?
        .unwrap_or_else(|| (e.clone(), Basic::zero())))
}

/// The explicit part of the residue polynomial, the sums over the roots of
/// the other factors, the sum of their logarithmic derivatives and whether a
/// class was left undecided (`_Sums`).
type Sums = (QPoly, Vec<LogarithmTerm>, Pair, bool);

/// The natural number whose `k`-th power is `p >= 0`, or `None`
/// (`_integer_root`).
fn integer_root(p: &Int, k: usize) -> Option<Int> {
    let (mut low, mut high): (Int, Int) = (Int::ZERO, Int::ONE);
    while high.pow(k) <= *p {
        high *= Int::from(2);
    }
    while low < &high - Int::ONE {
        let middle: Int = (&low + &high) / Int::from(2);
        if middle.pow(k) <= *p {
            low = middle;
        } else {
            high = middle;
        }
    }
    if low.pow(k) == *p {
        Some(low)
    } else {
        None
    }
}

/// The logarithms `logs` of a real integrand (rational coefficients) with
/// those which have `I` replaced by their real part where `x` and `w` are
/// real (`Q > 0`), written with real logarithms and arctangents: `c*log(N/d)`
/// with `c = c_r + I*c_i`, `N = u + v*w = N_r + I*N_i` and `d = d_r + I*d_i`
/// gives `c_r*(log(N_r**2 + N_i**2) - log(d_r**2 + d_i**2))/2 -
/// c_i*(atan(N_i/N_r) - atan(d_i/d_r))` (the arguments up to piecewise
/// constants, an arctangent turned over where its denominator vanishes inside
/// the real domain, [`continuous_arctangent`]); the logarithms of the moduli
/// are split into the factors of `N_r**2 + N_i**2` reduced modulo `w**2 == Q`
/// ([`log_of_factors`]). The real part is an antiderivative: the derivative of
/// the logarithmic part is real where the integrand is (that of the other
/// terms is: sums over conjugate roots, real logarithms), so its imaginary
/// part is locally constant, and the derivatives, algebraic functions of `x`
/// and `w`, agree everywhere once they agree on an interval. The terms are
/// left as they are when `Q` is negative on the real line (no interval where
/// `w` is real) or a real and an imaginary part are not separated
/// (`_real_logarithms_of`).
///
/// The bug: the logarithmic part of `(2*x**2 + 1)/((x**2 + 1)*sqrt(x**4 +
/// x**2 + 1))` was `-I*log((-I*x + sqrt(x**4 + x**2 + 1))/(x**2 + 1))/2`, real
/// for real `x` but written with `I`; now `-atan(x/sqrt(x**4 + x**2 + 1))/2`.
fn real_logarithms_of(logs: Vec<LogarithmTerm>, q: &QPoly, w: &Basic, x: &Basic) -> PolyResult<Vec<LogarithmTerm>> {
    if !(q.LC() > Rat::ZERO || q.count_real_roots(None, None) > 0) {
        return Ok(logs);
    }
    let big_x: Basic = fresh("x", true, false);
    let big_w: Basic = fresh("w", true, false);
    let to_x: Vec<(Basic, Basic)> = vec![(x.clone(), big_x.clone())];
    let q_x: Basic = replaced(&rationals().poly_expr(q)?, &to_x)?;
    let back: Vec<(Basic, Basic)> = vec![(big_x.clone(), x.clone()), (big_w.clone(), w.clone())];
    let parts_of = |e: &Basic| -> PolyResult<(Basic, Basic)> { real_imag(&expand(&replaced(e, &to_x)?)?) };
    let modulus =
        |r: &Basic, i: &Basic| -> R { log_of_factors(&(ex(r).pow(2) + ex(i).pow(2)).get()?, &big_x, &big_w, 2, &q_x) };
    let mut kept: Vec<LogarithmTerm> = Vec::new();
    let mut total: Basic = Basic::zero();
    for term in &logs {
        if !has_imaginary_unit(term) {
            kept.push(term.clone());
            continue;
        }
        let (c_r, c_i) = real_imag(&term.coefficient)?;
        let (u_r, u_i) = parts_of(&term.u)?;
        let (v_r, v_i) = parts_of(&term.v)?;
        let (d_r, d_i) = parts_of(&term.denominator)?;
        let n_r: Basic = expand(&(ex(u_r) + ex(v_r) * &big_w).get()?)?;
        let n_i: Basic = expand(&(ex(u_i) + ex(v_i) * &big_w).get()?)?;
        if [&c_r, &c_i, &n_r, &n_i, &d_r, &d_i]
            .iter()
            .any(|part| has_complex_parts(part))
        {
            return Ok(logs);
        }
        let mut contribution: Basic = Basic::zero();
        if c_r != Basic::zero() {
            let difference: Basic = sub(&modulus(&n_r, &n_i)?, &modulus(&d_r, &d_i)?)?;
            contribution = (ex(contribution) + ex(c_r) * difference / 2).get()?;
        }
        if c_i != Basic::zero() {
            for (numerator, denominator, sign) in [(&n_i, &n_r, -1), (&d_i, &d_r, 1)] {
                // (denominator zero, a purely imaginary factor: its argument is constant)
                if *numerator != Basic::zero() && *denominator != Basic::zero() {
                    let angle: Basic = continuous_arctangent(numerator, denominator, &big_x, &big_w, 2, &q_x)?;
                    contribution = (ex(contribution) + ex(sign) * &c_i * angle).get()?;
                }
            }
        }
        let mut parts: Vec<Basic> = vec![total];
        for part in crate::core::expr::terms_of(&contribution) {
            parts.push(crate::core::function::expand_mul(&part, false)?);
        }
        total = add(&parts)?;
    }
    if total == Basic::zero() {
        return Ok(kept);
    }
    kept.push(LogarithmTerm::expression(replaced(&total, &back)?, w));
    Ok(kept)
}

/// The rationals `q` with `q**k == c` (`_rational_roots_of`).
fn rational_roots_of(c: &Rat, k: usize) -> Vec<Rat> {
    if c.is_zero() {
        return vec![Rat::ZERO];
    }
    let a: Option<Int> = integer_root(&crate::numbers::abs(&crate::numbers::numer(c)), k);
    let b: Option<Int> = integer_root(&crate::numbers::denom(c), k);
    let (Some(a), Some(b)) = (a, b) else {
        return Vec::new();
    };
    let root: Rat = crate::numbers::rat_from_parts(a, b);
    let candidates: Vec<Rat> = if k % 2 == 0 {
        vec![root.clone(), -root]
    } else if *c > Rat::ZERO {
        vec![root]
    } else {
        vec![-root]
    };
    candidates.into_iter().filter(|q| rat_power(q, k) == *c).collect()
}

/// `q**k` of a rational.
fn rat_power(q: &Rat, k: usize) -> Rat {
    crate::numbers::rat_from_parts(crate::numbers::numer(q).pow(k), crate::numbers::denom(q).pow(k))
}

/// The rational `q` with `T(z) == q**d*S(z/q)` (the roots of `T` are `q`
/// times those of `S`), both monic of degree `d`, or `None` (`_ratio_of`).
fn ratio_of(t: &QPoly, s: &QPoly) -> Option<Rat> {
    if t.degree() != s.degree() {
        return None;
    }
    let (t, s) = (&t.rep, &s.rep);
    for i in 1..s.len() {
        if !s[i].is_zero() && !t[i].is_zero() {
            return rational_roots_of(&(&t[i] / &s[i]), i)
                .into_iter()
                .find(|q| (0..s.len()).all(|j| t[j] == &s[j] * rat_power(q, j)));
        }
        if !s[i].is_zero() || !t[i].is_zero() {
            return None;
        }
    }
    None
}

/// The classes of the residues which are summed over: for each irreducible
/// factor `T` of the residue polynomial `R` which is not written explicitly,
/// the logarithmic term `RootSum(T, Lambda(t, t/(kappa*n)*log((u +
/// v*w)/G**n)))`, `u`, `v` and `G` polynomials in `x` over `QQ(t) = QQ[t]/(T)`
/// (`_sums_over_roots`).
///
/// The class of a generic root `alpha` of `T` is that of [`ResidueClass`]: the
/// points of residue `q*alpha` and their conjugates `(a, -w_a)` of residue
/// `-q*alpha`, for the rationals `q` for which `q*alpha` is a residue (the
/// roots of another factor `q**d*T(z/q)`, whose own sum is left out), `G` the
/// polynomial of their abscissae over `QQ(alpha)`; its divisor `Delta(alpha)`
/// has degree zero, and the function of divisor `n*Delta(alpha)` found by
/// [`function_with_divisor`] over `QQ(alpha)` gives the term of every
/// conjugate of `alpha` at once, its conjugates being those of `alpha` (the
/// integrand has rational coefficients). An even `T` has `-alpha` among its
/// roots, of the same class, so that the sum counts each class twice: `kappa =
/// 2`, `1` otherwise. `None` when every factor is written explicitly.
///
/// The multiples of the divisor tried are the divisors of a proved bound on
/// the order of the torsion of the Jacobian over `QQ(alpha)`
/// ([`square_root_torsion_bound`]); when none is principal and `alpha` is
/// outside the span over the rationals of the other residues
/// ([`isolated_root`]), the class is proved not torsion and its part is left
/// in the remainder (the integral is not elementary); otherwise a class
/// without a function found leaves the question undecided.
fn sums_over_roots(
    big_r: &QPoly,
    r: &QPoly,
    d: &QPoly,
    q: &QPoly,
    x: &Basic,
    w: &Basic,
    q_expr: &Basic,
) -> PolyResult<Option<Sums>> {
    let choice: Option<bool> = logsums::rootsum_choice();
    let xs: Symbol = Symbol(x.clone());
    let (_, factors) = big_r.factor_list()?;
    let mut explicit: QPoly = one_like(big_r);
    let mut summed: Vec<QPoly> = Vec::new();
    for (factor, k) in &factors {
        let monic: QPoly = factor.monic()?;
        if logsums::written_explicitly(&monic.rep, choice) {
            explicit = explicit.mul(&monic.pow(*k))?;
        } else {
            summed.push(monic);
        }
    }
    if summed.is_empty() {
        return Ok(None);
    }
    let mut groups: Vec<(QPoly, Vec<Rat>)> = Vec::new();
    for t_ in summed {
        let mut placed: bool = false;
        for (s, ratios) in groups.iter_mut() {
            if let Some(ratio) = ratio_of(&t_, s) {
                let size: Rat = if ratio < Rat::ZERO { -ratio } else { ratio };
                if !ratios.contains(&size) {
                    ratios.push(size);
                }
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push((t_, vec![Rat::ONE]));
        }
    }
    let t: Basic = Dummy::new("t", &[]).0;
    let mut terms: Vec<LogarithmTerm> = Vec::new();
    let mut contribution: Pair = Pair::new(Basic::zero(), Basic::zero(), q_expr, x);
    let mut undecided: bool = false;
    for (t_, ratios) in &groups {
        let l: AlgebraicField = logsums::root_field(&t_.rep, &t)?;
        let alpha: Number = l.alpha();
        let (d_l, r_l, q_l) = (logsums::lifted(d, &l), logsums::lifted(r, &l), logsums::lifted(q, &l));
        let dd: KPoly = d_l.diff(1);
        let mut finite: Vec<(Rat, KPoly, KPoly)> = Vec::new();
        for ratio in ratios {
            let residue: Number = l.mul(&l.from_rational(ratio), &alpha);
            let g: KPoly = d_l.gcd(
                &r_l.mul(&r_l)?
                    .sub(&dd.pow(2).mul(&q_l)?.mul_ground(&l.mul(&residue, &residue)))?,
            )?;
            if g.degree() == 0 {
                return Ok(None);
            }
            let w_: KPoly = r_l.mul(&inverse(&dd.mul_ground(&residue), &g)?)?.rem(&g)?;
            finite.push((ratio.clone(), g.monic()?, w_));
        }
        let cls: ResidueClass<AlgebraicField> = ResidueClass {
            rho: t.clone(),
            finite,
            q_infinity: Rat::ZERO,
        };
        let n0: i64 = i64::try_from(cls.denominator()).unwrap_or(i64::MAX);
        let mut found: Option<(KPoly, KPoly)> = None;
        let mut n: i64 = n0;
        // the multiples k of the integral divisor D0 = cls.denominator*Delta(alpha)
        // tried: 1, then the divisors of a proved bound B on the order of the
        // torsion of the Jacobian over QQ(alpha) (from its reductions at primes
        // of any residue degree: square_root_torsion_bound), those up to
        // LARGEST_TORSION_ORDER when B is larger (then not a proof), 2, ..., 12
        // when no bound is found
        let mut bound: Option<Int> = None;
        let mut multiples: Vec<i64> = vec![1];
        let mut position: usize = 0;
        while position < multiples.len() {
            let k: i64 = multiples[position];
            position += 1;
            n = k * n0;
            found = function_with_divisor(&cls, n, &q_l, None, &xs)?;
            if found.is_some() {
                break;
            }
            if position == 1 {
                bound = square_root_torsion_bound(&q.rep, Some(&t_.rep))?;
                match &bound {
                    None => multiples.extend(2..=TORSION_BOUND),
                    Some(bound) => multiples.extend(
                        torsion_divisors(bound)
                            .iter()
                            .filter_map(|k| i64::try_from(k).ok())
                            .filter(|k| *k <= LARGEST_TORSION_ORDER),
                    ),
                }
            }
        }
        let Some((u, v)) = found else {
            // No multiple k | B of D0 is principal over QQ(alpha), nor then over
            // the algebraic closure (Hilbert 90: D0 is defined over QQ(alpha)), so
            // D0 is not torsion: the order of a torsion point of J(QQ(alpha))
            // divides B (good reduction at the primes used, and the reduction
            // injective on the torsion prime to p: curves_torsion::torsion_bound).
            // When alpha is outside the span over the rationals of the other
            // residues (isolated_root; the residues are the roots of R and, for an
            // even degree of Q, at the two places at infinity opposite rational
            // multiples of sqrt(lc(Q)): at a ramified place the residue is its own
            // opposite, zero), the linear form "coordinate of alpha" on the span of
            // the residues gives Delta(alpha) as one of Trager's divisors, which
            // must be torsion if the integral is elementary (Liouville: h = v' +
            // sum c_i u_i'/u_i, the residues sum c_i ord_P(u_i)): not elementary.
            // The part of the class stays in the remainder, which the explicit
            // logarithms then leave nonzero: the verdict true. Otherwise undecided.
            let mut residues: Vec<Vec<Rat>> = factors.iter().map(|(f, _)| f.rep.clone()).collect();
            if q.degree() % 2 == 0 {
                residues.push(vec![Rat::ONE, Rat::ZERO, -q.LC()]);
            }
            let proved: bool = match &bound {
                Some(bound) if *bound <= Int::from(LARGEST_TORSION_ORDER) => isolated_root(&t_.rep, &residues)?,
                _ => false,
            };
            if !proved {
                undecided = true;
            }
            continue;
        };
        let scaled: Vec<KPoly> = logsums::smallest_scaling(vec![u, v], &l)?;
        let (u, v) = (&scaled[0], &scaled[1]);
        let mut denominator: KPoly = one_like(&q_l);
        for (ratio, g, _) in &cls.finite {
            let e: i64 = (i64::try_from(crate::numbers::numer(ratio)).unwrap_or(0) * n)
                .div_euclid(i64::try_from(crate::numbers::denom(ratio)).unwrap_or(1));
            denominator = denominator.mul(&g.pow(e as usize))?;
        }
        let kappa: i64 = if t_.rep.iter().skip(1).step_by(2).all(|c| c.is_zero()) {
            2
        } else {
            1
        };
        let argument: Basic = ((ex(logsums::poly_expr(u, &t)?) + ex(logsums::poly_expr(v, &t)?) * w)
            / logsums::poly_expr(&denominator, &t)?)
        .get()?;
        terms.push(LogarithmTerm::expression(
            logsums::logarithm_sum(&t_.rep, &t, &crate::numbers::rat(1, kappa * n), &argument)?,
            w,
        ));
        // the sum of the logarithmic derivatives: d log((u + v w)/G**n) =
        // (2 Q (u v' - u' v) + u v Q')/(2 Q (u**2 - v**2 Q)) w, its norm
        // being a constant times G**(2 n)
        let a: KPoly = u
            .mul(&v.diff(1))?
            .sub(&u.diff(1).mul(v)?)?
            .mul(&q_l.mul_ground(&l.from_int(2)))?
            .add(&u.mul(v)?.mul(&q_l.diff(1))?)?
            .mul_ground(&alpha);
        let (numerator, norm_) = logsums::trace_of_fraction(&a, &u.mul(u)?.sub(&v.mul(v)?.mul(&q_l)?)?, &l)?;
        let a1: Basic = cancel(&(ex(numerator.to_expr()?) / (ex(norm_.to_expr()?) * q_expr * (2 * kappa * n))).get()?)?;
        contribution = Pair::new(Basic::zero(), cancel(&add(&[contribution.a1, a1])?)?, q_expr, x);
    }
    Ok(Some((explicit, terms, contribution, undecided)))
}

/// The logarithmic terms of the residues which are the roots of `R` written
/// in closed form (and of the residue at infinity): the residues and the
/// field they generate, then [`logarithms_in`] (`_explicit_logarithms`).
fn explicit_logarithms<D: Domain>(
    f: &Field<D>,
    reduction: &Reduction<D>,
    q: &DensePoly<D>,
    x: &Basic,
    remainder: Pair,
    w: &Basic,
    big_r: &DensePoly<D>,
    z: &Basic,
) -> PolyResult<Logs> {
    let Some(values) = residue_values(f, big_r, z)? else {
        return Ok((Vec::new(), remainder, None, Vec::new()));
    };
    let m: isize = q.degree() / 2;
    let mut infinity: Option<Basic> = None;
    let mut s_value: Option<Basic> = None;
    if q.degree() % 2 == 0 {
        let s: Basic = denested(&sqrt(&f.expr(&q.LC())?)?)?;
        if reduction.polynomial.degree() == m - 1 {
            infinity = Some(div(&neg(&f.expr(&reduction.polynomial.LC())?)?, &s)?);
        }
        s_value = Some(s);
    }
    if values.is_empty() && infinity.is_none() {
        // no residue anywhere (or none left by the sums over the roots): the
        // remainder, with simple poles only and no residue, is a differential
        // of the first kind, whose integral is elementary only when it is
        // zero (its integral would be a function of the field without poles,
        // a constant)
        let verdict: bool = !remainder.is_zero();
        return Ok((Vec::new(), remainder, Some(verdict), Vec::new()));
    }
    let mut generators: Vec<Basic> = values.clone();
    if let Some(v) = &infinity {
        generators.push(v.clone());
    }
    if let Some(v) = &s_value {
        generators.push(v.clone());
    }
    let undecided: Logs = (
        Vec::new(),
        remainder.clone(),
        None,
        generators
            .iter()
            .filter(|v| !v.free_symbols().is_empty())
            .cloned()
            .collect(),
    );
    let numbers: Vec<Basic> = algebraic_atoms(&generators);
    let parameters: &[Basic] = &f.parameters;
    let input = LogInput {
        values: &values,
        infinity: infinity.as_ref(),
        s_value: s_value.as_ref(),
    };
    if numbers.is_empty() {
        if !parameters.is_empty() {
            return logarithms_in(
                &parametric(parameters),
                f,
                reduction,
                q,
                x,
                remainder,
                w,
                &input,
                undecided,
            );
        }
        return logarithms_in(&rationals(), f, reduction, q, x, remainder, w, &input, undecided);
    }
    let n: NumberField = match NumberField::new(&numbers, MAX_FIELD_DEGREE) {
        Ok(n) => n,
        Err(PolyError::Arithmetic(_)) => return Ok(undecided),
        Err(e) => return Err(e),
    };
    if !parameters.is_empty() {
        return logarithms_in(
            &algebraic_parametric(&n, parameters),
            f,
            reduction,
            q,
            x,
            remainder,
            w,
            &input,
            undecided,
        );
    }
    logarithms_in(&algebraic(&n), f, reduction, q, x, remainder, w, &input, undecided)
}

struct LogInput<'a> {
    values: &'a [Basic],
    infinity: Option<&'a Basic>,
    s_value: Option<&'a Basic>,
}

/// The logarithms over the field `L` of the residues (`_logarithms_in`).
fn logarithms_in<U: Domain, D: Domain>(
    l: &Field<U>,
    f: &Field<D>,
    reduction: &Reduction<D>,
    q0: &DensePoly<D>,
    x: &Basic,
    mut remainder: Pair,
    w: &Basic,
    input: &LogInput,
    undecided: Logs,
) -> PolyResult<Logs> {
    let converted = (|| -> PolyResult<(Vec<U::Elem>, Option<U::Elem>, Option<U::Elem>)> {
        let elements: Vec<U::Elem> = input.values.iter().map(|v| l.element(v)).collect::<PolyResult<_>>()?;
        let infinity: Option<U::Elem> = input.infinity.map(|v| l.element(v)).transpose()?;
        let s: Option<U::Elem> = input.s_value.map(|v| l.element(v)).transpose()?;
        Ok((elements, infinity, s))
    })();
    let (elements, infinity, s) = match caught(converted)? {
        Some(v) => v,
        None => return Ok(undecided),
    };
    let k: &U = &l.domain;
    let xs: Symbol = Symbol(x.clone());
    let (r, d, q) = (l.poly(&reduction.r)?, l.poly(&reduction.d)?, l.poly(q0)?);
    let Some(found_classes) = classes(&elements, infinity.as_ref(), l, &r, &d, &q)? else {
        return Ok((Vec::new(), remainder, None, Vec::new()));
    };
    let genus_one: bool = matches!(q.degree(), 3 | 4);
    let mut logs: Vec<LogarithmTerm> = Vec::new();
    let mut undecided_: bool = false;
    let q_expr: Basic = f.poly_expr(q0)?;
    for cls in &found_classes {
        let n0: i64 = i64::try_from(cls.denominator()).unwrap_or(i64::MAX);
        let mut n: i64 = n0;
        let mut found: Option<(DensePoly<U>, DensePoly<U>)> = None;
        for j in 1..=TORSION_BOUND {
            n = j * n0;
            found = function_with_divisor(cls, n, &q, s.as_ref(), &xs)?;
            if found.is_some() {
                break;
            }
        }
        let Some((mut u, mut v)) = found else {
            if !(genus_one && l.rationals) {
                undecided_ = true;
            }
            continue;
        };
        let mut rho: Basic = cls.rho.clone();
        if !v.is_zero() && crate::core::expr::is(&l.expr(&k.mul(&u.LC(), &v.LC()))?, Predicate::negative) == Some(true)
        {
            v = v.neg();
            rho = neg(&rho)?;
        }
        if crate::core::expr::is(&l.expr(&u.LC())?, Predicate::negative) == Some(true) {
            u = u.neg();
            v = v.neg();
        }
        let mut denominator: DensePoly<U> = one_like(&q);
        for (qq, g, _) in &cls.finite {
            let e: i64 = (i64::try_from(crate::numbers::numer(qq)).unwrap_or(0) * n)
                .div_euclid(i64::try_from(crate::numbers::denom(qq)).unwrap_or(1));
            denominator = denominator.mul(&g.pow(e as usize))?;
        }
        let (u_expr, v_expr, d_expr) = (l.poly_expr(&u)?, l.poly_expr(&v)?, l.poly_expr(&denominator)?);
        let scale: Basic = div(&rho, &int(n))?;
        logs.push(LogarithmTerm {
            coefficient: scale.clone(),
            u: u_expr.clone(),
            v: v_expr.clone(),
            w: w.clone(),
            denominator: d_expr.clone(),
            value: None,
        });
        let pair: Pair = Pair::new(div(&u_expr, &d_expr)?, div(&v_expr, &d_expr)?, &q_expr, x);
        remainder = remainder.sub(&pair.logarithmic_derivative()?.scaled(&scale)?)?;
    }
    if remainder.is_zero() {
        return Ok((logs, remainder, Some(false), Vec::new()));
    }
    let verdict: Option<bool> = if undecided_ { None } else { Some(true) };
    Ok((logs, remainder, verdict, Vec::new()))
}

// ---------------------------------------------------------------------
// the verification and the public functions

fn settings_timeout() -> Option<f64> {
    crate::settings::settings().timeout
}

/// Whether `e` is positive at `values` (`_positive_at`).
fn positive_at(e: &Basic, values: &[(Basic, Basic)]) -> PolyResult<bool> {
    let v: Basic = replaced(e, values)?;
    if let Some(q) = v.as_rational() {
        return Ok(*q > Rat::ZERO);
    }
    if !v.free_symbols().is_empty() {
        return Ok(crate::core::expr::is(&v, Predicate::positive) == Some(true));
    }
    let Some(found) = crate::numeric::reliable_value(&v, 30, &[]) else {
        return Ok(false);
    };
    let (re, im) = crate::core::evalf::parts(&found);
    Ok(im == crate::core::evalf::Real::ZERO && re > crate::core::evalf::Real::ZERO)
}

fn without_deltas(e: &Basic) -> R {
    crate::core::traversal::bottom_up(
        e,
        &|node: &Basic| {
            let delta: bool = matches!(node.head(), Head::Function(crate::core::basic::Function::DiracDelta));
            let sign_derivative: bool = matches!(node.head(), Head::Derivative)
                && matches!(
                    node.args()[0].head(),
                    Head::Function(crate::core::basic::Function::Sign)
                );
            Ok(if delta || sign_derivative {
                Basic::zero()
            } else {
                node.clone()
            })
        },
        false,
    )
}

/// Whether `F' = f` numerically at random points where the radicands are
/// positive (`_verified`).
pub fn verified(big_f: &Basic, f: &Basic, x: &Basic, p: &Basic) -> PolyResult<bool> {
    use crate::core::evalf::{parts, real_rat, Real};
    let derivative: Basic = without_deltas(&diff(big_f, x)?)?;
    let mut rng = crate::random::PyRandom::from_string(&f.to_string());
    let parameters: Vec<Basic> = symbols(f).into_iter().filter(|s| s != x).collect();
    let mut radicands: Vec<Basic> = vec![p.clone()];
    for node in pows(f) {
        if node.has(x) && half_integer(&node) {
            radicands.push(node.args()[0].clone());
        }
    }
    let mut checked: usize = 0;
    let tolerance: Real = real_rat(&(Rat::ONE / Rat::from(Int::from(10u8).pow(20))), 140);
    for _ in 0..40 {
        crate::timeout::check()?;
        let mut values: Vec<(Basic, Basic)> = Vec::new();
        for s in &parameters {
            values.push((
                s.clone(),
                Basic::from_rational(Rat::from_parts(
                    Int::from(rng.randint(-400, 400)),
                    dashu_int::UBig::from(100u8),
                )),
            ));
        }
        values.push((
            x.clone(),
            Basic::from_rational(Rat::from_parts(
                Int::from(rng.randint(-400, 400)),
                dashu_int::UBig::from(100u8),
            )),
        ));
        let step = (|| -> PolyResult<Option<(crate::core::evalf::Complex, crate::core::evalf::Complex)>> {
            for radicand in &radicands {
                if !positive_at(radicand, &values)? {
                    return Ok(None);
                }
            }
            let expected = crate::numeric::reliable_value(f, 30, &values);
            let found = crate::numeric::reliable_value(&derivative, 30, &values);
            Ok(match (expected, found) {
                (Some(e), Some(g)) => Some((e, g)),
                _ => None,
            })
        })();
        let Some(Some((e, g))) = caught(step)? else {
            continue;
        };
        let (er, ei) = parts(&e);
        let (gr, gi) = parts(&g);
        let (dr, di) = (&gr - &er, &gi - &ei);
        let magnitude: Real = {
            let m2: Real = &(&er * &er) + &(&ei * &ei);
            m2.sqrt()
        };
        let bound: Real = &tolerance * &(&Real::ONE + &magnitude);
        if &(&dr * &dr) + &(&di * &di) > &bound * &bound {
            return Ok(false);
        }
        checked += 1;
        if checked >= 4 {
            return Ok(true);
        }
    }
    Ok(checked > 0)
}

/// `(F, h)` with `f = F' + h`, `F` elementary and `h` the part not
/// integrated, verified (`trager_reduce`); `None` when the integrand is
/// none of those handled. The logarithms of the residues which are the roots
/// of an irreducible polynomial over the rationals of degree three or more
/// (for one square root of a polynomial with rational coefficients) are a sum
/// over those roots, `RootSum(R(z), Lambda(z, z*log(v(z, x, y))/(kappa*n)))`;
/// rational and quadratic residues, and those of an even quartic whose roots
/// are written with two square roots, are written explicitly, the logarithms
/// with complex coefficients of a real integrand in real form (logarithms of
/// moduli and arctangents). See [`trager_reduce_rootsum`] for the other forms.
pub fn trager_reduce(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (mut g, mut rational_roots) = polynomial_radicands(f, x)?;
    let first: Option<IntegrationResult> =
        crate::timeout::attempt_within(settings_timeout(), || integrate(&g, x, true))?.flatten();
    let Some(mut result) = first else {
        let found = crate::timeout::attempt_within(settings_timeout(), || index_n(f, x))?.flatten();
        if found.is_some() {
            return Ok(found);
        }
        return Ok(crate::timeout::attempt_within(settings_timeout(), || {
            crate::integrals::curves::curve_reduce(f, x)
        })?
        .flatten());
    };
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    let original: Basic = result.p.clone();
    if result.nonelementary.is_none() && !result.generators.is_empty() {
        let params: Vec<Basic> = symbols(&g).into_iter().filter(|s| s != x).collect();

        if let Some((substitution, back_)) = rational_parameters(&result.generators, &params)? {
            let g_: Basic = replaced(&g, &substitution)?;
            let again = crate::timeout::attempt_within(settings_timeout(), || integrate(&g_, x, true))?.flatten();
            if let Some(again) = again {
                if again.nonelementary.is_some() {
                    result = again;
                    g = g_;
                    let mut roots_: Vec<(Basic, Basic)> = Vec::new();
                    for (product, y) in &rational_roots {
                        roots_.push((expand(&replaced(product, &substitution)?)?, replaced(y, &substitution)?));
                    }
                    rational_roots = roots_;
                    back = back_;
                }
            }
        }
    }
    if result.nonelementary.is_none() && symbols(f).iter().any(|s| s != x) {
        // still undecided with parameters: the logarithmic part over the field
        // of the residues of the parameters, on the general curve
        // (curves_parametric_logs), exact there
        let on_curve =
            crate::timeout::attempt_within(settings_timeout(), || crate::integrals::curves::curve_reduce(f, x))?
                .flatten();
        if let Some((antiderivative, rest)) = on_curve {
            if rest == Basic::zero() {
                return Ok(Some((antiderivative, rest)));
            }
        }
    }
    let mut p: Basic = result.p.clone();
    let mut big_f: Basic = restored(&original_roots(&result.elementary()?, &g, x, &p)?, &rational_roots)?;
    let mut h: Basic = restored(&original_roots(&result.remainder_expr()?, &g, x, &p)?, &rational_roots)?;
    if !back.is_empty() {
        let p_: Basic = replaced(&p, &back)?;
        big_f = replaced(&big_f, &back)?;
        h = replaced(&h, &back)?;
        let pairs: Vec<(Basic, Basic)> = vec![(expand(&p_)?, sqrt(&original)?)];
        big_f = restored(&big_f, &pairs)?;
        h = restored(&h, &pairs)?;
        p = original;
    }
    if !verified(&big_f, &sub(f, &h)?, x, &p)? {
        return Ok(None);
    }
    Ok(Some((big_f, h)))
}

/// [`trager_reduce`] with the form of the logarithmic part (the option
/// `rootsum` of the Python function): `Some(true)` writes a sum for every
/// residue polynomial of degree two or more, `Some(false)` the explicit form
/// always (`None` when the roots have no closed form), `None` the form of the
/// enclosing `logsums::rootsum_form`, the default rule without one.
pub fn trager_reduce_rootsum(f: &Basic, x: &Basic, rootsum: Option<bool>) -> PolyResult<Option<(Basic, Basic)>> {
    if rootsum.is_none() {
        return trager_reduce(f, x);
    }
    let _form = logsums::rootsum_form(rootsum);
    trager_reduce(f, x)
}

/// [`trager_antiderivative`] with the form of the logarithmic part, see
/// [`trager_reduce_rootsum`].
pub fn trager_antiderivative_rootsum(f: &Basic, x: &Basic, rootsum: Option<bool>) -> PolyResult<Option<Basic>> {
    if rootsum.is_none() {
        return trager_antiderivative(f, x);
    }
    let _form = logsums::rootsum_form(rootsum);
    trager_antiderivative(f, x)
}

/// An elementary antiderivative, `None` when none is found
/// (`trager_antiderivative`).
pub fn trager_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Some((big_f, h)) = trager_reduce(f, x)? else {
        return Ok(None);
    };
    if h != Basic::zero() {
        return Ok(None);
    }
    Ok(Some(big_f))
}

/// The antiderivative of [`trager_antiderivative`] of `f`, a rational function
/// of `x` and of the square root of a polynomial of degree one or two with
/// rational coefficients, when its logarithmic part is a sum over the roots of
/// a residue polynomial (a `RootSum`, `docs/conventions.md`, "Logarithmic parts
/// of algebraic integrals"); `None` otherwise, and without trying when no
/// irreducible factor of degree three or more of the denominator of `f` is
/// prime to the radicand (the residues are then rational or quadratic).
///
/// The integrals of these radicands are also found by the Euler substitutions
/// of [`crate::integrals::radicals`], which write the roots of the residue
/// polynomial by Cardano's formulas (nested complex radicals, slow to check):
/// the sum over the roots is the form of the algebraic integrals of the
/// library, found in a fraction of a second (`rootsum_antiderivative`).
pub fn rootsum_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Some(parsed) = parse(f, x)? else {
        return Ok(None);
    };
    if symbols(f).iter().any(|s| s != x) {
        return Ok(None);
    }
    let rationals_: Field<Rationals> = rationals();
    let read = || -> PolyResult<(QPoly, Vec<QPoly>)> {
        let radicand: QPoly = rationals_.from_expr(&parsed.base, x)?;
        let mut denominators: Vec<QPoly> = Vec::new();
        for part in [&parsed.a, &parsed.b] {
            denominators.push(rationals_.from_expr(&fraction(&cancel(part)?)?.1, x)?);
        }
        Ok((radicand, denominators))
    };
    let (radicand, denominators) = match read() {
        Ok(found) => found,
        Err(PolyError::Value(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !matches!(radicand.degree(), 1 | 2) {
        return Ok(None);
    }
    let mut higher: bool = false;
    'denominators: for denominator in &denominators {
        for (factor_, _) in &denominator.factor_list()?.1 {
            if factor_.degree() >= 3 && factor_.gcd(&radicand)?.degree() == 0 {
                higher = true;
                break 'denominators;
            }
        }
    }
    if !higher {
        return Ok(None);
    }
    let found: Option<Basic> = trager_antiderivative(f, x)?;
    Ok(found.filter(|e| e.preorder().iter().any(|node| matches!(node.head(), Head::RootSum))))
}

/// The Hermite reduction `(g, h)` with `f = g' + h`, `h` with simple poles
/// only, verified (`hermite_reduce_algebraic`).
pub fn hermite_reduce_algebraic(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(Some(result)) = crate::timeout::attempt_within(settings_timeout(), || integrate(f, x, false))? else {
        return Ok(None);
    };
    let g: Basic = result.exact_part()?;
    let h: Basic = add(&[result.rational_logs.clone(), result.remainder_expr()?])?;
    if !verified(&g, &sub(f, &h)?, x, &result.p)? {
        return Ok(None);
    }
    Ok(Some((g, h)))
}

/// Whether the integral is proved not elementary (`None` when undecided)
/// (`is_nonelementary_algebraic`): `Some(true)` when the reduced integrand
/// keeps a pole of order two or more at infinity, on a curve of genus one
/// over the rationals with rational residues when the residue divisor is not
/// torsion (Mazur's bound), and on a curve `y**n == P` (`n >= 2`) when a
/// residue divisor is proved not torsion by the reductions of the curve
/// modulo primes or a differential of the first kind is left, for the generic
/// values of the parameters when there are some (proved at one value where the
/// curve and the residues have good reduction, [`parametric_component`]);
/// `None` when the question is not settled (orders of the reductions not
/// computed, the logarithmic part of a parametric integrand, fields of
/// residues too large). The divisor of the residues `+-1/sqrt(2)` of `1/((x -
/// 1)*sqrt(x**3 + 1))` is not torsion (its reductions modulo primes of
/// `QQ(sqrt(2))` have different orders).
pub fn is_nonelementary_algebraic(f: &Basic, x: &Basic) -> PolyResult<Option<bool>> {
    if let Some(binomial) = crate::integrals::algebraic::binomial_exponents(f, x)? {
        if symbols(f).iter().all(|s| s == x) {
            return Ok(Some(!crate::integrals::algebraic::chebyshev_elementary(&binomial)));
        }
    }
    let Some(result) = crate::timeout::attempt_within(settings_timeout(), || integrate(f, x, true))?.flatten() else {
        // one root of index n >= 3: the verdict of the components
        let index_n = crate::timeout::attempt_within(settings_timeout(), || index_n_integral(f, x))?.flatten();
        if let Some(verdict) = index_n.and_then(|found| found.nonelementary) {
            return Ok(Some(verdict));
        }
        let verdict = crate::timeout::attempt_within(settings_timeout(), || {
            crate::integrals::curves::is_nonelementary_on_curve(f, x)
        })?;
        return Ok(verdict.flatten());
    };
    if result.nonelementary == Some(false) {
        return Ok(if trager_antiderivative(f, x)?.is_some() {
            Some(false)
        } else {
            None
        });
    }
    if result.nonelementary.is_none() && symbols(f).iter().any(|s| s != x) {
        // with parameters: the verdict on the general curve, whose
        // logarithmic part is computed over the field of the residues
        let verdict = crate::timeout::attempt_within(settings_timeout(), || {
            crate::integrals::curves::is_nonelementary_on_curve(f, x)
        })?;
        return Ok(verdict.flatten());
    }
    Ok(result.nonelementary)
}

/// The square roots of rational functions made roots of polynomials
/// (`_polynomial_radicands`): `sqrt(N/D)**k` as `sqrt(N D)**k/D**k`, with
/// the pairs to restore them.
fn polynomial_radicands(f: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<(Basic, Basic)>)> {
    let mut replacements: Vec<(Basic, Basic)> = Vec::new();
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let xs: [Basic; 1] = [x.clone()];
    for node in pows(f) {
        if !(half_integer(&node) && node.has(x)) {
            continue;
        }
        let base: &Basic = &node.args()[0];
        if is_polynomial(base, &xs) || !is_rational_function(base, &xs) {
            continue;
        }
        let (numerator, denominator) = fraction(&cancel(base)?)?;
        if !(is_polynomial(&numerator, &xs) && is_polynomial(&denominator, &xs) && denominator.has(x)) {
            continue;
        }
        let k: i64 = i64::try_from(crate::numbers::numer(&exponent(&node)?)).unwrap_or(1);
        let product: Basic = expand(&mul(&[numerator, denominator.clone()])?)?;
        replacements.push((
            node.clone(),
            div(&pw(&product, &node.args()[1])?, &pw(&denominator, &int(k))?)?,
        ));
        pairs.push((product, mul(&[denominator, sqrt(base)?])?));
    }
    Ok((replaced(f, &replacements)?, pairs))
}

/// The roots of the products back to the original radicals (`_restored`).
fn restored(big_f: &Basic, pairs: &[(Basic, Basic)]) -> R {
    if pairs.is_empty() {
        return Ok(big_f.clone());
    }
    let restore = |node: &Basic| -> R {
        if is_pow(node) && half_integer(node) {
            let base: Basic = expand(&node.args()[0])?;
            for (product, y) in pairs {
                if base == *product {
                    let k: i64 = i64::try_from(crate::numbers::numer(&exponent(node)?)).unwrap_or(1);
                    let m: i64 = k.rem_euclid(2);
                    return mul(&[pw(&node.args()[0], &int((k - m) / 2))?, pw(y, &int(m))?]);
                }
            }
        }
        Ok(node.clone())
    };
    crate::core::traversal::bottom_up(big_f, &restore, false)
}

/// Rational parameters which make the residues rational: a square root
/// of an expression linear in a symbol `p` as `delta` with
/// `p = (delta**2 - offset)/slope` (`_rational_parameters`).
fn rational_parameters(
    values: &[Basic],
    parameters: &[Basic],
) -> PolyResult<Option<(Vec<(Basic, Basic)>, Vec<(Basic, Basic)>)>> {
    let mut substitution: Vec<(Basic, Basic)> = Vec::new();
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    let mut current: Vec<Basic> = values.to_vec();
    let symbolic_half = |n: &Basic| half_integer(n) && !n.free_symbols().is_empty();
    for _ in 0..8 {
        let mut nodes: Vec<Basic> = Vec::new();
        for value in &current {
            for node in pows(value) {
                if symbolic_half(&node) {
                    nodes.push(node);
                }
            }
        }
        let mut inner: Vec<Basic> = nodes
            .iter()
            .filter(|node| !pows(&node.args()[0]).iter().any(&symbolic_half))
            .cloned()
            .collect();
        if inner.is_empty() {
            break;
        }
        inner.sort_by_key(|n| n.to_string());
        let node: Basic = inner.swap_remove(0);
        let (numerator, denominator) = fraction(&cancel(&node.args()[0])?)?;
        let nd: Basic = mul(&[numerator, denominator.clone()])?;
        let syms: Vec<Basic> = symbols(&nd);
        let Some((content, factors)) = caught(crate::polys::polytools::factor_list(&nd, &syms))? else {
            return Ok(None);
        };
        let mut e0: Vec<Basic> = Vec::new();
        let mut square: Vec<Basic> = Vec::new();
        for (factor, multiplicity) in factors {
            let Some(m) = multiplicity
                .as_rational()
                .filter(|q| q.is_int())
                .map(crate::numbers::numer)
            else {
                return Ok(None);
            };
            let m: i64 = i64::try_from(&m).unwrap_or(0);
            e0.push(pw(&factor, &int(m.rem_euclid(2)))?);
            square.push(pw(&factor, &int(m.div_euclid(2)))?);
        }
        let e0: Basic = mul(&e0)?;
        let square: Basic = mul(&square)?;
        let mut candidates: Vec<Basic> = symbols(&e0);
        candidates.sort_by_key(|p| (!parameters.contains(p), p.to_string()));
        let mut chosen: Option<Basic> = None;
        let mut linear: Vec<(i64, Basic)> = Vec::new();
        for p in &candidates {
            let Ok(l) = powers_of(&e0, p) else { continue };
            if power_degree(&l) == 1 {
                linear = l;
                chosen = Some(p.clone());
                break;
            }
        }
        let Some(chosen) = chosen else {
            return Ok(None);
        };
        let (slope, offset) = (power_get(&linear, 1), power_get(&linear, 0));
        let delta: Basic = fresh("delta", false, true);
        let value: Basic = div(&sub(&pw(&delta, &int(2))?, &offset)?, &slope)?;
        back.push((delta.clone(), replaced(&sqrt(&e0)?, &back)?));
        let rule: Vec<(Basic, Basic)> = vec![(chosen.clone(), value.clone())];
        let mut new_substitution: Vec<(Basic, Basic)> = Vec::new();
        for (q, e) in &substitution {
            new_substitution.push((q.clone(), replaced(e, &rule)?));
        }
        substitution = new_substitution;
        if parameters.contains(&chosen) {
            substitution.push((chosen.clone(), value.clone()));
        }
        let root: Basic = div(&mul(&[sqrt(&content)?, square, delta])?, &denominator)?;
        let mut replacement: Vec<(Basic, Basic)> = Vec::new();
        for other in &nodes {
            if other.args()[0] == node.args()[0] && !replacement.iter().any(|(k, _)| k == other) {
                let k: i64 = i64::try_from(crate::numbers::numer(&exponent(other)?)).unwrap_or(1);
                replacement.push((other.clone(), pw(&root, &int(k))?));
            }
        }
        let mut next: Vec<Basic> = Vec::new();
        for c in &current {
            next.push(cancel(&replaced(&replaced(c, &replacement)?, &rule)?)?);
        }
        current = next;
    }
    if substitution.is_empty() {
        return Ok(None);
    }
    Ok(Some((substitution, back)))
}

/// The root of the product of several radicands back to the product of
/// their roots (`_original_roots`).
fn original_roots(big_f: &Basic, f: &Basic, x: &Basic, p: &Basic) -> R {
    let xs: [Basic; 1] = [x.clone()];
    let mut bases: Vec<Basic> = Vec::new();
    for node in pows(f) {
        if node.has(x) && half_integer(&node) && is_polynomial(&node.args()[0], &xs) && !bases.contains(&node.args()[0])
        {
            bases.push(node.args()[0].clone());
        }
    }
    if bases.len() < 2 {
        return Ok(big_f.clone());
    }
    bases.sort_by_key(|b| b.to_string());
    let roots_: Vec<Basic> = bases.iter().map(sqrt).collect::<PolyResult<_>>()?;
    let y: Basic = mul(&roots_)?;
    let p_: Basic = expand(p)?;
    let restore = |node: &Basic| -> R {
        if is_pow(node) && half_integer(node) && expand(&node.args()[0])? == p_ {
            let k: i64 = i64::try_from(crate::numbers::numer(&exponent(node)?)).unwrap_or(1);
            let m: i64 = k.rem_euclid(2);
            return mul(&[pw(&node.args()[0], &int((k - m) / 2))?, pw(&y, &int(m))?]);
        }
        Ok(node.clone())
    };
    crate::core::traversal::bottom_up(big_f, &restore, false)
}

// ---------------------------------------------------------------------
// the roots of index n >= 3

/// A rational `y` with `y' + f y = g`, `None` when there is none
/// (`_rational_risch_de`).
fn rational_risch_de(f: &Basic, g: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::integrals::risch::risch::{frac_in, DifferentialExtension};
    use crate::integrals::risch::tower::{RationalFunction, TowerPoly};
    let fe: RationalFunction = RationalFunction::from_expr(f)?;
    let ge: RationalFunction = RationalFunction::from_expr(g)?;
    let solve = || -> R {
        let mut de: DifferentialExtension =
            DifferentialExtension::manual(vec![TowerPoly::one(x)], Vec::new(), Vec::new(), None, None, None);
        let (fa, fd) = frac_in(&fe, x, false)?;
        let (ga, gd) = frac_in(&ge, x, false)?;
        let (ya, yd) = match crate::integrals::risch::rde::risch_de(&fa, &fd, &ga, &gd, &mut de) {
            Ok(v) => v,
            Err(e) if crate::integrals::risch::risch::is_non_elementary(&e) => {
                return Err(PolyError::NotImplemented("no rational solution".to_string()))
            }
            Err(e) => return Err(e),
        };
        ya.as_element()?.div(&yd.as_element()?)?.as_expr()
    };
    crate::timeout::attempt_within(settings_timeout(), solve)
}

/// The integral of `f` rational in `x` and in one root of index `n >= 3`: the
/// elementary part `F`, the remainder `h` (the components left) and the
/// verdict: `true` when a component is proved not elementary (then the
/// integral is not: the component `A_k*y**k` is `sum(zeta**(-l*k)*f(x,
/// zeta**l*y))/n`, whose integral would be elementary with that of `f`),
/// `false` when every component is integrated, `None` otherwise (`_IndexN`).
struct IndexN {
    big_f: Basic,
    h: Basic,
    nonelementary: Option<bool>,
}

/// The integrand by components on `y**n = P`, `n >= 3`: `(F, h)`, `h` the
/// components left, proved not elementary or undecided (`_index_n`).
fn index_n(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    Ok(index_n_integral(f, x)?.map(|found| (found.big_f, found.h)))
}

/// [`index_n`] with the verdict; `None` when `f` is not of that kind or the
/// answer does not check (`_index_n_integral`).
fn index_n_integral(f: &Basic, x: &Basic) -> PolyResult<Option<IndexN>> {
    let Some((p_, n, components)) = root_components(f, x)? else {
        return Ok(None);
    };
    if let Some(linear) = linear_radicand(&components, &p_, n, x)? {
        if verified(&linear, f, x, &p_)? {
            return Ok(Some(IndexN {
                big_f: linear,
                h: Basic::zero(),
                nonelementary: Some(false),
            }));
        }
    }
    let rational: Basic = if components[0] != Basic::zero() {
        ratint_expr(&components[0], x)?
    } else {
        Basic::zero()
    };
    let mut big_f: Basic = Basic::zero();
    let mut h: Basic = Basic::zero();
    let mut square_root_logs: Vec<LogarithmTerm> = Vec::new();
    let mut proved: bool = false;
    let mut undecided: bool = false;
    for k in 1..n {
        let a: &Basic = &components[k as usize];
        if *a == Basic::zero() {
            continue;
        }
        let coefficient: Basic = cancel(&div(&mul(&[int(k), diff(&p_, x)?])?, &mul(&[int(n), p_.clone()])?)?)?;
        let root_k: Basic = pw(&p_, &Basic::from_rational(crate::numbers::rat(k, n)))?;
        match rational_risch_de(&coefficient, &cancel(a)?, x)? {
            None => {
                // no rational solution: the logarithmic part on the curve
                let component: Component = component_with_logarithms(a, &p_, n, k, x)?;
                match component.found {
                    None => {
                        h = add(&[h, mul(&[a.clone(), root_k])?])?;
                        if component.nonelementary == Some(true) {
                            proved = true;
                        } else {
                            undecided = true;
                        }
                    }
                    Some((found, logs)) => {
                        big_f = add(&[big_f, found])?;
                        square_root_logs.extend(logs);
                    }
                }
            }
            Some(y) => big_f = add(&[big_f, mul(&[cancel(&y)?, root_k])?])?,
        }
    }
    // the logarithms of a square root component joined with those of the
    // rational component which compensate their jumps (see `joined`)
    let (rational, joined_terms) = joined_logarithms(&rational, &square_root_logs, x)?;
    let others: Vec<Basic> = big_f.atoms(Some(&is_log));
    let mut parts: Vec<Basic> = vec![rational, big_f];
    for term in &joined_terms {
        parts.push(square_logarithm(term, &p_, n, x, &others)?);
    }
    let big_f: Basic = add(&parts)?;
    // (nothing integrated: f == h, the components of the integral basis,
    // which the numerical check could not see as a zero difference)
    if big_f != Basic::zero() && !verified(&big_f, &sub(f, &h)?, x, &p_)? {
        return Ok(None);
    }
    let nonelementary: Option<bool> = if proved {
        Some(true)
    } else if undecided {
        None
    } else {
        Some(false)
    };
    Ok(Some(IndexN {
        big_f,
        h,
        nonelementary,
    }))
}

/// The antiderivative of `sum(components[k]*P**(k/n))` for a radicand `P =
/// a*x + b` of degree one, by the rational substitution `x = (t**n - b)/a`,
/// `t = P**(1/n)`: one rational integral, whose logarithms are those of its
/// own poles; `None` when `P` is not linear or the rational integral is not
/// found. The components integrated one by one have poles which cancel in
/// their sum, and their logarithms jump there (`_linear_radicand`).
fn linear_radicand(components: &[Basic], p: &Basic, n: i64, x: &Basic) -> PolyResult<Option<Basic>> {
    let coefficients: Vec<(i64, Basic)> = powers_of(p, x)?;
    if power_degree(&coefficients) != 1 || coefficients.iter().any(|(_, c)| !c.free_symbols().is_empty()) {
        return Ok(None);
    }
    let (a, b) = (power_get(&coefficients, 1), power_get(&coefficients, 0));
    let t: Basic = fresh("t", false, false);
    let in_t: Vec<(Basic, Basic)> = vec![(x.clone(), ((ex(&t).pow(n) - b) / &a).get()?)];
    let mut terms: Vec<Basic> = Vec::new();
    for (k, component) in components.iter().enumerate() {
        if *component != Basic::zero() {
            terms.push(mul(&[replaced(component, &in_t)?, pw(&t, &int(k as i64))?])?);
        }
    }
    let rational: Basic = cancel(&(ex(add(&terms)?) * n * ex(&t).pow(n - 1) / a).get()?)?;
    if !is_rational_function(&rational, std::slice::from_ref(&t)) {
        return Ok(None);
    }
    let found = crate::timeout::attempt_within(Some(FIELD_SECONDS * 5.0), || ratint_expr(&rational, &t))?;
    let Some(found) = found.filter(|found| !found.has(&Basic::imaginary_unit())) else {
        return Ok(None);
    };
    let root: Basic = pw(p, &Basic::from_rational(crate::numbers::rat(1, n)))?;
    Ok(Some(replaced(&found, &[(t, root)])?))
}

pub const INDEX_N_FIELD_DEGREE: usize = 12;
const FIELD_SECONDS: f64 = 2.0;

type QPoly = DensePoly<Rationals>;
type KPoly = DensePoly<AlgebraicField>;

/// The rational square root of the rational `r`, or `None`
/// (`_rational_square_root`).
fn rational_square_root(r: &Basic) -> Option<Basic> {
    let q: &Rat = r.as_rational()?;
    if *q < Rat::ZERO {
        return None;
    }
    let root = |v: Int| -> Option<Int> {
        let found: Int = crate::numbers::isqrt(&v);
        (&found * &found == v).then_some(found)
    };
    let (p, q) = (root(crate::numbers::numer(q))?, root(crate::numbers::denom(q))?);
    Some(Basic::from_rational(Rat::from(p) / Rat::from(q)))
}

/// `(k, s)` with `A == k*s**2`, `k` a rational and `s` a polynomial in `x`
/// with rational coefficients, or `None` (`_constant_times_square`).
fn constant_times_square(a: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (coefficient, factors) = crate::polys::polytools::factor_list(a, std::slice::from_ref(x))?;
    if coefficient.as_rational().is_none() {
        return Ok(None);
    }
    let mut root: Basic = Basic::one();
    for (factor, multiplicity) in factors {
        let m: Option<i64> = multiplicity
            .as_rational()
            .filter(|q| q.is_int())
            .and_then(|q| i64::try_from(crate::numbers::numer(q)).ok());
        let Some(m) = m.filter(|m| m % 2 == 0) else {
            return Ok(None);
        };
        root = mul(&[root, pw(&factor, &int(m / 2))?])?;
    }
    Ok(Some((coefficient, expand(&root)?)))
}

/// `(s, t)`, polynomials in `x`, with `u + v*w == k*(s + t*w)**2` for a
/// rational `k` and `w**2 == Q`, or `None`: `u = k*(s**2 + t**2*Q)`, `v =
/// 2*k*s*t`, so that the norm `u**2 - v**2*Q` is the square of `m = k*(s**2 -
/// t**2*Q)`, `(u + m)/2 = k*s**2` and `(u - m)/2 = k*t**2*Q`
/// (`_square_root_of`).
fn square_root_of(u: &Basic, v: &Basic, q: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let search = || -> PolyResult<Option<(Basic, Basic)>> {
        let xs: &[Basic] = std::slice::from_ref(x);
        let zero: Basic = Basic::zero();
        if *v == zero || ![u, v, q].iter().all(|e| is_polynomial(e, xs)) {
            return Ok(None);
        }
        let norm: Basic = expand(&(ex(u).pow(2) - ex(v).pow(2) * q).get()?)?;
        let Some((constant, root)) = constant_times_square(&norm, x)? else {
            return Ok(None);
        };
        let Some(scale) = rational_square_root(&constant) else {
            return Ok(None);
        };
        let m: Basic = mul(&[scale, root])?;
        for sign in [1, -1] {
            let a: Basic = expand(&((ex(u) + ex(sign) * &m) / 2).get()?)?;
            let b: Basic = cancel(&((ex(u) - ex(sign) * &m) / (ex(2) * q)).get()?)?;
            if a == zero || b == zero || !is_polynomial(&b, xs) {
                continue;
            }
            let (Some((k, s)), Some((second, factor))) = (constant_times_square(&a, x)?, constant_times_square(&b, x)?)
            else {
                continue;
            };
            let Some(ratio) = rational_square_root(&cancel(&div(&second, &k)?)?) else {
                continue;
            };
            let t: Basic = mul(&[ratio, factor])?;
            if expand(&(ex(&k) * (ex(&s).pow(2) + ex(&t).pow(2) * q) - u).get()?)? != zero {
                continue;
            }
            if expand(&(ex(2) * &k * &s * &t - v).get()?)? == zero {
                return Ok(Some((s, t)));
            }
            if expand(&(ex(2) * &k * &s * &t + v).get()?)? == zero {
                return Ok(Some((s, neg(&t)?)));
            }
        }
        Ok(None)
    };
    Ok(caught(search())?.flatten())
}

/// The logarithm `term` of the square root component of the root `y =
/// P**(1/n)` (`n` even, `w = sqrt(P) = y**(n/2)`): when `u + v*w` is a
/// constant times the square of `s + t*w`, twice the logarithm of `s +
/// t*y**(n/2)` split into the logarithms of its factors over the curve
/// ([`log_of_factors`]), those of the other components, so that the jumps
/// cancel term by term. The split is kept only when each of its logarithms
/// is one of `others`, those of the other components: a factor of its own
/// would bring jumps of its own (`_square_logarithm`).
fn square_logarithm(term: &LogarithmTerm, p: &Basic, n: i64, x: &Basic, others: &[Basic]) -> R {
    let p: Basic = expand(p)?;
    if n % 2 != 0
        || !is_pow(&term.w)
        || expand(&term.w.args()[0])? != p
        || term.w.args()[1] != Basic::half()
        || term.denominator.has(x)
    {
        return term.expr();
    }
    let Some((s, t)) = square_root_of(&term.u, &term.v, &p, x)? else {
        return term.expr();
    };
    let big_x: Basic = fresh("x", true, false);
    let big_y: Basic = fresh("y", true, false);
    let to_x: Vec<(Basic, Basic)> = vec![(x.clone(), big_x.clone())];
    let p_x: Basic = replaced(&p, &to_x)?;
    let m: Basic = expand(&(ex(replaced(&s, &to_x)?) + ex(replaced(&t, &to_x)?) * ex(&big_y).pow(n / 2)).get()?)?;
    let root: Basic = pw(&p, &Basic::from_rational(crate::numbers::rat(1, n)))?;
    let logs: Basic = replaced(
        &log_of_factors(&m, &big_x, &big_y, n as usize, &p_x)?,
        &[(big_x.clone(), x.clone()), (big_y.clone(), root)],
    )?;
    if !logs.atoms(Some(&is_log)).iter().all(|node| others.contains(node)) {
        return term.expr();
    }
    mul(&[int(2), term.coefficient.clone(), logs])
}

/// The largest proved bound on the torsion order whose divisors are tried as
/// the orders of the residue divisors (beyond, the linear systems are too
/// large).
const LARGEST_TORSION_BOUND: i64 = 144;

/// The primes scanned for two of residue degree one of the field of the
/// residues, modulo which the orders of the residue divisors are computed.
const MODULAR_PRIMES: usize = 300;

/// The largest number of unknowns of the linear system for `m*D` principal
/// over a prime field (it grows with `m`).
const LARGEST_SYSTEM: i64 = 240;

/// The integral of a component `A*y**k` on `y**n == P`: the antiderivative and
/// the logarithms of a square root component to join with those of the
/// rational component (`found`, `None` when not found), and the verdict
/// (`true` proved not elementary, `false` found, `None` undecided)
/// (`_Component`).
struct Component {
    found: Option<(Basic, Vec<LogarithmTerm>)>,
    nonelementary: Option<bool>,
}

impl Component {
    fn found(exact: Basic, logs: Vec<LogarithmTerm>) -> Component {
        Component {
            found: Some((exact, logs)),
            nonelementary: Some(false),
        }
    }

    fn left(nonelementary: Option<bool>) -> Component {
        Component {
            found: None,
            nonelementary,
        }
    }
}

/// An antiderivative of the component `A*y**k` (`A` rational in `x`, `y**n ==
/// P` squarefree, `1 <= k < n`) with logarithms of functions of the curve,
/// verified by differentiation, or the proof that there is none (a pole of
/// order two at infinity after the Hermite reduction, a residue divisor which
/// is not torsion, or a differential of the first kind left); undecided
/// otherwise. A component with `gcd(k, n) > 1` is one of the index `n/gcd(k,
/// n)` (`A*y**2` on `y**4 == P` is `A*sqrt(P)`), whose logarithms on the curve
/// `w**2 == P` are returned apart, to be joined with those of the rational
/// component ([`joined_logarithms`]) (`_component_with_logarithms`).
fn component_with_logarithms(a: &Basic, base: &Basic, n: i64, k: i64, x: &Basic) -> PolyResult<Component> {
    let g: i64 = gcd_i64(k, n);
    let (n, k) = if g > 1 { (n / g, k / g) } else { (n, k) };
    if n == 2 {
        let Some(result) = integrate(&mul(&[a.clone(), sqrt(base)?])?, x, true)? else {
            return Ok(Component::left(None));
        };
        if !result.remainder.is_zero() {
            return Ok(Component::left(result.nonelementary.filter(|proved| *proved)));
        }
        let exact: Basic = add(&[result.exact_part()?, result.rational_logs.clone()])?;
        return Ok(Component::found(exact, result.logs));
    }
    let mut parameters: Vec<Basic> = Vec::new();
    for s in symbols(base).into_iter().chain(symbols(a)) {
        if s != *x && !parameters.contains(&s) {
            parameters.push(s);
        }
    }
    parameters.sort_by_key(|s| s.to_string());
    if !parameters.is_empty() {
        return parametric_component(a, base, n, k, x, &parameters);
    }
    let field: Field<Rationals> = rationals();
    let p: QPoly = match field.from_expr(base, x) {
        Ok(p) => p,
        Err(PolyError::Value(_)) => return Ok(Component::left(None)),
        Err(e) => return Err(e),
    };
    let Some((terms, m, d)) = hermite_index_n(a, &p, n, k, x, &field)? else {
        // a pole of order two or more at infinity which no function of the
        // curve removes
        return Ok(Component::left(Some(true)));
    };
    let exact: Basic = exact_index_n(&terms, base, n, k, &field)?;
    let found: Basic = if m.is_zero() {
        exact
    } else {
        let (logs, nonelementary) = logarithms_index_n(&m, &d, &p, n, k, x)?;
        let Some(logs) = logs else {
            return Ok(Component::left(nonelementary));
        };
        add(&[exact, logs])?
    };
    if !verified(&found, &mul(&[a.clone(), root_power(base, n, k)?])?, x, base)? {
        return Ok(Component::left(None));
    }
    Ok(Component::found(found, Vec::new()))
}

/// `(P**(1/n))**k`.
fn root_power(base: &Basic, n: i64, k: i64) -> R {
    pw(&pw(base, &Basic::from_rational(crate::numbers::rat(1, n)))?, &int(k))
}

/// The exact part `sum(S*y**k/T)` of a Hermite reduction on `y**n == P`.
fn exact_index_n<D: Domain>(terms: &[(DensePoly<D>, DensePoly<D>)], base: &Basic, n: i64, k: i64, f: &Field<D>) -> R {
    let yk: Basic = root_power(base, n, k)?;
    let mut exact: Vec<Basic> = Vec::new();
    for (s, t) in terms {
        exact.push(mul(&[div(&f.poly_expr(s)?, &f.poly_expr(t)?)?, yk.clone()])?);
    }
    add(&exact)
}

/// The values given to the parameters of a component on `y**n == P` to decide
/// its integral at one value ([`parametric_component`]), and the number of
/// good ones tried.
const SPECIAL_VALUES: [i64; 8] = [2, 3, 5, 7, -3, 11, 13, -5];
const SPECIALIZATIONS: usize = 2;

/// The values of the new parameters `delta` (positive) at which the places of
/// a parametric integrand are specialized for the torsion test.
const POSITIVE_VALUES: [i64; 6] = [2, 3, 5, 7, 11, 13];

type ParametricElement = SparseFracElement<Rationals>;
type ParametricPoly = DensePoly<Parametric>;

/// The integral of the component `A*y**k` on `y**n == P` with the parameters
/// `parameters`, for their generic values: the Hermite reduction over `QQ(a,
/// ...)` (a pole of order two or more at infinity proves the integral not
/// elementary), and the verdict on the logarithmic part at values of the
/// parameters where the reduced differential `M*y**k/(D*P) dx` has a good
/// specialization (`_parametric_component`).
///
/// The argument (Davenport 1981, chapter 6, for constants transcendental over
/// the rationals): at a value `a0` where the coefficients of `M`, `D`, `P`
/// have no pole, `P(a0)` and `D(a0)` keep their degrees and stay squarefree,
/// and `D(a0)` is coprime to `P(a0)` and to `M(a0)`, the curve has good
/// reduction (a smooth proper model over the local ring at `a0`) and the
/// residues of the differential are regular there. If the generic integral
/// were elementary, the differential would be `sum(beta_j/m_j*du_j/u_j)` with
/// `beta_j` among its residues (Risch, Trager: it has simple poles only), and,
/// each `u_j` normalised to a unit at the special fiber, its value at `a0`
/// would be `sum(beta_j(a0)/m_j*du_j(a0)/u_j(a0))`: elementary too. So a value
/// `a0` at which the integral is proved not elementary
/// ([`logarithms_index_n`]) proves the generic integral not elementary. The
/// generic logarithmic part is computed when the residues are rational in the
/// parameters up to algebraic constants and `n`-th roots of the parameters, or
/// of one factor `u*a + v` linear in a parameter ([`parametric_logarithms`]);
/// the integral is otherwise left undecided unless a specialization proves it
/// not elementary.
fn parametric_component(
    a: &Basic,
    base: &Basic,
    n: i64,
    k: i64,
    x: &Basic,
    parameters: &[Basic],
) -> PolyResult<Component> {
    let f: Field<Parametric> = parametric(parameters);
    let reduction = caught((|| {
        let p: ParametricPoly = f.from_expr(base, x)?;
        let reduced = hermite_index_n(a, &p, n, k, x, &f)?;
        Ok((p, reduced))
    })())?;
    let Some((p, reduced)) = reduction else {
        return Ok(Component::left(None));
    };
    let Some((terms, m, d)) = reduced else {
        // a pole of order two or more at infinity for the generic values
        return Ok(Component::left(Some(true)));
    };
    let integrand: Basic = mul(&[a.clone(), root_power(base, n, k)?])?;
    let exact: Basic = exact_index_n(&terms, base, n, k, &f)?;
    if m.is_zero() {
        if !verified(&exact, &integrand, x, base)? {
            return Ok(Component::left(None));
        }
        return Ok(Component::found(exact, Vec::new()));
    }
    let (logs, verdict) = parametric_logarithms(&m, &d, &p, &f, n, k, x, parameters, base)?;
    if let Some(logs) = logs {
        let found: Basic = add(&[exact, logs])?;
        if verified(&found, &integrand, x, base)? {
            return Ok(Component::found(found, Vec::new()));
        }
        return Ok(Component::left(None));
    }
    if verdict == Some(true) {
        return Ok(Component::left(Some(true)));
    }
    let mut tried: usize = 0;
    for values in special_values(parameters) {
        let Some(special) = specialized(&[&m, &d, &p], &f, &values, x)? else {
            continue;
        };
        if !good_specialization(&special, p.degree(), d.degree())? {
            continue;
        }
        let (_, nonelementary) = logarithms_index_n(&special[0], &special[1], &special[2], n, k, x)?;
        if nonelementary == Some(true) {
            return Ok(Component::left(Some(true)));
        }
        tried += 1;
        if tried == SPECIALIZATIONS {
            break;
        }
    }
    Ok(Component::left(None))
}

/// The logarithmic part of `M*y**k/(D*P) dx` on `y**n == P` over `QQ(a, ...)`
/// for generic values of the parameters, as [`logarithms_index_n`] over the
/// rationals, when the norms `rho**n` of the residues are rational functions
/// of the parameters whose `n`-th roots are rational after `a = delta**N` (`N`
/// the least such power for each parameter `a` appearing in a norm with an
/// exponent not divisible by `n`), or after `u*a + v = delta**N` when the factor
/// of the norms with such an exponent is `u*a + v` rather than `a`
/// ([`root_parts`]; `a = (delta**N - v)/u` is a polynomial in `delta`): the
/// residues are then in `K(delta, ...)` with `K` the number field of `zeta` and of the roots of rational constants,
/// where the places and the functions are found. The antiderivative in `delta`
/// holds for every `delta` (an identity in `delta`), so `delta = a**(1/N)`
/// (`(u*a + v)**(1/N)`) gives the antiderivative in `a`. The orders of the residue divisors are
/// those of their specializations at a value of the `delta` where the curve,
/// the differential and the places have good reduction (the specialization is
/// injective on the torsion of the Jacobian, which is étale in characteristic
/// zero), found by [`TorsionSearch`] there. Returns the logarithms and
/// `false`, or `None` and `true` when proved not elementary, `None` and `None`
/// otherwise (`_parametric_logarithms`).
fn parametric_logarithms(
    m: &ParametricPoly,
    d: &ParametricPoly,
    p: &ParametricPoly,
    f: &Field<Parametric>,
    n: i64,
    k: i64,
    x: &Basic,
    parameters: &[Basic],
    base: &Basic,
) -> PolyResult<(Option<Basic>, Option<bool>)> {
    let undecided: (Option<Basic>, Option<bool>) = (None, None);
    let xs: Symbol = Symbol(x.clone());
    let nu: usize = n as usize;
    let tau: Basic = fresh("tau", false, false);
    let big_r: ParametricPoly = residue_norms(m, d, p, n, k, &tau)?;
    let mut norms: Vec<Basic> = Vec::new();
    if big_r.degree() >= 1 {
        for e in factor_exprs(f, &big_r, &tau)? {
            let coefficients: Vec<(i64, Basic)> = powers_of(&e, &tau)?;
            let degree: i64 = power_degree(&coefficients);
            if degree == 0 {
                continue;
            }
            if degree > 1 {
                // norms algebraic over the field of the parameters
                return Ok(undecided);
            }
            let c0: Basic = power_get(&coefficients, 0);
            if c0 != Basic::zero() {
                norms.push(cancel(&div(&neg(&c0)?, &power_get(&coefficients, 1))?)?);
            }
        }
    }
    let kappa: ParametricElement = if p.degree() as i64 % n == 0 {
        residue_at_infinity(m, d, p, n, k)?
    } else {
        f.domain.zero()
    };
    let at_infinity: bool = !f.domain.is_zero(&kappa);
    let mut radicands: Vec<Basic> = norms.clone();
    if at_infinity {
        radicands.push(f.expr(&p.LC())?);
    }
    // the base u*a + v of each parameter a whose powers in the norms are not
    // n-th powers (a itself, or one linear factor), the same for all norms
    let mut bases: Vec<Option<LinearBase>> = vec![None; parameters.len()];
    for value in &radicands {
        let Some(found) = root_parts(value, n, parameters, None)? else {
            return Ok(undecided);
        };
        for (chosen, pair) in bases.iter_mut().zip(found.bases) {
            let Some(pair) = pair else {
                continue;
            };
            if *chosen.get_or_insert_with(|| pair.clone()) != pair {
                return Ok(undecided);
            }
        }
    }
    let mut splits: Vec<RootParts> = Vec::new();
    for value in &radicands {
        let Some(split) = root_parts(value, n, parameters, Some(&bases))? else {
            return Ok(undecided);
        };
        splits.push(split);
    }
    let powers: Vec<i64> = (0..parameters.len())
        .map(|i| {
            splits.iter().fold(1, |power, split| {
                let e: i64 = n / gcd_i64(split.exponents[i], n);
                power / gcd_i64(power, e) * e
            })
        })
        .collect();
    let deltas: Vec<Basic> = parameters.iter().map(|p| fresh(&name_of(p), false, true)).collect();
    // a = delta**N, or u*a + v = delta**N: a rational function of delta
    let mut to_delta: Vec<(Basic, Basic)> = Vec::new();
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    for (((parameter, delta), power), base) in parameters.iter().zip(&deltas).zip(&powers).zip(&bases) {
        let (u, v) = base.clone().unwrap_or_else(identity_base);
        let (u, v): (Basic, Basic) = (Basic::integer(u), Basic::integer(v));
        to_delta.push((parameter.clone(), div(&sub(&pw(delta, &int(*power))?, &v)?, &u)?));
        back.push((
            delta.clone(),
            pw(
                &add(&[mul(&[u, parameter.clone()])?, v])?,
                &Basic::from_rational(crate::numbers::rat(1, *power)),
            )?,
        ));
    }
    let z: Basic = fresh("z", false, false);
    let Some(zeta) = primitive_root_of_unity(n, &z)? else {
        return Ok(undecided);
    };
    let mut constant_roots: Vec<Basic> = Vec::new();
    let mut rests: Vec<Basic> = Vec::new();
    for split in &splits {
        let root: Basic = if split.constant != Basic::one() {
            let Some(root) = preferably_real_root(&split.constant, n, &z)? else {
                return Ok(undecided);
            };
            root
        } else {
            Basic::one()
        };
        constant_roots.push(root);
        let mut monomial: Vec<Basic> = Vec::new();
        for ((delta, power), exponent) in deltas.iter().zip(&powers).zip(&split.exponents) {
            monomial.push(pw(delta, &int((power * exponent).div_euclid(n)))?);
        }
        let rest: Basic = mul(&[mul(&monomial)?, replaced(&split.rest, &to_delta)?])?;
        rests.push(crate::core::function::expand_mul(&rest, true)?);
    }
    let mut roots: Vec<Basic> = Vec::new();
    for root in &constant_roots {
        if root.as_rational().is_none() && !roots.contains(root) {
            roots.push(root.clone());
        }
    }
    let mut generators: Vec<Basic> = vec![zeta.clone()];
    generators.extend(sorted_by_str(roots));
    let Some(nf) = index_n_field(&generators)? else {
        return Ok(undecided);
    };
    let field: &AlgebraicField = &nf.field;
    let l: Field<AlgebraicParametric> = algebraic_parametric(&nf, &deltas);
    let kd: &AlgebraicParametric = &l.domain;
    let converted = caught((|| {
        let over = |q: &ParametricPoly| l.from_expr(&replaced(&f.poly_expr(q)?, &to_delta)?, x);
        let polys = (over(m)?, over(d)?, over(p)?);
        let mut values: Vec<SparseFracElement<AlgebraicField>> = Vec::new();
        for (root, rest) in constant_roots.iter().zip(&rests) {
            values.push(kd.mul(&l.element(root)?, &l.element(rest)?));
        }
        Ok((polys, values, l.element(&zeta)?))
    })())?;
    let Some(((m_, d_, p_), values, zeta_)) = converted else {
        return Ok(undecided);
    };
    let Some(finite) = finite_places(&m_, &d_, &p_, n, k, &values[..norms.len()], &zeta_)? else {
        return Ok(undecided);
    };
    let infinite: Vec<PlaceAtInfinity<AlgebraicParametric>> = if at_infinity {
        let kappa_: SparseFracElement<AlgebraicField> = l.element(&replaced(&f.expr(&kappa)?, &to_delta)?)?;
        infinite_places(&values[values.len() - 1], &kappa_, n, k, &zeta_, kd)
    } else {
        Vec::new()
    };
    if finite.is_empty() && infinite.is_empty() {
        let difference = logarithmic_difference(&[], &m_, &d_, &p_, nu, k as usize, &xs)?;
        return Ok((None, first_kind_verdict(&difference, &p_, nu)?));
    }
    let Some((finite0, infinite0, p0)) =
        special_places(&finite, &infinite, &[m, d, p], f, field, parameters, &powers, x, &bases)?
    else {
        return Ok(undecided);
    };
    let search: TorsionSearch = TorsionSearch::new(&finite0, &infinite0, field, &p0, nu, &xs)?;
    let p_delta: Basic = replaced(base, &to_delta)?;
    let mut logs = orbit_logarithms(&finite, &infinite, &zeta_, &p_, nu, &xs, &search)?;
    if let Some(found) = &logs {
        if !logarithmic_derivative_matches(found, &m_, &d_, &p_, nu, k as usize, &xs)? {
            logs = None;
        }
    }
    let logs: Vec<LogTermN<AlgebraicParametric>> = match logs {
        Some(logs) => logs,
        None => {
            let residues: Vec<SparseFracElement<AlgebraicField>> = residues_of(&finite, &infinite);
            let vectors: Vec<Vec<Rat>> = parametric_vectors(&residues, &kd.ring, field)?;
            match basis_or_verdict(
                &finite, &infinite, &vectors, &m_, &d_, &p_, nu, k as usize, &xs, &search,
            )? {
                Ok(logs) => logs,
                Err(verdict) => return Ok((None, verdict)),
            }
        }
    };
    Ok((
        Some(replaced(&real_logarithms(&logs, &l, &p_delta, nu, x)?, &back)?),
        Some(false),
    ))
}

/// The integers `u > 0`, `v` of a factor `u*a + v` linear in a parameter `a`.
pub type LinearBase = (Int, Int);

/// The base `a` itself, `u = 1`, `v = 0`.
fn identity_base() -> LinearBase {
    (Int::ONE, Int::ZERO)
}

/// `value == constant*prod(B_a**exponents[a])*rest**n`, `B_a = u*a + v` for the
/// base `u, v` of `a` (`a` itself without one), the exponents and the bases in
/// the order of the parameters.
pub struct RootParts {
    pub constant: Basic,
    pub exponents: Vec<i64>,
    pub rest: Basic,
    pub bases: Vec<Option<LinearBase>>,
}

/// `c, exponents, g, bases` with `value == c*prod(B_a**exponents[a])*g**n`,
/// `B_a = u*a + v` for `u, v` the base of `a` (`fixed` when given: the bases
/// chosen for all the norms), `c` rational and `g` a rational function of the
/// parameters, or `None` when a factor other than the `B_a` has an exponent not
/// divisible by `n`, or two factors linear in the same parameter do
/// (`_root_parts`).
pub fn root_parts(
    value: &Basic,
    n: i64,
    parameters: &[Basic],
    fixed: Option<&[Option<LinearBase>]>,
) -> PolyResult<Option<RootParts>> {
    let (numerator, denominator) = fraction(&cancel(value)?)?;
    let mut constant: Basic = Basic::one();
    let mut linear: Vec<(Basic, i64, Option<(usize, LinearBase)>)> = Vec::new();
    for (part, sign) in [(numerator, 1i64), (denominator, -1)] {
        let Some((coefficient, factors)) = caught(crate::polys::polytools::factor_list(&part, &[]))? else {
            return Ok(None);
        };
        constant = mul(&[constant, pw(&coefficient, &int(sign))?])?;
        for (factor, multiplicity) in factors {
            let Some(e) = multiplicity
                .as_rational()
                .filter(|q| q.is_int())
                .and_then(|q| i64::try_from(crate::numbers::numer(q)).ok())
            else {
                return Ok(None);
            };
            let base = linear_base(&factor, parameters)?;
            linear.push((factor, sign * e, base));
        }
    }
    if constant.as_rational().is_none() {
        return Ok(None);
    }
    let mut bases: Vec<Option<LinearBase>> = match fixed {
        Some(fixed) => fixed.to_vec(),
        None => vec![None; parameters.len()],
    };
    if fixed.is_none() {
        for (_, e, base) in &linear {
            if let Some((i, pair)) = base {
                if e % n != 0 && bases[*i].get_or_insert_with(|| pair.clone()) != pair {
                    return Ok(None);
                }
            }
        }
    }
    let mut exponents: Vec<i64> = vec![0; parameters.len()];
    let mut rest: Basic = Basic::one();
    for (factor, e, base) in &linear {
        let of_the_base: Option<usize> = base
            .as_ref()
            .filter(|(i, pair)| bases[*i].clone().unwrap_or_else(identity_base) == *pair)
            .map(|(i, _)| *i);
        if let Some(i) = of_the_base {
            exponents[i] += e;
        } else if e % n == 0 {
            rest = mul(&[rest, pw(factor, &int(e / n))?])?;
        } else {
            return Ok(None);
        }
    }
    let bases: Vec<Option<LinearBase>> = bases
        .into_iter()
        .map(|base| base.filter(|pair| *pair != identity_base()))
        .collect();
    Ok(Some(RootParts {
        constant,
        exponents,
        rest,
        bases,
    }))
}

/// The index of `a` and `u, v` when the irreducible factor `f` is `u*a + v`,
/// `a` a parameter, `u` and `v` integers (`u` positive) (`_linear_base`).
fn linear_base(f: &Basic, parameters: &[Basic]) -> PolyResult<Option<(usize, LinearBase)>> {
    if let Some(i) = parameters.iter().position(|p| p == f) {
        return Ok(Some((i, identity_base())));
    }
    let present: Vec<usize> = (0..parameters.len())
        .filter(|i| symbols(f).contains(&parameters[*i]))
        .collect();
    let &[i] = present.as_slice() else {
        return Ok(None);
    };
    if !is_polynomial(f, std::slice::from_ref(&parameters[i])) {
        return Ok(None);
    }
    let Some(coefficients) = caught(powers_of(f, &parameters[i]))? else {
        return Ok(None);
    };
    if power_degree(&coefficients) != 1 {
        return Ok(None);
    }
    let integer = |k: i64| -> Option<Int> {
        power_get(&coefficients, k)
            .as_rational()
            .filter(|q| q.is_int())
            .map(crate::numbers::numer)
    };
    let (Some(u), Some(v)) = (integer(1), integer(0)) else {
        return Ok(None);
    };
    Ok(Some((i, if u < Int::ZERO { (-u, -v) } else { (u, v) })))
}

/// The coordinates over the rationals of elements of `N(delta, ...)`: over a
/// common denominator, the coordinates in `N` of the coefficients of every
/// monomial in the `delta` (`_parametric_vectors`).
fn parametric_vectors(
    values: &[SparseFracElement<AlgebraicField>],
    ring: &SparsePolynomialRing<AlgebraicField>,
    n: &AlgebraicField,
) -> PolyResult<Vec<Vec<Rat>>> {
    let mut common: PolyElement<AlgebraicField> = ring.one();
    for value in values {
        common = ring.mul(&common, &value.denom);
    }
    let mut numerators: Vec<PolyElement<AlgebraicField>> = Vec::new();
    for value in values {
        numerators.push(ring.mul(&value.numer, &ring.exquo(&common, &value.denom)?));
    }
    let monomials: std::collections::BTreeSet<&Vec<u32>> = numerators.iter().flat_map(|p| p.terms.keys()).collect();
    Ok(numerators
        .iter()
        .map(|p| {
            let coefficients: Vec<Number> = monomials
                .iter()
                .map(|m| p.terms.get(*m).cloned().unwrap_or_else(|| n.zero()))
                .collect();
            number_vectors(&coefficients, n).into_iter().flatten().collect()
        })
        .collect())
}

/// The element `c` of `N(delta, ...)` at `delta = point`; `ZeroDivision` when
/// its denominator vanishes there (`_number_at`).
fn number_at(c: &SparseFracElement<AlgebraicField>, n: &AlgebraicField, point: &[i64]) -> PolyResult<Number> {
    let value = |p: &PolyElement<AlgebraicField>| -> Number {
        let mut total: Number = n.zero();
        for (monomial, coefficient) in &p.terms {
            let mut power: Int = Int::ONE;
            for (exponent, v) in monomial.iter().zip(point) {
                power *= Int::from(*v).pow(*exponent as usize);
            }
            total = n.add(&total, &n.mul(coefficient, &n.from_integer(&power)));
        }
        total
    };
    let denominator: Number = value(&c.denom);
    if n.is_zero(&denominator) {
        return Err(crate::error::zero_division("a pole of the specialization"));
    }
    n.exquo(&value(&c.numer), &denominator)
}

/// The errors of a bad reduction of the places: `ZeroDivisionError`,
/// `NotInvertible`, `ValueError`.
fn is_bad_reduction(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::ZeroDivision(_)
            | PolyError::Value(_)
            | PolyError::Polys(crate::error::PolysErrorKind::NotInvertible, _)
    )
}

/// The product of the `G` of the places, one of each group, for the check that
/// the places stay distinct in a reduction.
struct Collected<D: Domain> {
    places: Vec<Places<D>>,
    product: DensePoly<D>,
    seen: Vec<usize>,
}

impl<D: Domain> Collected<D> {
    fn new(p: &DensePoly<D>) -> Collected<D> {
        Collected {
            places: Vec::new(),
            product: one_like(p),
            seen: Vec::new(),
        }
    }

    /// The reduction of a place above `degree` points; `ZeroDivision` for a
    /// bad one.
    fn push(
        &mut self,
        g: DensePoly<D>,
        w: DensePoly<D>,
        rho: D::Elem,
        group: usize,
        p: &DensePoly<D>,
        n: usize,
        degree: isize,
    ) -> PolyResult<()> {
        if g.degree() != degree || !g.is_squarefree() || g.gcd(p)?.degree() > 0 {
            return Err(crate::error::zero_division("bad reduction of the places"));
        }
        if !self.seen.contains(&group) {
            self.seen.push(group);
            self.product = self.product.mul(&g)?;
        }
        self.places.push(Places::new(g, w, rho, group, p.clone(), n)?);
        Ok(())
    }

    fn finished(self) -> PolyResult<Vec<Places<D>>> {
        if !self.product.is_squarefree() {
            return Err(crate::error::zero_division("places meet"));
        }
        Ok(self.places)
    }
}

type SpecialPlaces = (Vec<Places<AlgebraicField>>, Vec<PlaceAtInfinity<AlgebraicField>>, QPoly);

/// The places at `delta = delta0` (`a = delta0**N`, or `u*a + v = delta0**N`
/// with `u, v` the base of `a`) for the first values of [`POSITIVE_VALUES`] where the reduced differential (`polys`: `M`, `D`, `P`)
/// specializes well ([`good_specialization`]) and the places keep their
/// degrees, stay squarefree, distinct and off the ramified points, with the
/// radicand there; `None` without such values (`_special_places`).
fn special_places(
    finite: &[Places<AlgebraicParametric>],
    infinite: &[PlaceAtInfinity<AlgebraicParametric>],
    polys: &[&ParametricPoly; 3],
    f: &Field<Parametric>,
    n: &AlgebraicField,
    parameters: &[Basic],
    powers: &[i64],
    x: &Basic,
    bases: &[Option<LinearBase>],
) -> PolyResult<Option<SpecialPlaces>> {
    let xs: Symbol = Symbol(x.clone());
    let count: usize = POSITIVE_VALUES.len();
    for i in 0..count {
        let deltas: Vec<i64> = (0..parameters.len())
            .map(|j| POSITIVE_VALUES[(i + j) % count])
            .collect();
        let values: Vec<(Basic, Basic)> = parameters
            .iter()
            .zip(&deltas)
            .zip(powers)
            .zip(bases)
            .map(|(((p, delta), power), base)| {
                let (u, v) = base.clone().unwrap_or_else(identity_base);
                let value: Int = Int::from(*delta).pow(*power as usize) - v;
                (
                    p.clone(),
                    Basic::from_rational(crate::numbers::rat_from_parts(value, u)),
                )
            })
            .collect();
        let Some(special) = specialized(polys, f, &values, x)? else {
            continue;
        };
        if !good_specialization(&special, polys[2].degree(), polys[1].degree())? {
            continue;
        }
        let p0: QPoly = special[2].clone();
        let reduced = (|| -> PolyResult<_> {
            let lifted: Vec<Number> = p0.rep.iter().map(|c| n.from_rational(c)).collect();
            let p0_: KPoly = DensePoly::new(&lifted, n.clone(), xs.clone());
            let at = |q: &DensePoly<AlgebraicParametric>| -> PolyResult<KPoly> {
                let rep: Vec<Number> = q
                    .rep
                    .iter()
                    .map(|c| number_at(c, n, &deltas))
                    .collect::<PolyResult<_>>()?;
                Ok(DensePoly::new(&rep, n.clone(), xs.clone()))
            };
            let mut collected: Collected<AlgebraicField> = Collected::new(&p0_);
            for place in finite {
                let (g0, w0) = (at(&place.g)?, at(&place.w)?);
                let rho0: Number = number_at(&place.rho, n, &deltas)?;
                if n.is_zero(&rho0) {
                    return Err(crate::error::zero_division("bad reduction of the places"));
                }
                let w0: KPoly = w0.rem(&g0)?;
                collected.push(g0, w0, rho0, place.group, &p0_, place.n, place.g.degree())?;
            }
            let finite0: Vec<Places<AlgebraicField>> = collected.finished()?;
            let mut infinite0: Vec<PlaceAtInfinity<AlgebraicField>> = Vec::new();
            for point in infinite {
                let s: Number = number_at(&point.s, n, &deltas)?;
                if n.is_zero(&s) {
                    return Err(crate::error::zero_division("bad reduction at infinity"));
                }
                let rho: Number = number_at(&point.rho, n, &deltas)?;
                infinite0.push(PlaceAtInfinity { s, rho });
            }
            Ok((finite0, infinite0))
        })();
        match reduced {
            Ok((finite0, infinite0)) => return Ok(Some((finite0, infinite0, p0))),
            Err(e) if is_bad_reduction(&e) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

/// Values of the parameters (integers, a different one for each parameter) at
/// which a parametric integral is specialized (`_special_values`).
fn special_values(parameters: &[Basic]) -> Vec<Vec<(Basic, Basic)>> {
    let count: usize = SPECIAL_VALUES.len();
    (0..count)
        .map(|i| {
            parameters
                .iter()
                .enumerate()
                .map(|(j, p)| (p.clone(), int(SPECIAL_VALUES[(i + j) % count])))
                .collect()
        })
        .collect()
}

/// The polynomials over `F` (the rational functions of the parameters) with
/// the values `values` of the parameters, over the rationals, with their
/// degrees; `None` when a coefficient has a pole there (`_specialized`).
fn specialized<D: Domain>(
    polys: &[&DensePoly<D>],
    f: &Field<D>,
    values: &[(Basic, Basic)],
    x: &Basic,
) -> PolyResult<Option<Vec<QPoly>>> {
    let mut found: Vec<QPoly> = Vec::new();
    for p in polys {
        let mut coefficients: Vec<Rat> = Vec::new();
        for c in &p.rep {
            let (numerator, denominator) = fraction(&cancel(&f.expr(c)?)?)?;
            let value: Basic = replaced(&denominator, values)?;
            let numerator_value: Basic = replaced(&numerator, values)?;
            match (numerator_value.as_rational(), value.as_rational()) {
                (Some(a), Some(b)) if !b.is_zero() => coefficients.push(a / b),
                _ => return Ok(None),
            }
        }
        found.push(DensePoly::new(
            &coefficients,
            crate::polys::domains::QQ,
            Symbol(x.clone()),
        ));
    }
    Ok(Some(found))
}

/// Whether `M0, D0, P0` (`M, D, P` at values of the parameters) is a good
/// specialization of the reduced differential `M*y**k/(D*P) dx`: `P0` and `D0`
/// of the generic degrees, squarefree, `D0` coprime to `P0` and to `M0`
/// (`_good_specialization`).
fn good_specialization(special: &[QPoly], degree_p: isize, degree_d: isize) -> PolyResult<bool> {
    let (m0, d0, p0) = (&special[0], &special[1], &special[2]);
    if p0.degree() != degree_p || d0.degree() != degree_d {
        return Ok(false);
    }
    if !p0.is_squarefree() || !d0.is_squarefree() {
        return Ok(false);
    }
    Ok(p0.gcd(d0)?.degree() == 0 && !m0.is_zero() && m0.gcd(d0)?.degree() == 0)
}

type HermiteN<D> = (Vec<(DensePoly<D>, DensePoly<D>)>, DensePoly<D>, DensePoly<D>);

/// The Hermite reduction of `A*y**k dx` on `y**n == P` over the field `F` (the
/// rationals, or the rational functions of the parameters, whose values are
/// then generic): the terms `(S, T)` of the exact part `sum(S*y**k/T)` and `M,
/// D` with `A*y**k == sum((S*y**k/T)') + M*y**k/(D*P)`, `D` squarefree and
/// coprime to `P`; `None` when a pole of order two or more is left at infinity
/// (`_hermite_index_n_over`, and `_hermite_index_n` over the rationals).
fn hermite_index_n<D: Domain>(
    a: &Basic,
    p: &DensePoly<D>,
    n: i64,
    k: i64,
    x: &Basic,
    f: &Field<D>,
) -> PolyResult<Option<HermiteN<D>>> {
    let field: &D = &f.domain;
    let ratio = |p: i64, q: i64| -> PolyResult<D::Elem> { field.exquo(&field.from_int(p), &field.from_int(q)) };
    let xs: Symbol = Symbol(x.clone());
    let (numerator, denominator) = fraction(&cancel(a)?)?;
    let mut m: DensePoly<D> = f.from_expr(&numerator, x)?;
    let mut d: DensePoly<D> = f.from_expr(&denominator, x)?;
    let mut j: usize = 0;
    loop {
        let (quotient, remainder) = d.div(p)?;
        if !remainder.is_zero() {
            break;
        }
        d = quotient;
        j += 1;
    }
    if j == 0 {
        m = m.mul(p)?;
        j = 1;
    }
    let mut terms: Vec<(DensePoly<D>, DensePoly<D>)> = Vec::new();
    let kn: D::Elem = ratio(k, n)?;
    let pd: DensePoly<D> = p.diff(1);
    while j >= 2 {
        crate::timeout::check()?;
        let c: D::Elem = ratio((j as i64 - 1) * n - k, n)?;
        let s: DensePoly<D> = m.mul(&inverse(&d.mul(&pd)?.mul_ground(&c), p)?)?.rem(p)?.neg();
        m = m
            .sub(&d.mul(&s.diff(1).mul(p)?.sub(&s.mul(&pd)?.mul_ground(&c))?)?)?
            .exquo(p)?;
        terms.push((s, p.pow(j - 1)));
        j -= 1;
    }
    loop {
        crate::timeout::check()?;
        let common: DensePoly<D> = m.gcd(&d)?;
        m = m.exquo(&common)?;
        d = d.exquo(&common)?;
        let (_, factors) = d.sqf_list();
        let mut ramified: Option<(DensePoly<D>, usize)> = None;
        for (v, e) in &factors {
            let g: DensePoly<D> = v.gcd(p)?;
            if g.degree() > 0 {
                ramified = Some((g, *e));
                break;
            }
        }
        if let Some((v, e)) = ramified {
            let u_: DensePoly<D> = d.exquo(&v.pow(e))?;
            let p1: DensePoly<D> = p.exquo(&v)?;
            let c: D::Elem = ratio(e as i64 * n - k, n)?;
            let s: DensePoly<D> = m
                .mul(&inverse(&u_.mul(&v.diff(1))?.mul(&p1)?.mul_ground(&c), &v)?)?
                .rem(&v)?
                .neg();
            let subtracted: DensePoly<D> = s
                .diff(1)
                .mul(&v)?
                .mul(&p1)?
                .add(&s.mul(&v)?.mul(&p1.diff(1))?.mul_ground(&kn))?
                .sub(&s.mul(&v.diff(1))?.mul(&p1)?.mul_ground(&c))?;
            m = m.sub(&u_.mul(&subtracted)?)?.exquo(&v)?;
            d = u_.mul(&v.pow(e - 1))?;
            terms.push((s, v.pow(e)));
            continue;
        }
        let multiple: Vec<(DensePoly<D>, usize)> = factors.into_iter().filter(|(_, e)| *e >= 2).collect();
        if multiple.is_empty() {
            break;
        }
        // max by the multiplicity, the first of the largest
        let mut best: usize = 0;
        for (i, (_, e)) in multiple.iter().enumerate() {
            if *e > multiple[best].1 {
                best = i;
            }
        }
        let (v, e) = multiple[best].clone();
        let u_: DensePoly<D> = d.exquo(&v.pow(e))?;
        let c: D::Elem = field.from_int(e as i64 - 1);
        let s: DensePoly<D> = m
            .mul(&inverse(&u_.mul(&v.diff(1))?.mul(p)?.mul_ground(&c), &v)?)?
            .rem(&v)?
            .neg();
        let subtracted: DensePoly<D> = s
            .diff(1)
            .mul(&v)?
            .mul(p)?
            .sub(&s.mul(&v.diff(1))?.mul(p)?.mul_ground(&c))?
            .add(&s.mul(&pd)?.mul(&v)?.mul_ground(&kn))?;
        m = m.sub(&u_.mul(&subtracted)?)?.exquo(&v)?;
        d = u_.mul(&v.pow(e - 1))?;
        terms.push((s, v.pow(e - 1)));
    }
    let (mut q, r) = m.div(&d)?;
    let dp: i64 = p.degree() as i64;
    let mut s: DensePoly<D> = p.with_rep(Vec::new());
    while !q.is_zero() && q.degree() as i64 >= dp - 1 {
        crate::timeout::check()?;
        let i: i64 = q.degree() as i64 - dp + 1;
        let c: D::Elem = field.exquo(&q.LC(), &field.mul(&p.LC(), &ratio(i * n + k * dp, n)?))?;
        let mono: DensePoly<D> = monomial(c, i as usize, field, &xs);
        s = s.add(&mono)?;
        q = q.sub(&mono.diff(1).mul(p)?.add(&mono.mul(&pd)?.mul_ground(&kn))?)?;
    }
    if !s.is_zero() {
        terms.push((s, one_like(p)));
    }
    if !q.is_zero() && n * (q.degree() as i64 + 1 - dp) + k * dp >= gcd_i64(n, dp) {
        return Ok(None);
    }
    let m: DensePoly<D> = q.mul(&d)?.add(&r)?;
    let common: DensePoly<D> = m.gcd(&d)?;
    Ok(Some((terms, m.exquo(&common)?, d.exquo(&common)?)))
}

/// The places of the curve `y**n == P` above the roots of `G` (unramified: `G`
/// coprime to `P`) on the branch `y = W mod G`, where the differential has the
/// residue `rho`; `group` is the index of the norm `rho**n` of the residue
/// (the places above the same roots on the `n` branches share it). Over the
/// field of the residues, or over the residue field of a prime of it
/// ([`Modular`]) (`_Places`): the branch lifted on demand.
struct Places<D: Domain> {
    g: DensePoly<D>,
    w: DensePoly<D>,
    rho: D::Elem,
    group: usize,
    p: DensePoly<D>,
    n: usize,
    /// The branch lifted modulo `G**N` with the inverse of `n*W**(n - 1)`
    /// there, for the largest `N` computed (a cache).
    lifted: std::cell::RefCell<(usize, DensePoly<D>, DensePoly<D>)>,
}

impl<D: Domain> Places<D> {
    fn new(
        g: DensePoly<D>,
        w: DensePoly<D>,
        rho: D::Elem,
        group: usize,
        p: DensePoly<D>,
        n: usize,
    ) -> PolyResult<Places<D>> {
        let start: DensePoly<D> = inverse(&w.pow(n - 1).mul_ground(&p.domain.from_int(n as i64)), &g)?;
        let lifted = std::cell::RefCell::new((1, w.clone(), start));
        Ok(Places {
            g,
            w,
            rho,
            group,
            p,
            n,
            lifted,
        })
    }

    /// `W` with `W**n == P` modulo `G**N`, by Hensel's lifting with the
    /// precision doubled at each step (`W - (W**n - P)*I` and
    /// `I*(2 - n*W**(n - 1)*I)` modulo `G**(2*N)`), continued from the largest
    /// precision computed so far.
    fn branch(&self, big_n: usize) -> PolyResult<DensePoly<D>> {
        let (mut precision, mut w, mut inv) = self.lifted.borrow().clone();
        let k: &D = &self.p.domain;
        let n_: D::Elem = k.from_int(self.n as i64);
        let two: DensePoly<D> = self.g.with_rep(vec![k.from_int(2)]);
        while precision < big_n {
            crate::timeout::check()?;
            precision = (2 * precision).min(big_n);
            let modulus: DensePoly<D> = self.g.pow(precision);
            w = w
                .sub(
                    &power_modulo(&w, self.n as i64, &modulus)?
                        .sub(&self.p)?
                        .mul(&inv)?
                        .rem(&modulus)?,
                )?
                .rem(&modulus)?;
            let derivative: DensePoly<D> = power_modulo(&w, self.n as i64 - 1, &modulus)?.mul_ground(&n_);
            inv = inv
                .mul(&two.sub(&derivative.mul(&inv)?.rem(&modulus)?)?)?
                .rem(&modulus)?;
        }
        *self.lifted.borrow_mut() = (precision, w.clone(), inv);
        w.rem(&self.g.pow(big_n))
    }
}

/// The point at infinity of the curve `y**n == P` with `n` dividing `deg P`
/// where `y ~ s*x**(deg P/n)`, `s` an `n`-th root of the leading coefficient,
/// and the residue `rho` there (`_PlaceAtInfinity`).
struct PlaceAtInfinity<D: Domain> {
    s: D::Elem,
    rho: D::Elem,
}

/// `(beta/m)*(power*log(U) - log(denominator))` with `U = sum(U[i]*y**i)` a
/// function of the curve `y**n == P` and `denominator` a polynomial in `x`,
/// over the field of the residues (`_LogTermN`).
struct LogTermN<D: Domain> {
    beta: D::Elem,
    m: i64,
    u: Vec<DensePoly<D>>,
    denominator: DensePoly<D>,
    power: i64,
}

/// The polynomial of the norms `rho**n` of the residues of `M*y**k/(D*P) dx` on
/// `y**n == P`, `Res_x(D, tau*D'**n*P**(n - k) - M**n)`.
fn residue_norms<D: Domain>(
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    p: &DensePoly<D>,
    n: i64,
    k: i64,
    tau: &Basic,
) -> PolyResult<DensePoly<D>> {
    let nu: usize = n as usize;
    let g1: DensePoly<D> = d.diff(1).pow(nu).mul(&p.pow((n - k) as usize))?;
    Ok(resultant_in(d, &m.pow(nu).neg(), &g1, 1, tau))
}

/// The number field of the constants of a logarithmic part of index `n`, within
/// its limits of degree and time.
fn index_n_field(generators: &[Basic]) -> PolyResult<Option<NumberField>> {
    let found = crate::timeout::attempt_within(Some(FIELD_SECONDS), || {
        NumberField::new(generators, INDEX_N_FIELD_DEGREE)
    })?;
    Ok(found.filter(|nf| nf.degree <= INDEX_N_FIELD_DEGREE))
}

/// The residues at the places, the finite ones first.
fn residues_of<D: Domain>(finite: &[Places<D>], infinite: &[PlaceAtInfinity<D>]) -> Vec<D::Elem> {
    let mut residues: Vec<D::Elem> = finite.iter().map(|place| place.rho.clone()).collect();
    residues.extend(infinite.iter().map(|point| point.rho.clone()));
    residues
}

/// `Some(true)` (not elementary) when the difference left is a nonzero
/// differential of the first kind; anything else is undecided.
fn first_kind_verdict<D: Domain>(
    difference: &[FracElement<D::Elem>],
    p: &DensePoly<D>,
    n: usize,
) -> PolyResult<Option<bool>> {
    Ok(if is_first_kind(difference, p, n)? {
        Some(true)
    } else {
        None
    })
}

/// The logarithms of [`basis_logarithms`] when they give the differential
/// exactly, or the verdict (the end which [`logarithms_index_n`] and
/// [`parametric_logarithms`] share).
fn basis_or_verdict<D: Domain>(
    finite: &[Places<D>],
    infinite: &[PlaceAtInfinity<D>],
    vectors: &[Vec<Rat>],
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    p: &DensePoly<D>,
    n: usize,
    k: usize,
    x: &Symbol,
    search: &TorsionSearch,
) -> PolyResult<Result<Vec<LogTermN<D>>, Option<bool>>> {
    let Some((logs, torsion)) = basis_logarithms(finite, infinite, vectors, p, n, x, search)? else {
        return Ok(Err(None));
    };
    match torsion {
        None => return Ok(Err(None)),
        // a divisor of the basis is not principal at any of its possible
        // orders: not torsion, the integral is not elementary
        Some(false) => return Ok(Err(Some(true))),
        Some(true) => {}
    }
    let difference = logarithmic_difference(&logs, m, d, p, n, k, x)?;
    if difference.iter().any(|c| !c.numer.is_empty()) {
        // every divisor torsion: what is left is a nonzero differential of
        // the first kind, whose integral is not elementary (anything else is
        // a contradiction, left undecided)
        return Ok(Err(first_kind_verdict(&difference, p, n)?));
    }
    Ok(Ok(logs))
}

/// The logarithmic part `sum(beta_j/m_j*log(u_j))` of the reduced differential
/// `M*y**k/(D*P) dx` on `y**n == P` (`D` squarefree and coprime to `P`, simple
/// poles at the finite points, `gcd(k, n) = 1`) and `false`, or `None` and the
/// verdict when it is not found: `true` when the integral is proved not
/// elementary, `None` when it is undecided (`_logarithms_index_n`).
///
/// The residue at the place `(a, y_a)` above a root `a` of `D` is
/// `M(a)*y_a**k/(D'(a)*P(a))`, so the norms `rho**n` of the residues are the
/// roots of [`norm_polynomial`]. The logarithms are searched by orbits first
/// ([`orbit_logarithms`]), then over a basis `beta_j` of the rational span of
/// the residues ([`basis_logarithms`]), over which the residue divisor is
/// `sum(beta_j D_j)`: each `D_j` with `m_j*D_j` principal contributes
/// `beta_j/m_j*log(u_j)`. The differential minus the logarithmic derivatives
/// found is checked to vanish exactly, which it must when the integral is
/// elementary (what is left is a differential of the first kind).
///
/// The order `m_j` tried is the order of `D_j` reduced modulo a prime of the
/// field of the residues ([`TorsionSearch`]: the reduction is injective on the
/// torsion), times the denominator of the coordinates: a `D_j` whose
/// reductions have different orders, or which is not principal at that order,
/// is not torsion, and the integral is not elementary (Risch, Trager: if it
/// were, the residue divisor would be a combination of principal divisors over
/// the basis `beta_j`). When every `D_j` is torsion and the logarithmic
/// derivatives leave a nonzero differential, that differential is of the first
/// kind and the integral is not elementary either. Without such a prime the
/// divisors of the bound of [`superelliptic::torsion_bound`] are tried, and
/// without a bound (a curve of large genus) the multiples up to twelve, a
/// failure being then left undecided.
///
/// When the field of all the residues is too large (degree above
/// [`INDEX_N_FIELD_DEGREE`], or norms which are the roots of a cubic), the
/// logarithmic part is written as sums over the roots of the residues
/// ([`sums_index_n`]), or else one orbit of places may prove the integral not
/// elementary ([`orbit_verdict`]).
fn logarithms_index_n(
    m: &QPoly,
    d: &QPoly,
    p: &QPoly,
    n: i64,
    k: i64,
    x: &Basic,
) -> PolyResult<(Option<Basic>, Option<bool>)> {
    let xs: Symbol = Symbol(x.clone());
    let at_infinity: bool = p.degree() as i64 % n == 0;
    let tau: Basic = fresh("tau", false, false);
    let nu: usize = n as usize;
    // the norms are the values of M**n/(D'**n*P**(n - k)) at the roots of D
    let big_r: QPoly = norm_polynomial(
        d,
        &m.pow(nu).rem(d)?,
        &d.diff(1).pow(nu).mul(&p.pow((n - k) as usize))?.rem(d)?,
        &tau,
    )?;
    let mut norms: Vec<Basic> = Vec::new();
    if big_r.degree() >= 1 {
        let (_, factors) = big_r.factor_list()?;
        if factors.iter().map(|(f, _)| f.degree()).max().unwrap_or(0) > 2 {
            // the n-th roots of the roots of a cubic are nested radicals of
            // Cardano's formula: their number field is beyond the bound below
            // and its construction does not finish; sums over the roots of the
            // residues, or an orbit of places may still prove the integral not
            // elementary
            return over_the_roots(m, d, p, n, k, x, &big_r);
        }
        match residue_values(&rationals(), &big_r, &tau)? {
            Some(values) => norms = values,
            None => return over_the_roots(m, d, p, n, k, x, &big_r),
        }
    }
    let z: Basic = fresh("z", false, false);
    let Some(zeta) = primitive_root_of_unity(n, &z)? else {
        return Ok((None, None));
    };
    let mut generators: Vec<Basic> = vec![zeta.clone()];
    let mut principal_roots: Vec<Basic> = Vec::new();
    for value in &norms {
        let Some(root) = preferably_real_root(value, n, &z)? else {
            // the residues are not written in radicals (the square roots of
            // irrational norms, for n = 2)
            return over_the_roots(m, d, p, n, k, x, &big_r);
        };
        principal_roots.push(root.clone());
        generators.push(root);
    }
    let kappa: Rat = if at_infinity {
        residue_at_infinity(m, d, p, n, k)?
    } else {
        Rat::ZERO
    };
    let mut s0: Option<Basic> = None;
    if kappa != Rat::ZERO {
        let Some(s) = preferably_real_root(&Basic::from_rational(p.LC()), n, &z)? else {
            return Ok((None, None));
        };
        generators.push(s.clone());
        s0 = Some(s);
    }
    let mut distinct: Vec<Basic> = Vec::new();
    for g in &generators {
        if g.as_rational().is_none() && !distinct.contains(g) {
            distinct.push(g.clone());
        }
    }
    distinct.sort_by_key(|g| g.to_string());
    if distinct.is_empty() {
        // (n = 2 with rational residues: the field is that of the rationals)
        distinct.push(Basic::one());
    }
    let Some(nf) = index_n_field(&distinct)? else {
        if big_r.degree() >= 1 {
            return over_the_roots(m, d, p, n, k, x, &big_r);
        }
        return Ok((None, None));
    };
    let l: Field<AlgebraicField> = algebraic(&nf);
    let kf: &AlgebraicField = &nf.field;
    let coordinate = |e: &Basic| -> PolyResult<Number> {
        if e.as_rational().is_some() {
            return l.element(e);
        }
        nf.coordinates
            .iter()
            .find(|(g, _)| g == e)
            .map(|(_, c)| c.clone())
            .ok_or_else(|| PolyError::Value(format!("{} is not a generator", e)))
    };
    let (m_, d_, p_) = (l.poly(m)?, l.poly(d)?, l.poly(p)?);
    let zeta_: Number = coordinate(&zeta)?;
    let rhos: Vec<Number> = principal_roots.iter().map(coordinate).collect::<PolyResult<_>>()?;
    let Some(finite) = finite_places(&m_, &d_, &p_, n, k, &rhos, &zeta_)? else {
        return Ok((None, None));
    };
    let infinite: Vec<PlaceAtInfinity<AlgebraicField>> = match &s0 {
        Some(s0) => infinite_places(&coordinate(s0)?, &kf.from_rational(&kappa), n, k, &zeta_, kf),
        None => Vec::new(),
    };
    if finite.is_empty() && infinite.is_empty() {
        // no residue and simple poles only: a nonzero differential of the
        // first kind, whose integral is not elementary
        let difference = logarithmic_difference(&[], &m_, &d_, &p_, nu, k as usize, &xs)?;
        return Ok((None, first_kind_verdict(&difference, &p_, nu)?));
    }
    let search: TorsionSearch = TorsionSearch::new(&finite, &infinite, kf, p, nu, &xs)?;
    let p_expr: Basic = rationals().poly_expr(p)?;
    // the orbit form first (a function of divisor m*(n*Q - sum of the
    // conjugates of Q) for each orbit of places, which has a plain
    // representative), the basis form when an orbit is not torsion by itself
    // or the residues of different orbits are dependent
    if let Some(logs) = orbit_logarithms(&finite, &infinite, &zeta_, &p_, nu, &xs, &search)? {
        if logarithmic_derivative_matches(&logs, &m_, &d_, &p_, nu, k as usize, &xs)? {
            return Ok((Some(real_logarithms(&logs, &l, &p_expr, nu, x)?), Some(false)));
        }
    }
    let vectors: Vec<Vec<Rat>> = number_vectors(&residues_of(&finite, &infinite), kf);
    match basis_or_verdict(
        &finite, &infinite, &vectors, &m_, &d_, &p_, nu, k as usize, &xs, &search,
    )? {
        Ok(logs) => Ok((Some(real_logarithms(&logs, &l, &p_expr, nu, x)?), Some(false))),
        Err(verdict) => Ok((None, verdict)),
    }
}

/// The result of [`logarithms_index_n`] when the field of all the residues is
/// too large or not written in radicals: the logarithmic part as sums over the
/// roots of the residues ([`sums_index_n`]), or the verdict of one orbit of
/// places ([`orbit_verdict`]), or that of all the residues over their
/// splitting field ([`splitting_verdict`]) (`_over_the_roots`).
fn over_the_roots(
    m: &QPoly,
    d: &QPoly,
    p: &QPoly,
    n: i64,
    k: i64,
    x: &Basic,
    big_r: &QPoly,
) -> PolyResult<(Option<Basic>, Option<bool>)> {
    let sums = crate::timeout::attempt_within(Some(FIELD_SECONDS * 15.0), || sums_index_n(m, d, p, n, k, x, big_r))?;
    if let Some(sums) = sums {
        if sums.found.is_some() {
            return Ok((sums.found, Some(false)));
        }
        if sums.nonelementary == Some(true) {
            return Ok((None, Some(true)));
        }
    }
    let verdict: Option<bool> = orbit_verdict(m, d, p, n, k, x, big_r)?;
    if verdict.is_some() {
        return Ok((None, verdict));
    }
    let found = crate::timeout::attempt_within(Some(FIELD_SECONDS * 15.0), || {
        splitting_verdict(m, d, p, n, k, x, big_r)
    })?
    .flatten();
    Ok((None, found.filter(|v| *v)))
}

/// The largest degree of the splitting field of the residues in
/// [`splitting_verdict`] (`_SPLITTING_FIELD_DEGREE`).
const SPLITTING_FIELD_DEGREE: usize = 24;

/// The coefficients of a rational polynomial in the number field `k`.
fn rational_in(k: &AlgebraicField, f: &[Rat]) -> Vec<Number> {
    f.iter().map(|c| k.from_rational(c)).collect()
}

/// The splitting field over the rationals of the product of `polynomials`
/// (rational coefficients, highest degree first), built exactly by primitive
/// elements (`puiseux::adjoin_root`: no root is evaluated numerically), as a
/// field whose elements have no sign (`AlgebraicField::unordered`); `None`
/// when its degree exceeds `bound` (`_splitting_field`).
fn splitting_field(polynomials: &[Vec<Rat>], bound: usize) -> PolyResult<Option<AlgebraicField>> {
    use crate::polys::puiseux::{adjoin_root, factor_over};
    let mut k: AlgebraicField = crate::polys::puiseux::rationals();
    for f in polynomials {
        loop {
            crate::timeout::check()?;
            // (the first of the least length)
            let least: Option<Vec<Number>> = factor_over(&k, &rational_in(&k, f))?
                .into_iter()
                .map(|(g, _)| g)
                .filter(|g| g.len() > 2)
                .min_by_key(|g| g.len());
            let Some(g) = least else {
                break;
            };
            if k.degree * (g.len() - 1) > bound {
                return Ok(None);
            }
            (k, _, _) = adjoin_root(&k, &g)?;
        }
    }
    if k.degree == 1 {
        return Ok(None);
    }
    AlgebraicField::unordered(k.minpoly.clone(), k.alpha_expr.clone()).map(Some)
}

/// The roots in `k` of the polynomial `f` with rational coefficients (those of
/// its linear factors over `k`) (`_roots_in`).
fn roots_in(k: &AlgebraicField, f: &[Rat]) -> PolyResult<Vec<Number>> {
    let mut found: Vec<Number> = Vec::new();
    for (g, _) in crate::polys::puiseux::factor_over(k, &rational_in(k, f))? {
        if g.len() == 2 {
            found.push(k.neg(&k.quo(&g[1], &g[0])?));
        }
    }
    Ok(found)
}

/// `t**n - c` (highest degree first).
fn pure_binomial(n: usize, c: &Rat) -> Vec<Rat> {
    let mut f: Vec<Rat> = vec![Rat::ZERO; n + 1];
    f[0] = Rat::ONE;
    f[n] = -c;
    f
}

/// The verdict on `M*y**k/(D*P) dx` on `y**n == P` over the splitting field
/// `K` of the residues (degree at most [`SPLITTING_FIELD_DEGREE`]), when they
/// have no closed form or their field is too large for the closed forms: the
/// places of [`finite_places`] and [`infinite_places`] over `K`, Trager's
/// divisors over a basis of the rational span of all the residues
/// ([`basis_logarithms`], the orders of [`TorsionSearch`]). `Some(true)` when
/// one of them is proved not torsion, or every one is torsion and a nonzero
/// differential of the first kind is left (Risch, Trager); `Some(false)` when
/// the logarithmic derivatives found account for the whole differential
/// (elementary, without the expressions of the logarithms over `K`); `None`
/// otherwise (`_splitting_verdict`).
///
/// The residues at the places above the roots of `D` are the roots of
/// `R(t**n)` (`R` the polynomial of their `n`-th powers), those at infinity
/// `-(s*zeta**l)**k*kappa` with `s**n == lc(P)`: `K` is the splitting field of
/// `R(t**n)*(t**n - lc(P))*(t**n - 1)`, which contains them all and the `n`-th
/// roots of unity, so that no residue is left out of the span (a basis of a
/// smaller span would decide nothing).
fn splitting_verdict(
    m: &QPoly,
    d: &QPoly,
    p: &QPoly,
    n: i64,
    k: i64,
    x: &Basic,
    big_r: &QPoly,
) -> PolyResult<Option<bool>> {
    let xs: Symbol = Symbol(x.clone());
    let nu: usize = n as usize;
    let mut stretched: Vec<Vec<Rat>> = Vec::new();
    let (_, factors) = big_r.factor_list()?;
    for (f, _) in &factors {
        if f.degree() >= 1 && !f.TC().is_zero() {
            let mut inner: Vec<Rat> = vec![Rat::ZERO; nu * f.degree() as usize + 1];
            for (i, c) in f.rep.iter().enumerate() {
                inner[i * nu] = c.clone();
            }
            stretched.push(inner);
        }
    }
    let kappa: Rat = if p.degree() as i64 % n == 0 {
        residue_at_infinity(m, d, p, n, k)?
    } else {
        Rat::ZERO
    };
    let leading: Vec<Rat> = pure_binomial(nu, &p.LC());
    let of_unity: Vec<Rat> = pure_binomial(nu, &Rat::ONE);
    let mut polynomials: Vec<Vec<Rat>> = stretched.clone();
    if !kappa.is_zero() {
        polynomials.push(leading.clone());
    }
    polynomials.push(of_unity.clone());
    let Some(kf) = splitting_field(&polynomials, SPLITTING_FIELD_DEGREE)? else {
        return Ok(None);
    };
    let is_primitive =
        |r: &Number| -> bool { (1..nu).filter(|d| nu % d == 0).all(|d| kf.pow(r, d as u64) != kf.one()) };
    let Some(zeta) = roots_in(&kf, &of_unity)?.into_iter().find(is_primitive) else {
        return Ok(None);
    };
    let mut rhos: Vec<Number> = Vec::new();
    let mut norms: Vec<Number> = Vec::new();
    for f in &stretched {
        for rho in roots_in(&kf, f)? {
            let norm_: Number = kf.pow(&rho, n as u64);
            if !norms.contains(&norm_) {
                norms.push(norm_);
                rhos.push(rho);
            }
        }
    }
    let over = |q: &QPoly| -> KPoly { DensePoly::new(&rational_in(&kf, &q.rep), kf.clone(), xs.clone()) };
    let (m_, d_, p_) = (over(m), over(d), over(p));
    let Some(finite) = finite_places(&m_, &d_, &p_, n, k, &rhos, &zeta)? else {
        return Ok(None);
    };
    let mut infinite: Vec<PlaceAtInfinity<AlgebraicField>> = Vec::new();
    if !kappa.is_zero() {
        let Some(s) = roots_in(&kf, &leading)?.into_iter().next() else {
            return Ok(None);
        };
        infinite = infinite_places(&s, &kf.from_rational(&kappa), n, k, &zeta, &kf);
    }
    if finite.is_empty() && infinite.is_empty() {
        return Ok(None);
    }
    let search: TorsionSearch = TorsionSearch::new(&finite, &infinite, &kf, p, nu, &xs)?;
    let vectors: Vec<Vec<Rat>> = number_vectors(&residues_of(&finite, &infinite), &kf);
    // (a divisor of the basis is not principal at any of its possible orders:
    // not torsion, the integral is not elementary)
    Ok(
        match basis_or_verdict(
            &finite, &infinite, &vectors, &m_, &d_, &p_, nu, k as usize, &xs, &search,
        )? {
            Ok(_) => Some(false),
            Err(verdict) => verdict,
        },
    )
}

/// The largest degree of the field of one orbit of residues in
/// [`orbit_verdict`].
const ORBIT_FIELD_DEGREE: usize = 24;

/// `Some(true)` when the integral of `M*y**k/(D*P) dx` on `y**n == P` is proved
/// not elementary by one orbit of finite places, when the field of all the
/// residues is too large (`None` otherwise) (`_orbit_verdict`).
///
/// The residues at the places above the roots where the norm `rho**n` is a
/// root `nu` of a factor `f` of `R` are `zeta**l*alpha`, `alpha**n == nu`. If
/// `nu/nu'` is not an `n`-th power in the field `K` of `zeta` and of all the
/// norms for every other norm `nu'`, then `alpha` is not in the `K`-span of
/// the other roots (Kummer theory: they are eigenvectors of the Galois group
/// of distinct characters), so the rational span of the residues is the direct
/// sum of the span of the orbit and of the others, and the divisors of the
/// coordinates on a basis of the orbit's span are among those which must be
/// torsion if the integral is elementary (Risch, Trager). Not being an `n`-th
/// power is checked modulo a prime `p = 1 (mod n)` where all the norms are
/// distinct roots of `R` (`p` splits completely in `K`, and an `n`-th power
/// stays one modulo `p`); it holds for one root of `f` if it holds for one
/// root of `f` modulo `p` (the Galois group permutes the roots of `f` and the
/// other norms). The orbit's divisors are then tested over `QQ(zeta, alpha)`
/// alone ([`TorsionSearch`]). The norm of the residues at infinity is one of
/// the others.
fn orbit_verdict(
    m: &QPoly,
    d: &QPoly,
    p: &QPoly,
    n: i64,
    k: i64,
    x: &Basic,
    big_r: &QPoly,
) -> PolyResult<Option<bool>> {
    let (_, factors) = big_r.factor_list()?;
    let mut norm_factors: Vec<QPoly> = Vec::new();
    for (f, _) in &factors {
        if f.degree() >= 1 && !f.TC().is_zero() {
            norm_factors.push(f.monic()?);
        }
    }
    if norm_factors.is_empty() {
        return Ok(None);
    }
    let mut product: QPoly = one_like(big_r);
    for f in &norm_factors {
        product = product.mul(f)?;
    }
    if p.degree() as i64 % n == 0 {
        // the residues -s**k*kappa*zeta**(l*k) at infinity, of norm
        // (-kappa)**n*lc(P)**k, are among the others
        let kappa: Rat = residue_at_infinity(m, d, p, n, k)?;
        if !kappa.is_zero() {
            let norm: Rat = rat_power(&-kappa, n as usize) * rat_power(&p.LC(), k as usize);
            product = product.mul(&big_r.with_rep(vec![Rat::ONE, -norm]))?;
        }
    }
    let integral: Vec<Int> = cleared(&product.rep);
    let n_: u64 = n as u64;
    let mut prime: u64 = n_;
    let mut independent: Vec<&QPoly> = Vec::new();
    for _ in 0..MODULAR_PRIMES {
        crate::timeout::check()?;
        prime = superelliptic::nextprime_u64(prime)?;
        let reduced: Vec<u64> = modulo(&integral, prime);
        if prime % n_ != 1 || reduced[0] == 0 || reduced[reduced.len() - 1] == 0 {
            continue;
        }
        let roots: Vec<u64> = (1..prime).filter(|r| value_modulo(&reduced, *r, prime) == 0).collect();
        if roots.len() != integral.len() - 1 {
            continue;
        }
        let exponent: u64 = (prime - 1) / n_;
        for f in &norm_factors {
            let f_modular: Vec<u64> = modulo(&cleared(&f.rep), prime);
            let alone = |r: &u64| -> PolyResult<bool> {
                let inverse_: u64 = modular_inverse(*r, prime);
                Ok(roots
                    .iter()
                    .filter(|other| *other != r)
                    .all(|other| power_mod(product_mod(*other, inverse_, prime), exponent, prime) != 1))
            };
            for r in roots.iter().filter(|r| value_modulo(&f_modular, **r, prime) == 0) {
                if alone(r)? {
                    independent.push(f);
                    break;
                }
            }
        }
        break;
    }
    independent.sort_by_key(|f| f.degree());
    for f in independent {
        let verdict =
            crate::timeout::attempt_within(Some(FIELD_SECONDS * 5.0), || orbit_is_torsion(m, d, p, n, k, x, f))?;
        if verdict.flatten() == Some(false) {
            return Ok(Some(true));
        }
    }
    Ok(None)
}

/// The integer polynomial `common*f`, `common` the least common multiple of
/// the denominators.
fn cleared(f: &[Rat]) -> Vec<Int> {
    let common: Int = f
        .iter()
        .fold(Int::ONE, |c, a| crate::numbers::lcm(&c, &crate::numbers::denom(a)));
    f.iter()
        .map(|a| crate::numbers::numer(a) * (&common / crate::numbers::denom(a)))
        .collect()
}

/// The coefficients modulo `p`.
fn modulo(f: &[Int], p: u64) -> Vec<u64> {
    f.iter().map(|c| superelliptic::int_modulo(c, p)).collect()
}

/// Whether the divisors of the coordinates of the residues of one orbit of
/// places, those where the norm is a root of `f` (on a basis of their rational
/// span), are torsion: `false` when one is proved not to be, `true` when all
/// are, `None` when undecided (`_orbit_is_torsion`).
fn orbit_is_torsion(m: &QPoly, d: &QPoly, p: &QPoly, n: i64, k: i64, x: &Basic, f: &QPoly) -> PolyResult<Option<bool>> {
    let xs: Symbol = Symbol(x.clone());
    let nu: usize = n as usize;
    let mut inner: Vec<Int> = vec![Int::ZERO; nu * f.degree() as usize + 1];
    for (i, c) in cleared(&f.rep).into_iter().enumerate() {
        inner[i * nu] = c;
    }
    let Some((field, zeta, alpha)) = orbit_field(&inner, nu)? else {
        return Ok(None);
    };
    let over = |q: &QPoly| -> KPoly {
        let rep: Vec<Number> = q.rep.iter().map(|c| field.from_rational(c)).collect();
        DensePoly::new(&rep, field.clone(), xs.clone())
    };
    let (m_, d_, p_) = (over(m), over(d), over(p));
    let Some(places) = finite_places(&m_, &d_, &p_, n, k, &[alpha], &zeta)? else {
        return Ok(None);
    };
    let search: TorsionSearch = TorsionSearch::new(&places, &[], &field, p, nu, &xs)?;
    let Some((chosen, coordinates)) = rational_basis_of(&number_vectors(&residues_of(&places, &[]), &field)) else {
        return Ok(None);
    };
    let mut torsion: Option<bool> = Some(true);
    for j in 0..chosen.len() {
        let c_finite: Vec<Rat> = coordinates.iter().map(|row| row[j].clone()).collect();
        let n0: i64 = common_denominator(&c_finite);
        let candidates: Candidates = search.candidates(&c_finite, &[], n0, &Rat::ZERO)?;
        let mut principal: bool = false;
        for t in &candidates.orders {
            if function_with_divisor_n(&places, &c_finite, &[], &[], t * n0, &p_, nu, &xs, 0, None)?.is_some() {
                principal = true;
                break;
            }
        }
        if !principal {
            if candidates.decisive {
                return Ok(Some(false));
            }
            torsion = None;
        }
    }
    Ok(torsion)
}

/// The least common multiple of the denominators.
fn common_denominator(values: &[Rat]) -> i64 {
    let n0: Int = values
        .iter()
        .fold(Int::ONE, |n0, c| crate::numbers::lcm(&n0, &crate::numbers::denom(c)));
    i64::try_from(&n0).unwrap_or(i64::MAX)
}

/// The largest degree of an irreducible factor of the residue polynomial whose
/// roots are summed over in [`sums_index_n`].
const SUM_FIELD_DEGREE: isize = 24;

thread_local! {
    /// The variable of the sums over the roots of [`sums_index_n`], one for all
    /// of them, so that equal sums of two components are one term
    /// (`_SUM_VARIABLE`).
    static SUM_VARIABLE: Basic = Dummy::new("t", &[]).0;
}

/// The logarithmic part of [`sums_index_n`] (`found`), or the verdict without
/// it (`nonelementary`: `true` when a nonzero differential of the first kind is
/// left, `None` otherwise) (`_SumsIndexN`).
struct SumsIndexN {
    found: Option<Basic>,
    nonelementary: Option<bool>,
}

impl SumsIndexN {
    fn found(e: Basic) -> SumsIndexN {
        SumsIndexN {
            found: Some(e),
            nonelementary: Some(false),
        }
    }

    fn left(nonelementary: Option<bool>) -> SumsIndexN {
        SumsIndexN {
            found: None,
            nonelementary,
        }
    }
}

/// The logarithmic part of `M*y**k/(D*P) dx` on `y**n == P` (simple poles at
/// the finite points, `gcd(k, n) = 1`) as sums over the roots of the
/// irreducible factors `h` of the polynomial `R(t**n)` of the residues at the
/// finite places (`R` that of their norms, [`logarithms_index_n`]), when the
/// field of all the residues is too large to be built; the residues at infinity
/// (`n` dividing `deg P`) are those of what is left, `M'*y**k/P dx`, whose
/// logarithms are found by [`logarithms_index_n`] over the small field of the
/// points at infinity (`_sums_index_n`).
///
/// For a root `alpha` of `h` the places `Q_alpha` of residue `alpha` are those
/// above the roots of `G = gcd(D, M**n - alpha**n*D'**n*P**(n - k))` on the
/// branch `y**k = alpha*D'*P/M`, defined over `QQ(alpha) = QQ[t]/(h)`; the
/// residues of the places above one root of `D` are `rho*zeta**(l*k)`, of sum
/// zero, so that the residue divisor is `sum(alpha*E_alpha)` with `E_alpha =
/// Q_alpha - (deg G/g)*I`, `I` the sum of the `g = gcd(n, deg P)` points at
/// infinity. When `E_alpha` is torsion over `QQ(alpha)` (its order from
/// [`TorsionSearch`], the function `w` of divisor `m*E_alpha` by
/// [`function_with_divisor_n`], written as a power when it is one), the term of
/// every conjugate of `alpha` is `alpha/m*log(w(alpha, x, y))`: the integrand
/// has rational coefficients, so the conjugate functions have the conjugate
/// divisors (Bronstein's sums over the roots, [`logsums`]). The sum of the
/// logarithmic derivatives over the roots of each `h` is a trace over `QQ(x)`
/// ([`logsums::trace_of_fraction`]), compared exactly with the differential:
/// when they differ (and there is no residue at infinity) the difference has no
/// residue and simple poles at most, a differential of the first kind, whose
/// integral is not elementary when it is not zero (Risch, Trager), which
/// [`is_first_kind`] checks. A quadratic `h` with real roots gives its two
/// terms explicitly (unless `rootsum=True`), the others a `RootSum`. `E_alpha`
/// is torsion when the integral is elementary and the residues of the places
/// above different roots of `D` are independent over the rationals, `n` prime;
/// otherwise (a divisor not torsion by itself, a factor of degree above
/// [`SUM_FIELD_DEGREE`]) nothing is decided here.
fn sums_index_n(m: &QPoly, d: &QPoly, p: &QPoly, n: i64, k: i64, x: &Basic, big_r: &QPoly) -> PolyResult<SumsIndexN> {
    let choice: Option<bool> = logsums::rootsum_choice();
    if choice == Some(false) {
        // the explicit form always: the closed forms of the residues
        return Ok(SumsIndexN::left(None));
    }
    let qq = crate::polys::domains::QQ;
    let xs: Symbol = Symbol(x.clone());
    let (nu, ku): (usize, usize) = (n as usize, k as usize);
    let degree: i64 = p.degree() as i64;
    let g: i64 = gcd_i64(n, degree);
    let (a, b) = bezout(k, n);
    let t: Basic = SUM_VARIABLE.with(|t| t.clone());
    let y: Basic = pw(&p.to_expr()?, &Basic::from_rational(crate::numbers::rat(1, n)))?;
    let qx: FractionField<Rationals> = FractionField::new(PolynomialRing::new(qq, &name_of(x)));
    let mut totals: Vec<FracElement<Rat>> = vec![qx.zero(); nu];
    let mut terms: Vec<Basic> = Vec::new();
    let (_, norm_factors) = big_r.factor_list()?;
    for (f, _) in &norm_factors {
        if f.degree() < 1 || f.TC().is_zero() {
            // a zero residue
            continue;
        }
        let mut inner: Vec<Rat> = vec![Rat::ZERO; nu * f.degree() as usize + 1];
        for (i, c) in f.rep.iter().enumerate() {
            inner[i * nu] = c.clone();
        }
        let (_, factors) = DensePoly::new(&inner, qq, Symbol(t.clone())).factor_list()?;
        for (h, _) in &factors {
            crate::timeout::check()?;
            if h.degree() > SUM_FIELD_DEGREE {
                return Ok(SumsIndexN::left(None));
            }
            let monic: QPoly = h.monic()?;
            let field: AlgebraicField = logsums::root_field(&monic.rep, &t)?;
            let alpha: Number = field.alpha();
            let (m_, d_, p_) = (
                logsums::lifted(m, &field),
                logsums::lifted(d, &field),
                logsums::lifted(p, &field),
            );
            let dd: KPoly = d_.diff(1);
            let norm_: Number = field.pow(&alpha, n as u64);
            let big_g: KPoly = d_.gcd(
                &m_.pow(nu)
                    .sub(&dd.pow(nu).mul(&p_.pow((n - k) as usize))?.mul_ground(&norm_))?,
            )?;
            if big_g.degree() == 0 {
                return Ok(SumsIndexN::left(None));
            }
            let w_k: KPoly = dd
                .mul(&p_)?
                .mul(&inverse(&m_, &big_g)?)?
                .mul_ground(&alpha)
                .rem(&big_g)?;
            let w: KPoly = power_modulo(&w_k, a, &big_g)?
                .mul(&power_modulo(&p_, b, &big_g)?)?
                .rem(&big_g)?;
            let rate: Rat = crate::numbers::rat(big_g.degree() as i64, g);
            let place: [Places<AlgebraicField>; 1] = [Places::new(big_g, w, alpha.clone(), 0, p_.clone(), nu)?];
            let n0: i64 = common_denominator(std::slice::from_ref(&rate));
            let search: TorsionSearch = TorsionSearch::new(&place, &[], &field, p, nu, &xs)?;
            let mut found: Option<(Vec<KPoly>, KPoly)> = None;
            let mut order: i64 = n0;
            for multiple in search.candidates(&[Rat::ONE], &[], n0, &rate)?.orders {
                order = multiple * n0;
                let extra: i64 = int_of_rat_toward_zero(&(&rate * Rat::from(order)));
                found = function_with_divisor_n(&place, &[Rat::ONE], &[], &[], order, &p_, nu, &xs, extra, None)?;
                if found.is_some() {
                    break;
                }
            }
            let Some((function, _)) = found else {
                return Ok(SumsIndexN::left(None));
            };
            let (function, power) = root_on_the_curve(&function, &place[0], order as usize, &p_, nu, &xs)?;
            let function: Vec<KPoly> = logsums::smallest_scaling(function, &field)?;
            let term: LogTermN<AlgebraicField> = LogTermN {
                beta: alpha.clone(),
                m: order,
                u: function.clone(),
                denominator: one_like(&p_),
                power,
            };
            let zero: KPoly = p_.with_rep(Vec::new());
            let derivative = logarithmic_difference(&[term], &zero, &d_, &p_, nu, ku, &xs)?;
            for (total, r_i) in totals.iter_mut().zip(&derivative) {
                if r_i.numer.is_empty() {
                    continue;
                }
                let (numerator, denominator) = logsums::trace_of_fraction(
                    &p_.with_rep(r_i.numer.clone()),
                    &p_.with_rep(r_i.denom.clone()),
                    &field,
                )?;
                // the difference with M = 0 is minus the logarithmic derivative
                let quotient: FracElement<Rat> =
                    qx.exquo(&qx.from_ring(&numerator.rep), &qx.from_ring(&denominator.rep))?;
                *total = qx.sub(total, &quotient);
            }
            let mut parts: Vec<Basic> = Vec::new();
            for (i, w_i) in function.iter().enumerate() {
                if !w_i.is_zero() {
                    parts.push(mul(&[logsums::poly_expr(w_i, &t)?, pw(&y, &int(i as i64))?])?);
                }
            }
            let argument: Basic = add(&parts)?;
            let scale: Rat = crate::numbers::rat(power, order);
            let explicit: Option<Vec<Basic>> = if h.degree() == 1 || (h.degree() == 2 && choice.is_none()) {
                explicit_roots(&monic)?
            } else {
                None
            };
            match explicit {
                Some(values) => {
                    for value in values {
                        let at_root: Basic = expand(&replaced(&argument, &[(t.clone(), value.clone())])?)?;
                        // (the rational factor distributed over a sum first, as Python's products)
                        let coefficient: Basic = mul(&[Basic::from_rational(scale.clone()), value])?;
                        terms.push(mul(&[coefficient, log(&at_root)?])?);
                    }
                }
                None => terms.push(logsums::logarithm_sum(&h.rep, &t, &scale, &argument)?),
            }
        }
    }
    let expected: FracElement<Rat> = qx.exquo(&qx.from_ring(&m.rep), &qx.from_ring(&d.mul(p)?.rep))?;
    let difference: Vec<FracElement<Rat>> = totals
        .iter()
        .enumerate()
        .map(|(i, total)| {
            if i == ku {
                qx.sub(&expected, total)
            } else {
                qx.neg(total)
            }
        })
        .collect();
    if difference.iter().all(|c| c.numer.is_empty()) {
        return Ok(SumsIndexN::found(add(&terms)?));
    }
    if degree % n == 0
        && difference
            .iter()
            .enumerate()
            .all(|(i, c)| i == ku || c.numer.is_empty())
    {
        // the residues at infinity: what is left has its poles there and at
        // the ramified points only (simple ones, with no residue), so it is
        // M'*y**k/P dx with M' a polynomial
        let left: &FracElement<Rat> = &difference[ku];
        let (quotient, remainder) = p
            .with_rep(left.numer.clone())
            .mul(p)?
            .div(&p.with_rep(left.denom.clone()))?;
        if !remainder.is_zero() {
            return Ok(SumsIndexN::left(None));
        }
        let (logs, verdict) = logarithms_index_n(&quotient, &one_like(p), p, n, k, x)?;
        if let Some(logs) = logs {
            terms.push(logs);
            return Ok(SumsIndexN::found(add(&terms)?));
        }
        // what is left not elementary: neither is the differential
        return Ok(SumsIndexN::left(verdict.filter(|v| *v)));
    }
    // every residue matched: a nonzero differential of the first kind is left,
    // whose integral is not elementary (anything else is a contradiction, left
    // undecided)
    Ok(SumsIndexN::left(first_kind_verdict(&difference, p, nu)?))
}

/// The roots of the monic `h` of degree one, or of degree two with real roots,
/// in closed form (`None` otherwise) (`_explicit_roots`).
fn explicit_roots(h: &QPoly) -> PolyResult<Option<Vec<Basic>>> {
    if h.degree() == 1 {
        return Ok(Some(vec![Basic::from_rational(-&h.rep[1])]));
    }
    if h.degree() != 2 {
        return Ok(None);
    }
    let (b, c) = (&h.rep[1], &h.rep[2]);
    let discriminant: Rat = b * b - Rat::from(4) * c;
    if discriminant <= Rat::ZERO {
        return Ok(None);
    }
    let half: Basic = mul(&[Basic::half(), sqrt(&Basic::from_rational(discriminant))?])?;
    let middle: Basic = Basic::from_rational(-b / Rat::from(2));
    Ok(Some(vec![add(&[middle.clone(), half.clone()])?, sub(&middle, &half)?]))
}

/// `QQ(zeta, alpha)` with `zeta` a primitive `n`-th root of unity and `alpha` a
/// root of the integer polynomial `inner` (a root of an irreducible factor),
/// and the two as its elements; `None` beyond [`ORBIT_FIELD_DEGREE`]
/// (`_orbit_field`).
fn orbit_field(inner: &[Int], n: usize) -> PolyResult<Option<(AlgebraicField, Number, Number)>> {
    let Some(zeta) = algebraic_roots(&cyclotomic_polynomial(n))?.into_iter().next() else {
        return Ok(None);
    };
    let Some(alpha) = algebraic_roots(inner)?.into_iter().next() else {
        return Ok(None);
    };
    if alpha.degree() > ORBIT_FIELD_DEGREE {
        return Ok(None);
    }
    let (theta, p, q) = primitive_element(&zeta, &alpha)?;
    if theta.degree() > ORBIT_FIELD_DEGREE {
        return Ok(None);
    }
    let k: AlgebraicField = AlgebraicField::unordered(monic_minpoly(&theta.minpoly()), fresh("theta", false, false))?;
    let (zeta_, alpha_) = (horner(&p, &k.alpha(), &k), horner(&q, &k.alpha(), &k));
    Ok(Some((k, zeta_, alpha_)))
}

/// `a*b` modulo `p`.
fn product_mod(a: u64, b: u64, p: u64) -> u64 {
    (a as u128 * b as u128 % p as u128) as u64
}

/// `a**e` modulo `p` (`_power_mod`).
fn power_mod(a: u64, e: u64, p: u64) -> u64 {
    let (mut result, mut a, mut e): (u64, u64, u64) = (1, a % p, e);
    while e != 0 {
        if e & 1 == 1 {
            result = product_mod(result, a, p);
        }
        a = product_mod(a, a, p);
        e >>= 1;
    }
    result
}

/// The `n`-th cyclotomic polynomial (integer coefficients, highest degree
/// first) (`_cyclotomic_polynomial`).
fn cyclotomic_polynomial(n: usize) -> Vec<Int> {
    let mut result: Vec<Int> = vec![Int::ZERO; n + 1];
    result[0] = Int::ONE;
    result[n] = Int::NEG_ONE;
    for d in 1..n {
        if n % d == 0 {
            result = integer_quotient(&result, &cyclotomic_polynomial(d));
        }
    }
    result
}

/// The exact quotient of integer polynomials (`g` monic)
/// (`_integer_quotient`).
fn integer_quotient(f: &[Int], g: &[Int]) -> Vec<Int> {
    let mut f: Vec<Int> = f.to_vec();
    let mut quotient: Vec<Int> = Vec::new();
    for i in 0..(f.len() + 1).saturating_sub(g.len()) {
        let c: Int = f[i].clone();
        for (j, b) in g.iter().enumerate() {
            f[i + j] -= &c * b;
        }
        quotient.push(c);
    }
    quotient
}

/// The places of `y**n == P` where `M*y**k/(D*P) dx` has the residues `rhos`
/// (one for each norm `rho**n`) and their multiples by the powers of `zeta`:
/// above the roots of `G = gcd(D, M**n - rho**n*D'**n*P**(n - k))`, on the
/// branch where `y**k == rho*D'*P/M` (`y` is `(y**k)**a*P**b` with `a*k + b*n
/// == 1`); `None` when a norm has no roots there (`_finite_places`).
fn finite_places<D: Domain>(
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    p: &DensePoly<D>,
    n: i64,
    k: i64,
    rhos: &[D::Elem],
    zeta: &D::Elem,
) -> PolyResult<Option<Vec<Places<D>>>> {
    let field: &D = &p.domain;
    let nu: usize = n as usize;
    let (a, b) = bezout(k, n);
    let dd: DensePoly<D> = d.diff(1);
    let mut finite: Vec<Places<D>> = Vec::new();
    for (group, rho) in rhos.iter().enumerate() {
        let mut rho: D::Elem = rho.clone();
        let norm: D::Elem = field.pow(&rho, n as u64);
        let g: DensePoly<D> = d.gcd(
            &m.pow(nu)
                .sub(&dd.pow(nu).mul(&p.pow((n - k) as usize))?.mul_ground(&norm))?,
        )?;
        if g.degree() == 0 {
            return Ok(None);
        }
        for _ in 0..n {
            let w_k: DensePoly<D> = dd.mul(p)?.mul(&inverse(m, &g)?)?.mul_ground(&rho).rem(&g)?;
            let w: DensePoly<D> = power_modulo(&w_k, a, &g)?.mul(&power_modulo(p, b, &g)?)?.rem(&g)?;
            finite.push(Places::new(g.clone(), w, rho.clone(), group, p.clone(), nu)?);
            rho = field.mul(&rho, zeta);
        }
    }
    Ok(Some(finite))
}

/// The points at infinity `y ~ s*zeta**l*x**(deg P/n)` with their residues
/// `-(s*zeta**l)**k*kappa` ([`residue_at_infinity`]) (`_infinite_places`).
fn infinite_places<D: Domain>(
    s: &D::Elem,
    kappa: &D::Elem,
    n: i64,
    k: i64,
    zeta: &D::Elem,
    field: &D,
) -> Vec<PlaceAtInfinity<D>> {
    let mut s: D::Elem = s.clone();
    let mut infinite: Vec<PlaceAtInfinity<D>> = Vec::new();
    for _ in 0..n {
        let rho: D::Elem = field.neg(&field.mul(&field.pow(&s, k as u64), kappa));
        let next: D::Elem = field.mul(&s, zeta);
        infinite.push(PlaceAtInfinity { s, rho });
        s = next;
    }
    infinite
}

/// A multiple of the order of every point of finite order of the Jacobian of
/// `y**n == P` over the number field ([`superelliptic::torsion_bound`]), or
/// `None` when none is found within the limits (a curve of large genus)
/// (`_torsion_bound`).
fn torsion_bound(p: &QPoly, n: usize, k: &AlgebraicField) -> PolyResult<Option<Int>> {
    let minpoly: Option<&[Rat]> = if k.degree > 1 { Some(&k.minpoly) } else { None };
    Ok(crate::timeout::attempt_within(Some(FIELD_SECONDS * 5.0), || {
        superelliptic::torsion_bound(&p.rep, n as u64, minpoly)
    })?
    .flatten())
}

/// The places of the residue divisor reduced modulo a prime of residue degree
/// one of the field of the residues, of good reduction for the curve and for
/// the places (the roots of the `G` stay simple, distinct and off the ramified
/// points): `finite`, `infinite` in the order of the places over the field,
/// the radicand `P` (over the prime field, whose modulus is the prime) and the
/// order of the Jacobian over the prime field (`None` when its points are not
/// counted) (`_Modular`).
struct Modular {
    finite: Vec<Places<FiniteField>>,
    infinite: Vec<PlaceAtInfinity<FiniteField>>,
    p: DensePoly<FiniteField>,
    p_rational: QPoly,
    jacobian: Option<Int>,
}

impl Modular {
    /// [`series_of_the_root`] of the radicand, over the rationals and reduced
    /// (its coefficients are integral at the prime, the binomial coefficients
    /// of a `p`-adic integer).
    fn series(&self, exponent: &Rat, order: usize) -> PolyResult<Vec<u64>> {
        let prime: u64 = self.p.domain.p();
        series_of_the_root(&self.p_rational, exponent, order)?
            .iter()
            .map(|c| modular_number(std::slice::from_ref(c), 0, prime))
            .collect()
    }
}

/// The element `c` of a number field (coordinates in the powers of its
/// generator, highest first) modulo the prime of degree one at which the
/// generator is `image`; `ZeroDivision` when a denominator is divisible by `p`
/// (`_modular_number`).
fn modular_number(c: &[Rat], image: u64, p: u64) -> PolyResult<u64> {
    let mut total: u64 = 0;
    for a in c {
        let denominator: u64 = superelliptic::int_modulo(&crate::numbers::denom(a), p);
        if denominator == 0 {
            return Err(crate::error::zero_division(&format!("not integral at {}", p)));
        }
        let numerator: u64 = superelliptic::int_modulo(&crate::numbers::numer(a), p);
        let value: u64 = product_mod(numerator, modular_inverse(denominator, p), p);
        total = (product_mod(total, image, p) + value) % p;
    }
    Ok(total)
}

/// The inverse of `a` modulo the prime `p` (`a` not divisible by `p`)
/// (`_modular_inverse`).
fn modular_inverse(a: u64, p: u64) -> u64 {
    let (mut r, mut r_): (i128, i128) = ((a % p) as i128, p as i128);
    let (mut u, mut u_): (i128, i128) = (1, 0);
    while r_ != 0 {
        let quotient: i128 = r / r_;
        (r, r_) = (r_, r - quotient * r_);
        (u, u_) = (u_, u - quotient * u_);
    }
    u.rem_euclid(p as i128) as u64
}

/// The polynomial `m` (highest degree first, reduced) at `r` modulo `p`
/// (`_value_modulo`).
fn value_modulo(m: &[u64], r: u64, p: u64) -> u64 {
    m.iter().fold(0, |total, c| (product_mod(total, r, p) + c) % p)
}

/// The reduction of a polynomial over the number field (`_modular_poly`).
fn modular_poly(g: &KPoly, image: u64, field: &FiniteField) -> PolyResult<DensePoly<FiniteField>> {
    let rep: Vec<u64> = g
        .rep
        .iter()
        .map(|c| modular_number(c, image, field.p()))
        .collect::<PolyResult<_>>()?;
    Ok(DensePoly::new(&rep, *field, g.gen.clone()))
}

/// The reductions of the places modulo two primes `p >= 3` of `K` (above
/// `start`) unramified and of residue degree one (a simple root `r` of the minimal polynomial of
/// the generator modulo `p`: the generator is sent to `r`), of good reduction
/// for the curve and the places, as many as are found among the primes scanned
/// (`_modular_places`).
fn modular_places(
    finite: &[Places<AlgebraicField>],
    infinite: &[PlaceAtInfinity<AlgebraicField>],
    k: &AlgebraicField,
    big_p: &QPoly,
    n: usize,
    start: u64,
) -> PolyResult<Vec<Modular>> {
    let (minimal, scale): (Vec<Int>, Int) = if k.degree > 1 {
        superelliptic::integral_minimal_polynomial(&k.minpoly)?
    } else {
        (vec![Int::ONE, Int::ZERO], Int::ONE)
    };
    let derivative: Vec<Int> = minimal[..minimal.len() - 1]
        .iter()
        .enumerate()
        .map(|(i, c)| c * Int::from(minimal.len() - 1 - i))
        .collect();
    let mut found: Vec<Modular> = Vec::new();
    let mut p: u64 = start.max(2);
    for _ in 0..MODULAR_PRIMES {
        if found.len() >= 2 {
            break;
        }
        crate::timeout::check()?;
        p = superelliptic::nextprime_u64(p)?;
        let scale_p: u64 = superelliptic::int_modulo(&scale, p);
        if scale_p == 0 || superelliptic::good_reduction(&big_p.rep, n as u64, p)?.is_none() {
            continue;
        }
        let (m, dm): (Vec<u64>, Vec<u64>) = (modulo(&minimal, p), modulo(&derivative, p));
        let Some(root) = (0..p).find(|r| value_modulo(&m, *r, p) == 0 && value_modulo(&dm, *r, p) != 0) else {
            continue;
        };
        let field: FiniteField = FiniteField::new(p)?;
        let image: u64 = product_mod(root, modular_inverse(scale_p, p), p);
        let reduced = (|| -> PolyResult<_> {
            let rep: Vec<u64> = big_p
                .rep
                .iter()
                .map(|c| modular_number(std::slice::from_ref(c), 0, p))
                .collect::<PolyResult<_>>()?;
            let p_p: DensePoly<FiniteField> = DensePoly::new(&rep, field, big_p.gen.clone());
            let mut collected: Collected<FiniteField> = Collected::new(&p_p);
            for place in finite {
                let g_p: DensePoly<FiniteField> = modular_poly(&place.g, image, &field)?;
                let w_p: DensePoly<FiniteField> = modular_poly(&place.w, image, &field)?;
                let rho: u64 = modular_number(&place.rho, image, p)?;
                collected.push(g_p, w_p, rho, place.group, &p_p, n, place.g.degree())?;
            }
            let finite_p: Vec<Places<FiniteField>> = collected.finished()?;
            let mut infinite_p: Vec<PlaceAtInfinity<FiniteField>> = Vec::new();
            for point in infinite {
                let s: u64 = modular_number(&point.s, image, p)?;
                if s == 0 {
                    return Err(crate::error::zero_division("bad reduction at infinity"));
                }
                let rho: u64 = modular_number(&point.rho, image, p)?;
                infinite_p.push(PlaceAtInfinity { s, rho });
            }
            Ok((p_p, finite_p, infinite_p))
        })();
        let (p_p, finite_p, infinite_p) = match reduced {
            Ok(v) => v,
            Err(e) if is_bad_reduction(&e) => continue,
            Err(e) => return Err(e),
        };
        let jacobian: Option<Int> = if superelliptic::is_countable(&big_p.rep, n as u64, p) {
            // the points over the fields of p**i elements, fewer by the
            // characters when p = 1 (mod n) (superelliptic::character_l_polynomial)
            match superelliptic::l_polynomial(&big_p.rep, n as u64, p) {
                Ok(l) => Some(superelliptic::jacobian_order(&l, 1)),
                Err(PolyError::Value(_)) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        found.push(Modular {
            finite: finite_p,
            infinite: infinite_p,
            p: p_p,
            p_rational: big_p.clone(),
            jacobian,
        });
    }
    Ok(found)
}

/// The orders `t` to try for `t*n0*D` principal over the field of the residues,
/// and whether they are all the possible ones (`decisive`: when none of them
/// makes it principal, `D` is not torsion) (`_Candidates`).
struct Candidates {
    orders: Vec<i64>,
    decisive: bool,
}

/// The orders tried for the residue divisors on the places `finite`,
/// `infinite` of `y**n == P` over a number field `K` (`_TorsionSearch`).
///
/// The order of a divisor `D` reduced modulo a prime `p >= 3` of `K`,
/// unramified and of residue degree one, where the curve and the places have
/// good reduction ([`modular_places`]), is the order of `D` when `D` is
/// torsion: the reduction is injective on the whole torsion of the Jacobian
/// when the ramification index `e = 1` is below `p - 1` (Katz 1981, appendix;
/// Silverman VII.3.1 for elliptic curves). It divides the order `#J(GF(p))` of
/// the Jacobian there (from the numbers of points, when they are counted) and,
/// `D` torsion, the bound `M` of [`torsion_bound`]; it is found by the same
/// linear algebra over `GF(p)`. Two reductions of different orders, or a
/// reduction whose order is none of the possible ones, prove `D` not torsion;
/// otherwise only that order is tried over `K`, where the linear systems are
/// much slower, and decides. Without such a prime, the divisors of `M` are
/// tried over `K` (decisive), and without `M`, the multiples up to
/// [`TORSION_BOUND`] (not decisive).
struct TorsionSearch<'a> {
    bound: Option<Int>,
    n: usize,
    x: Symbol,
    modular: Vec<Modular>,
    finite: &'a [Places<AlgebraicField>],
    infinite: &'a [PlaceAtInfinity<AlgebraicField>],
    k: &'a AlgebraicField,
    p: &'a QPoly,
    /// The reductions at larger primes, where the curve has the points needed
    /// by the arithmetic of the divisor classes (computed when first needed).
    larger: std::cell::RefCell<Option<Rc<Vec<Modular>>>>,
}

impl<'a> TorsionSearch<'a> {
    fn new(
        finite: &'a [Places<AlgebraicField>],
        infinite: &'a [PlaceAtInfinity<AlgebraicField>],
        k: &'a AlgebraicField,
        p: &'a QPoly,
        n: usize,
        x: &Symbol,
    ) -> PolyResult<TorsionSearch<'a>> {
        let bound: Option<Int> = torsion_bound(p, n, k)?;
        let modular: Vec<Modular> = if bound == Some(Int::ONE) {
            Vec::new()
        } else {
            crate::timeout::attempt_within(Some(FIELD_SECONDS * 5.0), || {
                modular_places(finite, infinite, k, p, n, 2)
            })?
            .unwrap_or_default()
        };
        Ok(TorsionSearch {
            bound,
            n,
            x: x.clone(),
            modular,
            finite,
            infinite,
            k,
            p,
            larger: std::cell::RefCell::new(None),
        })
    }

    /// The reductions of the places at two primes above [`arithmetic_start`]
    /// (the curve has enough points there for [`modular_order`])
    /// (`_larger_primes`).
    fn larger_primes(&self) -> PolyResult<Rc<Vec<Modular>>> {
        if let Some(known) = self.larger.borrow().as_ref() {
            return Ok(known.clone());
        }
        let degrees: usize = self.finite.iter().map(|place| place.g.degree() as usize).sum();
        let start: u64 = arithmetic_start(self.p.degree() as u64, self.n as u64, (self.n * degrees) as u64);
        let found: Vec<Modular> = crate::timeout::attempt_within(Some(FIELD_SECONDS * 5.0), || {
            modular_places(self.finite, self.infinite, self.k, self.p, self.n, start)
        })?
        .unwrap_or_default();
        let found: Rc<Vec<Modular>> = Rc::new(found);
        *self.larger.borrow_mut() = Some(found.clone());
        Ok(found)
    }

    /// The greatest common divisor of the bound `M` and of the order of a
    /// reduction of the Jacobian, those which are known.
    fn known_multiple(&self, jacobian: Option<&Int>) -> Option<Int> {
        [self.bound.as_ref(), jacobian]
            .into_iter()
            .flatten()
            .cloned()
            .reduce(|a, b| crate::numbers::gcd(&a, &b))
    }

    /// The order of `n0*D` reduced modulo the first of `primes` (then of the
    /// larger primes) where [`modular_order`] computes it (zero when it divides
    /// none of the possible orders), or `None` (`_exact_order`).
    fn exact_order(
        &self,
        c_finite: &[Rat],
        c_infinite: &[Rat],
        n0: i64,
        primes: &[&Modular],
        rate: &Rat,
    ) -> PolyResult<Option<Int>> {
        let order_at = |modular: &Modular| -> PolyResult<Option<Int>> {
            match self.known_multiple(modular.jacobian.as_ref()) {
                Some(known) => modular_order(modular, c_finite, c_infinite, n0, &known, self.n, &self.x, rate),
                None => Ok(None),
            }
        };
        for modular in primes {
            if let Some(exact) = order_at(modular)? {
                return Ok(Some(exact));
            }
        }
        for modular in self.larger_primes()?.iter() {
            if let Some(exact) = order_at(modular)? {
                return Ok(Some(exact));
            }
        }
        Ok(None)
    }

    /// The possible orders `t` of a torsion divisor `n0*D`, from the bound `M`
    /// and the order `jacobian` of a reduction of the Jacobian (whose divisors
    /// are tried), all of them (`decisive`) unless some are beyond
    /// [`LARGEST_TORSION_BOUND`] or they are unknown (`_possible`, whose
    /// argument `n0` is not used).
    fn possible(&self, jacobian: Option<&Int>) -> PolyResult<Candidates> {
        let Some(known) = self.known_multiple(jacobian) else {
            return Ok(Candidates {
                orders: (1..=TORSION_BOUND).collect(),
                decisive: false,
            });
        };
        let orders: Vec<Int> = superelliptic::torsion_orders(&known)?;
        let small: Vec<i64> = orders
            .iter()
            .filter_map(|t| i64::try_from(t).ok())
            .filter(|t| *t <= LARGEST_TORSION_BOUND)
            .collect();
        let decisive: bool = small.len() == orders.len();
        Ok(Candidates {
            orders: small,
            decisive,
        })
    }

    /// The multiples `t` of `n0` to try for `t*n0*D` principal over the field,
    /// `D` the divisor with the coefficients `c_finite`, `c_infinite` on the
    /// places, less `rate` times every point at infinity (`n0*rate` an integer;
    /// none, decisive, when `D` is proved not torsion) (`candidates`).
    fn candidates(&self, c_finite: &[Rat], c_infinite: &[Rat], n0: i64, rate: &Rat) -> PolyResult<Candidates> {
        let none = |decisive: bool| Candidates {
            orders: Vec::new(),
            decisive,
        };
        if self.modular.is_empty() {
            return self.possible(None);
        }
        let extra = |t: i64| -> i64 { int_of_rat_toward_zero(&(rate * Rat::from(Int::from(t) * Int::from(n0)))) };
        let size = |modular: &Modular, t: i64| -> i64 {
            let d: i64 = modular.p.degree() as i64;
            system_size(&modular.finite, c_finite, c_infinite, t * n0, d, self.n, extra(t))
        };
        let mut found: std::collections::BTreeSet<Int> = std::collections::BTreeSet::new();
        let mut unknown: Vec<&Modular> = Vec::new();
        for modular in &self.modular {
            let possible: Candidates = self.possible(modular.jacobian.as_ref())?;
            let orders: Vec<i64> = possible
                .orders
                .iter()
                .copied()
                .filter(|t| size(modular, *t) <= LARGEST_SYSTEM)
                .collect();
            let decisive: bool = possible.decisive && orders.len() == possible.orders.len();
            let series = |exponent: &Rat, order: usize| modular.series(exponent, order);
            let mut order: Option<i64> = None;
            for t in orders {
                let function = function_with_divisor_n(
                    &modular.finite,
                    c_finite,
                    &modular.infinite,
                    c_infinite,
                    t * n0,
                    &modular.p,
                    self.n,
                    &self.x,
                    extra(t),
                    Some(&series),
                )?;
                if function.is_some() {
                    order = Some(t);
                    break;
                }
            }
            match order {
                Some(order) => {
                    found.insert(Int::from(order));
                }
                // the order of the reduction is none of the possible orders
                None if decisive => return Ok(none(true)),
                None => unknown.push(modular),
            }
        }
        if !unknown.is_empty() {
            // possible orders beyond the linear systems: the order of the
            // reduction by the arithmetic of the divisor classes
            if let Some(exact) = self.exact_order(c_finite, c_infinite, n0, &unknown, rate)? {
                if exact.is_zero() {
                    // the order of the reduction is none of the possible orders
                    return Ok(none(true));
                }
                found.insert(exact);
            }
        }
        if found.len() > 1 {
            return Ok(none(true));
        }
        let Some(order) = found.into_iter().next() else {
            return Ok(none(false));
        };
        // (an order beyond 32 bits is beyond the linear systems too)
        match i32::try_from(&order).ok().map(i64::from) {
            Some(order) if size(&self.modular[0], order) <= LARGEST_SYSTEM => Ok(Candidates {
                orders: vec![order],
                decisive: true,
            }),
            // a torsion divisor of a large order (if it is torsion): the
            // function of that divisor is beyond the linear algebra
            _ => Ok(none(false)),
        }
    }
}

/// The least `p` above which the curve `y**n = P` (`deg P = degree`) has the
/// affine points over the field of `p` elements needed by
/// [`superelliptic::ModularJacobian`] (`5*d_0 + 1 + more`): by the Weil bound,
/// at least `p + 1 - 2*g*sqrt(p)` points less those at infinity
/// (`_arithmetic_start`).
fn arithmetic_start(degree: u64, n: u64, more: u64) -> u64 {
    let g: u64 = superelliptic::genus(n, degree);
    let at_infinity: u64 = gcd_i64(n as i64, degree as i64) as u64;
    // ceil((2*g + 1)/at_infinity)*at_infinity
    let needed: u64 = 5 * ((2 * g + at_infinity) / at_infinity * at_infinity) + 1 + more;
    let root =
        |p: u64| u64::try_from(&crate::numbers::isqrt(&Int::from(p))).expect("a square root of a machine integer");
    let mut p: u64 = needed;
    while p + 1 < needed + 2 * g * (root(p) + 1) + at_infinity {
        p += 1;
    }
    p
}

/// The order of the class of `E = n0*D` reduced modulo the prime of `modular`
/// (`D` the divisor with the coordinates `c_finite`, `c_infinite` on its
/// places, less `rate` times every point at infinity) when it divides
/// `multiple`, zero when it does not; `None` when it is not computed (too few
/// points over the prime field). The class is that of `-E` from `H^0(D_0 - E)`
/// (the functions `U/denominator` of [`divisor_system`] with the further pole
/// `D_0` at infinity), in the arithmetic of [`superelliptic::ModularJacobian`]
/// (Khuri-Makdisi's linear algebra over the prime field) (`_modular_order`).
fn modular_order(
    modular: &Modular,
    c_finite: &[Rat],
    c_infinite: &[Rat],
    n0: i64,
    multiple: &Int,
    n: usize,
    x: &Symbol,
    rate: &Rat,
) -> PolyResult<Option<Int>> {
    let field: &FiniteField = &modular.p.domain;
    let p: u64 = field.p();
    let scaled = |c: &Rat| -> Rat { c * Rat::from(n0) };
    let e_finite: Vec<Rat> = c_finite.iter().map(scaled).collect();
    let e_infinite: Vec<Rat> = c_infinite.iter().map(scaled).collect();
    let poles = |c: &Rat| -> i64 { (-int_of_rat_toward_zero(c)).max(0) };
    let extra: i64 = int_of_rat_toward_zero(&scaled(rate));
    let mut negative: i64 = extra * gcd_i64(n as i64, modular.p.degree() as i64);
    for (place, c) in modular.finite.iter().zip(&e_finite) {
        negative += poles(c) * place.g.degree() as i64;
    }
    negative += e_infinite.iter().map(poles).sum::<i64>();
    let factors: std::collections::BTreeSet<&Vec<u64>> = modular.finite.iter().map(|place| &place.g.rep).collect();
    let excluded: std::collections::BTreeSet<u64> = (0..p)
        .filter(|x0| factors.iter().any(|g| value_modulo(g, *x0, p) == 0))
        .collect();
    let radicand: Vec<Int> = modular.p.rep.iter().map(|c| Int::from(*c)).collect();
    let jacobian =
        match superelliptic::ModularJacobian::new(&radicand, n as u64, p, negative.max(0) as usize, &excluded) {
            Ok(jacobian) => jacobian,
            Err(PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
    let series = |exponent: &Rat, order: usize| modular.series(exponent, order);
    let Some(system) = divisor_system(
        &modular.finite,
        &e_finite,
        &modular.infinite,
        &e_infinite,
        1,
        &modular.p,
        n,
        x,
        jacobian.c0 as i64 + extra,
        Some(&series),
    )?
    else {
        return Ok(None);
    };
    let space: Vec<Vec<u64>> = if system.rows.is_empty() {
        (0..system.unknowns)
            .map(|i| (0..system.unknowns).map(|j| u64::from(i == j)).collect())
            .collect()
    } else {
        field.nullspace(&system.rows, system.unknowns)?
    };
    if space.len() != jacobian.degree + 1 - jacobian.genus {
        // (Riemann-Roch)
        return Ok(None);
    }
    let denominators: Vec<u64> = jacobian
        .points
        .iter()
        .map(|(x0, _)| modular_inverse(value_modulo(&system.denominator.rep, *x0, p), p))
        .collect();
    let mut values: Vec<Vec<u64>> = Vec::new();
    for vector in &space {
        let u: Vec<Vec<u64>> = system
            .functions(vector, &modular.p, x)
            .into_iter()
            .map(|u_i| u_i.rep)
            .collect();
        values.push(
            jacobian
                .values(&u)
                .iter()
                .zip(&denominators)
                .map(|(v, w)| product_mod(*v, *w, p))
                .collect(),
        );
    }
    Ok(Some(jacobian.order(&jacobian.from_space(&values)?, multiple)?))
}

/// The order of the class of `sum(c_Q*Q)` on `y**n = P` modulo the prime `p`,
/// `Q` the `n` places above each of `abscissae` (all rational), in the order of
/// the abscissae and of `y`: `(by the divisor class arithmetic, the least m <=
/// 12 with a function of divisor m*D by the linear algebra)`, for the tests
/// which compare [`modular_order`] with Python (the helpers `_places` and
/// `_modular` of `test_round30_TS.py`).
pub fn order_above_abscissae(
    big_p: &[Rat],
    n: u64,
    p: u64,
    abscissae: &[u64],
    c_finite: &[Rat],
) -> PolyResult<(Option<Int>, Option<i64>)> {
    let Some(reduced) = superelliptic::good_reduction(big_p, n, p)? else {
        return Err(PolyError::Value(format!("the curve has bad reduction at {}", p)));
    };
    let x: Symbol = Symbol(Dummy::new("x", &[]).0);
    let field: FiniteField = FiniteField::new(p)?;
    let radicand: DensePoly<FiniteField> = DensePoly::new(&reduced, field, x.clone());
    let mut finite: Vec<Places<FiniteField>> = Vec::new();
    for (group, a) in abscissae.iter().enumerate() {
        let value: u64 = value_modulo(&reduced, *a, p);
        for b in (0..p).filter(|b| power_mod(*b, n, p) == value) {
            finite.push(Places::new(
                radicand.with_rep(vec![1, (p - a % p) % p]),
                radicand.with_rep(vec![b]),
                0,
                group,
                radicand.clone(),
                n as usize,
            )?);
        }
    }
    if finite.len() != c_finite.len() {
        return Err(PolyError::Value(format!("{} places", finite.len())));
    }
    let jacobian: Int = superelliptic::jacobian_order(&superelliptic::l_polynomial(big_p, n, p)?, 1);
    let modular: Modular = Modular {
        finite,
        infinite: Vec::new(),
        p: radicand,
        p_rational: DensePoly::new(big_p, crate::polys::domains::QQ, x.clone()),
        jacobian: Some(jacobian.clone()),
    };
    let order: Option<Int> = modular_order(&modular, c_finite, &[], 1, &jacobian, n as usize, &x, &Rat::ZERO)?;
    for m in 1..=12 {
        let function = function_with_divisor_n(
            &modular.finite,
            c_finite,
            &[],
            &[],
            m,
            &modular.p,
            n as usize,
            &x,
            0,
            None,
        )?;
        if function.is_some() {
            return Ok((order, Some(m)));
        }
    }
    Ok((order, None))
}

/// The logarithmic terms `rho_l/m*log(v(x, zeta**l*y))` over each orbit `Q_0,
/// ..., Q_(n-1)` of places under `y -> zeta*y` (the `n` places above the same
/// roots, or the `n` points at infinity), with `v` of divisor `m*(Q_0 -
/// sum(Q_l)/n)` and `rho_l` the residue at the place where `v(x, zeta**l*y)`
/// vanishes, `m` `n` times one of the orders of `search`; `None` when no such
/// `v` is found for an orbit (`_orbit_logarithms`).
fn orbit_logarithms<D: Domain>(
    finite: &[Places<D>],
    infinite: &[PlaceAtInfinity<D>],
    zeta: &D::Elem,
    p: &DensePoly<D>,
    n: usize,
    x: &Symbol,
    search: &TorsionSearch,
) -> PolyResult<Option<Vec<LogTermN<D>>>> {
    let k: &D = &p.domain;
    let mut logs: Vec<LogTermN<D>> = Vec::new();
    let groups: std::collections::BTreeSet<usize> = finite.iter().map(|place| place.group).collect();
    let mut orbits: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for group in groups {
        orbits.push((
            (0..finite.len()).filter(|i| finite[*i].group == group).collect(),
            Vec::new(),
        ));
    }
    if !infinite.is_empty() {
        orbits.push((Vec::new(), (0..infinite.len()).collect()));
    }
    let coefficient =
        |position: usize| -> Rat { crate::numbers::rat(if position == 0 { n as i64 - 1 } else { -1 }, n as i64) };
    for (indices, points_) in &orbits {
        // the divisor Q_0 - sum(Q_l)/n of the orbit, nothing elsewhere
        let mut c_finite: Vec<Rat> = vec![Rat::ZERO; finite.len()];
        let mut c_infinite: Vec<Rat> = vec![Rat::ZERO; infinite.len()];
        for (position, i) in indices.iter().enumerate() {
            c_finite[*i] = coefficient(position);
        }
        for (position, i) in points_.iter().enumerate() {
            c_infinite[*i] = coefficient(position);
        }
        let places: Vec<&Places<D>> = indices.iter().map(|i| &finite[*i]).collect();
        let points: Vec<&PlaceAtInfinity<D>> = points_.iter().map(|i| &infinite[*i]).collect();
        let mut found: Option<(Vec<DensePoly<D>>, DensePoly<D>)> = None;
        let mut m: usize = n;
        for multiple in search.candidates(&c_finite, &c_infinite, n as i64, &Rat::ZERO)?.orders {
            m = multiple as usize * n;
            found = function_with_divisor_n(finite, &c_finite, infinite, &c_infinite, m as i64, p, n, x, 0, None)?;
            if found.is_some() {
                break;
            }
        }
        let Some((mut v, denominator)) = found else {
            return Ok(None);
        };
        let mut power: i64 = 1;
        if !places.is_empty() {
            (v, power) = root_on_the_curve(&v, places[0], m, p, n, x)?;
        }
        for l in 0..n {
            // v(x, zeta**l*y) vanishes on the branch zeta**(-l)*W_0, at the
            // point at infinity with s = zeta**(-l)*s_0
            let u: Vec<DensePoly<D>> = v
                .iter()
                .enumerate()
                .map(|(i, vi)| vi.mul_ground(&k.pow(zeta, (l * i) as u64)))
                .collect();
            let turned: D::Elem = k.pow(zeta, ((n - l) % n) as u64);
            let mut rho: Option<D::Elem> = None;
            if !places.is_empty() {
                let w: DensePoly<D> = places[0].w.mul_ground(&turned).rem(&places[0].g)?;
                for place in &places {
                    if place.w.sub(&w)?.is_zero() {
                        rho = Some(place.rho.clone());
                        break;
                    }
                }
            } else {
                let s: D::Elem = k.mul(&points[0].s, &turned);
                rho = points
                    .iter()
                    .find(|point| k.is_zero(&k.sub(&point.s, &s)))
                    .map(|point| point.rho.clone());
            }
            let Some(rho) = rho else {
                return Ok(None);
            };
            logs.push(LogTermN {
                beta: rho,
                m: m as i64,
                u,
                denominator: denominator.clone(),
                power,
            });
        }
    }
    Ok(Some(logs))
}

/// `w, mu` with `V == c*w**mu` on the curve for the largest `mu` dividing `m`
/// (`V` vanishes to order `m` at the places of `place` and has its poles at
/// infinity, so `w` vanishes there to order `m/mu`), `V, 1` without one
/// (`_root_on_the_curve`).
fn root_on_the_curve<D: Domain>(
    v: &[DensePoly<D>],
    place: &Places<D>,
    m: usize,
    p: &DensePoly<D>,
    n: usize,
    x: &Symbol,
) -> PolyResult<(Vec<DensePoly<D>>, i64)> {
    let d: usize = p.degree() as usize;
    let g: usize = gcd_i64(n as i64, d as i64) as usize;
    // the poles of V at each point at infinity: (n/g)*(m/n)*deg G for the
    // orbits (m a multiple of n), m*deg G/g for one place (sums_index_n)
    let big_b: usize = m * place.g.degree() as usize / g;
    let mut candidates: Vec<usize> = (2..=m).filter(|mu| m % mu == 0 && big_b % mu == 0).collect();
    candidates.sort_by(|a, b| b.cmp(a));
    for mu in candidates {
        let Some((w, _)) = function_with_divisor_n(
            std::slice::from_ref(place),
            &[Rat::ONE],
            &[],
            &[],
            (m / mu) as i64,
            p,
            n,
            x,
            (big_b / mu) as i64,
            None,
        )?
        else {
            continue;
        };
        let power: Vec<DensePoly<D>> = power_on_the_curve(&w, mu, p, n)?;
        let pairs: Vec<(&DensePoly<D>, &DensePoly<D>)> = v
            .iter()
            .zip(&power)
            .filter(|(a, b)| !a.is_zero() || !b.is_zero())
            .collect();
        if pairs.is_empty() || !pairs.iter().all(|(a, b)| !a.is_zero() && !b.is_zero()) {
            continue;
        }
        let (a0, b0) = pairs[0];
        let mut proportional: bool = true;
        for (a, b) in &pairs {
            if !a.mul(b0)?.sub(&b.mul(a0)?)?.is_zero() {
                proportional = false;
                break;
            }
        }
        if proportional {
            return Ok((w, mu as i64));
        }
    }
    Ok((v.to_vec(), 1))
}

/// `w**mu` on the curve `y**n = P` as the coefficients of `1, y, ...`
/// (`_power_on_the_curve`).
fn power_on_the_curve<D: Domain>(
    w: &[DensePoly<D>],
    mu: usize,
    p: &DensePoly<D>,
    n: usize,
) -> PolyResult<Vec<DensePoly<D>>> {
    let zero: DensePoly<D> = p.with_rep(Vec::new());
    let mut result: Vec<DensePoly<D>> = vec![one_like(p)];
    result.extend(std::iter::repeat(zero.clone()).take(n - 1));
    for _ in 0..mu {
        crate::timeout::check()?;
        let mut product: Vec<DensePoly<D>> = vec![zero.clone(); 2 * n - 1];
        for (i, a) in result.iter().enumerate() {
            for (j, b) in w.iter().enumerate() {
                product[i + j] = product[i + j].add(&a.mul(b)?)?;
            }
        }
        for i in (n..=2 * n - 2).rev() {
            let term: DensePoly<D> = product[i].mul(p)?;
            product[i - n] = product[i - n].add(&term)?;
        }
        product.truncate(n);
        result = product;
    }
    Ok(result)
}

/// The logarithmic terms `beta_j/m_j*log(u_j)` over a basis `beta_j` of the
/// rational span of the residues, `u_j` of divisor `m_j*D_j` with `D_j` the
/// divisor of the coordinates of the residues on `beta_j` and `m_j` the
/// denominator of the coordinates times one of the orders of `search`, and
/// `true`; the terms found and `false` when a `D_j` is proved not torsion (not
/// principal at any of the orders, which were all the possible ones), `None`
/// when it is not principal at the orders tried; `None` when the basis is not
/// found. `vectors` are the coordinates over the rationals of the residues at
/// the places (in a basis of the field over the rationals, or over the field
/// of the parameters and the monomials in them) (`_basis_logarithms`).
fn basis_logarithms<D: Domain>(
    finite: &[Places<D>],
    infinite: &[PlaceAtInfinity<D>],
    vectors: &[Vec<Rat>],
    p: &DensePoly<D>,
    n: usize,
    x: &Symbol,
    search: &TorsionSearch,
) -> PolyResult<Option<(Vec<LogTermN<D>>, Option<bool>)>> {
    let residues: Vec<D::Elem> = residues_of(finite, infinite);
    let Some((chosen, coordinates)) = rational_basis_of(vectors) else {
        return Ok(None);
    };
    let mut logs: Vec<LogTermN<D>> = Vec::new();
    for (j, index) in chosen.iter().enumerate() {
        let column: Vec<Rat> = coordinates.iter().map(|row| row[j].clone()).collect();
        let n0: i64 = common_denominator(&column);
        let (c_finite, c_infinite) = column.split_at(finite.len());
        let mut found: Option<(Vec<DensePoly<D>>, DensePoly<D>)> = None;
        let mut m: i64 = n0;
        let candidates: Candidates = search.candidates(c_finite, c_infinite, n0, &Rat::ZERO)?;
        for multiple in &candidates.orders {
            m = multiple * n0;
            found = function_with_divisor_n(finite, c_finite, infinite, c_infinite, m, p, n, x, 0, None)?;
            if found.is_some() {
                break;
            }
        }
        let Some((u, denominator)) = found else {
            return Ok(Some((logs, if candidates.decisive { Some(false) } else { None })));
        };
        logs.push(LogTermN {
            beta: residues[*index].clone(),
            m,
            u,
            denominator,
            power: 1,
        });
    }
    Ok(Some((logs, Some(true))))
}

fn sorted_by_str(mut v: Vec<Basic>) -> Vec<Basic> {
    v.sort_by_key(|e| e.to_string());
    v
}

/// An `n`-th root of `value`, a real one when there is one
/// (`_preferably_real_root`).
fn preferably_real_root(value: &Basic, n: i64, z: &Basic) -> PolyResult<Option<Basic>> {
    let candidates: Vec<Basic> = if value.as_rational().is_some() {
        let Some(found) = roots_of(&sub(&pw(z, &int(n))?, value)?, z)? else {
            return Ok(None);
        };
        if found.iter().map(|(_, k)| *k as i64).sum::<i64>() != n {
            return Ok(None);
        }
        sorted_by_str(found.into_iter().map(|(r, _)| r).collect())
    } else {
        if let Some(root) = root_of_imaginary(value, n, z)? {
            return Ok(Some(root));
        }
        let binomial: Option<Vec<Basic>> = if n != 2 { binomial_roots(value, n, z)? } else { None };
        let Some(b) = binomial else {
            return Ok(None);
        };
        sorted_by_str(b)
    };
    for root in &candidates {
        if crate::core::expr::is(root, Predicate::real) == Some(true) {
            return Ok(Some(root.clone()));
        }
    }
    Ok(candidates.into_iter().next())
}

/// A root of `z**n - c*I` (`value`, `c` real and nonzero) written with real
/// radicals and `I`: `|c|**(1/n)*u` with `u = exp(+-I*pi/(2*n))` in closed form
/// (a root of `z**(4*n) - 1`), so that the expressions in the field of the
/// residues separate into real and imaginary parts (`I**(1/3)` is `(sqrt(3) +
/// I)/2`); `None` when `value` is not of that form or the root of unity has no
/// closed form (`_root_of_imaginary`).
fn root_of_imaginary(value: &Basic, n: i64, z: &Basic) -> PolyResult<Option<Basic>> {
    let i: Basic = Basic::imaginary_unit();
    let c: Basic = expand(&mul(&[value.clone(), neg(&i)?])?)?;
    if !c.free_symbols().is_empty() || c.has(&i) || crate::core::expr::is(&c, Predicate::real) != Some(true) {
        return Ok(None);
    }
    let numeric = |e: &Basic| -> Option<(f64, f64)> {
        let (re, im) = crate::core::evalf::parts(&crate::core::evalf::numeric_value(e, 80)?);
        Some((re.to_f64().value(), im.to_f64().value()))
    };
    let Some(sign_) = numeric(&c).filter(|s| s.0.hypot(s.1) >= 1e-10) else {
        return Ok(None);
    };
    let positive: bool = sign_.0 > 0.0;
    let Some(unity) = roots_of(&sub(&pw(z, &int(4 * n))?, &int(1))?, z)? else {
        return Ok(None);
    };
    if unity.iter().map(|(_, k)| *k as i64).sum::<i64>() != 4 * n {
        return Ok(None);
    }
    let angle: f64 = std::f64::consts::PI / (2.0 * n as f64) * if positive { 1.0 } else { -1.0 };
    let target: (f64, f64) = (angle.cos(), angle.sin());
    for (u, _) in unity {
        // (the roots of unity of order 4*n are at least pi/(2*n) apart)
        if numeric(&u).is_some_and(|v| (v.0 - target.0).hypot(v.1 - target.1) < 1e-10) {
            let modulus: Basic = if positive { c } else { neg(&c)? };
            let root: Basic = pw(&modulus, &Basic::from_rational(crate::numbers::rat(1, n)))?;
            return crate::core::function::expand_mul(&mul(&[root, u])?, true).map(Some);
        }
    }
    Ok(None)
}

/// A primitive `n`-th root of unity in closed form
/// (`_primitive_root_of_unity`).
fn primitive_root_of_unity(n: i64, z: &Basic) -> PolyResult<Option<Basic>> {
    let Some(found) = roots_of(&sub(&pw(z, &int(n))?, &int(1))?, z)? else {
        return Ok(None);
    };
    if found.iter().map(|(_, k)| *k as i64).sum::<i64>() != n {
        return Ok(None);
    }
    let divisors: Vec<i64> = (1..n).filter(|d| n % d == 0).collect();
    for root in sorted_by_str(found.into_iter().map(|(r, _)| r).collect()) {
        let mut primitive: bool = true;
        for d in &divisors {
            let value = crate::numeric::reliable_complex(&sub(&expand(&pw(&root, &int(*d))?)?, &int(1))?, 30, &[]);
            match value {
                Some((a, b)) if (a * a + b * b).sqrt() > 1e-10 => {}
                _ => {
                    primitive = false;
                    break;
                }
            }
        }
        if primitive {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

/// `(a, b)` with `a k + b n = gcd(k, n)` (`_bezout`).
fn bezout(k: i64, n: i64) -> (i64, i64) {
    let (mut r, mut r_) = (k, n);
    let (mut a, mut a_) = (1i64, 0i64);
    let (mut b, mut b_) = (0i64, 1i64);
    while r_ != 0 {
        let quotient: i64 = r.div_euclid(r_);
        (r, r_) = (r_, r - quotient * r_);
        (a, a_) = (a_, a - quotient * a_);
        (b, b_) = (b_, b - quotient * b_);
    }
    (a, b)
}

/// `p**exponent mod G`, a negative exponent through the inverse
/// (`_power_modulo`).
fn power_modulo<D: Domain>(p: &DensePoly<D>, exponent: i64, g: &DensePoly<D>) -> PolyResult<DensePoly<D>> {
    let base: DensePoly<D> = if exponent >= 0 {
        p.rem(g)?
    } else {
        inverse(&p.rem(g)?, g)?
    };
    let mut result: DensePoly<D> = one_like(p);
    for _ in 0..exponent.unsigned_abs() {
        result = result.mul(&base)?.rem(g)?;
    }
    Ok(result)
}

fn series_multiply<D: Domain>(a: &[D::Elem], b: &[D::Elem], order: usize, k: &D) -> Vec<D::Elem> {
    let mut product: Vec<D::Elem> = vec![k.zero(); order + 1];
    for (i, ai) in a.iter().take(order + 1).enumerate() {
        for (j, bj) in b.iter().take(order + 1 - i).enumerate() {
            product[i + j] = k.add(&product[i + j], &k.mul(ai, bj));
        }
    }
    product
}

fn series_inverse<D: Domain>(p: &[D::Elem], order: usize, k: &D) -> PolyResult<Vec<D::Elem>> {
    let mut inverse_: Vec<D::Elem> = vec![k.exquo(&k.one(), &p[0])?];
    for i in 1..=order {
        let mut total: D::Elem = k.zero();
        for a in 1..=i {
            if a < p.len() {
                total = k.add(&total, &k.mul(&p[a], &inverse_[i - a]));
            }
        }
        inverse_.push(k.exquo(&k.neg(&total), &p[0])?);
    }
    Ok(inverse_)
}

fn series_power<D: Domain>(p: &[D::Elem], exponent: &Rat, order: usize, k: &D) -> PolyResult<Vec<D::Elem>> {
    let mut sigma: Vec<D::Elem> = vec![k.one()];
    for i in 1..=order {
        let mut total: D::Elem = k.zero();
        for a in 0..i {
            if i - a < p.len() {
                let c: Rat = exponent * Rat::from((i - a) as i64) - Rat::from(a as i64);
                let cc: D::Elem = k.exquo(
                    &k.from_integer(&crate::numbers::numer(&c)),
                    &k.from_integer(&crate::numbers::denom(&c)),
                )?;
                total = k.add(&total, &k.mul(&k.mul(&sigma[a], &p[i - a]), &cc));
            }
        }
        sigma.push(k.exquo(&total, &k.from_int(i as i64))?);
    }
    Ok(sigma)
}

fn series_of_the_root<D: Domain>(p: &DensePoly<D>, exponent: &Rat, order: usize) -> PolyResult<Vec<D::Elem>> {
    series_power(&p.monic()?.rep, exponent, order, &p.domain)
}

/// The coefficient of the differential at infinity which gives the
/// residues there (`_residue_at_infinity`).
///
/// With `x = 1/t`, `M(1/t)/(D(1/t)*P(1/t))` is `t**shift` times the quotient of
/// the series whose coefficients are those of `M` and `D*P` from the leading
/// one (the bug: they were taken from the constant one, right only for `D*P`
/// and `M` palindromic; `1/(x**3 + 2)**(1/3)` was called not elementary).
fn residue_at_infinity<D: Domain>(
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    p: &DensePoly<D>,
    n: i64,
    k: i64,
) -> PolyResult<D::Elem> {
    let field: &D = &p.domain;
    let dp: i64 = p.degree() as i64;
    let order: i64 = (k * dp).div_euclid(n) + 1;
    let shift: i64 = d.degree() as i64 + dp - m.degree() as i64;
    if shift > order {
        return Ok(field.zero());
    }
    let order_: usize = order as usize;
    let quotient: Vec<D::Elem> = series_inverse(&d.mul(p)?.rep, order_, field)?;
    let h: Vec<D::Elem> = series_multiply(&m.rep, &quotient, order_, field);
    let shift_: usize = shift.max(0) as usize;
    let mut shifted: Vec<D::Elem> = vec![field.zero(); shift_];
    shifted.extend(h.into_iter().take(order_ + 1 - shift_));
    let root: Vec<D::Elem> = series_of_the_root(p, &crate::numbers::rat(k, n), order_)?;
    Ok(series_multiply(&shifted, &root, order_, field)[order_].clone())
}

/// The reduced row echelon form of rational rows and the pivot columns
/// (`_rref`).
fn rref(rows: &[Vec<Rat>]) -> (Vec<Vec<Rat>>, Vec<usize>) {
    let mut matrix: Vec<Vec<Rat>> = rows.to_vec();
    let mut pivots: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    let columns: usize = matrix.first().map(|row| row.len()).unwrap_or(0);
    for c in 0..columns {
        let Some(pivot) = (r..matrix.len()).find(|i| matrix[*i][c] != Rat::ZERO) else {
            continue;
        };
        matrix.swap(r, pivot);
        let lead: Rat = matrix[r][c].clone();
        matrix[r] = matrix[r].iter().map(|v| v / &lead).collect();
        for i in 0..matrix.len() {
            if i != r && matrix[i][c] != Rat::ZERO {
                let factor: Rat = matrix[i][c].clone();
                let pivot_row: Vec<Rat> = matrix[r].clone();
                matrix[i] = matrix[i].iter().zip(&pivot_row).map(|(a, b)| a - &factor * b).collect();
            }
        }
        pivots.push(c);
        r += 1;
        if r == matrix.len() {
            break;
        }
    }
    (matrix, pivots)
}

/// The coordinates of elements of the number field over the rationals, in the
/// powers of its generator (`_number_vectors`).
fn number_vectors(values: &[Number], k: &AlgebraicField) -> Vec<Vec<Rat>> {
    let degree: usize = k.degree;
    values
        .iter()
        .map(|value| {
            let mut c: Vec<Rat> = value.iter().rev().cloned().collect();
            c.resize(degree.max(c.len()), Rat::ZERO);
            c
        })
        .collect()
}

/// The indices of a basis over the rationals of the span of the values with
/// the coordinates `vectors`, and the coordinates of every value in that
/// basis, or `None` when a value has none (it cannot happen for a basis of
/// the span) (`_rational_basis_of`; `_rational_basis` takes the elements of a
/// number field through [`number_vectors`]).
fn rational_basis_of(vectors: &[Vec<Rat>]) -> Option<(Vec<usize>, Vec<Vec<Rat>>)> {
    let degree: usize = vectors.first().map(|v| v.len()).unwrap_or(0);
    let mut chosen: Vec<usize> = Vec::new();
    let mut rank: usize = 0;
    for (index, vector) in vectors.iter().enumerate() {
        let mut rows: Vec<Vec<Rat>> = chosen.iter().map(|i| vectors[*i].clone()).collect();
        rows.push(vector.clone());
        let (_, pivots) = rref(&rows);
        if pivots.len() > rank {
            chosen.push(index);
            rank += 1;
        }
    }
    let mut columns: Vec<Vec<Rat>> = chosen.iter().map(|i| vectors[*i].clone()).collect();
    columns.extend(vectors.iter().cloned());
    let rows: Vec<Vec<Rat>> = (0..degree)
        .map(|r| columns.iter().map(|c| c[r].clone()).collect())
        .collect();
    let (reduced, pivots) = rref(&rows);
    if pivots.iter().take(chosen.len()).cloned().collect::<Vec<_>>() != (0..chosen.len()).collect::<Vec<_>>() {
        return None;
    }
    let mut coordinates: Vec<Vec<Rat>> = Vec::new();
    for index in 0..vectors.len() {
        let column: usize = chosen.len() + index;
        coordinates.push((0..chosen.len()).map(|r| reduced[r][column].clone()).collect());
    }
    Some((chosen, coordinates))
}

fn int_of_rat_toward_zero(q: &Rat) -> i64 {
    let (n, d) = (crate::numbers::numer(q), crate::numbers::denom(q));
    i64::try_from(&(n / d)).unwrap_or(0)
}

/// The largest pole order of `m*sum(c_Q*Q)` over the branches above each
/// factor `G` (by the index of its group) (`_pole_orders`).
fn pole_orders_of<D: Domain>(finite: &[Places<D>], c_finite: &[Rat], m: i64) -> Vec<(usize, i64)> {
    let mut pole_orders: Vec<(usize, i64)> = Vec::new();
    for (place, c) in finite.iter().zip(c_finite) {
        let order_: i64 = if *c < Rat::ZERO {
            int_of_rat_toward_zero(&(-c * Rat::from(m)))
        } else {
            0
        };
        match pole_orders.iter_mut().find(|(gr, _)| *gr == place.group) {
            Some(entry) => entry.1 = entry.1.max(order_),
            None => pole_orders.push((place.group, order_)),
        }
    }
    pole_orders
}

/// The orders required of `U` at the points at infinity in
/// [`function_with_divisor_n`] (one for all of them when the divisor has none
/// there) (`_required_at_infinity`).
fn required_at_infinity<D: Domain>(
    finite: &[Places<D>],
    c_finite: &[Rat],
    c_infinite: &[Rat],
    m: i64,
    d: i64,
    n: usize,
    extra_pole: i64,
) -> Vec<i64> {
    let e: i64 = n as i64 / gcd_i64(n as i64, d);
    let mut big_b: i64 = 0;
    for (group, order_) in pole_orders_of(finite, c_finite, m) {
        let degree: i64 = finite
            .iter()
            .rev()
            .find(|place| place.group == group)
            .map(|place| place.g.degree() as i64)
            .unwrap_or(0);
        big_b += e * order_ * degree;
    }
    if c_infinite.is_empty() {
        return vec![-big_b - extra_pole];
    }
    c_infinite
        .iter()
        .map(|c| -big_b - extra_pole + int_of_rat_toward_zero(&(c * Rat::from(m))))
        .collect()
}

/// The number of unknowns of the linear system of [`function_with_divisor_n`]
/// for `m*D` (`_system_size`).
fn system_size<D: Domain>(
    finite: &[Places<D>],
    c_finite: &[Rat],
    c_infinite: &[Rat],
    m: i64,
    d: i64,
    n: usize,
    extra_pole: i64,
) -> i64 {
    let g: i64 = gcd_i64(n as i64, d);
    let required: Vec<i64> = required_at_infinity(finite, c_finite, c_infinite, m, d, n, extra_pole);
    let pole: i64 = -required.iter().min().copied().unwrap_or(0);
    (0..n as i64)
        .map(|i| ((pole - i * (d / g)).div_euclid(n as i64 / g) + 1).max(0))
        .sum()
}

/// The expansions of the powers of the root at infinity given to
/// [`function_with_divisor_n`] (the exponent and the order).
type RootSeries<'a, D> = &'a dyn Fn(&Rat, usize) -> PolyResult<Vec<<D as Domain>::Elem>>;

/// The linear system of [`function_with_divisor_n`]: `rows` on the `unknowns`
/// coefficients of the `U_i` (degrees at most `bounds[i]`, from the position
/// `offsets[i]`), the `denominator` and the pole orders of the divisor above
/// the factors `groups` (by the index of the group) (`_DivisorSystem`).
struct DivisorSystem<D: Domain> {
    rows: Vec<Vec<D::Elem>>,
    unknowns: usize,
    bounds: Vec<i64>,
    offsets: Vec<usize>,
    denominator: DensePoly<D>,
    pole_orders: Vec<(usize, i64)>,
    groups: Vec<(usize, DensePoly<D>)>,
}

/// The pole order above the group `gr`, zero without one.
fn order_of_group(pole_orders: &[(usize, i64)], gr: usize) -> i64 {
    pole_orders
        .iter()
        .find(|(g_, _)| *g_ == gr)
        .map(|(_, o)| *o)
        .unwrap_or(0)
}

impl<D: Domain> DivisorSystem<D> {
    /// The `U_i` of a solution (`functions`).
    fn functions(&self, vector: &[D::Elem], p: &DensePoly<D>, x: &Symbol) -> Vec<DensePoly<D>> {
        self.bounds
            .iter()
            .zip(&self.offsets)
            .map(|(bound, offset)| {
                if *bound < 0 {
                    return p.with_rep(Vec::new());
                }
                let slice: Vec<D::Elem> = vector[*offset..offset + *bound as usize + 1]
                    .iter()
                    .rev()
                    .cloned()
                    .collect();
                DensePoly::new(&slice, p.domain.clone(), x.clone())
            })
            .collect()
    }
}

/// The linear system of the functions `U/denominator` whose divisor is at least
/// `m*sum(c_Q*Q) - extra_pole*(the places at infinity)`
/// ([`function_with_divisor_n`]); `None` when it has no unknowns
/// (`_divisor_system`).
fn divisor_system<D: Domain>(
    finite: &[Places<D>],
    c_finite: &[Rat],
    infinite: &[PlaceAtInfinity<D>],
    c_infinite: &[Rat],
    m: i64,
    p: &DensePoly<D>,
    n: usize,
    x: &Symbol,
    extra_pole: i64,
    series: Option<RootSeries<D>>,
) -> PolyResult<Option<DivisorSystem<D>>> {
    crate::timeout::check()?;
    let k: &D = &p.domain;
    let d: i64 = p.degree() as i64;
    let g: i64 = gcd_i64(n as i64, d);
    let e: i64 = n as i64 / g;
    let pole_orders: Vec<(usize, i64)> = pole_orders_of(finite, c_finite, m);
    let mut denominator: DensePoly<D> = one_like(p);
    let mut groups: Vec<(usize, DensePoly<D>)> = Vec::new();
    for place in finite {
        match groups.iter_mut().find(|(gr, _)| *gr == place.group) {
            Some(entry) => entry.1 = place.g.clone(),
            None => groups.push((place.group, place.g.clone())),
        }
    }
    let group_poly = |gr: usize| -> &DensePoly<D> { &groups.iter().find(|(g_, _)| *g_ == gr).expect("a group").1 };
    for (group, order_) in &pole_orders {
        if *order_ != 0 {
            denominator = denominator.mul(&group_poly(*group).pow(*order_ as usize))?;
        }
    }
    let required_infinity: Vec<i64> = required_at_infinity(finite, c_finite, c_infinite, m, d, n, extra_pole);
    let pole: i64 = -required_infinity.iter().min().copied().unwrap_or(0);
    let bounds: Vec<i64> = (0..n as i64).map(|i| (pole - i * (d / g)).div_euclid(e)).collect();
    let mut offsets: Vec<usize> = Vec::new();
    let mut unknowns: usize = 0;
    for i in 0..n {
        offsets.push(unknowns);
        unknowns += (bounds[i] + 1).max(0) as usize;
    }
    if unknowns == 0 {
        return Ok(None);
    }
    let mut rows: Vec<Vec<D::Elem>> = Vec::new();
    for (place, c) in finite.iter().zip(c_finite) {
        let big_n: i64 = int_of_rat_toward_zero(&(c * Rat::from(m))) + order_of_group(&pole_orders, place.group);
        if big_n <= 0 {
            continue;
        }
        let modulus: DensePoly<D> = place.g.pow(big_n as usize);
        let size: usize = modulus.degree() as usize;
        let w_n: DensePoly<D> = place.branch(big_n as usize)?;
        let mut powers: Vec<DensePoly<D>> = vec![one_like(p)];
        for _ in 1..n {
            let next: DensePoly<D> = powers[powers.len() - 1].mul(&w_n)?.rem(&modulus)?;
            powers.push(next);
        }
        let mut columns: Vec<Vec<D::Elem>> = Vec::new();
        for i in 0..n {
            for a in 0..=bounds[i] {
                if a < 0 {
                    break;
                }
                columns.push(coefficients(
                    &monomial(k.one(), a as usize, k, x).mul(&powers[i])?.rem(&modulus)?,
                    size,
                ));
            }
        }
        for r in 0..size {
            rows.push(columns.iter().map(|col| col[r].clone()).collect());
        }
    }
    let max_required: i64 = required_infinity.iter().max().copied().unwrap_or(0);
    if !infinite.is_empty() && max_required > -pole {
        let order: i64 = pole + max_required;
        let expansions: Vec<Vec<D::Elem>> = (0..n)
            .map(|i| {
                let exponent: Rat = crate::numbers::rat(i as i64, n as i64);
                match series {
                    Some(series) => series(&exponent, order as usize),
                    None => series_of_the_root(p, &exponent, order as usize),
                }
            })
            .collect::<PolyResult<_>>()?;
        for (point, required) in infinite.iter().zip(&required_infinity) {
            for r in 0..(required + pole).max(0) {
                let mut row: Vec<D::Elem> = Vec::new();
                for i in 0..n {
                    for a in 0..=bounds[i] {
                        if a < 0 {
                            break;
                        }
                        let index: i64 = -pole + r + a + (i as i64 * d).div_euclid(n as i64);
                        let value: D::Elem = if index >= 0 && index <= order {
                            expansions[i][index as usize].clone()
                        } else {
                            k.zero()
                        };
                        row.push(k.mul(&k.pow(&point.s, i as u64), &value));
                    }
                }
                rows.push(row);
            }
        }
    }
    Ok(Some(DivisorSystem {
        rows,
        unknowns,
        bounds,
        offsets,
        denominator,
        pole_orders,
        groups,
    }))
}

/// A function `U/denominator`, `U = sum U_i y**i`, with the divisor
/// `m (sum c_j Q_j)` at the places and points, or `None` when no such function
/// exists: `denominator` is the product of the `G**(m*p_G)` with `p_G` the
/// largest pole order over the branches above `G`, `U` must vanish to order
/// `m*(c_Q + p_G)` on each branch (a linear system in the coefficients of the
/// `U_i`, the branches lifted by Newton's iteration) and have poles at
/// infinity at most as the denominator, less the orders prescribed there; the
/// norm of `U` is checked to be the expected product. `extra_pole` allows `U`
/// a further pole of that order at every point at infinity (the root of a
/// function, [`root_on_the_curve`]); `series` gives the expansions of the
/// powers of the root at infinity ([`series_of_the_root`] of `P` by default;
/// over a finite field, those of the rational radicand reduced,
/// [`Modular::series`]) (`_function_with_divisor_n`).
fn function_with_divisor_n<D: Domain>(
    finite: &[Places<D>],
    c_finite: &[Rat],
    infinite: &[PlaceAtInfinity<D>],
    c_infinite: &[Rat],
    m: i64,
    p: &DensePoly<D>,
    n: usize,
    x: &Symbol,
    extra_pole: i64,
    series: Option<RootSeries<D>>,
) -> PolyResult<Option<(Vec<DensePoly<D>>, DensePoly<D>)>> {
    let k: &D = &p.domain;
    let system = divisor_system(finite, c_finite, infinite, c_infinite, m, p, n, x, extra_pole, series)?;
    let Some(system) = system else {
        return Ok(None);
    };
    if system.rows.is_empty() {
        return Ok(None);
    }
    let space: Vec<Vec<D::Elem>> = k.nullspace(&system.rows, system.unknowns)?;
    let Some(mut vector) = space.into_iter().next() else {
        return Ok(None);
    };
    let Some(lead) = vector.iter().find(|entry| !k.is_zero(entry)).cloned() else {
        return Ok(None);
    };
    vector = vector
        .iter()
        .map(|entry| k.exquo(entry, &lead))
        .collect::<PolyResult<_>>()?;
    let u: Vec<DensePoly<D>> = system.functions(&vector, p, x);
    let big_norm: DensePoly<D> = norm(&u, p, n)?;
    let mut expected: DensePoly<D> = one_like(p);
    let mut exponents: Vec<(usize, Rat)> = Vec::new();
    for (place, c) in finite.iter().zip(c_finite) {
        match exponents.iter_mut().find(|(g_, _)| *g_ == place.group) {
            Some(entry) => entry.1 = &entry.1 + c,
            None => exponents.push((place.group, c.clone())),
        }
    }
    for (group, gp) in &system.groups {
        let total: Rat = exponents
            .iter()
            .find(|(g_, _)| g_ == group)
            .map(|(_, r)| r.clone())
            .unwrap_or(Rat::ZERO);
        let exponent_: i64 =
            int_of_rat_toward_zero(&(total * Rat::from(m))) + n as i64 * order_of_group(&system.pole_orders, *group);
        expected = expected.mul(&gp.pow(exponent_.max(0) as usize))?;
    }
    if big_norm.is_zero()
        || big_norm.degree() != expected.degree()
        || !big_norm.sub(&expected.mul_ground(&big_norm.LC()))?.is_zero()
    {
        return Ok(None);
    }
    Ok(Some((u, system.denominator)))
}

/// Whether the sum of the logarithmic derivatives is the differential
/// `M y**k/(D P)` exactly on the curve ([`logarithmic_difference`])
/// (`_logarithmic_derivative_matches`).
fn logarithmic_derivative_matches<D: Domain>(
    logs: &[LogTermN<D>],
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    p: &DensePoly<D>,
    n: usize,
    k: usize,
    x: &Symbol,
) -> PolyResult<bool> {
    let difference = logarithmic_difference(logs, m, d, p, n, k, x)?;
    Ok(difference.iter().all(|c| c.numer.is_empty()))
}

/// The coefficients `R_i` (`i = 0, ..., n - 1`) of `M*y**k/(D*P) -
/// sum((beta/m)*dlog(U/denominator)) == sum(R_i*y**i)` on the curve: the
/// logarithmic derivative of `U = sum(U_i*y**i)` is `sum((U_i' +
/// (i/n)*U_i*P'/P)*y**i)` times the inverse of `U` modulo `y**n - P` over the
/// rational functions (`_logarithmic_difference`).
fn logarithmic_difference<D: Domain>(
    logs: &[LogTermN<D>],
    m: &DensePoly<D>,
    d: &DensePoly<D>,
    p: &DensePoly<D>,
    n: usize,
    k: usize,
    x: &Symbol,
) -> PolyResult<Vec<FracElement<D::Elem>>> {
    let kf: &D = &p.domain;
    let kx: FractionField<D> = FractionField::new(PolynomialRing::new(kf.clone(), &name_of(&x.0)));
    let y: Symbol = Symbol(fresh("y", false, false));
    let fraction_of = |q: &DensePoly<D>| -> FracElement<D::Elem> { kx.from_ring(&q.rep) };
    let in_y = |coefficients: &[(usize, FracElement<D::Elem>)]| -> DensePoly<FractionField<D>> {
        let degree: usize = coefficients.iter().map(|(i, _)| *i).max().unwrap_or(0);
        let rep: Vec<FracElement<D::Elem>> = (0..=degree)
            .rev()
            .map(|i| {
                coefficients
                    .iter()
                    .find(|(j, _)| *j == i)
                    .map(|(_, c)| c.clone())
                    .unwrap_or_else(|| kx.zero())
            })
            .collect();
        DensePoly::new(&rep, kx.clone(), y.clone())
    };
    let p_: FracElement<D::Elem> = fraction_of(p);
    let modulus = in_y(&[(n, kx.one()), (0, kx.neg(&p_))]);
    let mut total = in_y(&[]);
    let pd: DensePoly<D> = p.diff(1);
    for term in logs {
        let mut uc: Vec<(usize, FracElement<D::Elem>)> = Vec::new();
        let mut duc: Vec<(usize, FracElement<D::Elem>)> = Vec::new();
        for (i, ui) in term.u.iter().enumerate() {
            if ui.is_zero() {
                continue;
            }
            uc.push((i, fraction_of(ui)));
            let c: D::Elem = kf.exquo(&kf.from_int(i as i64), &kf.from_int(n as i64))?;
            let numerator: DensePoly<D> = ui.diff(1).mul(p)?.add(&ui.mul(&pd)?.mul_ground(&c))?;
            duc.push((i, kx.exquo(&fraction_of(&numerator), &p_)?));
        }
        let u = in_y(&uc);
        let du = in_y(&duc);
        let mut dlog = du
            .mul(&inverse(&u, &modulus)?)?
            .rem(&modulus)?
            .mul_ground(&kx.from_int(term.power));
        if term.denominator.degree() >= 1 {
            let piece: FracElement<D::Elem> =
                kx.exquo(&fraction_of(&term.denominator.diff(1)), &fraction_of(&term.denominator))?;
            dlog = dlog.sub(&in_y(&[(0, piece)]))?;
        }
        let beta: FracElement<D::Elem> = kx.from_ring(&if kf.is_zero(&term.beta) {
            Vec::new()
        } else {
            vec![term.beta.clone()]
        });
        total = total.add(&dlog.mul_ground(&kx.exquo(&beta, &kx.from_int(term.m))?))?;
    }
    let expected = in_y(&[(k, kx.exquo(&fraction_of(m), &kx.mul(&fraction_of(d), &p_))?)]);
    let difference = expected.sub(&total)?;
    Ok((0..n).map(|i| difference.coeff(i)).collect())
}

/// Whether `sum(R_i*y**i) dx` is a nonzero differential of the first kind on
/// `y**n == P` (`P` squarefree): it is when `R_0 == 0` and each `R_i*y**i dx =
/// B_i*dx/y**(n - i)` has `B_i = R_i*P` a polynomial (`x - alpha = u**n`, `y ~
/// u` at a root of `P`, where `dx/y**(n - i)` has the order `i - 1`) of degree
/// at most `(n - i)*deg P/n - 2 + (e - 1)/e`, `e = n/gcd(n, deg P)` the
/// ramification at infinity. A logarithmic part whose difference with the
/// differential is not of that kind was computed wrong (the bug of
/// [`residue_at_infinity`]), so this check stands between the difference and
/// the verdict (`_is_first_kind`).
fn is_first_kind<D: Domain>(r: &[FracElement<D::Elem>], p: &DensePoly<D>, n: usize) -> PolyResult<bool> {
    let d: i64 = p.degree() as i64;
    let g: i64 = gcd_i64(n as i64, d);
    let e: i64 = n as i64 / g;
    if !r[0].numer.is_empty() {
        return Ok(false);
    }
    let mut nonzero: bool = false;
    for (i, r_i) in r.iter().enumerate().take(n).skip(1) {
        if r_i.numer.is_empty() {
            continue;
        }
        nonzero = true;
        // B_i = R_i*P: the reduced denominator of R_i must divide P
        let (quotient, remainder) = p
            .with_rep(r_i.numer.clone())
            .mul(p)?
            .div(&p.with_rep(r_i.denom.clone()))?;
        if !remainder.is_zero() {
            return Ok(false);
        }
        if ((n - i) as i64 * d).div_euclid(g) - 2 * e - e * quotient.degree() as i64 + e - 1 < 0 {
            return Ok(false);
        }
    }
    Ok(nonzero)
}

/// The norm of `U = sum U_i y**i` from the function field to `K[x]`
/// (`_norm`).
fn norm<D: Domain>(u: &[DensePoly<D>], p: &DensePoly<D>, n: usize) -> PolyResult<DensePoly<D>> {
    let k: &D = &p.domain;
    let kx: PolynomialRing<D> = PolynomialRing::new(k.clone(), &name_of(&p.gen.0));
    let mut curve: Vec<Vec<D::Elem>> = vec![vec![k.one()]];
    curve.extend(std::iter::repeat(Vec::new()).take(n - 1));
    curve.push(p.neg().rep);
    let function: Vec<Vec<D::Elem>> = dup_strip(&u.iter().rev().map(|ui| ui.rep.clone()).collect::<Vec<_>>(), &kx);
    let resultant: Vec<D::Elem> = dup_resultant(&curve, &function, &kx);
    Ok(DensePoly::new(&resultant, k.clone(), p.gen.clone()))
}

/// The logarithms as an expression, their real form (logarithms of sums
/// of squares and arc tangents) when the parts are real
/// (`_real_logarithms`).
fn real_logarithms<D: Domain>(logs: &[LogTermN<D>], l: &Field<D>, p_expr: &Basic, n: usize, x: &Basic) -> R {
    let big_x: Basic = fresh("x", true, false);
    let big_y: Basic = fresh("y", true, false);
    let y: Basic = pw(p_expr, &Basic::from_rational(crate::numbers::rat(1, n as i64)))?;
    let mut total: Vec<Basic> = Vec::new();
    let mut complex_form: Vec<Basic> = Vec::new();
    let mut real: bool = true;
    let p_x: Basic = replaced(p_expr, &[(x.clone(), big_x.clone())])?;
    let back: Vec<(Basic, Basic)> = vec![(big_x.clone(), x.clone()), (big_y.clone(), y)];
    let to_x: Vec<(Basic, Basic)> = vec![(x.clone(), big_x.clone())];
    for term in logs {
        let beta: Basic = div(&l.expr(&term.beta)?, &int(term.m))?;
        let mut u_terms: Vec<Basic> = Vec::new();
        for (i, ui) in term.u.iter().enumerate() {
            u_terms.push(mul(&[l.poly_expr(ui)?, pw(&big_y, &int(i as i64))?])?);
        }
        let u: Basic = replaced(&add(&u_terms)?, &to_x)?;
        let denominator: Basic = replaced(&l.poly_expr(&term.denominator)?, &to_x)?;
        complex_form.push(replaced(
            &mul(&[
                beta.clone(),
                sub(&mul(&[int(term.power), log(&u)?])?, &log(&denominator)?)?,
            ])?,
            &back,
        )?);
        let (b_r, b_i) = real_imag(&beta)?;
        let (u_r, u_i) = real_imag(&expand(&u)?)?;
        let (u_r, u_i) = (expand(&u_r)?, expand(&u_i)?);
        let (d_r, d_i) = real_imag(&expand(&denominator)?)?;
        let (d_r, d_i) = (expand(&d_r)?, expand(&d_i)?);
        if [&u_r, &u_i, &d_r, &d_i, &b_r, &b_i]
            .iter()
            .any(|part| has_complex_parts(part))
        {
            real = false;
            continue;
        }
        let mut contribution: Vec<Basic> = Vec::new();
        if b_r != Basic::zero() {
            let squares_u: Basic = add(&[pw(&u_r, &int(2))?, pw(&u_i, &int(2))?])?;
            let squares_d: Basic = add(&[pw(&d_r, &int(2))?, pw(&d_i, &int(2))?])?;
            contribution.push(div(
                &mul(&[
                    b_r.clone(),
                    sub(
                        &mul(&[int(term.power), log_of_factors(&squares_u, &big_x, &big_y, n, &p_x)?])?,
                        &log_of_factors(&squares_d, &big_x, &big_y, n, &p_x)?,
                    )?,
                ])?,
                &int(2),
            )?);
        }
        if b_i != Basic::zero() {
            for (numerator, denominator_, sign) in [(&u_i, &u_r, -term.power), (&d_i, &d_r, 1)] {
                if *numerator != Basic::zero() && *denominator_ != Basic::zero() {
                    let at: Basic = continuous_arctangent(numerator, denominator_, &big_x, &big_y, n, &p_x)?;
                    contribution.push(mul(&[int(sign), b_i.clone(), at])?);
                }
            }
        }
        let contribution: Basic = add(&contribution)?;
        for part in crate::core::expr::terms_of(&contribution) {
            total.push(crate::core::function::expand_mul(&part, false)?);
        }
    }
    if !real {
        return add(&complex_form);
    }
    replaced(&add(&total)?, &back)
}

/// `atan(numerator/denominator)`, an argument of `denominator + I*numerator`
/// up to a piecewise constant, in `X` and `Y = P_X**(1/n)`: or
/// `-atan(denominator/numerator)`, which differs from it by a constant where
/// neither vanishes, when `denominator` vanishes where `P_X > 0` and
/// `numerator` does not, so that the arctangent does not jump inside the real
/// domain (`_continuous_arctangent`).
fn continuous_arctangent(
    numerator: &Basic,
    denominator: &Basic,
    big_x: &Basic,
    big_y: &Basic,
    n: usize,
    p_x: &Basic,
) -> R {
    let factor = |e: &Basic| crate::polys::polytools::factor(e, &[], false, true);
    let atan = |a: &Basic, b: &Basic| -> R {
        crate::functions::apply_function(Function::Atan, &[div(&factor(a)?, &factor(b)?)?])
    };
    let first: Basic = atan(numerator, denominator)?;
    if vanishes_inside(denominator, big_x, big_y, n, p_x)? != Some(true)
        || vanishes_inside(numerator, big_x, big_y, n, p_x)? != Some(false)
    {
        return Ok(first);
    }
    neg(&atan(denominator, numerator)?)
}

/// Whether `e`, in `X` and `Y = P_X**(1/n)`, vanishes at a real `X` where
/// `P_X > 0`; `None` when the solver does not say within its time
/// (`_vanishes_inside`).
fn vanishes_inside(e: &Basic, big_x: &Basic, big_y: &Basic, n: usize, p_x: &Basic) -> PolyResult<Option<bool>> {
    let root: Basic = pw(p_x, &Basic::from_rational(crate::numbers::rat(1, n as i64)))?;
    let on_curve: Basic = replaced(e, &[(big_y.clone(), root)])?;
    if symbols(&on_curve).iter().any(|s| s != big_x) {
        // parameters (a**(1/N) of a parametric integrand): the zeros move
        // with them, not decided
        return Ok(None);
    }
    let found = crate::timeout::attempt_within(Some(FIELD_SECONDS), || {
        crate::solvers::solveset::solveset(
            &crate::core::relational::eq(&on_curve, &Basic::zero())?,
            big_x,
            &Basic::atom(Head::Reals),
        )
    })?;
    let Some(found) = found else {
        return Ok(None);
    };
    if crate::sets::sets::is_empty(&found)? == Some(true) {
        return Ok(Some(false));
    }
    if !matches!(found.head(), Head::FiniteSet) {
        return Ok(None);
    }
    for root in found.args() {
        let value: Basic = replaced(p_x, &[(big_x.clone(), root.clone())])?;
        match crate::core::expr::is(&value, Predicate::positive) {
            None => return Ok(None),
            Some(true) => return Ok(Some(true)),
            Some(false) => {}
        }
    }
    Ok(Some(false))
}

/// `log(p)` as the sum of the logarithms of its factors, `p` reduced on
/// `Y**n = P(X)` (`_log_of_factors`).
fn log_of_factors(p: &Basic, big_x: &Basic, big_y: &Basic, n: usize, p_x: &Basic) -> R {
    let attempt = || -> PolyResult<(Basic, Vec<(Basic, Basic)>)> {
        let mut coefficients: Vec<(i64, Basic)> = powers_of(p, big_y)?;
        coefficients.sort_by_key(|c| std::cmp::Reverse(c.0));
        let mut reduced: std::collections::BTreeMap<i64, Basic> = coefficients.iter().cloned().collect();
        let keys: Vec<i64> = coefficients.iter().map(|(k, _)| *k).collect();
        for i in keys {
            if i >= n as i64 {
                if let Some(c) = reduced.remove(&i) {
                    let old: Basic = reduced.get(&(i - n as i64)).cloned().unwrap_or_else(Basic::zero);
                    reduced.insert(i - n as i64, add(&[old, mul(&[c, p_x.clone()])?])?);
                }
            }
        }
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in &reduced {
            terms.push(mul(&[c.clone(), pw(big_y, &int(*i))?])?);
        }
        let reduced: Basic = expand(&add(&terms)?)?;
        crate::polys::polytools::factor_list(&reduced, &[big_x.clone(), big_y.clone()])
    };
    let Some((coefficient, factors)) = caught(attempt())? else {
        return log(p);
    };
    let mut total: Vec<Basic> = Vec::new();
    for (factor, multiplicity) in factors {
        total.push(mul(&[multiplicity, log(&factor)?])?);
    }
    if coefficient.has(big_x) || coefficient.has(big_y) {
        total.push(log(&coefficient)?);
    }
    add(&total)
}

/// The integrand as `sum A_k y**k` with `y = P**(1/n)`, `n >= 3`, `P`
/// squarefree (`_root_components`).
fn root_components(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, i64, Vec<Basic>)>> {
    let mut bases: Vec<(Basic, Int)> = Vec::new();
    let xs: [Basic; 1] = [x.clone()];
    for node in pows(f) {
        let Some(q) = node.args()[1].as_rational() else {
            continue;
        };
        if crate::numbers::denom(q) > Int::ONE && node.has(x) {
            let base: &Basic = &node.args()[0];
            if !is_polynomial(base, &xs) {
                return Ok(None);
            }
            let den: Int = crate::numbers::denom(q);
            match bases.iter_mut().find(|(b, _)| b == base) {
                Some(entry) => entry.1 = crate::numbers::lcm(&entry.1, &den),
                None => bases.push((base.clone(), den)),
            }
        }
    }
    if bases.len() != 1 {
        return Ok(None);
    }
    let (base, n) = bases.swap_remove(0);
    let n: i64 = i64::try_from(&n).unwrap_or(0);
    if n < 3 {
        return Ok(None);
    }
    let parameters: Vec<Basic> = symbols(f).into_iter().filter(|s| s != x).collect();
    let squarefree = if !parameters.is_empty() {
        caught(
            parametric(&parameters)
                .from_expr(&base, x)
                .map(|p| (p.degree(), p.is_squarefree())),
        )?
    } else {
        caught(rationals().from_expr(&base, x).map(|p| (p.degree(), p.is_squarefree())))?
    };
    let Some((degree, is_squarefree)) = squarefree else {
        return Ok(None);
    };
    if degree < 1 || !is_squarefree {
        return Ok(None);
    }
    let y: Basic = fresh("y", false, false);
    let to_y = |node: &Basic| -> R {
        if is_pow(node) && node.args()[0] == base {
            if let Some(q) = node.args()[1].as_rational() {
                let p_: i64 = i64::try_from(crate::numbers::numer(q)).unwrap_or(0);
                let q_: i64 = i64::try_from(crate::numbers::denom(q)).unwrap_or(1);
                return pw(&y, &int((p_ * n).div_euclid(q_)));
            }
        }
        Ok(node.clone())
    };
    let g: Basic = crate::core::traversal::bottom_up(f, &to_y, false)?;
    if !is_rational_function(&g, &[x.clone(), y.clone()]) {
        return Ok(None);
    }
    let (numerator, denominator) = fraction(&cancel(&g)?)?;
    let mut field_parameters: Vec<Basic> = vec![x.clone()];
    field_parameters.extend(parameters.iter().cloned());
    let kf: Field<Parametric> = parametric(&field_parameters);
    let reduced = caught((|| -> PolyResult<DensePoly<Parametric>> {
        let modulus = kf.from_expr(&sub(&pw(&y, &int(n))?, &base)?, &y)?;
        let inv = inverse(&kf.from_expr(&denominator, &y)?, &modulus)?;
        kf.from_expr(&numerator, &y)?.mul(&inv)?.rem(&modulus)
    })())?;
    let Some(reduced) = reduced else {
        return Ok(None);
    };
    let mut components: Vec<Basic> = Vec::new();
    for k in 0..n as usize {
        components.push(cancel(&kf.expr(&reduced.coeff(k))?)?);
    }
    Ok(Some((base, n, components)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn x() -> Basic {
        Symbol::new("x", &[]).0
    }

    fn poly(c: &[i64]) -> QPoly {
        let rep: Vec<Rat> = c.iter().map(|c| rat(*c, 1)).collect();
        DensePoly::new(&rep, crate::polys::domains::QQ, Symbol(x()))
    }

    /// `P**(p/q)`.
    fn root(p: &QPoly, num: i64, den: i64) -> Basic {
        pw(&p.to_expr().unwrap(), &Basic::from_rational(rat(num, den))).unwrap()
    }

    fn quotient(numerator: &[i64], denominator: &[i64], radicand: &[i64], den: i64) -> Basic {
        let bottom: Basic = mul(&[poly(denominator).to_expr().unwrap(), root(&poly(radicand), 1, den)]).unwrap();
        div(&poly(numerator).to_expr().unwrap(), &bottom).unwrap()
    }

    #[test]
    fn cyclotomic_polynomials() {
        let ints = |c: &[i64]| -> Vec<Int> { c.iter().map(|c| Int::from(*c)).collect() };
        assert_eq!(cyclotomic_polynomial(3), ints(&[1, 1, 1]));
        assert_eq!(cyclotomic_polynomial(4), ints(&[1, 0, 1]));
        assert_eq!(cyclotomic_polynomial(6), ints(&[1, -1, 1]));
        assert_eq!(cyclotomic_polynomial(12), ints(&[1, 0, -1, 0, 1]));
    }

    #[test]
    fn rational_roots_and_ratios() {
        assert_eq!(rational_roots_of(&rat(8, 27), 3), [rat(2, 3)]);
        assert_eq!(rational_roots_of(&rat(-8, 27), 3), [rat(-2, 3)]);
        assert_eq!(rational_roots_of(&rat(9, 4), 2), [rat(3, 2), rat(-3, 2)]);
        assert!(rational_roots_of(&rat(2, 1), 2).is_empty());
        assert!(rational_roots_of(&rat(-4, 1), 2).is_empty());
        // z**3 + 4*z + 8 == 2**3*S(z/2), S = z**3 + z + 1
        assert_eq!(ratio_of(&poly(&[1, 0, 4, 8]), &poly(&[1, 0, 1, 1])), Some(rat(2, 1)));
        assert_eq!(ratio_of(&poly(&[1, 0, 4, 7]), &poly(&[1, 0, 1, 1])), None);
    }

    /// The residues of `M*y**k/(D*P) dx` at infinity from the leading terms by
    /// hand. The bug: the series of `M/(D*P)` was taken from the constant
    /// coefficients.
    #[test]
    fn residue_at_infinity_of_leading_coefficients() {
        let one: QPoly = poly(&[1]);
        // x**3 + 2 with M = 1, y**2/(x**3 + 2) = 1/x + ...
        assert_eq!(
            residue_at_infinity(&one, &one, &poly(&[1, 0, 0, 2]), 3, 2).unwrap(),
            rat(1, 1)
        );
        assert_eq!(
            residue_at_infinity(&one, &poly(&[1, 0]), &poly(&[1, 0, 0, 1]), 3, 2).unwrap(),
            rat(0, 1)
        );
        // (x + 5)*(P/2)**(2/3)/((x - 3)*P), P = 2*x**3 + ...: 1/2 of 1/x
        let p: QPoly = poly(&[2, 1, 0, 3]);
        assert_eq!(
            residue_at_infinity(&poly(&[1, 5]), &poly(&[1, -3]), &p, 3, 2).unwrap(),
            rat(1, 2)
        );
    }

    #[test]
    fn differentials_of_the_first_kind() {
        let xs: Symbol = Symbol(x());
        let p: QPoly = poly(&[1, 0, 0, 1]);
        let (one, zero, line): (QPoly, QPoly, QPoly) = (poly(&[1]), poly(&[]), poly(&[1, 0]));
        let first_kind = |m: &QPoly, d: &QPoly, k: usize| -> bool {
            let difference = logarithmic_difference(&[], m, d, &p, 3, k, &xs).unwrap();
            is_first_kind(&difference, &p, 3).unwrap()
        };
        assert!(first_kind(&one, &one, 1));
        assert!(!first_kind(&one, &one, 2));
        assert!(!first_kind(&one, &line, 1));
        assert!(!first_kind(&zero, &one, 1));
    }

    /// `a = -1` puts the pole of `1/((x - a)*(x**3 + 1))` on a ramified point.
    /// The characteristic polynomials of `1 + 1/x` at `x**2 = 2` and of a
    /// quotient modulo a cubic (values of the Python).
    #[test]
    fn norm_polynomials() {
        let z: Basic = Symbol::new("z", &[]).0;
        let found = norm_polynomial(&poly(&[1, 0, -2]), &poly(&[1, 1]), &poly(&[1, 0]), &z).unwrap();
        assert_eq!(found.rep, [rat(1, 1), rat(-2, 1), rat(1, 2)]);
        let found = norm_polynomial(&poly(&[2, 0, 1, 3]), &poly(&[1, 0, 1]), &poly(&[1, -1]), &z).unwrap();
        assert_eq!(found.rep, [rat(1, 1), rat(-2, 3), rat(-5, 6), rat(5, 6)]);
        assert_eq!(
            norm_polynomial(&poly(&[1]), &poly(&[1]), &poly(&[1]), &z).unwrap().rep,
            [rat(1, 1)]
        );
    }

    #[test]
    fn factors_linear_in_a_parameter() {
        let a: Basic = Symbol::new("a", &[]).0;
        let parameters: [Basic; 1] = [a.clone()];
        let line = |u: i64, v: i64| add(&[mul(&[int(u), a.clone()]).unwrap(), int(v)]).unwrap();
        assert_eq!(linear_base(&a, &parameters).unwrap(), Some((0, identity_base())));
        assert_eq!(
            linear_base(&line(-1, 2), &parameters).unwrap(),
            Some((0, (Int::ONE, Int::from(-2))))
        );
        assert_eq!(linear_base(&pw(&a, &int(2)).unwrap(), &parameters).unwrap(), None);
        // a**3*(a + 1)**2: the base a + 1, a into g
        let value: Basic = mul(&[pw(&a, &int(3)).unwrap(), pw(&line(1, 1), &int(2)).unwrap()]).unwrap();
        let parts = root_parts(&value, 3, &parameters, None).unwrap().unwrap();
        assert_eq!(
            (parts.constant, parts.exponents, parts.rest),
            (Basic::one(), vec![2], a.clone())
        );
        assert_eq!(parts.bases, [Some((Int::ONE, Int::ONE))]);
        // a and a + 1 both with exponents not divisible by 3: refused, and a
        // power of a alone with the base a + 1 fixed
        assert!(
            root_parts(&mul(&[a.clone(), line(1, 1)]).unwrap(), 3, &parameters, None)
                .unwrap()
                .is_none()
        );
        let fixed = [Some((Int::ONE, Int::ONE))];
        assert!(root_parts(&pw(&a, &int(2)).unwrap(), 3, &parameters, Some(&fixed))
            .unwrap()
            .is_none());
    }

    /// The orders on `y**3 = x**3 + 1` modulo 43 by the arithmetic of the
    /// classes and by the linear algebra (values of the Python).
    #[test]
    fn orders_of_divisor_classes_modulo_a_prime() {
        let curve: [Rat; 4] = [rat(1, 1), rat(0, 1), rat(0, 1), rat(1, 1)];
        for (c, order) in [
            ([1, 0, 0, -1, 0, 0], 6i64),
            ([1, -1, 0, 0, 0, 0], 3),
            ([1, 1, 1, -1, -1, -1], 1),
        ] {
            let c: Vec<Rat> = c.iter().map(|v| rat(*v, 1)).collect();
            let found = order_above_abscissae(&curve, 3, 43, &[0, 1], &c).unwrap();
            assert_eq!(found, (Some(Int::from(order)), Some(order)));
        }
        assert_eq!((arithmetic_start(4, 4, 8), arithmetic_start(3, 3, 6)), (118, 38));
    }

    /// The residues `c/3`, `c**3 = c + 1`, on `y**3 = x**2 + 1`: sums over the
    /// roots (none before).
    #[test]
    fn sums_over_the_roots_of_a_cubic() {
        let x: Basic = x();
        let y: Basic = root(&poly(&[1, 0, 1]), 1, 3);
        // y'*(y*p'(y)/p(y) - 3), p = c**3 - c - 1
        let p: Basic = add(&[pw(&y, &int(3)).unwrap(), neg(&y).unwrap(), int(-1)]).unwrap();
        let dp: Basic = add(&[mul(&[int(3), pw(&y, &int(2)).unwrap()]).unwrap(), int(-1)]).unwrap();
        let quotient: Basic = div(&mul(&[y.clone(), dp]).unwrap(), &p).unwrap();
        let f: Basic = mul(&[diff(&y, &x).unwrap(), sub(&quotient, &int(3)).unwrap()]).unwrap();
        let found = trager_antiderivative_rootsum(&f, &x, None).unwrap().unwrap();
        assert!(found.to_string().contains("RootSum"));
        assert_eq!(is_nonelementary_algebraic(&f, &x).unwrap(), Some(false));
    }

    #[test]
    fn good_specializations() {
        let (x, a): (Basic, Basic) = (x(), Symbol::new("a", &[]).0);
        let f: Field<Parametric> = parametric(std::slice::from_ref(&a));
        let cube: Basic = poly(&[1, 0, 0, 1]).to_expr().unwrap();
        let p: ParametricPoly = f.from_expr(&cube, &x).unwrap();
        let integrand: Basic = div(&int(1), &mul(&[sub(&x, &a).unwrap(), cube]).unwrap()).unwrap();
        let (_, m, d) = hermite_index_n(&integrand, &p, 3, 2, &x, &f).unwrap().unwrap();
        let at = |v: i64| -> bool {
            let special = specialized(&[&m, &d, &p], &f, &[(a.clone(), int(v))], &x)
                .unwrap()
                .unwrap();
            good_specialization(&special, 3, 1).unwrap()
        };
        assert!(!at(-1));
        assert!(at(2));
    }

    /// The order of `Q_0 - Q_1` on `y**3 = x**3 + 1` over the field of 7
    /// elements divides the order 9 of the Jacobian there, whose exponent is
    /// 3 (its points are the nine flexes).
    #[test]
    fn orders_of_divisors_modulo_a_prime() {
        let field: FiniteField = FiniteField::new(7).unwrap();
        let xs: Symbol = Symbol(x());
        let over = |c: &[u64]| DensePoly::new(c, field, xs.clone());
        let p: DensePoly<FiniteField> = over(&[1, 0, 0, 1]);
        // the points (0, b) with b**3 = 1
        let place = |b: u64| Places::new(over(&[1, 0]), over(&[b]), 0, 0, p.clone(), 3).unwrap();
        let places = [place(1), place(2), place(4)];
        let coefficients: Vec<Rat> = vec![rat(1, 1), rat(-1, 1), rat(0, 1)];
        let order = (1..10).find(|m| {
            function_with_divisor_n(&places, &coefficients, &[], &[], *m, &p, 3, &xs, 0, None)
                .unwrap()
                .is_some()
        });
        assert_eq!(order, Some(3));
    }

    /// The orbit test is true on integrals which are not elementary, and never
    /// on those which are.
    #[test]
    fn orbit_verdicts() {
        let x: Basic = x();
        let verdict = |f: &Basic| -> Option<bool> {
            let (base, n, components) = root_components(f, &x).unwrap().unwrap();
            let p: QPoly = rationals().from_expr(&base, &x).unwrap();
            let k: i64 = (1..n).find(|k| components[*k as usize] != Basic::zero()).unwrap();
            let (_, m, d) = hermite_index_n(&components[k as usize], &p, n, k, &x, &rationals())
                .unwrap()
                .unwrap();
            let tau: Basic = fresh("tau", false, false);
            let norms: QPoly = residue_norms(&m, &d, &p, n, k, &tau).unwrap();
            orbit_verdict(&m, &d, &p, n, k, &x, &norms).unwrap()
        };
        assert_eq!(verdict(&quotient(&[1], &[1, -2], &[1, 0, 0, 1], 3)), Some(true));
        assert_eq!(verdict(&quotient(&[1], &[1, 0], &[1, 0, 1, 1], 3)), Some(true));
        assert_ne!(verdict(&quotient(&[1], &[1, 0], &[1, 0, 0, 2], 3)), Some(true));
        assert_ne!(verdict(&quotient(&[1], &[1, 0], &[1, 0, 0, 0, 1], 4)), Some(true));
    }

    /// The bugs of the round: residue divisors not torsion left undecided, an
    /// integral refused because of the residue at infinity, parameters
    /// refused.
    #[test]
    fn components_of_index_n() {
        let x: Basic = x();
        let verdict = |f: &Basic| -> Option<bool> { index_n_integral(f, &x).unwrap().unwrap().nonelementary };
        assert_eq!(verdict(&quotient(&[1], &[1, 0], &[1, 0, 1, 1], 3)), Some(true));
        assert_eq!(verdict(&quotient(&[1], &[1, 0, -2], &[1, 0, 0, 1], 3)), Some(true));
        assert_eq!(verdict(&quotient(&[1], &[1], &[1, 0, 0, 2], 3)), Some(false));
        let a: Basic = Symbol::new("a", &[]).0;
        let radicand: Basic = add(&[pw(&x, &int(3)).unwrap(), a.clone()]).unwrap();
        let y: Basic = pw(&radicand, &Basic::from_rational(rat(1, 3))).unwrap();
        let elementary: Basic = div(&int(1), &mul(&[x.clone(), y.clone()]).unwrap()).unwrap();
        assert_eq!(verdict(&elementary), Some(false));
        assert_eq!(verdict(&div(&y, &sub(&x, &int(1)).unwrap()).unwrap()), Some(true));
    }
}
