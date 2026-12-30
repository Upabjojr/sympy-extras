//! Port of `sympy_extras/integrals/telescoping.py`: the Almkvist–Zeilberger
//! algorithm (differential creative telescoping) for hyperexponential
//! integrands, the differential equation of a parametric integral with its
//! boundary values, and its solution with the constants fixed by values of
//! the integral (`holonomic_integral`).
//!
//! The rational functions of `x` have their coefficients in `QQ_I(t, ...)`
//! ([`FunctionField`]), factored over `QQ` or over `QQ_I` as SymPy factors
//! them.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp, UndefinedFunction};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::integrals::conditions::ConditionalValue;
use crate::integrals::holonomic_constants::Interval;
use crate::numbers::{Int, Rat};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::gaussiandomains::{GaussianRational, GaussianRationalField, QQ_I};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;
use crate::polys::polyclasses::DensePoly;
use crate::polys::rings::PolyElement;

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &int(-1))?])
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn diff(e: &Basic, x: &Basic, n: u64) -> R {
    if n == 0 {
        return Ok(e.clone());
    }
    crate::core::function::diff(e, &[(x.clone(), n)])
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[]).0
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn is_rational_function(e: &Basic, symbols: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, symbols, crate::core::expr::PolynomialKind::Rational) == Some(true)
}
fn is_polynomial(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true)
}
fn integer_of(e: &Basic) -> Option<i64> {
    if !matches!(e.head(), Head::Rational { value, .. } if value.is_int()) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
fn timeout() -> Option<f64> {
    crate::settings::settings().timeout
}
fn attempt<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(timeout(), f)
}
fn function_of(name: &str, t: &Basic) -> R {
    Arc::new(UndefinedFunction::new(name, None, &[])).apply(vec![t.clone()])
}
fn has_head(e: &Basic, pred: &dyn Fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(pred)
}

/// `e.has(nan, zoo, oo, -oo)`
fn has_infinity(e: &Basic) -> bool {
    has_head(e, &|n| {
        matches!(
            n.head(),
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    })
}
/// `e.has(nan, zoo, oo, -oo, Piecewise)`
fn has_infinity_or_cases(e: &Basic) -> bool {
    has_infinity(e) || has_head(e, &|n| matches!(n.head(), Head::Piecewise))
}

/// The trigonometric and hyperbolic functions written as exponentials
/// (`_TRIGONOMETRIC`).
const TRIGONOMETRIC: [Function; 12] = [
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
];

fn has_trigonometric(e: &Basic) -> bool {
    has_head(e, &|n| TRIGONOMETRIC.iter().any(|f| n.is_function(*f)))
}

/// What the polynomial layer raises on an expression it cannot take
/// (`_POLYNOMIAL_FAILURES`).
pub(crate) fn polynomial_failure(e: &PolyError) -> bool {
    match e {
        PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// The output of the Almkvist–Zeilberger algorithm for `F(x, t)`
/// (`DifferentialTelescoper`).
#[derive(Clone, Debug)]
pub struct DifferentialTelescoper {
    pub term: Basic,
    pub x: Basic,
    pub t: Basic,
    pub coefficients: Vec<Basic>,
    pub certificate: Basic,
}

impl DifferentialTelescoper {
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    /// `sum_j a_j(t) I^(j)(t)` (`operator`).
    pub fn operator(&self, name: &str) -> R {
        let f: Basic = function_of(name, &self.t)?;
        let mut terms: Vec<Basic> = Vec::new();
        for (j, a) in self.coefficients.iter().enumerate() {
            terms.push(mul(&[a.clone(), diff(&f, &self.t, j as u64)?])?);
        }
        add(&terms)
    }

    /// Verify `sum_j a_j d^j F/dt^j = d(R F)/dx` (`check`).
    pub fn check(&self) -> PolyResult<bool> {
        if self.check_by_terms()? {
            return Ok(true);
        }
        let f: &Basic = &self.term;
        let mut terms: Vec<Basic> = Vec::new();
        for (j, a) in self.coefficients.iter().enumerate() {
            terms.push(mul(&[a.clone(), diff(f, &self.t, j as u64)?])?);
        }
        let lhs: Basic = add(&terms)?;
        let mut difference: Basic = div(
            &sub(&lhs, &diff(&mul(&[self.certificate.clone(), f.clone()])?, &self.x, 1)?)?,
            f,
        )?;
        if has_trigonometric(&difference) {
            difference = crate::core::rewriting::rewrite(&difference, &[], "exp", &Default::default())?;
        }
        let difference: Basic = cancel(&expand(&difference)?)?;
        Ok(difference == Basic::zero() || simplify(&difference)? == Basic::zero())
    }

    /// The identity proved on hyperexponential terms (`_check_by_terms`).
    fn check_by_terms(&self) -> PolyResult<bool> {
        let result = (|| -> PolyResult<bool> {
            let (x, t) = (&self.x, &self.t);
            let xt: [Basic; 2] = [x.clone(), t.clone()];
            let mut g: Basic = mul(&[self.certificate.clone(), self.term.clone()])?;
            if !is_rational_function(&self.certificate, &xt) {
                g = cancel(&g)?;
            }
            let mut groups: Vec<(Basic, Basic)> = Vec::new();
            let collect = |groups: &mut Vec<(Basic, Basic)>, term: &Basic, c: &Basic| -> PolyResult<()> {
                for (s, total) in groups.iter_mut() {
                    let ratio: Basic = cancel(&div(term, s)?)?;
                    if is_rational_function(&ratio, &xt) {
                        *total = add(&[total.clone(), mul(&[ratio, c.clone()])?])?;
                        return Ok(());
                    }
                }
                groups.push((term.clone(), c.clone()));
                Ok(())
            };
            for term in terms(&self.term, x, t)? {
                let Some(p) = logarithmic_derivative(&term, t)? else {
                    return Ok(false);
                };
                let mut pj: Basic = Basic::one();
                let mut total: Basic = self.coefficients[0].clone();
                for a in &self.coefficients[1..] {
                    pj = cancel(&add(&[diff(&pj, t, 1)?, mul(&[p.clone(), pj.clone()])?])?)?;
                    total = add(&[total, mul(&[a.clone(), pj.clone()])?])?;
                }
                collect(&mut groups, &term, &total)?;
            }
            for u in terms(&g, x, t)? {
                let Some(q) = logarithmic_derivative(&u, x)? else {
                    return Ok(false);
                };
                collect(&mut groups, &u, &neg(&q)?)?;
            }
            if groups.is_empty() {
                return Ok(false);
            }
            for (_, total) in &groups {
                if cancel(total)? != Basic::zero() {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        match result {
            Ok(v) => Ok(v),
            Err(e) if polynomial_failure(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

/// `diff(F, x)/F` as a rational function of `x`, or `None`
/// (`logarithmic_derivative`).
pub fn logarithmic_derivative(f: &Basic, x: &Basic) -> R2 {
    if *f == Basic::zero() {
        return Ok(None);
    }
    let ratio = (|| -> R {
        let mut ratio: Basic = cancel(&div(&diff(f, x, 1)?, f)?)?;
        if has_head(&ratio, &|n| n.is_function(Function::Exp)) && !is_rational_function(&ratio, std::slice::from_ref(x))
        {
            // powers written as exponentials of logarithms
            ratio = cancel(&expand(&ratio)?)?;
        }
        Ok(ratio)
    })();
    let ratio: Basic = match ratio {
        Ok(r) => r,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !is_rational_function(&ratio, std::slice::from_ref(x)) {
        return Ok(None);
    }
    Ok(Some(ratio))
}

/// Whether both logarithmic derivatives of `F` are rational functions of
/// `x` and `t` (`is_hyperexponential`).
pub fn is_hyperexponential(f: &Basic, x: &Basic, t: &Basic) -> PolyResult<bool> {
    let xt: [Basic; 2] = [x.clone(), t.clone()];
    let q: Option<Basic> = logarithmic_derivative(f, x)?;
    let p: Option<Basic> = logarithmic_derivative(f, t)?;
    Ok(match (q, p) {
        (Some(q), Some(p)) => is_rational_function(&q, &xt) && is_rational_function(&p, &xt),
        _ => false,
    })
}

// ---------------------------------------------------------------------------
// rational functions of x over QQ_I(t, ...)

/// An element of the field of the coefficients (`Element`).
pub type Element = SparseFracElement<GaussianRationalField>;
/// A polynomial in `x` over it (`KPoly`).
pub type KPoly = DensePoly<FunctionField>;

/// The field `QQ_I(y1, ..., yk)` of the coefficients with the
/// factorisation of the polynomials over it in one more variable
/// (`_FunctionField`).
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionField {
    pub field: SparseFractionField<GaussianRationalField>,
    pub variables: Vec<String>,
    pub gaussian: bool,
}

impl FunctionField {
    fn new(names: &[String], gaussian: bool) -> FunctionField {
        FunctionField {
            field: SparseFractionField::new(SparsePolynomialRing::sympy(QQ_I, names.to_vec())),
            variables: names.to_vec(),
            gaussian,
        }
    }
}

impl Domain for FunctionField {
    type Elem = Element;

    fn name(&self) -> String {
        self.field.name()
    }
    fn is_field(&self) -> bool {
        true
    }
    fn is_ordered(&self) -> bool {
        self.field.is_ordered()
    }
    fn characteristic(&self) -> Int {
        self.field.characteristic()
    }
    fn zero(&self) -> Element {
        self.field.zero()
    }
    fn one(&self) -> Element {
        self.field.one()
    }
    fn to_expr(&self, a: &Element) -> R {
        self.field.to_expr(a)
    }
    fn from_expr(&self, e: &Basic) -> PolyResult<Element> {
        self.field.from_expr(e)
    }
    fn is_zero(&self, a: &Element) -> bool {
        self.field.is_zero(a)
    }
    fn is_one(&self, a: &Element) -> bool {
        self.field.is_one(a)
    }
    fn is_negative(&self, a: &Element) -> bool {
        self.field.is_negative(a)
    }
    fn is_unit(&self, a: &Element) -> bool {
        self.field.is_unit(a)
    }
    fn add(&self, a: &Element, b: &Element) -> Element {
        self.field.add(a, b)
    }
    fn sub(&self, a: &Element, b: &Element) -> Element {
        self.field.sub(a, b)
    }
    fn neg(&self, a: &Element) -> Element {
        self.field.neg(a)
    }
    fn mul(&self, a: &Element, b: &Element) -> Element {
        self.field.mul(a, b)
    }
    fn pow(&self, a: &Element, n: u64) -> Element {
        self.field.pow(a, n)
    }
    fn pow_signed(&self, a: &Element, n: i64) -> PolyResult<Element> {
        self.field.pow_signed(a, n)
    }
    fn exquo(&self, a: &Element, b: &Element) -> PolyResult<Element> {
        self.field.exquo(a, b)
    }
    fn quo(&self, a: &Element, b: &Element) -> PolyResult<Element> {
        self.field.quo(a, b)
    }
    fn rem(&self, a: &Element, b: &Element) -> PolyResult<Element> {
        self.field.rem(a, b)
    }
    fn invert(&self, a: &Element) -> PolyResult<Element> {
        self.field.invert(a)
    }
    fn gcd(&self, a: &Element, b: &Element) -> Element {
        self.field.gcd(a, b)
    }
    fn lcm(&self, a: &Element, b: &Element) -> Element {
        self.field.lcm(a, b)
    }
    fn gcdex(&self, a: &Element, b: &Element) -> PolyResult<(Element, Element, Element)> {
        self.field.gcdex(a, b)
    }
    fn canonical_unit(&self, a: &Element) -> Element {
        self.field.canonical_unit(a)
    }
    fn size(&self, a: &Element) -> u64 {
        self.field.size(a)
    }
    fn from_int(&self, n: i64) -> Element {
        self.field.from_int(n)
    }
    fn from_integer(&self, n: &Int) -> Element {
        self.field.from_integer(n)
    }
    fn to_str(&self, a: &Element) -> String {
        self.field.to_str(a)
    }

    /// Over `QQ` (the factors of the numerator over `QQ[x, y]` which depend
    /// on `x`) unless `gaussian`, over `QQ_I` then (`factor_dense`).
    fn factor_dense(&self, f: &[Element]) -> PolyResult<(Element, Vec<(Vec<Element>, usize)>)> {
        if f.is_empty() {
            return Ok((self.zero(), Vec::new()));
        }
        let ring = &self.field.ring;
        let mut common = ring.one();
        for c in f {
            common = ring.lcm(&common, &c.denom);
        }
        let n: usize = f.len() - 1;
        let mut terms: BTreeMap<Vec<u32>, GaussianRational> = BTreeMap::new();
        for (i, c) in f.iter().enumerate() {
            let scaled = c.numer.mul(&common.exquo(&c.denom)?);
            for (m, value) in &scaled.terms {
                let mut monomial: Vec<u32> = vec![(n - i) as u32];
                monomial.extend(m.iter().copied());
                terms.insert(monomial, value.clone());
            }
        }
        let mut variables: Vec<String> = vec!["_kfx".to_string()];
        variables.extend(self.variables.iter().cloned());
        let real: bool = terms.values().all(|c| c.y == Rat::ZERO);
        let found: Vec<(BTreeMap<Vec<u32>, GaussianRational>, usize)> = if self.gaussian || !real {
            let g_ring =
                crate::polys::rings::PolyRing::new(QQ_I, variables.clone(), crate::polys::rings::MonomialOrder::Lex)?;
            let element: PolyElement<GaussianRationalField> = g_ring.from_dict(terms.into_iter().collect());
            let (_, factors) = crate::polys::gaussianfactor::gaussian_factor_list(&element, false)?;
            factors
                .into_iter()
                .map(|(g, k)| (g.terms.clone().into_iter().collect(), k))
                .collect()
        } else {
            let rational: Vec<(Vec<u32>, Rat)> = terms.iter().map(|(m, c)| (m.clone(), c.x.clone())).collect();
            let gens: Vec<Basic> = variables.iter().map(|v| symbol(v)).collect();
            let poly = crate::polys::polytools::Poly::from_dict(&rational, &gens)?;
            let (_, poly_factors) = poly.factor_list()?;
            poly_factors
                .into_iter()
                .map(|(g, k)| -> PolyResult<(BTreeMap<Vec<u32>, GaussianRational>, usize)> {
                    let gaussian: BTreeMap<Vec<u32>, GaussianRational> = g
                        .rep()?
                        .terms
                        .iter()
                        .map(|(m, c)| {
                            (
                                m.clone(),
                                GaussianRational {
                                    x: c.clone(),
                                    y: Rat::ZERO,
                                },
                            )
                        })
                        .collect();
                    Ok((gaussian, k))
                })
                .collect::<PolyResult<_>>()?
        };
        let mut result: Vec<(Vec<Element>, usize)> = Vec::new();
        let mut product: Element = self.one();
        for (g, k) in found {
            let degree: u32 = g.keys().map(|m| m[0]).max().unwrap_or(0);
            if degree == 0 {
                continue;
            }
            let mut by_degree: BTreeMap<u32, Vec<(Vec<u32>, GaussianRational)>> = BTreeMap::new();
            for (m, value) in &g {
                by_degree
                    .entry(m[0])
                    .or_default()
                    .push((m[1..].to_vec(), value.clone()));
            }
            let mut dense: Vec<Element> = Vec::new();
            for i in 0..=degree {
                let entries = by_degree.get(&(degree - i)).cloned().unwrap_or_default();
                dense.push(
                    self.field
                        .from_ring(&ring.ring.from_dict(entries.into_iter().collect())),
                );
            }
            product = self.mul(&product, &self.pow(&dense[0], k as u64));
            result.push((dense, k));
        }
        Ok((self.quo(&f[0], &product)?, result))
    }
}

/// The generators of `e` as a rational function over `QQ_I`
/// (`_generators`).
fn generators(e: &Basic, x: &Basic, found: &mut Vec<Basic>) -> PolyResult<()> {
    if e.is_add() || e.is_mul() {
        for a in e.args() {
            if !crate::core::logic::is_boolean(a) {
                generators(a, x, found)?;
            }
        }
        return Ok(());
    }
    if e.is_pow() && integer_of(&e.args()[1]).is_some() {
        return generators(&e.args()[0], x, found);
    }
    if matches!(e.head(), Head::Rational { .. } | Head::ImaginaryUnit) {
        return Ok(());
    }
    if e == x {
        return Ok(());
    }
    if e.is_number_node() || e.has(x) {
        return Err(PolyError::Value(format!("{} is not a rational function of {}", e, x)));
    }
    if !found.contains(e) {
        found.push(e.clone());
    }
    Ok(())
}

/// Rational functions of `x` with their coefficients in the field of the
/// generators of the given expressions (`_Context`).
#[derive(Clone, Debug)]
pub(crate) struct Context {
    pub x: Basic,
    pub generators: Vec<Basic>,
    pub gaussian: bool,
    renamed: HashMap<Basic, Basic>,
    restored: HashMap<Basic, Basic>,
    pub variable: Basic,
    pub field: FunctionField,
}

impl Context {
    pub(crate) fn new(exprs: &[Basic], x: &Basic, given: &[Basic], gaussian: bool) -> PolyResult<Context> {
        let mut found: Vec<Basic> = given.to_vec();
        for e in exprs {
            generators(e, x, &mut found)?;
        }
        if given.is_empty() {
            found.sort_by_cached_key(crate::core::sorting::sort_key);
        }
        let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
        let gaussian: bool = gaussian || exprs.iter().any(|e| e.has(&i_unit));
        let mut names: Vec<String> = (0..found.len()).map(|i| format!("_k{}", i)).collect();
        if names.is_empty() {
            names.push("_k".to_string());
        }
        let mut renamed: HashMap<Basic, Basic> =
            found.iter().zip(&names).map(|(g, n)| (g.clone(), symbol(n))).collect();
        let mut restored: HashMap<Basic, Basic> =
            found.iter().zip(&names).map(|(g, n)| (symbol(n), g.clone())).collect();
        let variable: Basic = symbol("_kx");
        renamed.insert(x.clone(), variable.clone());
        restored.insert(variable.clone(), x.clone());
        Ok(Context {
            x: x.clone(),
            generators: found,
            gaussian,
            renamed,
            restored,
            variable,
            field: FunctionField::new(&names, gaussian),
        })
    }

    /// Whether the expressions are rational functions over the field
    /// (`covers`).
    pub(crate) fn covers(&self, exprs: &[Basic]) -> PolyResult<bool> {
        let mut found: Vec<Basic> = self.generators.clone();
        for e in exprs {
            generators(e, &self.x, &mut found)?;
        }
        Ok(found.len() == self.generators.len())
    }

    /// The context of the generators of `exprs` too (`extended`).
    pub(crate) fn extended(&self, exprs: &[Basic], gaussian: bool) -> PolyResult<Context> {
        let mut found: Vec<Basic> = self.generators.clone();
        for e in exprs {
            generators(e, &self.x, &mut found)?;
        }
        Context::new(exprs, &self.x, &found, self.gaussian || gaussian)
    }

    /// A polynomial of the context `other` in this one (`convert`).
    pub(crate) fn convert(&self, p: &KPoly, other: &Context) -> PolyResult<KPoly> {
        if std::ptr::eq(self, other) {
            return Ok(p.clone());
        }
        self.poly(&other.poly_expr(p)?)
    }

    fn internal(&self, e: &Basic) -> Basic {
        e.xreplace(&self.renamed)
    }

    pub(crate) fn restore(&self, e: &Basic) -> R {
        crate::core::function::xreplace_evaluated(e, &self.restored)
    }

    /// An expression free of `x` as an element of the field (`element`).
    pub(crate) fn element(&self, e: &Basic) -> PolyResult<Element> {
        self.field.from_expr(&self.internal(e))
    }

    pub(crate) fn element_expr(&self, c: &Element) -> R {
        self.restore(&self.field.to_expr(c)?)
    }

    /// A polynomial in `x` with coefficients in the field (`poly`).
    pub(crate) fn poly(&self, e: &Basic) -> PolyResult<KPoly> {
        let name: String = self.variable.to_string();
        let ring = crate::polys::domains::polynomialring::PolynomialRing::new(self.field.clone(), &name);
        let rep: Vec<Element> = ring.from_expr(&expand(&self.internal(e))?)?;
        Ok(DensePoly::new(
            &rep,
            self.field.clone(),
            crate::core::Symbol::new(&name, &[]),
        ))
    }

    pub(crate) fn from_elements(&self, coefficients: &[Element]) -> KPoly {
        let name: String = self.variable.to_string();
        DensePoly::new(coefficients, self.field.clone(), crate::core::Symbol::new(&name, &[]))
    }

    pub(crate) fn constant(&self, c: &Element) -> KPoly {
        self.from_elements(std::slice::from_ref(c))
    }

    pub(crate) fn poly_expr(&self, p: &KPoly) -> R {
        let name: String = self.variable.to_string();
        let ring = crate::polys::domains::polynomialring::PolynomialRing::new(self.field.clone(), &name);
        self.restore(&ring.to_expr(&p.rep)?)
    }

    /// Numerator and denominator of a rational function of `x`
    /// (`fraction`).
    pub(crate) fn fraction(&self, e: &Basic) -> PolyResult<(KPoly, KPoly)> {
        let (numerator, denominator) = numer_denom(&together(e)?)?;
        Ok((self.poly(&numerator)?, self.poly(&denominator)?))
    }

    pub(crate) fn fraction_expr(&self, numerator: &KPoly, denominator: &KPoly) -> R {
        cancel(&div(&self.poly_expr(numerator)?, &self.poly_expr(denominator)?)?)
    }
}

pub(crate) fn context(exprs: &[Basic], x: &Basic) -> PolyResult<Option<Context>> {
    match Context::new(exprs, x, &[], false) {
        Ok(c) => Ok(Some(c)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The canonical basis of the null space of a matrix of rational
/// functions over the field of the generators of the entries, `None` when
/// an entry is not a rational function (`_nullspace`).
pub(crate) fn nullspace(rows: &[Vec<Basic>], columns: usize) -> PolyResult<Option<Vec<Vec<Basic>>>> {
    let entries: Vec<Basic> = rows.iter().flatten().cloned().collect();
    let Some(k) = context(&entries, &dummy("_kn"))? else {
        return Ok(None);
    };
    let converted = rows
        .iter()
        .map(|row| row.iter().map(|e| k.element(e)).collect::<PolyResult<Vec<Element>>>())
        .collect::<PolyResult<Vec<Vec<Element>>>>();
    let converted: Vec<Vec<Element>> = match converted {
        Ok(c) => c,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let basis: Vec<Vec<Basic>> = k
        .field
        .nullspace(&converted, columns)?
        .iter()
        .map(|vector| vector.iter().map(|v| k.element_expr(v)).collect::<PolyResult<_>>())
        .collect::<PolyResult<_>>()?;
    Ok(Some(basis))
}

fn positive_integer(e: &Basic) -> PolyResult<Option<i64>> {
    Ok(integer_of(&cancel(e)?).filter(|v| *v > 0))
}

/// `(factor, multiplicity)` for the monic irreducible factors of `P`
/// which depend on the variable (`_irreducibles`).
fn irreducibles(p: &KPoly) -> PolyResult<Vec<(KPoly, usize)>> {
    let (_, factors) = p.factor_list()?;
    let mut result: Vec<(KPoly, usize)> = Vec::new();
    for (d, k) in factors {
        if d.degree() > 0 {
            result.push((d.monic()?, k));
        }
    }
    Ok(result)
}

/// The polynomial `D` the denominator of `R` divides (`_denominator_bound`).
fn denominator_bound(k: &Context, a: &KPoly, b: &KPoly, denominators: &[KPoly]) -> PolyResult<KPoly> {
    // factor -> (order in B, max order in the p_j)
    let mut factors: Vec<(KPoly, usize, usize)> = irreducibles(b)?.into_iter().map(|(d, m)| (d, m, 0)).collect();
    for l in denominators {
        for (d, m) in irreducibles(l)? {
            match factors.iter_mut().find(|(e, _, _)| *e == d) {
                Some(entry) => entry.2 = entry.2.max(m),
                None => factors.push((d, 0, m)),
            }
        }
    }
    let mut result: KPoly = k.constant(&k.field.one());
    for (d, order_b, order_s) in factors {
        let mut m: i64;
        if order_b <= 1 {
            m = order_s as i64 - 1;
            if order_b == 1 {
                // a simple pole of q with a positive integer residue rho
                // allows a pole of order rho of R (the leading terms cancel);
                // the residue at a root of d is A/(cofactor*d') there (the
                // bug: without d' the residue at the roots of x**2 + x + 1
                // was 1 + 2*x, not 1, and x**(t - 1)*(x**2 + x + 1)*exp(-x)
                // got no first-order recurrence)
                let cofactor: KPoly = b.quo(&d)?;
                let residue = (|| -> PolyResult<KPoly> { a.mul(&cofactor.mul(&d.diff(1))?.invert(&d)?)?.rem(&d) })();
                let residue: Option<KPoly> = match residue {
                    Ok(r) => Some(r),
                    Err(e) if polynomial_failure(&e) => None,
                    Err(e) => return Err(e),
                };
                if let Some(residue) = residue.filter(|r| r.degree() <= 0) {
                    let value: Basic = if residue.is_zero() {
                        Basic::zero()
                    } else {
                        k.element_expr(&residue.LC())?
                    };
                    if let Some(rho) = positive_integer(&value)? {
                        m = m.max(rho);
                    }
                }
            }
        } else {
            m = order_s as i64 - order_b as i64;
        }
        if m > 0 {
            result = result.mul(&d.pow(m as usize))?;
        }
    }
    Ok(result)
}

/// The bound on the degree of the numerator `N` of `R = N/D`
/// (`_numerator_degree`).
fn numerator_degree(k: &Context, a: &KPoly, b: &KPoly, d: &KPoly, degree_s: i64) -> PolyResult<i64> {
    let degree_q: Option<i64> = if a.is_zero() {
        None
    } else {
        Some(a.degree() as i64 - b.degree() as i64)
    };
    let dd: i64 = d.degree() as i64;
    let n: i64 = match degree_q {
        Some(q) if q >= 0 => degree_s + dd - q,
        Some(-1) => {
            let mut n: i64 = degree_s + dd + 1;
            // R' + q R ~ (n - deg D + rho_oo) x^(n - deg D - 1) may cancel
            let rho: Basic = k.element_expr(&k.field.quo(&a.LC(), &b.LC())?)?;
            if let Some(zero) = positive_integer(&neg(&rho)?)? {
                n = n.max(dd + zero);
            } else if rho == Basic::zero() {
                n = n.max(dd);
            }
            n
        }
        _ => degree_s + dd + 1,
    };
    Ok(n.max(0))
}

type Telescoped = (Vec<Basic>, Basic);

/// `(a_0, ..., a_J, R)` for the given order `J`, or `None` (`_telescope`).
fn telescope(q: &Basic, p: &Basic, x: &Basic, t: &Basic, order: usize) -> PolyResult<Option<Telescoped>> {
    let mut ps: Vec<Basic> = vec![Basic::one()];
    for _ in 0..order {
        let last: Basic = ps.last().expect("nonempty").clone();
        ps.push(cancel(&add(&[diff(&last, t, 1)?, mul(&[p.clone(), last])?])?)?);
    }
    telescope_on(q, &ps, x, t)
}

/// `(a_0, ..., a_J, R)` with `R' + q R = sum_j a_j p_j` for the rational
/// functions `p_j` (`d^j F/dt^j / F`, or `F(t + j)/F(t)` for a recurrence),
/// `None` when there is none with a rational `R` (`_telescope_on`).
fn telescope_on(q: &Basic, ps: &[Basic], x: &Basic, t: &Basic) -> PolyResult<Option<Telescoped>> {
    let mut exprs: Vec<Basic> = vec![q.clone()];
    exprs.extend(ps.iter().cloned());
    let Some(k) = context(&exprs, x)? else {
        return Ok(None);
    };
    let fractions = (|| -> PolyResult<((KPoly, KPoly), Vec<(KPoly, KPoly)>)> {
        let ab = k.fraction(q)?;
        let fs: Vec<(KPoly, KPoly)> = ps.iter().map(|pj| k.fraction(pj)).collect::<PolyResult<_>>()?;
        Ok((ab, fs))
    })();
    let ((a, b), fractions) = match fractions {
        Ok(v) => v,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let denominators: Vec<KPoly> = fractions.iter().map(|(_, l)| l.clone()).collect();
    let d: KPoly = denominator_bound(&k, &a, &b, &denominators)?;
    let degree_s: i64 = fractions
        .iter()
        .filter(|(pp, _)| !pp.is_zero())
        .map(|(pp, l)| pp.degree() as i64 - l.degree() as i64)
        .max()
        .unwrap_or(0);
    let n: i64 = numerator_degree(&k, &a, &b, &d, degree_s)?;
    let mut l: KPoly = k.constant(&k.field.one());
    for (_, lj) in &fractions {
        l = l.lcm(lj)?;
    }
    // B L (N' D - N D') + A L N D = B D^2 sum_j a_j (L / L_j) P_j
    let mut columns: Vec<KPoly> = Vec::new();
    let x_: KPoly = k.from_elements(&[k.field.one(), k.field.zero()]);
    let d_prime: KPoly = d.diff(1);
    let bl: KPoly = b.mul(&l)?;
    let al: KPoly = a.mul(&l)?;
    for i in 0..=n {
        let monomial: KPoly = x_.pow(i as usize);
        let derivative: KPoly = if i != 0 {
            k.from_elements(&[k.field.from_int(i)]).mul(&x_.pow((i - 1) as usize))?
        } else {
            k.constant(&k.field.zero())
        };
        let inner: KPoly = derivative.mul(&d)?.sub(&monomial.mul(&d_prime)?)?;
        columns.push(bl.mul(&inner)?.add(&al.mul(&monomial)?.mul(&d)?)?);
    }
    for (pp, lj) in &fractions {
        columns.push(b.mul(&d)?.mul(&d)?.mul(&l.quo(lj)?)?.mul(pp)?.neg());
    }
    let height: isize = columns.iter().map(|c| c.degree()).max().unwrap_or(-1) + 1;
    if height <= 0 {
        return Ok(None);
    }
    let height: usize = height as usize;
    let rows: Vec<Vec<Element>> = (0..height)
        .map(|r| {
            columns
                .iter()
                .map(|c| {
                    let index: isize = height as isize - 1 - r as isize;
                    if index >= 0 && index <= c.degree() {
                        c.coeff(index as usize)
                    } else {
                        k.field.zero()
                    }
                })
                .collect()
        })
        .collect();
    let n1: usize = (n + 1) as usize;
    for vector in k.field.nullspace(&rows, columns.len())? {
        let a_values: Vec<Basic> = vector[n1..]
            .iter()
            .map(|v| k.element_expr(v))
            .collect::<PolyResult<_>>()?;
        if a_values.iter().all(|v| *v == Basic::zero()) {
            continue;
        }
        let n_coefficients: Vec<Element> = vector[..n1].iter().rev().cloned().collect();
        let n_value: KPoly = k.from_elements(&n_coefficients);
        let r: Basic = k.fraction_expr(&n_value, &d)?;
        let (normalized_values, factor) = normalized(&a_values, t)?;
        return Ok(Some((normalized_values, cancel(&mul(&[r, factor])?)?)));
    }
    Ok(None)
}

/// The coefficients cleared of denominators and common factors, and the
/// factor they were multiplied by (`_normalized`).
pub(crate) fn normalized(values: &[Basic], t: &Basic) -> PolyResult<(Vec<Basic>, Basic)> {
    let denominators: Vec<Basic> = values
        .iter()
        .map(|v| Ok(numer_denom(&together(v)?)?.1))
        .collect::<PolyResult<_>>()?;
    let attempt_scale = (|| -> PolyResult<(Basic, Vec<Basic>, Basic)> {
        let scale: Basic = crate::polys::polytools::lcm_list(&denominators, &[])?;
        let scaled: Vec<Basic> = values
            .iter()
            .map(|v| cancel(&mul(&[v.clone(), scale.clone()])?))
            .collect::<PolyResult<_>>()?;
        let nonzero: Vec<Basic> = scaled.iter().filter(|v| **v != Basic::zero()).cloned().collect();
        let common: Basic = crate::polys::polytools::gcd_list(&nonzero, &[])?;
        Ok((scale, scaled, common))
    })();
    let (scale, scaled, common) = match attempt_scale {
        Ok(v) => v,
        Err(e) if polynomial_failure(&e) => (Basic::one(), values.to_vec(), Basic::one()),
        Err(e) => return Err(e),
    };
    let mut result: Vec<Basic> = scaled
        .iter()
        .map(|v| cancel(&div(v, &common)?))
        .collect::<PolyResult<_>>()?;
    let mut factor: Basic = cancel(&div(&scale, &common)?)?;
    // a positive leading coefficient of the highest order term
    let lead: Basic = result.last().expect("nonempty").clone();
    let mut negative: bool = is(&lead, Predicate::negative) == Some(true);
    if !negative && !crate::core::assumptions::is_number(&lead) && is_polynomial(&lead, t) {
        negative = match crate::polys::polytools::Poly::new(&lead, std::slice::from_ref(t)).and_then(|p| p.LC()) {
            Ok(lc) => is(&lc, Predicate::negative) == Some(true),
            Err(e) if polynomial_failure(&e) => false,
            Err(e) => return Err(e),
        };
    }
    if negative {
        result = result.iter().map(neg).collect::<PolyResult<_>>()?;
        factor = neg(&factor)?;
    }
    Ok((result, factor))
}

/// `F` as a sum of hyperexponential terms, or `[]` (`_terms`).
pub(crate) fn terms(f: &Basic, x: &Basic, t: &Basic) -> PolyResult<Vec<Basic>> {
    let mut g: Basic = f.clone();
    if has_trigonometric(&g) {
        g = crate::core::rewriting::rewrite(&g, &[], "exp", &Default::default())?;
    }
    let g: Basic = expand(&g)?;
    let found: Vec<Basic> = terms_of(&g);
    let mut all: bool = true;
    for term in &found {
        if !is_hyperexponential(term, x, t)? {
            all = false;
            break;
        }
    }
    if all {
        return Ok(found);
    }
    if is_hyperexponential(f, x, t)? {
        return Ok(vec![f.clone()]);
    }
    Ok(Vec::new())
}

/// The Almkvist–Zeilberger algorithm for a hyperexponential `F(x, t)`, or
/// a sum of hyperexponential terms sharing the same equation
/// (`almkvist_zeilberger`).
pub fn almkvist_zeilberger(
    f: &Basic,
    x: &Basic,
    t: &Basic,
    max_order: usize,
    min_order: usize,
) -> PolyResult<Option<DifferentialTelescoper>> {
    let found_terms: Vec<Basic> = terms(f, x, t)?;
    if found_terms.is_empty() {
        return Ok(None);
    }
    let mut found: Vec<(Vec<Basic>, Basic, Basic)> = Vec::new();
    for term in found_terms {
        let (Some(q), Some(p)) = (logarithmic_derivative(&term, x)?, logarithmic_derivative(&term, t)?) else {
            return Ok(None);
        };
        let mut result: Option<Telescoped> = None;
        for order in min_order..=max_order {
            result = telescope(&q, &p, x, t, order)?;
            if result.is_some() {
                break;
            }
        }
        let Some((coefficients, r)) = result else {
            return Ok(None);
        };
        found.push((coefficients, r, term));
    }
    let coefficients: Vec<Basic> = found[0].0.clone();
    for (other, _, _) in &found[1..] {
        if other.len() != coefficients.len() {
            return Ok(None);
        }
        for (a, b) in other.iter().zip(&coefficients) {
            if cancel(&sub(a, b)?)? != Basic::zero() {
                // the terms of the sum satisfy different equations
                return Ok(None);
            }
        }
    }
    let certificate: Basic = if found.len() == 1 {
        found[0].1.clone()
    } else {
        let mut parts: Vec<Basic> = Vec::new();
        for (_, r, term) in &found {
            parts.push(mul(&[r.clone(), term.clone()])?);
        }
        cancel(&div(&add(&parts)?, f)?)?
    };
    Ok(Some(DifferentialTelescoper {
        term: f.clone(),
        x: x.clone(),
        t: t.clone(),
        coefficients,
        certificate,
    }))
}

// ---------------------------------------------------------------------------
// the differential equation of the integral, and its solution

/// The limit of the certificate at an end of a piece of the range; `None` when
/// it is infinite or does not exist (the bug: the certificate `-sin(t*x)/t` of
/// `sin(t*x)/(x*(1 + x**2))` oscillates at infinity, and the equation came out
/// with the right-hand side `AccumBounds(-1/t, 1/t)`) (`_boundary`).
fn boundary(g: &Basic, x: &Basic, point: &Basic, direction: &str, assumptions: &[Basic]) -> R2 {
    let value: Option<Basic> =
        attempt(|| crate::assumptions::limits::limit(g, x, point, direction, assumptions, None))?;
    Ok(value.filter(|v| {
        !has_infinity(v)
            && !has_head(v, &|n| {
                matches!(n.head(), Head::Piecewise | Head::AccumBounds | Head::Limit)
            })
            && !v.has(x)
    }))
}

/// The points of `(a, b)`, sorted, where the certificate `G` may be
/// discontinuous (its poles, the zeros of the arguments of its logarithms, ...:
/// [`crate::integrals::antiderivative::discontinuities`]); none when they cannot
/// be placed, a position depending on the parameter (the value then holds where
/// the integral converges, as documented) (`_cuts`).
fn cuts(g: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let found: Option<Option<Vec<Basic>>> =
        attempt(|| crate::integrals::antiderivative::discontinuities(g, x, a, b, assumptions))?;
    Ok(found.flatten().unwrap_or_default())
}

/// `sum_j a_j I^(j) = [G]_a^b` (the boundary values as limits, the range cut at
/// the points inside it where `G` may be discontinuous and the one-sided limits
/// taken there), `None` when one of them is not finite: the integral then
/// diverges (the bug, sympy/sympy#32047 HA6: `t/(1 - x)**2` over `(0, 2)` was
/// `-2*t`, the certificate taken at the ends only) (`_equation`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn equation(
    coefficients: &[Basic],
    g: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
    name: &str,
) -> R2 {
    let mut ends: Vec<Basic> = vec![a.clone()];
    ends.extend(cuts(g, x, a, b, assumptions)?);
    ends.push(b.clone());
    let mut total: Basic = Basic::zero();
    for pair in ends.windows(2) {
        let (Some(upper), Some(lower)) = (
            boundary(g, x, &pair[1], "-", assumptions)?,
            boundary(g, x, &pair[0], "+", assumptions)?,
        ) else {
            return Ok(None);
        };
        total = add(&[total, upper, neg(&lower)?])?;
    }
    let f: Basic = function_of(name, t)?;
    let mut terms: Vec<Basic> = Vec::new();
    for (j, c) in coefficients.iter().enumerate() {
        terms.push(mul(&[c.clone(), diff(&f, t, j as u64)?])?);
    }
    let operator: Basic = add(&terms)?;
    Ok(Some(crate::core::relational::rel(
        RelOp::Eq,
        &operator,
        &simplify(&total)?,
    )))
}

/// The linear differential equation satisfied by `Integral(F, (x, a, b))`, with
/// the boundary values taken as limits under the assumptions; `None` when no
/// telescoper is found or a boundary limit is not finite. The range is cut at
/// the points inside it where the certificate `R F` may be discontinuous (its
/// poles, the zeros of the arguments of its logarithms), with one-sided limits
/// there: an infinite one means that the integral diverges, and gives `None`
/// (`definite_integral` gives `oo` or `-oo` for it); a point whose position
/// against the range depends on the parameter is not cut, the equation holding
/// where the integral converges (see `docs/conventions.md`) (`holonomic_ode`).
pub fn holonomic_ode(f: &Basic, x: &Basic, a: &Basic, b: &Basic, t: &Basic, assumptions: &[Basic], name: &str) -> R2 {
    let Some(telescoper) = almkvist_zeilberger(f, x, t, 4, 0)? else {
        return Ok(None);
    };
    let g: Basic = mul(&[telescoper.certificate.clone(), f.clone()])?;
    equation(&telescoper.coefficients, &g, x, a, b, t, assumptions, name)
}

/// `I^(j)(t0)` for `j < order` by integrating `d^j F/dt^j` at `t = t0`
/// (`_initial_values`).
#[allow(clippy::too_many_arguments)]
fn initial_values(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    t0: &Basic,
    order: usize,
    assumptions: &[Basic],
) -> PolyResult<Option<Vec<Basic>>> {
    let mut values: Vec<Basic> = Vec::new();
    let options = crate::integrals::definite::Options {
        special_values: false,
        ..Default::default()
    };
    for j in 0..order {
        let integrand: Basic = crate::core::subs::subs(&diff(f, t, j as u64)?, t, t0)?;
        let value: Option<Basic> =
            attempt(|| crate::integrals::definite::definite_integral(&integrand, x, a, b, assumptions, &options))?;
        let Some(value) = value else {
            return Ok(None);
        };
        let bad: bool = crate::solvers::linear_ode::has_integral(&value)
            || has_head(&value, &|n| {
                matches!(
                    n.head(),
                    Head::Piecewise | Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
                )
            });
        if bad {
            return Ok(None);
        }
        values.push(value);
    }
    Ok(Some(values))
}

type General = (Basic, Vec<Basic>);

/// The general solution of `sum_j a_j I^(j) = rhs` with its constants
/// (`_general_solution`).
pub(crate) fn general_solution(
    coefficients: &[Basic],
    rhs: &Basic,
    t: &Basic,
    eq: &Basic,
) -> PolyResult<Option<General>> {
    use crate::solvers::linear_ode::{dsolve_linear, has_integral, LinearOperator};
    let order: usize = coefficients.len() - 1;
    if order == 0 {
        return Ok(Some((cancel(&div(rhs, &coefficients[0])?)?, Vec::new())));
    }
    let y: Basic = function_of("_y", t)?;
    let mut terms: Vec<Basic> = Vec::new();
    for (j, c) in coefficients.iter().enumerate() {
        terms.push(mul(&[c.clone(), diff(&y, t, j as u64)?])?);
    }
    let homogeneous: Basic = add(&terms)?;
    let basis: Option<Vec<Basic>> = attempt(|| dsolve_linear(&homogeneous, &y, true, false, false))?;
    if let Some(basis) = basis.filter(|b| b.len() == order && !b.iter().any(has_integral)) {
        let l: LinearOperator = LinearOperator::new(coefficients, t);
        let particular: Option<Basic> = if *rhs != Basic::zero() {
            attempt(|| crate::solvers::factorization::variation_of_parameters(&l, &basis, rhs))?
        } else {
            Some(Basic::zero())
        };
        if let Some(particular) = particular.filter(|p| !has_integral(p)) {
            let constants: Vec<Basic> = (0..order).map(|j| dummy(&format!("_C{}", j + 1))).collect();
            let mut parts: Vec<Basic> = vec![particular];
            for (c, s) in constants.iter().zip(&basis) {
                parts.push(mul(&[c.clone(), s.clone()])?);
            }
            return Ok(Some((add(&parts)?, constants)));
        }
    }
    let unknown: Basic = function_of("I", t)?;
    Ok(attempt(|| crate::solvers::dsolve::explicit_solution(eq, &unknown))?.flatten())
}

/// The unique solution of linear equations in the constants
/// (`_solve_constants`).
pub(crate) fn solve_constants(equations: &[Basic], constants: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    if let Some(found) = crate::solvers::linsolve::solve_linear_unique(equations, constants)? {
        return Ok(Some(found));
    }
    let zeros: HashMap<Basic, Basic> = constants.iter().map(|c| (c.clone(), Basic::zero())).collect();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for e in equations {
        let row: Vec<Basic> = constants.iter().map(|c| diff(e, c, 1)).collect::<PolyResult<_>>()?;
        let constant: Basic = crate::core::function::xreplace_evaluated(e, &zeros)?;
        if row.iter().any(|v| constants.iter().any(|c| v.has(c))) {
            return Ok(None);
        }
        let mut full: Vec<Basic> = row;
        full.push(neg(&constant)?);
        rows.push(full);
    }
    let (reduced, pivots) = match crate::solvers::recurr::row_reduce(&rows) {
        Ok(v) => v,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if pivots != (0..constants.len()).collect::<Vec<usize>>() {
        return Ok(None);
    }
    for row in &reduced[pivots.len()..] {
        if !crate::solvers::recurr::is_zero(row.last().expect("nonempty"))? {
            return Ok(None);
        }
    }
    Ok(Some(
        (0..constants.len())
            .map(|i| reduced[i].last().expect("nonempty").clone())
            .collect(),
    ))
}

/// The solution with its constants fixed by the initial values at `t0` (`1`,
/// `2`, `1/2`, `3`, the first at which they are found): for a parameter not
/// known to be real, `None` when a step fails (`_solve_at_points`).
#[allow(clippy::too_many_arguments)]
fn solve_at_points(
    coefficients: &[Basic],
    general: &General,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
) -> R2 {
    let (solution, constants) = general;
    let order: usize = coefficients.len() - 1;
    let points: [Basic; 4] = [int(1), int(2), Basic::half(), int(3)];
    for t0 in &points {
        let Some(values) = initial_values(f, x, a, b, t, t0, order, assumptions)? else {
            continue;
        };
        let mut equations: Vec<Basic> = Vec::new();
        for (j, v) in values.iter().enumerate() {
            equations.push(sub(&crate::core::subs::subs(&diff(solution, t, j as u64)?, t, t0)?, v)?);
        }
        let Some(solved) = attempt(|| solve_constants(&equations, constants))?.flatten() else {
            continue;
        };
        let assignment: HashMap<Basic, Basic> = constants.iter().cloned().zip(solved).collect();
        return Ok(Some(crate::core::function::xreplace_evaluated(solution, &assignment)?));
    }
    Ok(None)
}

/// The particular solution and the basis of a general solution linear in the
/// constants (`_split`).
fn split(solution: &Basic, constants: &[Basic]) -> PolyResult<Option<General>> {
    let zeros: HashMap<Basic, Basic> = constants.iter().map(|c| (c.clone(), Basic::zero())).collect();
    let particular: Basic = crate::core::function::xreplace_evaluated(solution, &zeros)?;
    let basis: Vec<Basic> = constants
        .iter()
        .map(|c| diff(solution, c, 1))
        .collect::<PolyResult<_>>()?;
    if basis
        .iter()
        .any(|y| *y == Basic::zero() || constants.iter().any(|c| y.has(c)))
    {
        return Ok(None);
    }
    Ok(Some((particular, basis)))
}

/// The integral as the solution of its equation, piece by piece: on each
/// interval of the real parameter between the singular points of the equation
/// the constants are fixed by
/// [`crate::integrals::holonomic_constants::fixed_constants`] (the behaviour at
/// the ends of the interval by dominated convergence, the values at points
/// inside), each value tidied and checked numerically on its interval when
/// `settings.numerical_checks` is on. An interval on which the conditions do not
/// fix the constants is left out of the condition (a value confirmed there by
/// quadrature would be a numerical identity only). For a parameter not known to
/// be real the constants are fixed at one point, as before, and the value is
/// claimed unconditionally. `None` when nothing is found (`_solutions`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solutions(
    coefficients: &[Basic],
    eq: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    use crate::integrals::holonomic_constants::{fixed_constants, intervals, parameter_domain, singular_points};
    let rhs: Basic = eq.args()[1].clone();
    let Some(general) = general_solution(coefficients, &rhs, t, eq)? else {
        return Ok(None);
    };
    let (solution, constants) = &general;
    let order: usize = coefficients.len() - 1;
    if constants.len() != order {
        return Ok(None);
    }
    let domain: Option<Interval> = parameter_domain(t, assumptions)?;
    let points: Option<Vec<Basic>> = match &domain {
        Some(d) => singular_points(coefficients, &rhs, t, d)?,
        None => None,
    };
    let parts: Option<General> = if constants.is_empty() {
        Some((solution.clone(), Vec::new()))
    } else {
        split(solution, constants)?
    };
    let (Some(domain), Some(points), Some((particular, basis))) = (domain, points, parts) else {
        let value: Option<Basic> = if constants.is_empty() {
            Some(solution.clone())
        } else {
            solve_at_points(coefficients, &general, f, x, a, b, t, assumptions)?
        };
        let Some(value) = value else {
            return Ok(None);
        };
        let value: Basic = tidy(&value, assumptions, &crate::core::logic::true_())?;
        if has_infinity_or_cases(&value) || !verified(&value, f, x, a, b, assumptions)? {
            return Ok(None);
        }
        return Ok(Some(ConditionalValue::new(value, crate::core::logic::true_())));
    };
    let pieces: Vec<Interval> = intervals(&domain, &points);
    let mut vectors: Vec<Option<Vec<Basic>>> = Vec::new();
    for j in &pieces {
        vectors.push(fixed_constants(
            &particular,
            &basis,
            constants,
            f,
            x,
            a,
            b,
            t,
            j,
            assumptions,
            true,
        )?);
    }
    // the same solution on two intervals (its constants agree, decided as
    // the zeros of linear algebra are): written with the simpler constants
    // (elliptic_k(t**2) for t > 1 too, not a combination of the complete
    // elliptic integrals at t = 2 and t = 3)
    for i in 0..vectors.len() {
        for k in 0..vectors.len() {
            let (Some(vector), Some(simpler)) = (&vectors[i], &vectors[k]) else {
                continue;
            };
            if i == k || size(simpler) >= size(vector) {
                continue;
            }
            if same_constants(vector, simpler)? {
                vectors[i] = vectors[k].clone();
            }
        }
    }
    let mut found: Vec<Option<Basic>> = Vec::new();
    for (j, fixed) in pieces.iter().zip(&vectors) {
        let Some(fixed) = fixed else {
            found.push(None);
            continue;
        };
        let mut terms: Vec<Basic> = vec![particular.clone()];
        for (c, y) in fixed.iter().zip(&basis) {
            terms.push(mul(&[c.clone(), y.clone()])?);
        }
        let candidate: Basic = tidy(&add(&terms)?, assumptions, &j.condition(t)?)?;
        let kept: bool = !has_infinity_or_cases(&candidate) && verified_on(&candidate, f, x, a, b, t, j, assumptions)?;
        found.push(kept.then_some(candidate));
    }
    if found.iter().all(Option::is_none) {
        return Ok(None);
    }
    // the same value on both sides of a singular point at which it and the
    // integral are continuous (an apparent singularity, 2*t**2 - 1 for
    // x**2*exp(-x**2)*cos(2*t*x)) holds there too: the intervals are joined
    let mut joined: Vec<(Interval, Option<Basic>)> = Vec::new();
    for (j, value_on) in pieces.iter().zip(&found) {
        let merged: Option<Interval> = match (joined.last(), value_on) {
            (Some((previous, before)), Some(value))
                if before.as_ref() == Some(value)
                    && continuous_across(value, f, x, a, b, t, previous, j, assumptions)? =>
            {
                Some(Interval::new(&previous.lower, &j.upper))
            }
            _ => None,
        };
        if let Some(merged) = merged {
            joined.pop();
            joined.push((merged, value_on.clone()));
        } else {
            joined.push((j.clone(), value_on.clone()));
        }
    }
    if let [(_, Some(value))] = joined.as_slice() {
        return Ok(Some(ConditionalValue::new(value.clone(), crate::core::logic::true_())));
    }
    // one branch per value, its intervals joined
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for (j, value_on) in &joined {
        let Some(value) = value_on else {
            continue;
        };
        let condition: Basic = j.condition(t)?;
        match branches.iter_mut().find(|(v, _)| v == value) {
            Some(branch) => branch.1 = crate::core::logic::or_(&[branch.1.clone(), condition]),
            None => branches.push((value.clone(), condition)),
        }
    }
    if let [(value, condition)] = branches.as_slice() {
        return Ok(Some(ConditionalValue::new(value.clone(), condition.clone())));
    }
    let mut condition: Basic = branches[0].1.clone();
    for (_, c) in &branches[1..] {
        condition = crate::core::logic::or_(&[condition, c.clone()]);
    }
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&branches)?,
        condition,
    )))
}

fn tidy(value: &Basic, assumptions: &[Basic], condition: &Basic) -> R {
    crate::integrals::marichev::tidy(value, assumptions, condition, None)
}

/// Whether the value and the integral are continuous at the common end `s` of
/// two adjacent intervals: the value finite at `s` and equal to its one-sided
/// limits, the integral dominated on both sides
/// ([`crate::integrals::holonomic_constants::end_behaviour`])
/// (`_continuous_across`).
#[allow(clippy::too_many_arguments)]
fn continuous_across(
    value: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    left: &Interval,
    right: &Interval,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    let s: &Basic = &left.upper;
    let at: Basic = crate::core::subs::subs(value, t, s)?;
    if has_infinity(&at) {
        return Ok(false);
    }
    for direction in ["+", "-"] {
        let side: Option<Basic> =
            attempt(|| crate::assumptions::limits::limit(value, t, s, direction, assumptions, None))?;
        let Some(side) = side else {
            return Ok(false);
        };
        if cancel(&sub(&side, &at)?)? != Basic::zero() {
            return Ok(false);
        }
    }
    for (j, direction) in [(right, "+"), (left, "-")] {
        let behaviour = attempt(|| {
            crate::integrals::holonomic_constants::end_behaviour(f, x, a, b, t, s, direction, j, assumptions, false)
        })?;
        if behaviour.flatten().is_none() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The number of nodes of the expressions (`_size`).
fn size(values: &[Basic]) -> usize {
    values.iter().map(Basic::count_nodes).sum()
}

/// Whether two vectors of constants are equal (each difference zero as
/// [`crate::solvers::recurr::is_zero`] decides) (`_same_constants`).
fn same_constants(first: &[Basic], second: &[Basic]) -> PolyResult<bool> {
    let equal = || -> PolyResult<bool> {
        for (p, q) in first.iter().zip(second) {
            if !crate::solvers::recurr::is_zero(&cancel(&sub(p, q)?)?)? {
                return Ok(false);
            }
        }
        Ok(true)
    };
    match equal() {
        Err(e) if polynomial_failure(&e) => Ok(false),
        other => other,
    }
}

/// The solution of the equation of the integral (see [`solutions`]) when it
/// holds for every value of the parameter, `None` otherwise (`_solve`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve(
    coefficients: &[Basic],
    eq: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
) -> R2 {
    let found = solutions(coefficients, eq, f, x, a, b, t, assumptions)?;
    Ok(found
        .filter(|v| matches!(v.condition.head(), Head::BooleanTrue))
        .map(|v| v.value))
}

/// Whether the numerical check (when it is on) does not reject the value on the
/// interval `J` of the parameter (three samples) (`_verified_on`).
#[allow(clippy::too_many_arguments)]
fn verified_on(
    value: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    j: &Interval,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(true);
    }
    let mut on: Vec<Basic> = vec![j.condition(t)?];
    on.extend(assumptions.iter().cloned());
    Ok(crate::integrals::definite::verify_numerically(value, f, x, a, b, &on, 3, &[])? != Some(false))
}

/// Whether the numerical check (when it is on) does not reject the value
/// (`_verified`).
pub(crate) fn verified(
    value: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    if !crate::settings::settings().numerical_checks {
        return Ok(true);
    }
    Ok(crate::integrals::definite::verify_numerically(value, f, x, a, b, assumptions, 2, &[])? != Some(false))
}

/// `Integral(F, (x, a, b))` as a function of the parameter `t` by the holonomic
/// method: the differential equation of [`holonomic_ode`] (the telescoper of
/// [`crate::integrals::reduction::reduction_telescoper`] when the ansatz finds
/// none) solved by the linear ODE solvers, its constants fixed on each interval
/// of the real parameter between the singular points of the equation by the
/// behaviour of the integral at the ends of the interval (dominated convergence)
/// and by its values at points inside computed by
/// [`crate::integrals::definite::definite_integral`]
/// ([`crate::integrals::holonomic_constants`]). The value is a `Piecewise` of the
/// intervals when it differs from one to another, under the condition that the
/// parameter lies in one which got a value; for a parameter not known to be real
/// the constants are fixed at one point (`1`, `2`, `1/2`, `3`) and the value is
/// unconditional (`holonomic_integral`).
pub fn holonomic_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    let mut telescoper: Option<DifferentialTelescoper> = almkvist_zeilberger(f, x, t, 4, 0)?;
    if telescoper.is_none() {
        telescoper = crate::integrals::reduction::reduction_telescoper(f, x, t, 6)?;
    }
    let Some(telescoper) = telescoper else {
        return Ok(None);
    };
    let g: Basic = mul(&[telescoper.certificate.clone(), f.clone()])?;
    let Some(eq) = equation(&telescoper.coefficients, &g, x, a, b, t, assumptions, "I")? else {
        return Ok(None);
    };
    solutions(&telescoper.coefficients, &eq, f, x, a, b, t, assumptions)
}

// ---------------------------------------------------------------------------
// recurrences in the parameter: integrals of Mellin type

/// A recurrence `sum_j a_j(t) F(x, t + j) = d(R F)/dx` for an integrand
/// hyperexponential in `x` whose quotient `sigma = F(x, t + 1)/F(x, t)` is a
/// rational function of `x` free of `t` (the parameter in exponents: `x**(t -
/// 1)*(1 - x)**2`); the integral then satisfies `sum_j a_j(t) I(t + j) = [R
/// F]_a^b` (`ShiftTelescoper`).
#[derive(Clone, Debug)]
pub struct ShiftTelescoper {
    pub term: Basic,
    pub x: Basic,
    pub t: Basic,
    pub coefficients: Vec<Basic>,
    pub certificate: Basic,
}

impl ShiftTelescoper {
    /// `order`
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }
}

/// `F = F_0(x)*prod_i b_i(x)**(k_i*t + c_i)`: the factor `F_0` free of `t`, the
/// bases `b_i` (rational functions of `x`) with their exponents `k_i*t + c_i`
/// (`k_i` an integer), and the logarithmic derivative `q` of `F` in `x`
/// (`_ShiftStructure`).
pub(crate) struct ShiftStructure {
    rest: Basic,
    powers: Vec<(Basic, Basic)>,
    slopes: Vec<Basic>,
    q: Basic,
}

impl ShiftStructure {
    /// `sigma = F(x, t + 1)/F(x, t) = prod_i b_i**k_i` (`quotient`).
    fn quotient(&self) -> R {
        let factors: Vec<Basic> = self
            .powers
            .iter()
            .zip(&self.slopes)
            .map(|((b, _), k)| pow(b, k))
            .collect::<PolyResult<_>>()?;
        cancel(&mul(&factors)?)
    }
}

/// The structure of an integrand in which `t` occurs only in exponents `k*t +
/// c` of rational functions of `x`, `k` an integer, the rest hyperexponential in
/// `x`; `None` otherwise (`_shift_structure`).
pub(crate) fn shift_structure(f: &Basic, x: &Basic, t: &Basic) -> PolyResult<Option<ShiftStructure>> {
    let mut powers: Vec<(Basic, Basic)> = Vec::new();
    let mut slopes: Vec<Basic> = Vec::new();
    let mut q_terms: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in crate::core::expr::factors_of(f) {
        if !factor.has(t) {
            rest.push(factor);
            continue;
        }
        if !factor.is_pow() {
            return Ok(None);
        }
        let (base, exponent) = (factor.args()[0].clone(), factor.args()[1].clone());
        if base.has(t) || !is_polynomial(&exponent, t) {
            return Ok(None);
        }
        let k: Basic = diff(&exponent, t, 1)?;
        if !k.is_integer_value()
            || k == Basic::zero()
            || !is_rational_function(&base, std::slice::from_ref(x))
            || base.free_symbols().iter().any(|s| s != x)
        {
            return Ok(None);
        }
        q_terms.push(div(&mul(&[exponent.clone(), diff(&base, x, 1)?])?, &base)?);
        powers.push((base, exponent));
        slopes.push(k);
    }
    if powers.is_empty() {
        return Ok(None);
    }
    let f_0: Basic = mul(&rest)?;
    let q_rest: Option<Basic> = if rest.is_empty() {
        Some(Basic::zero())
    } else {
        logarithmic_derivative(&f_0, x)?
    };
    let Some(q_rest) = q_rest else {
        return Ok(None);
    };
    let mut terms: Vec<Basic> = vec![q_rest];
    terms.extend(q_terms);
    let q: Basic = match add(&terms).and_then(|e| cancel(&e)) {
        Ok(q) => q,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    if !is_rational_function(&q, std::slice::from_ref(x)) {
        return Ok(None);
    }
    Ok(Some(ShiftStructure {
        rest: f_0,
        powers,
        slopes,
        q,
    }))
}

/// The recurrence of least order (at most `max_order`) of [`ShiftTelescoper`]
/// for an integrand in which `t` occurs only in exponents of rational functions
/// of `x`, found as the Almkvist–Zeilberger certificate with `F(x, t + j)/F(x,
/// t) = sigma**j` in place of the derivatives (the mixed discrete–continuous
/// case of [AZ], a recurrence in `t` for an integral in `x`); `None` when there
/// is none (`shift_telescoper`).
pub fn shift_telescoper(f: &Basic, x: &Basic, t: &Basic, max_order: usize) -> PolyResult<Option<ShiftTelescoper>> {
    let Some(structure) = shift_structure(f, x, t)? else {
        return Ok(None);
    };
    let sigma: Basic = structure.quotient()?;
    if !is_rational_function(&sigma, std::slice::from_ref(x)) || !sigma.has(x) {
        return Ok(None);
    }
    for order in 0..=max_order {
        let ps: Vec<Basic> = (0..=order)
            .map(|j| cancel(&pow(&sigma, &int(j as i64))?))
            .collect::<PolyResult<_>>()?;
        if let Some((coefficients, certificate)) = telescope_on(&structure.q, &ps, x, t)? {
            return Ok(Some(ShiftTelescoper {
                term: f.clone(),
                x: x.clone(),
                t: t.clone(),
                coefficients,
                certificate,
            }));
        }
    }
    Ok(None)
}

/// The leading coefficient and the roots, with multiplicity, of a polynomial in
/// `t` which splits into linear factors over the rationals; `None` otherwise
/// (`_linear_roots`).
fn linear_roots(p: &Basic, t: &Basic) -> PolyResult<Option<(Basic, Vec<Rat>)>> {
    let (constant, factors) = match crate::polys::polytools::factor_list(p, std::slice::from_ref(t)) {
        Ok(v) => v,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut lead: Basic = constant;
    let mut roots: Vec<Rat> = Vec::new();
    for (factor, power) in factors {
        let Some(multiplicity) = integer_of(&power) else {
            return Ok(None);
        };
        let coefficients =
            crate::polys::polytools::Poly::new(&factor, std::slice::from_ref(t)).and_then(|q| q.all_coeffs());
        let coefficients: Vec<Basic> = match coefficients {
            Ok(c) => c,
            Err(e) if polynomial_failure(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        lead = if coefficients.len() == 1 {
            mul(&[lead, pow(&coefficients[0], &int(multiplicity))?])?
        } else {
            if coefficients.len() != 2 {
                return Ok(None);
            }
            let root: Basic = cancel(&div(&neg(&coefficients[1])?, &coefficients[0])?)?;
            let Some(root) = root.as_rational() else {
                return Ok(None);
            };
            for _ in 0..multiplicity {
                roots.push(root.clone());
            }
            mul(&[lead, pow(&coefficients[0], &int(multiplicity))?])?
        };
    }
    Ok(Some((lead, roots)))
}

/// `h(t) = c**(t/J)*prod_i Gamma((t - alpha_i)/J)/prod_j Gamma((t -
/// beta_j)/J)`, a solution of `h(t + J) = rho(t) h(t)` for `rho = c*prod_i (t -
/// alpha_i)/prod_j (t - beta_j)` times a power of `J` (`_GammaSolution`).
struct GammaSolution {
    value: Basic,
    step: i64,
    alphas: Vec<Rat>,
    betas: Vec<Rat>,
}

impl GammaSolution {
    /// The largest real pole of `h` not above `below`: a point `alpha_i - J*n`
    /// where more Gamma functions of the numerator than of the denominator have a
    /// pole; `None` when there is none (`largest_pole`).
    fn largest_pole(&self, below: &Rat) -> Option<Rat> {
        let step: Rat = crate::numbers::rat(self.step, 1);
        let lowest: &Rat = self.alphas.iter().chain(&self.betas).min()?;
        let floor: Rat = lowest - &step;
        let mut candidates: Vec<Rat> = Vec::new();
        for alpha in &self.alphas {
            let mut s: Rat = alpha.clone();
            while s >= floor {
                if s <= *below {
                    candidates.push(s.clone());
                }
                s -= &step;
            }
        }
        candidates.sort();
        candidates.dedup();
        candidates.into_iter().rev().find(|s| {
            let count = |roots: &[Rat]| roots.iter().filter(|r| poles_at(r, s, &step)).count();
            count(&self.alphas) > count(&self.betas)
        })
    }
}

/// Whether `Gamma((t - alpha)/J)` has a pole at `t = s` (`_poles_at`).
fn poles_at(alpha: &Rat, s: &Rat, step: &Rat) -> bool {
    let n: Rat = (alpha - s) / step;
    crate::numbers::rat_is_integer(&n) && n >= Rat::ZERO
}

/// The solution of `h(t + step) = rho(t) h(t)` of [`GammaSolution`]; `None` when
/// `rho` does not split over the rationals or `c` is not positive
/// (`_gamma_solution`).
fn gamma_solution(rho: &Basic, step: i64, t: &Basic) -> PolyResult<Option<GammaSolution>> {
    let (numerator, denominator) = numer_denom(&together(rho)?)?;
    let top = linear_roots(&numerator, t)?;
    let bottom = linear_roots(&denominator, t)?;
    let (Some((lead_top, alphas)), Some((lead_bottom, betas))) = (top, bottom) else {
        return Ok(None);
    };
    let excess: i64 = alphas.len() as i64 - betas.len() as i64;
    let mut c: Basic = cancel(&mul(&[div(&lead_top, &lead_bottom)?, pow(&int(step), &int(excess))?])?)?;
    if is(&c, Predicate::positive) != Some(true) {
        return Ok(None);
    }
    // Gauss's multiplication formula: prod_i Gamma(z + i/k) is
    // (2*pi)**((k - 1)/2)*k**(1/2 - k z)*Gamma(k z), the constants dropped
    // (the solution is normalised by its value at a point)
    let mut h: Basic = Basic::one();
    for (roots, sign) in [(&alphas, 1i64), (&betas, -1i64)] {
        for (k, alpha) in gauss_groups(roots, step) {
            let shifted: Basic = sub(t, &Basic::from_rational(alpha))?;
            let argument: Basic = div(&mul(&[int(k), shifted])?, &int(step))?;
            let gamma: Basic = crate::functions::special::gamma_functions::gamma(&argument)?;
            h = mul(&[h, pow(&gamma, &int(sign))?])?;
            c = mul(&[c, pow(&int(k), &int(-sign * k))?])?;
        }
    }
    if c != Basic::one() {
        h = mul(&[pow(&c, &div(t, &int(step))?)?, h])?;
    }
    Ok(Some(GammaSolution {
        value: h,
        step,
        alphas,
        betas,
    }))
}

/// The roots grouped as `alpha - i*step/k` for `i < k`, the largest `k` (at most
/// 6) first: the arguments of Gauss's multiplication formula, `(k, alpha)`; the
/// roots left alone get `k = 1` (`_gauss_groups`).
fn gauss_groups(roots: &[Rat], step: i64) -> Vec<(i64, Rat)> {
    let mut left: Vec<Rat> = roots.to_vec();
    left.sort_by(|a, b| b.cmp(a));
    let mut groups: Vec<(i64, Rat)> = Vec::new();
    for k in (2..=6i64).rev() {
        let mut i: usize = 0;
        while i < left.len() {
            let alpha: Rat = left[i].clone();
            let mut rest: Vec<Rat> = left.clone();
            let mut found: bool = true;
            for j in 0..k {
                let member: Rat = &alpha - crate::numbers::rat(j * step, k);
                match rest.iter().position(|r| *r == member) {
                    Some(at) => {
                        rest.remove(at);
                    }
                    None => {
                        found = false;
                        break;
                    }
                }
            }
            if found {
                groups.push((k, alpha));
                left = rest;
            } else {
                i += 1;
            }
        }
    }
    groups.extend(left.into_iter().map(|alpha| (1, alpha)));
    groups
}

/// `Integral(F, (x, a, b))` for an integrand of constant sign in which the real
/// parameter `t` occurs only in exponents, `b_i(x)**(k_i*t + c_i)` with `b_i > 0`
/// on the range, `k_i` an integer and `c_i` real (Mellin transforms `x**(t -
/// 1)*g(x)`, Euler's integrals), by the recurrence of [`shift_telescoper`] when it
/// has two terms, `I(t + J) = rho(t) I(t)`, with `rho` splitting over the
/// rationals and no boundary term.
///
/// The integral converges, for every `s >= t0`, uniformly on vertical strips,
/// when `|F(x, s)|` decreases with `s` (`sigma = F(x, t + 1)/F(x, t) <= 1` on the
/// range) and `F(x, t0)` is absolutely integrable, or on `(0, oo)` for `x**(k*t)`
/// with `k > 0` and a rest decaying faster than any power. Then:
///
/// * `h(t) = c**(t/J) prod Gamma((t - alpha_i)/J)/prod Gamma((t - beta_j)/J)`
///   solves the recurrence, and `p = I/h` is holomorphic for large `Re t` and
///   `J`-periodic, hence entire;
/// * `|I(s + i y)| <= Integral(|F(x, s)|)` is bounded on the strips (`|b**(i y)| =
///   1`), and by Stirling's formula `|1/h|` grows like `exp(pi*(m - n)|y|/(2 J))`
///   there, `m - n` the excess of the Gamma functions of the numerator: for `m - n
///   < 4` this is below `exp(2*pi*|y|/J)`, so that `p(t) = P(exp(2*pi*i*t/J))` with
///   `P` holomorphic on the plane without 0 and both singularities removable: `p`
///   is constant (the argument of the proof of Wielandt's theorem, [Andrews]
///   1.2.2), and `I = I(t0) h(t)/h(t0)`, with `I(t0)` computed at an integer `t0`
///   beyond the roots of `rho` by
///   [`crate::integrals::definite::definite_integral`];
/// * the integrand having a constant sign, the integral tends to infinity where it
///   stops converging, `s*`, and is finite above: `s*` is the largest real pole of
///   `h` (the integral converges on an open half line, the rest being
///   hyperexponential). The value carries the condition `t > s*` when `s*` is
///   inside the domain of `t`.
///
/// A telescoper of order zero is an antiderivative: the value is then the
/// certificate between the bounds, a rational function of `t` whose largest real
/// pole is `s*`. The value is checked numerically when
/// `settings.numerical_checks` is on. `None` when a step fails
/// (`shift_integral`).
///
/// [Andrews] G. E. Andrews, R. Askey, R. Roy, Special Functions, Cambridge
/// University Press, 1999, theorems 1.2.2 (Wielandt) and 1.4.1 (Stirling).
pub fn shift_integral(
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<ConditionalValue>> {
    use crate::core::subs::subs;
    use crate::integrals::holonomic_constants::{absolutely_integrable, parameter_domain, positive, sign_on, Range};
    let Some(domain) = parameter_domain(t, assumptions)? else {
        return Ok(None);
    };
    if domain.upper != Basic::oo() || !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        return Ok(None);
    }
    let extended_real = |e: &Basic| is(e, Predicate::extended_real) == Some(true);
    if !extended_real(a) || !extended_real(b) {
        return Ok(None);
    }
    let Some(structure) = shift_structure(f, x, t)? else {
        return Ok(None);
    };
    let range: Range = Range::new(x, a, b);
    // positive bases and real exponents: |F(x, s + i y)| = |F(x, s)|, and F
    // of constant sign for real t
    for (base, exponent) in &structure.powers {
        if !extended_real(&subs(exponent, t, &Basic::zero())?) || sign_on(base, &range, &[])? != 1 {
            return Ok(None);
        }
    }
    if sign_on(&structure.rest, &range, &[])? == 0 {
        return Ok(None);
    }
    let sigma: Basic = structure.quotient()?;
    if sign_on(&sub(&sigma, &Basic::one())?, &range, &[])? != -1 {
        // x**(k t) on (0, oo) with the rest decaying faster than any power
        if *a != Basic::zero()
            || *b != Basic::oo()
            || structure.powers.len() != 1
            || structure.powers[0].0 != *x
            || is(&structure.slopes[0], Predicate::positive) != Some(true)
        {
            return Ok(None);
        }
        let n: Basic = crate::core::symbol::Dummy::new("N", &[(Predicate::positive, true)]).0;
        let tail: Option<Basic> = attempt(|| {
            let facts: [Basic; 1] = [crate::core::relational::gt(&n, &Basic::zero())?];
            crate::assumptions::limits::limit(&subs(f, t, &n)?, x, &Basic::oo(), "-", &facts, None)
        })?;
        if tail != Some(Basic::zero()) {
            return Ok(None);
        }
    }
    let Some(telescoper) = shift_telescoper(f, x, t, 4)? else {
        return Ok(None);
    };
    let mut coefficients: Vec<Basic> = telescoper.coefficients.clone();
    while coefficients.len() > 1 && coefficients.last() == Some(&Basic::zero()) {
        coefficients.pop();
    }
    let order: usize = coefficients.len() - 1;
    if order > 1 && coefficients[1..order].iter().any(|c| *c != Basic::zero()) {
        // a recurrence with more than two terms: not solved here
        return Ok(None);
    }
    let mut solution: Option<GammaSolution> = None;
    if order > 0 {
        let rho: Basic = cancel(&div(&neg(&coefficients[0])?, &coefficients[order])?)?;
        solution = gamma_solution(&rho, order as i64, t)?;
        if !solution.as_ref().is_some_and(|s| s.alphas.len() < s.betas.len() + 4) {
            return Ok(None);
        }
    }
    let mut start: Int = Int::ONE;
    if let Some(s) = &solution {
        for r in s.alphas.iter().chain(&s.betas) {
            start = start.max(crate::numbers::rat_floor(r) + Int::from(2));
        }
    }
    let g: Basic = mul(&[telescoper.certificate.clone(), f.clone()])?;
    for offset in 0..3i64 {
        let t0: Rat = crate::numbers::rat_from_int(&(&start + Int::from(offset)));
        let at: Basic = Basic::from_rational(t0.clone());
        if !absolutely_integrable(&subs(f, t, &at)?, &range, assumptions)? {
            continue;
        }
        let found = shift_value(f, &g, x, a, b, t, &t0, &coefficients[0], solution.as_ref(), assumptions)?;
        let Some((value, pole)) = found else {
            continue;
        };
        let mut lower: Basic = domain.lower.clone();
        if let Some(pole) = pole {
            let pole: Basic = Basic::from_rational(pole);
            if absolutely_integrable(&subs(f, t, &pole)?, &range, assumptions)? {
                // the integral should diverge at the pole: something is wrong
                return Ok(None);
            }
            if domain.lower == Basic::negative_oo() || positive(&sub(&pole, &domain.lower)?)? {
                lower = pole;
            }
        }
        let on: Interval = Interval::new(&lower, &Basic::oo());
        let value: Basic = tidy(&value, assumptions, &crate::core::logic::true_())?;
        if has_infinity_or_cases(&value) || !verified_on(&value, f, x, a, b, t, &on, assumptions)? {
            return Ok(None);
        }
        let condition: Basic = if lower == domain.lower {
            crate::core::logic::true_()
        } else {
            on.condition(t)?
        };
        return Ok(Some(ConditionalValue::new(value, condition)));
    }
    Ok(None)
}

/// The value of the integral for `t >= t0` and the largest real pole of it below
/// `t0` ([`shift_integral`]), from the boundary term `G = R F` of the recurrence;
/// `None` when a limit fails, the boundary term does not vanish for a recurrence
/// of order one or more, or the value is not a rational function of `t` for order
/// zero (`_shift_value`).
#[allow(clippy::too_many_arguments)]
fn shift_value(
    f: &Basic,
    g: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    t: &Basic,
    t0: &Rat,
    c0: &Basic,
    solution: Option<&GammaSolution>,
    assumptions: &[Basic],
) -> PolyResult<Option<(Basic, Option<Rat>)>> {
    use crate::core::subs::subs;
    let start: Basic = Basic::from_rational(t0.clone());
    // t = t0 + U with U > 0, the rational factors of R F factored (the
    // limits find x**U*(U*x + x - U) -> 0 at x = 0, not the expanded form)
    let u: Basic = crate::core::symbol::Dummy::new("U", &[(Predicate::positive, true)]).0;
    let xt: [Basic; 2] = [x.clone(), t.clone()];
    let (rational, others): (Vec<Basic>, Vec<Basic>) = crate::core::expr::factors_of(g)
        .into_iter()
        .partition(|factor| is_rational_function(factor, &xt));
    let factored = (|| -> R {
        let quotient: Basic = crate::polys::polytools::factor(&cancel(&mul(&rational)?)?, &[], false, true)?;
        mul(&[quotient, mul(&others)?])
    })();
    let moved: Basic = match factored {
        Ok(e) => subs(&e, t, &add(&[u.clone(), start.clone()])?)?,
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut ends: Vec<Basic> = Vec::new();
    for (end, direction) in [(b, "-"), (a, "+")] {
        let found: Option<Basic> = attempt(|| crate::assumptions::limits::limit(&moved, x, end, direction, &[], None))?;
        match found {
            Some(v) if !has_infinity_or_cases(&v) && !v.has(x) => ends.push(v),
            _ => return Ok(None),
        }
    }
    let boundary: Basic = cancel(&subs(&sub(&ends[0], &ends[1])?, &u, &sub(t, &start)?)?)?;
    let Some(solution) = solution else {
        // an antiderivative: I(t) = [R F]_a^b/c_0 for t > t0
        let value: Basic = cancel(&div(&boundary, c0)?)?;
        if !is_rational_function(&value, std::slice::from_ref(t)) {
            return Ok(None);
        }
        let Some((_, roots)) = linear_roots(&numer_denom(&together(&value)?)?.1, t)? else {
            return Ok(None);
        };
        return Ok(Some((value, roots.into_iter().filter(|r| r <= t0).max())));
    };
    if boundary != Basic::zero() {
        return Ok(None);
    }
    let initial: Option<Vec<Basic>> = initial_values(f, x, a, b, t, &start, 1, assumptions)?;
    let at: Basic = subs(&solution.value, t, &start)?;
    let Some(initial) = initial else {
        return Ok(None);
    };
    if at == Basic::zero()
        || has_head(&at, &|n| {
            matches!(n.head(), Head::NaN | Head::ComplexInfinity | Head::Infinity)
        })
    {
        return Ok(None);
    }
    let value: Basic = mul(&[div(&initial[0], &at)?, solution.value.clone()])?;
    Ok(Some((value, solution.largest_pole(t0))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    #[test]
    fn groups_of_the_multiplication_formula() {
        // Gamma((t + 1)/2)*Gamma(t/2): one Gamma function of t + 1
        assert_eq!(gauss_groups(&[rat(0, 1), rat(-1, 1)], 2), vec![(2, rat(0, 1))]);
        assert_eq!(
            gauss_groups(&[rat(1, 3), rat(1, 1)], 1),
            vec![(1, rat(1, 1)), (1, rat(1, 3))]
        );
    }

    #[test]
    fn largest_poles() {
        let h: GammaSolution = GammaSolution {
            value: Basic::one(),
            step: 1,
            alphas: vec![rat(1, 1)],
            betas: vec![],
        };
        assert_eq!(h.largest_pole(&rat(3, 1)), Some(rat(1, 1)));
        // the pole at 1 cancelled by the denominator, and all those below
        let cancelled: GammaSolution = GammaSolution {
            betas: vec![rat(1, 1)],
            ..h
        };
        assert_eq!(cancelled.largest_pole(&rat(3, 1)), None);
    }

    fn positive_symbol() -> Basic {
        crate::core::symbol::Symbol::new("t", &[(Predicate::positive, true)]).0
    }

    #[test]
    fn mellin_transform_of_the_exponential() {
        let (x, t) = (symbol("x"), positive_symbol());
        let decay: Basic = crate::functions::elementary::exponential::exp(&neg(&x).unwrap()).unwrap();
        let power: Basic = pow(&x, &sub(&t, &int(1)).unwrap()).unwrap();
        // x**(t - 1)*exp(-x): I(t + 1) = t*I(t), Gamma(t) for every t > 0
        let f: Basic = mul(&[power.clone(), decay.clone()]).unwrap();
        let telescoper: ShiftTelescoper = shift_telescoper(&f, &x, &t, 4).unwrap().unwrap();
        assert_eq!(telescoper.coefficients, vec![neg(&t).unwrap(), int(1)]);
        let found: ConditionalValue = shift_integral(&f, &x, &int(0), &Basic::oo(), &t, &[]).unwrap().unwrap();
        assert_eq!(
            found.value,
            crate::functions::special::gamma_functions::gamma(&t).unwrap()
        );
        assert_eq!(found.condition, crate::core::logic::true_());
        // the residue at the roots of x**2 + x + 1: a recurrence of order one
        let quadratic: Basic = add(&[pow(&x, &int(2)).unwrap(), x.clone(), int(1)]).unwrap();
        let g: Basic = mul(&[power, quadratic, decay]).unwrap();
        assert_eq!(shift_telescoper(&g, &x, &t, 4).unwrap().unwrap().order(), 1);
    }
}
