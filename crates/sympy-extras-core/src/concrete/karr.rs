//! Port of `sympy_extras/concrete/karr.py`: Karr's algorithm for
//! indefinite summation. The summand is analysed, a ΠΣ-field containing it
//! is built by adjoining a generator for every product or sum not already
//! expressible in the field ([`crate::concrete::pisigma`]), and the
//! telescoping equation `g(k + 1) - g(k) = f(k)` is solved there. The
//! isolated values of the parameters at which the closed form is undefined
//! get cases of their own ([`crate::special_values`]). The last resort of
//! [`summation`] is creative telescoping ([`crate::concrete::creative`]).
//!
//! A sum without a closed form may still be written with a sum of a simpler
//! summand, one with fewer nested sums (Schneider's reduction of the depth,
//! [`PiSigmaField::reduce`]): the sum of `2**k*harmonic(k)` from 1 to `n` is
//! `2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))` ([`karr_sum_with`]).
//! [`difference_field_sum`] is the method through which `Sum.doit` reaches all
//! this (with creative telescoping for a summand depending on a limit and the
//! harmonic numbers of a symbolic order summed by parts).
//!
//! M. Karr, Summation in finite terms, J. ACM 28 (1981) 305-350; C. Schneider,
//! A refined difference field theory for symbolic summation, J. Symbolic
//! Comput. 43 (2008) 611-644.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeSet, HashMap};

use crate::concrete::pisigma::{Constants, Kind, ParametricConstants, PiSigmaElement, PiSigmaField, RationalConstants};
use crate::concrete::sum_checks::{
    sum_of_zero_powers, with_cases_at_zero_powers, with_pole_cases, with_range_condition, zero_powers,
};
use crate::core::basic::{Basic, Function, Head};
use crate::error::{PolyError, PolyResult};

type R = PolyResult<Basic>;
type R2 = PolyResult<Option<Basic>>;

/// A point of the parameters: their values (`SumPoint`).
pub type SumPoint = Vec<(Basic, Basic)>;

/// The seconds given to the search for the poles of a summand at a point
/// (`_POLE_SECONDS`).
const POLE_SECONDS: f64 = 2.0;
/// The seconds given to the evaluation of a case at one sample point
/// (`_CHECK_SECONDS`).
const CHECK_SECONDS: f64 = 2.0;
/// The number of values of the upper limit (or of the index) checked
/// (`_CHECKS`).
const CHECKS: i64 = 3;
/// The relative difference beyond which a case disagrees with the direct
/// sum (`_TOLERANCE`).
const TOLERANCE: f64 = 1e-9;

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
fn div(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn doit(e: &Basic) -> R {
    crate::core::function::doit(e)
}
fn factor(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}
fn integer_of(e: &Basic) -> Option<i64> {
    let r = e.as_rational()?;
    if !r.is_int() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
fn has_head(e: &Basic, f: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| f(n.head()))
}
fn has_bad(e: &Basic) -> bool {
    has_head(e, &|h| {
        matches!(
            h,
            Head::NaN | Head::ComplexInfinity | Head::Infinity | Head::NegativeInfinity
        )
    })
}
fn has_nan_or_zoo(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity))
}
fn has_sum(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Sum))
}
fn is_harmonic(e: &Basic) -> bool {
    e.is_function(Function::Harmonic)
}
fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(data) | Head::Dummy(data, _) => data.name.clone(),
        _ => s.to_string(),
    }
}
fn by_name(symbols: BTreeSet<Basic>) -> Vec<Basic> {
    let mut v: Vec<Basic> = symbols.into_iter().filter(|s| s.is_symbol()).collect();
    v.sort_by_key(symbol_name);
    v
}
fn symbols_of(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect()
}
fn replaced(e: &Basic, point: &[(Basic, Basic)]) -> R {
    let map: HashMap<Basic, Basic> = point.iter().cloned().collect();
    crate::core::function::xreplace_evaluated(e, &map)
}
fn is_polynomial_in(e: &Basic, x: &Basic) -> bool {
    crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true)
}
fn is_not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}
fn value_error(message: String) -> PolyError {
    PolyError::Value(message)
}
/// The errors the conversion into the field may raise (`ValueError`,
/// `TypeError`, `ZeroDivisionError`, the polynomial errors).
fn conversion_failure(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_) | PolyError::Polys(..)
    )
}
fn ops(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}
fn sum_limits(e: &Basic) -> Vec<(Basic, Basic, Basic)> {
    crate::concrete::expr_with_limits::limits(e)
}
fn sum_function(e: &Basic) -> Basic {
    e.args()[0].clone()
}

/// The subexpressions of `expr` depending on `k` which are not rational
/// operations (`_atoms`).
pub(crate) fn atoms(expr: &Basic, k: &Basic) -> BTreeSet<Basic> {
    if !expr.has(k) || expr == k {
        return BTreeSet::new();
    }
    if expr.is_add() || expr.is_mul() {
        let mut result: BTreeSet<Basic> = BTreeSet::new();
        for a in expr.args() {
            result.extend(atoms(a, k));
        }
        return result;
    }
    if expr.is_pow() && integer_of(&expr.args()[1]).is_some() {
        return atoms(&expr.args()[0], k);
    }
    let mut one: BTreeSet<Basic> = BTreeSet::new();
    one.insert(expr.clone());
    one
}

/// `c` if `arg == k + c` with `c` an integer (`_linear_shift`).
fn linear_shift(arg: &Basic, k: &Basic) -> PolyResult<Option<i64>> {
    Ok(integer_of(&sub(arg, k)?))
}

/// `(a, b)` if `arg == a*k + b` with `a` a positive integer and `b` an
/// integer (`_linear`).
fn linear(arg: &Basic, k: &Basic) -> PolyResult<Option<(i64, i64)>> {
    let arg: Basic = crate::core::function::expand_method(arg)?;
    let a: Basic = crate::core::expr::coeff(&arg, k)?;
    let b: Basic = crate::core::function::expand_method(&sub(&arg, &mul(&[a.clone(), k.clone()])?)?)?;
    Ok(match (integer_of(&a), integer_of(&b)) {
        (Some(a), Some(b)) if a > 0 => Some((a, b)),
        _ => None,
    })
}

fn evaluate_at(expr: &Basic, k: &Basic, k0: i64) -> R2 {
    let value: Basic = subs(expr, k, &int(k0))?;
    let value: Basic = match doit(&value) {
        Ok(v) => v,
        Err(e) if is_not_ported(&e) => return Err(e),
        Err(_) => return Ok(None),
    };
    if has_bad(&value) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// Builds a ΠΣ-field containing given expressions (`_Builder`).
pub(crate) struct Builder<Cs: Constants> {
    pub(crate) k: Basic,
    pub(crate) field: PiSigmaField<Cs>,
    /// atom -> expression in k and the generator symbols, in insertion
    /// order
    pub(crate) known: Vec<(Basic, Basic)>,
}

impl<Cs: Constants> Builder<Cs> {
    fn lookup(&self, atom: &Basic) -> Option<Basic> {
        self.known.iter().find(|(a, _)| a == atom).map(|(_, e)| e.clone())
    }

    fn remember(&mut self, atom: &Basic, e: Basic) {
        if self.lookup(atom).is_none() {
            self.known.push((atom.clone(), e));
        }
    }

    /// The element of the field equal to `expr`, adjoining generators as
    /// needed (`convert`).
    pub(crate) fn convert(&mut self, expr: &Basic) -> PolyResult<PiSigmaElement> {
        let mut found: Vec<(i64, String, Basic)> = Vec::new();
        for a in atoms(expr, &self.k) {
            found.push((ops(&a)?, a.to_string(), a));
        }
        found.sort_by(|p, q| (p.0, &p.1).cmp(&(q.0, &q.1)));
        for (_, _, atom) in found {
            if self.lookup(&atom).is_none() {
                let e: Basic = self.represent(&atom)?;
                self.remember(&atom, e);
            }
        }
        let rule: HashMap<Basic, Basic> = self.known.iter().cloned().collect();
        let rewritten: Basic = expr.xreplace(&rule);
        match self.field.from_expr(&rewritten) {
            Ok(e) => Ok(e),
            Err(e) if conversion_failure(&e) => Err(value_error(format!(
                "{} is not a rational expression in the summation index, the parameters and the \
                 sequences of the field: {}",
                expr, e
            ))),
            Err(e) => Err(e),
        }
    }

    fn represent(&mut self, atom: &Basic) -> R {
        let k: Basic = self.k.clone();
        // sums and products with a shifted upper limit are expressed
        // through the unshifted ones
        let (canonical, shift) = self.canonical(atom)?;
        if shift != 0 {
            if self.lookup(&canonical).is_none() {
                let e: Basic = self.represent(&canonical)?;
                self.remember(&canonical, e);
            }
            let element: PiSigmaElement = self.field.from_expr(&self.lookup(&canonical).expect("known"))?;
            return self.field.to_expr(&self.field.sigma(&element, shift)?, false, false);
        }
        if is_harmonic(atom) {
            let order: Basic = if atom.args().len() > 1 {
                atom.args()[1].clone()
            } else {
                Basic::one()
            };
            if let Some((a, b)) = linear(&atom.args()[0], &k)? {
                if !order.has(&k) {
                    // H_{a(k+1)+b} - H_{ak+b} = the a reciprocals in between
                    let mut beta: Basic = Basic::zero();
                    for i in 1..=a {
                        let base: Basic = add(&[mul(&[int(a), k.clone()])?, int(b + i)])?;
                        beta = add(&[beta, div(&int(1), &pow(&base, &order)?)?])?;
                    }
                    return self.sigma_of(atom, &beta);
                }
            }
        }
        for kind in [Kind::Sigma, Kind::Pi] {
            let matching: bool = match kind {
                Kind::Sigma => matches!(atom.head(), Head::Sum),
                Kind::Pi => matches!(atom.head(), Head::Product),
            };
            if matching {
                let lims = sum_limits(atom);
                if lims.len() == 1 {
                    let (j, lo, hi) = &lims[0];
                    let function: Basic = sum_function(atom);
                    if *hi == k && !lo.has(&k) && !function.has(&k) {
                        let next: Basic = subs(&function, j, &add(&[k.clone(), int(1)])?)?;
                        return match kind {
                            Kind::Sigma => self.sigma_of(atom, &next),
                            Kind::Pi => self.pi_of(atom, &next),
                        };
                    }
                }
            }
        }
        if let Some(ratio) = crate::concrete::gosper::hypersimp(atom, &k)? {
            if ratio != Basic::zero() {
                return self.pi_of(atom, &ratio);
            }
        }
        Err(value_error(format!(
            "{} is not a hypergeometric term or an indefinite sum in {}",
            atom, k
        )))
    }

    /// `(atom with k in place of k + c, c)` (`_canonical`).
    fn canonical(&self, atom: &Basic) -> PolyResult<(Basic, i64)> {
        let k: &Basic = &self.k;
        if is_harmonic(atom) {
            if let Some((a, b)) = linear(&atom.args()[0], k)? {
                let b0: i64 = b.rem_euclid(a);
                if b != b0 {
                    let argument: Basic = add(&[mul(&[int(a), k.clone()])?, int(b0)])?;
                    let mut args: Vec<Basic> = vec![argument];
                    args.extend(atom.args()[1..].iter().cloned());
                    let shifted: Basic = Basic::new(Head::Function(Function::Harmonic), args);
                    return Ok((shifted, (b - b0).div_euclid(a)));
                }
            }
        }
        if matches!(atom.head(), Head::Sum | Head::Product) {
            let lims = sum_limits(atom);
            if lims.len() == 1 {
                let (j, lo, hi) = &lims[0];
                let function: Basic = sum_function(atom);
                if let Some(shift) = linear_shift(hi, k)? {
                    if shift != 0 && !lo.has(k) && !function.has(k) {
                        let unshifted: Basic = crate::concrete::expr_with_limits::node(
                            atom.head().clone(),
                            &function,
                            &[(j.clone(), lo.clone(), k.clone())],
                        )?;
                        return Ok((unshifted, shift));
                    }
                }
            }
        }
        Ok((atom.clone(), 0))
    }

    /// Whether `c` is a constant of the field (`_is_constant_expr`).
    fn is_constant_expr(&self, c: &Basic) -> PolyResult<bool> {
        match self.field.from_expr(c) {
            Ok(e) => Ok(self.field.is_constant(&e)),
            Err(PolyError::Value(_) | PolyError::Type(_) | PolyError::ZeroDivision(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// The constant `atom - w` (or `atom/w`) by evaluation at a point
    /// (`_initial_constant`).
    fn initial_constant(&self, atom: &Basic, w_expr: &Basic, ratio: bool) -> R2 {
        for k0 in 0..12 {
            let (Some(a0), Some(w0)) = (evaluate_at(atom, &self.k, k0)?, evaluate_at(w_expr, &self.k, k0)?) else {
                continue;
            };
            let c: Basic = if ratio {
                if w0 == Basic::zero() {
                    continue;
                }
                cancel(&div(&a0, &w0)?)?
            } else {
                cancel(&sub(&a0, &w0)?)?
            };
            if !self.is_constant_expr(&c)? {
                return Ok(None);
            }
            // the identity must hold for all k: check at another point
            let k1: i64 = k0 + 1;
            if let (Some(a1), Some(w1)) = (evaluate_at(atom, &self.k, k1)?, evaluate_at(w_expr, &self.k, k1)?) {
                let check: Basic = if ratio {
                    cancel(&sub(&div(&a1, &w1)?, &c)?)?
                } else {
                    cancel(&sub(&sub(&a1, &w1)?, &c)?)?
                };
                if check != Basic::zero() {
                    return Ok(None);
                }
            }
            return Ok(Some(c));
        }
        Ok(None)
    }

    fn sigma_of(&mut self, atom: &Basic, beta: &Basic) -> R {
        let b: PiSigmaElement = self.convert(beta)?;
        if let Some(w) = self.field.telescope(&b)? {
            let w_expr: Basic = self.field.to_expr(&w, true, false)?;
            if let Some(c) = self.initial_constant(atom, &w_expr, false)? {
                return add(&[self.field.to_expr(&w, false, false)?, c]);
            }
        }
        let (field, symbol) = self.field.extend(Kind::Sigma, &b, atom, Some("sigma"), None)?;
        self.field = field;
        Ok(symbol)
    }

    fn pi_of(&mut self, atom: &Basic, alpha: &Basic) -> R {
        let a: PiSigmaElement = self.convert(alpha)?;
        if let Some(sols) = self.field.solve_embedded(&a, &[], None)? {
            for (_, w) in sols {
                if w.is_nonzero() {
                    let w_expr: Basic = self.field.to_expr(&w, true, false)?;
                    if let Some(c) = self.initial_constant(atom, &w_expr, true)? {
                        return mul(&[c, self.field.to_expr(&w, false, false)?]);
                    }
                }
            }
        }
        let (field, symbol) = self.field.extend(Kind::Pi, &a, atom, Some("pi"), None)?;
        self.field = field;
        Ok(symbol)
    }
}

/// The degree of `expr` in `atom`, an upper bound (`_degree_in`).
fn degree_in(expr: &Basic, atom: &Basic) -> i64 {
    if expr == atom {
        return 1;
    }
    if !expr.has(atom) {
        return 0;
    }
    if expr.is_add() {
        return expr.args().iter().map(|a| degree_in(a, atom)).max().unwrap_or(0);
    }
    if expr.is_mul() {
        return expr.args().iter().map(|a| degree_in(a, atom)).sum();
    }
    if expr.is_pow() {
        if let Some(e) = integer_of(&expr.args()[1]) {
            return e.abs() * degree_in(&expr.args()[0], atom);
        }
    }
    1
}

fn harmonics(k: &Basic, upto: i64) -> PolyResult<Vec<Basic>> {
    let mut out: Vec<Basic> = Vec::new();
    for m in 1..=upto {
        out.push(crate::functions::combinatorial::numbers::harmonic(k, Some(&int(m)))?);
    }
    Ok(out)
}

/// Harmonic numbers to adjoin when the telescoping fails
/// (`_auto_extensions`).
pub(crate) fn auto_extensions(f: &Basic, k: &Basic) -> PolyResult<Vec<Basic>> {
    let found: Vec<Basic> = atoms(f, k)
        .into_iter()
        .filter(|a| is_harmonic(a) || matches!(a.head(), Head::Sum))
        .collect();
    if found.is_empty() {
        // a rational summand with no closed form in the rational functions
        // sums to harmonic numbers (sympy-extras#34)
        let (_, denominator) = crate::core::expr::as_numer_denom(f)?;
        if !denominator.has(k)
            || crate::core::expr::polynomial_like(
                f,
                std::slice::from_ref(k),
                crate::core::expr::PolynomialKind::Rational,
            ) != Some(true)
        {
            return Ok(Vec::new());
        }
        let factored =
            crate::polys::polytools::Poly::new(&denominator, std::slice::from_ref(k)).and_then(|p| p.factor_list());
        let factors = match factored {
            Ok((_, factors)) => factors,
            Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let multiplicity: i64 = factors.iter().map(|(_, m)| *m as i64).max().unwrap_or(0);
        return harmonics(k, multiplicity);
    }
    let mut order: i64 = 1;
    for a in &found {
        if is_harmonic(a) && a.args().len() > 1 {
            if let Some(m) = integer_of(&a.args()[1]) {
                order = order.max(m);
            }
        }
    }
    let degree: i64 = found.iter().map(|a| degree_in(f, a)).max().unwrap_or(0);
    harmonics(k, order + degree.max(1))
}

/// What a computation does with the field built for `f`: generic over the
/// constants of the field.
pub(crate) trait WithField {
    type Out;
    fn run<Cs: Constants>(&self, builder: Builder<Cs>) -> PolyResult<Self::Out>;
}

/// The field for the parameters (rational or parametric constants), the
/// computation run in it.
pub(crate) fn with_field<W: WithField>(k: &Basic, params: &[Basic], w: &W) -> PolyResult<W::Out> {
    if params.is_empty() {
        let field = crate::concrete::pisigma::rational_pisigma_field(k)?;
        w.run(Builder {
            k: k.clone(),
            field,
            known: Vec::new(),
        })
    } else {
        let field = crate::concrete::pisigma::parametric_pisigma_field(k, params)?;
        w.run(Builder {
            k: k.clone(),
            field,
            known: Vec::new(),
        })
    }
}

/// A field built for an expression and the element equal to it, over the
/// rationals or over the rational functions of the parameters.
pub enum BuiltField {
    Rational(PiSigmaField<RationalConstants>, PiSigmaElement),
    Parametric(PiSigmaField<ParametricConstants>, PiSigmaElement),
}

fn built<Cs: Constants>(
    mut builder: Builder<Cs>,
    f: &Basic,
    extensions: &[Basic],
) -> PolyResult<(PiSigmaField<Cs>, PiSigmaElement)> {
    for e in extensions {
        builder.convert(e)?;
    }
    let element: PiSigmaElement = builder.convert(f)?;
    Ok((builder.field, element))
}

/// A ΠΣ-field containing `f` and the `extensions`, and the element of the
/// field equal to `f`; the symbols other than `k` are parameters
/// (`build_pisigma_field`).
pub fn build_pisigma_field(f: &Basic, k: &Basic, extensions: &[Basic]) -> PolyResult<BuiltField> {
    if !k.is_symbol() {
        return Err(PolyError::Type(format!("{} is not a symbol", k)));
    }
    let params: Vec<Basic> = parameters_of(f, k, extensions);
    if params.is_empty() {
        let field = crate::concrete::pisigma::rational_pisigma_field(k)?;
        let builder = Builder {
            k: k.clone(),
            field,
            known: Vec::new(),
        };
        let (field, element) = built(builder, f, extensions)?;
        return Ok(BuiltField::Rational(field, element));
    }
    let field = crate::concrete::pisigma::parametric_pisigma_field(k, &params)?;
    let builder = Builder {
        k: k.clone(),
        field,
        known: Vec::new(),
    };
    let (field, element) = built(builder, f, extensions)?;
    Ok(BuiltField::Parametric(field, element))
}

fn parameters_of(f: &Basic, k: &Basic, extensions: &[Basic]) -> Vec<Basic> {
    let mut symbols: BTreeSet<Basic> = f.free_symbols();
    for e in extensions {
        symbols.extend(e.free_symbols());
    }
    symbols.remove(k);
    by_name(symbols)
}

/// The telescoper of `f` as expressions: `(g, sigma(g))` in `k`, the atoms
/// represented in the field; `None` when `f` has none.
struct Telescoped {
    g: Basic,
    shifted: Basic,
}

struct TelescopeJob<'a> {
    f: &'a Basic,
    extensions: Vec<Basic>,
}

impl WithField for TelescopeJob<'_> {
    type Out = (Option<Telescoped>, Vec<Basic>);
    fn run<Cs: Constants>(&self, mut builder: Builder<Cs>) -> PolyResult<Self::Out> {
        for e in &self.extensions {
            builder.convert(e)?;
        }
        let element: PiSigmaElement = builder.convert(self.f)?;
        let known: Vec<Basic> = builder.known.iter().map(|(a, _)| a.clone()).collect();
        let Some(g) = builder.field.telescope(&element)? else {
            return Ok((None, known));
        };
        let g_expr: Basic = builder.field.to_expr(&g, true, false)?;
        let shifted: Basic = builder.field.to_expr(&builder.field.sigma(&g, 1)?, true, false)?;
        Ok((Some(Telescoped { g: g_expr, shifted }), known))
    }
}

/// A telescoper for `f`, the automatic extensions tried when the first
/// attempt fails (`_telescope`).
fn telescope(f: &Basic, k: &Basic, extensions: &[Basic], auto: bool) -> PolyResult<Option<Telescoped>> {
    let job = TelescopeJob {
        f,
        extensions: extensions.to_vec(),
    };
    let (found, known) = with_field(k, &parameters_of(f, k, extensions), &job)?;
    if found.is_some() || !auto {
        return Ok(found);
    }
    let extra: Vec<Basic> = auto_extensions(f, k)?
        .into_iter()
        .filter(|e| !extensions.contains(e) && !known.contains(e))
        .collect();
    if extra.is_empty() {
        return Ok(None);
    }
    let mut all: Vec<Basic> = extensions.to_vec();
    all.extend(extra);
    let job = TelescopeJob {
        f,
        extensions: all.clone(),
    };
    Ok(with_field(k, &parameters_of(f, k, &all), &job)?.0)
}

/// The indefinite sum of `f` by Karr's algorithm: `g` with `g(k + 1) -
/// g(k) == f`, or `None` (`karr_term`).
pub fn karr_term(f: &Basic, k: &Basic, extensions: &[Basic], auto: bool, special_values: bool) -> R2 {
    if !k.is_symbol() {
        return Err(PolyError::Type(format!("{} is not a symbol", k)));
    }
    let Some(found) = telescope(f, k, extensions, auto)? else {
        return Ok(None);
    };
    let value: Basic = found.g;
    if !special_values {
        return Ok(Some(value));
    }
    let at_point = |point: &SumPoint| -> R2 {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let shifted: Vec<Basic> = extensions.iter().map(|e| e.xreplace(&rule)).collect();
        karr_term(&f.xreplace(&rule), k, &shifted, auto, true)
    };
    Ok(Some(with_special_values_sum(
        &value,
        f,
        std::slice::from_ref(k),
        &[],
        &at_point,
        false,
        None,
    )?))
}

/// The definite sum `sum_{k=a}^{b} f(k)` by Karr's algorithm, `g(b + 1) -
/// g(a)` (`karr_sum`); `bounds` `None` is the indefinite sum.
pub fn karr_sum(
    f: &Basic,
    index: &Basic,
    bounds: Option<(&Basic, &Basic)>,
    extensions: &[Basic],
    auto: bool,
    special_values: bool,
) -> R2 {
    let _evaluating = crate::core::parameters::evaluating();
    karr_sum_with(f, index, bounds, extensions, auto, special_values, false)
}

/// [`karr_sum`]; with `new_sums` a sum without a closed form in the field may
/// be given in terms of sums of fewer nested sums (Schneider's reduction of the
/// depth): `f = g(k + 1) - g(k) + h` with `h` free of the deepest sum of `f`
/// ([`PiSigmaField::reduce`]), and the sum is `g(b + 1) - g(a)` plus the sum of
/// `h`, a closed form where Karr's algorithm finds one, else `Sum(h(j), (j, a,
/// b))` with a new index `j` (an integer symbol named `j`, `i`, `l`, ... after
/// the names in use), the summand shifted to its simplest form and the range
/// moved back to `(a, b)` by the terms at its ends. `None` when no such
/// reduction exists either (no sum of `h` has fewer nested sums than that of
/// `f`).
pub fn karr_sum_with(
    f: &Basic,
    index: &Basic,
    bounds: Option<(&Basic, &Basic)>,
    extensions: &[Basic],
    auto: bool,
    special_values: bool,
    new_sums: bool,
) -> R2 {
    let _evaluating = crate::core::parameters::evaluating();
    let Some((a, b)) = bounds else {
        return karr_term(f, index, extensions, auto, special_values);
    };
    if !index.is_symbol() {
        return Err(PolyError::Type(format!("{} is not a symbol", index)));
    }
    let (value, antidifference): (Basic, Basic) = match telescope(f, index, extensions, auto)? {
        None => {
            if !new_sums {
                return Ok(None);
            }
            let Some(found) = reduced_sum(f, index, a, b, extensions, auto)? else {
                return Ok(None);
            };
            found
        }
        Some(found) => {
            // g(b + 1) is sigma(g) at b, which keeps the generators unshifted
            let difference = crate::concrete::gosper::difference_at_bounds(&found.shifted, &found.g, index, a, b)?;
            let Some(difference) = difference else {
                return Ok(None);
            };
            (common_factors(&cancel(&doit(&difference)?)?)?, found.g)
        }
    };
    let repaired: Basic = repaired_at_poles(&value, &antidifference, f, index, a, b)?;
    if !special_values {
        return Ok(Some(repaired));
    }
    let at_point = |point: &SumPoint| -> R2 {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let shifted: Vec<Basic> = extensions.iter().map(|e| e.xreplace(&rule)).collect();
        karr_sum_with(&f.xreplace(&rule), index, Some((a, b)), &shifted, auto, true, new_sums)
    };
    Ok(Some(with_special_values_sum(
        &repaired,
        f,
        std::slice::from_ref(index),
        &[a.clone(), b.clone()],
        &at_point,
        true,
        None,
    )?))
}

// ----------------------------------------------------------------------
// new sums in the answer: the reduction of the depth

/// `f = σ(g) - g + h` in a field, as expressions: `g` and `σ(g)`, `h` with
/// the sequences of the generators and with the generators as symbols, and
/// the generators with their sequences.
struct Reduced {
    g: Basic,
    shifted: Basic,
    rest: Basic,
    symbolic: Basic,
    generators: Vec<(Basic, Basic)>,
}

struct ReduceJob<'a> {
    f: &'a Basic,
    extensions: Vec<Basic>,
}

impl WithField for ReduceJob<'_> {
    type Out = Option<Reduced>;
    fn run<Cs: Constants>(&self, builder: Builder<Cs>) -> PolyResult<Self::Out> {
        let (field, element) = match built(builder, self.f, &self.extensions) {
            Ok(found) => found,
            Err(PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let depth: usize = field.sum_depth(&element);
        if depth == 0 {
            return Ok(None);
        }
        let mut g: PiSigmaElement = field.zero.clone();
        let mut h: PiSigmaElement = element;
        while h.is_nonzero() {
            let level: i64 = field.level_of(&h);
            if level < 1 {
                break;
            }
            let Some((step, rest)) = field.reduce(&h, Some(level as usize))? else {
                break;
            };
            h = rest;
            g = field.add(&g, &step);
        }
        if h.is_nonzero() && field.sum_depth(&h) >= depth {
            return Ok(None);
        }
        Ok(Some(Reduced {
            g: field.to_expr(&g, true, false)?,
            shifted: field.to_expr(&field.sigma(&g, 1)?, true, false)?,
            rest: field.to_expr(&h, true, false)?,
            symbolic: field.to_expr(&h, false, false)?,
            generators: field
                .extensions
                .iter()
                .map(|e| (e.symbol.clone(), e.expr.clone()))
                .collect(),
        }))
    }
}

/// `(g, h)` with `f = σ(g) - g + h` and `h` of a smaller nesting depth of
/// sums than `f` ([`PiSigmaField::sum_depth`]), or `None`. The field is built
/// with the hypergeometric terms first, so that the sums are the top
/// generators, and the top Σ-generators are reduced one after the other
/// ([`PiSigmaField::reduce`]) (`_reduced`).
fn reduced(f: &Basic, k: &Basic, extensions: &[Basic]) -> PolyResult<Option<Reduced>> {
    let mut found: Vec<(i64, String, Basic)> = Vec::new();
    for e in atoms(f, k) {
        found.push((ops(&e)?, e.to_string(), e));
    }
    found.sort_by(|p, q| (p.0, &p.1).cmp(&(q.0, &q.1)));
    let mut first: Vec<Basic> = found
        .into_iter()
        .map(|(_, _, e)| e)
        .filter(|e| !is_harmonic(e) && !matches!(e.head(), Head::Sum))
        .collect();
    first.extend(extensions.iter().cloned());
    let parameters: Vec<Basic> = parameters_of(f, k, &first);
    with_field(k, &parameters, &ReduceJob { f, extensions: first })
}

/// The sum of `f` from `a` to `b` with new sums of fewer nested sums
/// ([`reduced`]), and the antidifference of its closed part; `None` when
/// there is no reduction (`_reduced_sum`).
fn reduced_sum(
    f: &Basic,
    k: &Basic,
    a: &Basic,
    b: &Basic,
    extensions: &[Basic],
    auto: bool,
) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(found) = reduced(f, k, extensions)? else {
        return Ok(None);
    };
    let Some(difference) = crate::concrete::gosper::difference_at_bounds(&found.shifted, &found.g, k, a, b)? else {
        return Ok(None);
    };
    let groups: Vec<Vec<Basic>> = partial_fractions(&found, k)?;
    let (closed, sums) = sum_of(&found.rest, &groups, k, a, b, auto)?;
    let value: Basic = add(&[cancel(&add(&[doit(&difference)?, closed])?)?, sums])?;
    Ok(Some((common_factors(&value)?, found.g)))
}

/// `factor_terms(e)` with the default options.
fn common_factors(e: &Basic) -> R {
    crate::core::exprtools::factor_terms(e, false, false, false, true)
}

/// The part of `term` (a product) which depends on one of the `symbols`
/// (`term.as_independent(*symbols, as_Add=False)[1]`).
fn dependent_part(term: &Basic, symbols: &[(Basic, Basic)]) -> R {
    if crate::core::expr::is_zero_number(term) {
        return Ok(term.clone());
    }
    let kept: Vec<Basic> = crate::core::expr::factors_of(term)
        .into_iter()
        .filter(|x| {
            let free: BTreeSet<Basic> = x.free_symbols();
            symbols.iter().any(|(s, _)| free.contains(s))
        })
        .collect();
    mul(&kept)
}

/// The terms of the partial fractions of the rest `h` in the index, the
/// generators of the field taken as constants, grouped by their product of
/// generators, the generators then replaced by their sequences:
/// `-2**(k + 1)*(k - 1)/(k + 1)` is `-2*2**k + 4*2**k/(k + 1)`, whose first
/// term has a closed sum, and `(2*binomial(2*k, k)/4**k - 1)/(k + 1)` has the
/// groups `2*binomial(2*k, k)/(4**k*(k + 1))` and `-1/(k + 1)`
/// (`_partial_fractions`).
fn partial_fractions(found: &Reduced, k: &Basic) -> PolyResult<Vec<Vec<Basic>>> {
    let symbolic: &Basic = &found.symbolic;
    let decomposed: Option<Basic> = crate::timeout::attempt_within(Some(CHECK_SECONDS), || {
        crate::polys::partfrac::apart(symbolic, Some(k), false)
    })?;
    let mut groups: Vec<(Basic, Vec<Basic>)> = Vec::new();
    for fraction in crate::core::expr::terms_of(decomposed.as_ref().unwrap_or(symbolic)) {
        for term in crate::core::expr::terms_of(&crate::core::function::expand_method(&fraction)?) {
            // (a generator in the denominator, 4**k, cancelled from -4**k/(4**k*k + 4**k))
            let term: Basic = common_factors(&cancel(&term)?)?;
            let key: Basic = dependent_part(&term, &found.generators)?;
            match groups.iter_mut().find(|(g, _)| *g == key) {
                Some((_, group)) => group.push(term),
                None => groups.push((key, vec![term])),
            }
        }
    }
    groups
        .into_iter()
        .map(|(_, group)| group.iter().map(|t| replaced(t, &found.generators)).collect())
        .collect()
}

/// [`karr_sum`] without cases, `None` also for a summand out of its scope
/// (`_karr_closed`).
fn karr_closed(f: &Basic, k: &Basic, a: &Basic, b: &Basic, auto: bool) -> R2 {
    match karr_sum(f, k, Some((a, b)), &[], auto, false) {
        Err(e) if conversion_failure(&e) => Ok(None),
        found => found,
    }
}

/// The sum of `h`, whose terms are `groups` ([`partial_fractions`]), from `a`
/// to `b` as a closed part and new sums: the closed form of Karr's algorithm
/// for the whole, else for each group, else for each term; the terms of a
/// group without one in a new sum ([`new_sum`]) (`_sum_of`).
fn sum_of(h: &Basic, groups: &[Vec<Basic>], k: &Basic, a: &Basic, b: &Basic, auto: bool) -> PolyResult<(Basic, Basic)> {
    let zero: Basic = Basic::zero();
    if *h == zero {
        return Ok((zero.clone(), zero));
    }
    if let Some(whole) = karr_closed(h, k, a, b, auto)? {
        return Ok((whole, zero));
    }
    let (mut closed, mut sums) = (zero.clone(), zero.clone());
    for group in groups {
        if let Some(together) = karr_closed(&add(group)?, k, a, b, auto)? {
            closed = add(&[closed, together])?;
            continue;
        }
        let mut left: Basic = zero.clone();
        for term in group {
            match karr_closed(term, k, a, b, auto)? {
                None => left = add(&[left, term.clone()])?,
                Some(value) => closed = add(&[closed, value])?,
            }
        }
        if left != zero {
            let (boundary, new) = new_sum(&left, k, a, b)?;
            closed = add(&[closed, boundary])?;
            sums = add(&[sums, new])?;
        }
    }
    Ok((closed, sums))
}

/// The shifts of the index tried for the simplest summand of a new sum
/// (`_SHIFTS`).
const SHIFTS: [i64; 5] = [0, 1, -1, 2, -2];

/// A summation index for a new sum in an expression with the symbols of `e`
/// (`k` aside): an integer symbol named `j`, `i`, `l`, `m`, `p` or `q`, the
/// first one free (the convention of
/// [`definite_sum`](crate::concrete::creative::definite_sum)) (`_new_index`).
fn new_index(e: &Basic, k: &Basic) -> Basic {
    let integer = [(crate::core::assumptions::Predicate::integer, true)];
    let names: BTreeSet<String> = symbols_of(e).iter().filter(|s| *s != k).map(symbol_name).collect();
    for name in ["j", "i", "l", "m", "p", "q"] {
        if !names.contains(name) {
            return crate::core::Symbol::new(name, &integer).0;
        }
    }
    crate::core::Dummy::new("j", &integer).0
}

/// The sum of `q` at `j = first, ..., first + count - 1`, `None` if a term is
/// undefined (`_finite_terms`).
fn finite_terms(q: &Basic, j: &Basic, first: &Basic, count: i64) -> R2 {
    let mut total: Basic = Basic::zero();
    for d in 0..count {
        let term: Basic = doit(&replaced(q, &[(j.clone(), add(&[first.clone(), int(d)])?)])?)?;
        if has_nan_or_zoo(&term) {
            return Ok(None);
        }
        total = add(&[total, term])?;
    }
    Ok(Some(total))
}

/// The sum of `h` from `a` to `b` as an unevaluated sum over a new index, with
/// the terms at the ends: `(boundary, sum)`. The summand is shifted to its
/// simplest form (`2**j/j` rather than `2**(j + 1)/(j + 1)`), the upper limit
/// kept at `b` and the lower one moved back to `a` when `a` is an integer and
/// the shifted summand defined there; the factors free of the index are
/// outside (`_new_sum`).
fn new_sum(h: &Basic, k: &Basic, a: &Basic, b: &Basic) -> PolyResult<(Basic, Basic)> {
    let j: Basic = new_index(&add(&[h.clone(), a.clone(), b.clone()])?, k);
    type Candidate = ((i64, i64, usize, i64), i64, Basic, Basic);
    let mut candidates: Vec<Candidate> = Vec::new();
    for d in SHIFTS {
        let moved_index: Basic = sub(&j, &int(d))?;
        let shifted: Basic = cancel(&replaced(h, &[(k.clone(), moved_index)])?)?;
        let factored: Option<Basic> = crate::timeout::attempt_within(Some(CHECK_SECONDS), || factor(&shifted))?;
        let shifted: Basic = match factored {
            Some(factored) => factored,
            None => common_factors(&shifted)?,
        };
        // the sum over (a + d, b + d) with the upper limit moved back to b
        let upper: Option<Basic> = if d > 0 {
            finite_terms(&shifted, &j, &add(&[b.clone(), int(1)])?, d)?
        } else {
            finite_terms(&shifted, &j, &add(&[b.clone(), int(d + 1)])?, -d)?
                .map(|moved| crate::core::mul::neg(&moved))
                .transpose()?
        };
        if let Some(upper) = upper {
            // (the arguments of the factorials and binomials first: binomial(2*j, j) rather than
            // binomial(2*(j - 1), j - 1))
            let mut arguments: i64 = 0;
            for atom in atoms(&shifted, &j) {
                for e in atom.args().iter().filter(|e| crate::core::expr::is_expr(e)) {
                    arguments += ops(e)?;
                }
            }
            let key = (arguments, ops(&shifted)?, shifted.to_string().chars().count(), d.abs());
            candidates.push((key, d, shifted, upper));
        }
    }
    let (_, d, q, mut boundary) = candidates
        .into_iter()
        .min_by_key(|c| c.0)
        .ok_or_else(|| value_error("min() arg is an empty sequence".to_string()))?;
    let mut lower: Basic = add(&[a.clone(), int(d)])?;
    if crate::core::expr::is_integer_class(a) && d != 0 {
        // the lower limit moved back to a where the shifted summand is defined
        let ends: Option<Basic> = if d > 0 {
            finite_terms(&q, &j, a, d)?
        } else {
            finite_terms(&q, &j, &lower, -d)?
        };
        if let Some(ends) = ends {
            boundary = if d > 0 {
                sub(&boundary, &ends)?
            } else {
                add(&[boundary, ends])?
            };
            lower = a.clone();
        }
    }
    let (coefficient, summand) = crate::core::expr::as_independent(&q, &j, false)?;
    let sum: Basic = unevaluated_sum(&summand, &j, &lower, b)?;
    Ok((boundary, mul(&[coefficient, sum])?))
}

/// The sample values of the parameters left free by a point
/// (`_SAMPLES`).
fn sample(i: usize) -> R {
    let samples: [(i64, i64); 4] = [(17, 7), (23, 9), (31, 11), (41, 13)];
    let (p, q) = samples[i % 4];
    add(&[Basic::rational(p.into(), q.into())?, int((i / 4) as i64)])
}

/// Whether `term` has a pole at an integer of the range
/// (`_pole_in_range`).
pub(crate) fn pole_in_range(term: &Basic, k: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<bool> {
    let Some(low) = integer_of(lower) else {
        return Ok(false);
    };
    let together: Basic = crate::polys::rationaltools::together(term, false, true)?;
    let (_, denominator) = crate::core::expr::as_numer_denom(&together)?;
    if !denominator.has(k) || !is_polynomial_in(&denominator, k) {
        return Ok(false);
    }
    let factored = crate::timeout::attempt_within(Some(POLE_SECONDS), || {
        crate::polys::polytools::factor_list(&denominator, std::slice::from_ref(k))
    })?;
    let Some((_, factors)) = factored else {
        return Ok(false);
    };
    for (factor, _) in factors {
        let polynomial = crate::polys::polytools::Poly::new(&factor, std::slice::from_ref(k))?;
        if polynomial.degree(0)? != 1 {
            continue;
        }
        let coefficients: Vec<Basic> = polynomial.all_coeffs()?;
        let root: Basic = cancel(&div(&crate::core::mul::neg(&coefficients[1])?, &coefficients[0])?)?;
        if let Some(r) = integer_of(&root) {
            if r >= low && integer_of(upper).map_or(true, |u| r <= u) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The values of the symbol of `upper` at which a sum from `lower` is
/// checked, with the upper limit there (`_upper_values`).
fn upper_values(lower: i64, upper: &Basic) -> PolyResult<Option<Vec<(SumPoint, i64)>>> {
    if let Some(u) = integer_of(upper) {
        return Ok(Some(vec![(Vec::new(), u)]));
    }
    let symbols: Vec<Basic> = by_name(symbols_of(upper));
    if symbols.len() != 1 || !is_polynomial_in(upper, &symbols[0]) {
        return Ok(None);
    }
    let m: &Basic = &symbols[0];
    let polynomial = crate::polys::polytools::Poly::new(upper, std::slice::from_ref(m))?;
    if polynomial.degree(0)? != 1 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = polynomial.all_coeffs()?;
    let (Some(c), Some(d)) = (integer_of(&coefficients[0]), integer_of(&coefficients[1])) else {
        return Ok(None);
    };
    if c <= 0 {
        return Ok(None);
    }
    let first: i64 = 0i64.max(-(d - lower + 1).div_euclid(c));
    Ok(Some(
        (first..first + CHECKS)
            .map(|v| (vec![(m.clone(), int(v))], c * v + d))
            .collect(),
    ))
}

fn magnitude(e: &Basic) -> Option<f64> {
    crate::numeric::reliable_complex(e, 15, &[]).map(|(a, b)| a.hypot(b))
}

/// Whether `value` is refuted by the sum computed term by term
/// (`_disagrees`).
fn disagrees(
    value: &Basic,
    term: &Basic,
    k: &Basic,
    bounds: Option<(&Basic, &Basic)>,
    indefinite: bool,
) -> PolyResult<bool> {
    let mut checks: Vec<(Basic, Basic)> = Vec::new();
    if let Some((lower, upper)) = bounds {
        let Some(low) = integer_of(lower) else {
            return Ok(false);
        };
        let Some(uppers) = upper_values(low, upper)? else {
            return Ok(false);
        };
        for (at, top) in uppers {
            let shifted: Basic = replaced(term, &at)?;
            let mut terms: Vec<Basic> = Vec::new();
            for i in low..=top {
                terms.push(subs(&shifted, k, &int(i))?);
            }
            checks.push((replaced(value, &at)?, add(&terms)?));
        }
    } else if indefinite {
        for i in 2..2 + CHECKS {
            checks.push((
                sub(&subs(value, k, &int(i + 1))?, &subs(value, k, &int(i))?)?,
                subs(term, k, &int(i))?,
            ));
        }
    } else {
        return Ok(false);
    }
    for (case, direct) in checks {
        let mut others: BTreeSet<Basic> = symbols_of(&case);
        others.extend(symbols_of(&direct));
        others.remove(k);
        let mut samples: Vec<(Basic, Basic)> = Vec::new();
        for (i, s) in by_name(others).into_iter().enumerate() {
            samples.push((s, sample(i)?));
        }
        let evaluated: Option<Basic> =
            crate::timeout::attempt_within(Some(CHECK_SECONDS), || doit(&replaced(&case, &samples)?))?;
        let Some(evaluated) = evaluated else {
            continue;
        };
        let at_direct: Basic = replaced(&direct, &samples)?;
        let (Some(difference), Some(size)) = (magnitude(&sub(&evaluated, &at_direct)?), magnitude(&at_direct)) else {
            continue;
        };
        if difference > TOLERANCE * (1.0 + size) {
            return Ok(true);
        }
    }
    Ok(false)
}

type SumCompute<'a> = &'a dyn Fn(&SumPoint) -> R2;

/// The value of a sum of `f` with a case for each isolated value of the
/// parameters of the summand at which it is undefined; a case which is not
/// found, or is refuted, is the unevaluated sum at the point
/// (`_sum_special_values_native`).
fn sum_special_values_native(
    value: &Basic,
    f: &Basic,
    indices: &[Basic],
    limits: &[Basic],
    compute: SumCompute,
    keep_unevaluated: bool,
    defined: Option<&dyn Fn(&SumPoint) -> bool>,
) -> R {
    let mut excluded: BTreeSet<Basic> = indices.iter().cloned().collect();
    for limit in limits {
        excluded.extend(symbols_of(limit));
    }
    let parameters: Vec<Basic> = by_name(symbols_of(f).into_iter().filter(|s| !excluded.contains(s)).collect());
    if parameters.is_empty() {
        return Ok(value.clone());
    }
    let index: &Basic = &indices[0];
    let bounds: Option<(&Basic, &Basic)> = if limits.len() == 2 {
        Some((&limits[0], &limits[1]))
    } else {
        None
    };
    let indefinite: bool = limits.is_empty() && indices.len() == 1;
    let defined_at = |point: &SumPoint| -> bool {
        let Ok(term) = replaced(f, point) else {
            return false;
        };
        if has_nan_or_zoo(&term) {
            return false;
        }
        if let Some((lo, hi)) = bounds {
            if pole_in_range(&term, index, lo, hi).unwrap_or(false) {
                return false;
            }
        }
        defined.map_or(true, |d| d(point))
    };
    let checked = |point: &crate::special_values::Point, _at: &[Basic]| -> R2 {
        let term: Basic = replaced(f, point)?;
        let mut special: Option<Basic> = match bounds {
            Some((lo, hi)) if !zero_powers(&term, index).is_empty() => {
                match sum_of_zero_powers(&term, index, lo, hi)? {
                    // (the sum of binomial(n, k)*z**k/(k + 1) from 0 to n was 1 at z = 0 for every n, also for n = -1)
                    Some(value) => Some(with_range_condition(&value, &term, index, lo, hi, false)?),
                    None => None,
                }
            }
            _ => compute(point)?,
        };
        if let Some(value) = &special {
            if crate::settings::settings().numerical_checks && disagrees(value, &term, index, bounds, indefinite)? {
                special = None;
            }
        }
        if special.as_ref().map_or(true, has_nan_or_zoo) && indices.len() == 1 {
            if let Some((lo, hi)) = bounds {
                // the case stays, unevaluated
                return if keep_unevaluated {
                    Ok(Some(unevaluated_sum(&term, index, lo, hi)?))
                } else {
                    Ok(None)
                };
            }
        }
        Ok(special)
    };
    let found: Basic = crate::special_values::with_special_values(
        value,
        &parameters,
        &[],
        &checked,
        Some(&defined_at),
        false,
        None,
        keep_unevaluated,
        None,
        false,
        &[],
    )?;
    // the terms of an unevaluated sum in the value may be undefined at a point where a factor hides them:
    // z**n*(1 + Sum(1/(z**j*factorial(j)), (j, 1, n)))*factorial(n), the sum of binomial(n, k)*factorial(k)*z**k,
    // was 0 at z = 0, where the sum is 1 (creative telescoping divides by the homogeneous solution
    // z**n*factorial(n))
    let known: Vec<SumPoint> = crate::special_values::equality_points(&found, &parameters)?;
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for point in crate::special_values::points_of_inner_sums(&found, &parameters, Some(POLE_SECONDS))? {
        if known.contains(&point) || !defined_at(&point) {
            continue;
        }
        let mut special: Option<Basic> =
            crate::timeout::attempt_within(crate::settings::settings().timeout, || checked(&point, &[]))?.flatten();
        if let (None, Some((lo, hi))) = (&special, bounds) {
            if indices.len() == 1 && keep_unevaluated {
                // (no answer in time: the sum at the point stays)
                special = Some(unevaluated_sum(&replaced(f, &point)?, index, lo, hi)?);
            }
        }
        if let Some(special) = special.filter(|s| !has_nan_or_zoo(s)) {
            for (e, condition, _) in crate::special_values::flattened(&special, &point)? {
                cases.push((e, condition));
            }
        }
    }
    if cases.is_empty() {
        return Ok(found);
    }
    cases.extend(branches_of(&found));
    crate::functions::elementary::piecewise::piecewise(&cases)
}

/// `Sum(term, (k, a, b))`, not evaluated.
fn unevaluated_sum(term: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R {
    crate::concrete::expr_with_limits::node(Head::Sum, term, &[(k.clone(), a.clone(), b.clone())])
}

/// The branches of a `Piecewise`, the value itself under `true` otherwise.
fn branches_of(value: &Basic) -> Vec<(Basic, Basic)> {
    if matches!(value.head(), Head::Piecewise) {
        return value
            .args()
            .iter()
            .map(|pair| (pair.args()[0].clone(), pair.args()[1].clone()))
            .collect();
    }
    vec![(value.clone(), crate::core::logic::true_())]
}

/// `with_sum_special_values` for core expressions (`_with_special_values`).
pub(crate) fn with_special_values_sum(
    value: &Basic,
    f: &Basic,
    indices: &[Basic],
    limits: &[Basic],
    compute: SumCompute,
    keep_unevaluated: bool,
    defined: Option<&dyn Fn(&SumPoint) -> bool>,
) -> R {
    let mut excluded: BTreeSet<Basic> = indices.iter().cloned().collect();
    for limit in limits {
        excluded.extend(limit.free_symbols());
    }
    if f.free_symbols().iter().all(|s| excluded.contains(s)) {
        return Ok(value.clone());
    }
    sum_special_values_native(value, f, indices, limits, compute, keep_unevaluated, defined)
}

/// The closed form with the values where it is false restored
/// (`_repaired_at_poles`, sympy-extras#35).
fn repaired_at_poles(closed: &Basic, antidifference: &Basic, f: &Basic, index: &Basic, a: &Basic, b: &Basic) -> R {
    let mut symbols: BTreeSet<Basic> = antidifference.free_symbols();
    symbols.remove(index);
    let parameters: Vec<Basic> = by_name(symbols);
    if parameters.len() != 1 || !b.is_symbol() || *b != parameters[0] {
        return Ok(closed.clone());
    }
    let parameter: &Basic = &parameters[0];
    let together: Basic = crate::polys::rationaltools::together(antidifference, false, true)?;
    let (_, denominator) = crate::core::expr::as_numer_denom(&together)?;
    let poles = match crate::polys::polyroots::roots(&denominator, std::slice::from_ref(parameter), true, true, None) {
        Ok(p) => p,
        Err(PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) => return Ok(closed.clone()),
        Err(e) => return Err(e),
    };
    let mut found: Vec<Basic> = poles.iter().map(|(r, _)| r.clone()).collect();
    found.sort_by_key(|r| r.to_string());
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for pole in found {
        if !integer_of(&pole).is_some_and(|p| p >= 0) {
            continue;
        }
        let summand: Basic = subs(f, parameter, &pole)?;
        let direct: Basic = doit(&crate::concrete::expr_with_limits::node(
            Head::Sum,
            &summand,
            &[(index.clone(), a.clone(), pole.clone())],
        )?)?;
        if matches!(direct.head(), Head::Sum) {
            continue;
        }
        if cancel(&sub(&direct, &subs(closed, parameter, &pole)?)?)? != Basic::zero() {
            branches.push((direct, crate::core::relational::eq(parameter, &pole)?));
        }
    }
    if branches.is_empty() {
        return Ok(closed.clone());
    }
    branches.push((closed.clone(), crate::core::logic::true_()));
    crate::functions::elementary::piecewise::piecewise(&branches)
}

/// A summation limit `(k, a, b)`.
pub type Limit = (Basic, Basic, Basic);

/// Summation with the ported `summation` and Karr's algorithm
/// (`summation`).
pub fn summation(f: &Basic, limits: &[Limit], extensions: &[Basic], auto: bool, special_values: bool) -> R {
    for (k, _, _) in limits {
        if !k.is_symbol() {
            return Err(PolyError::Type(format!("{} is not a symbol", k)));
        }
    }
    let tuples: Vec<Basic> = limits
        .iter()
        .map(|(k, a, b)| Basic::new(Head::Tuple, vec![k.clone(), a.clone(), b.clone()]))
        .collect();
    let s: Basic = crate::concrete::expr_with_limits::sum_(f, &tuples)?;
    let mut result: Basic = if matches!(s.head(), Head::Sum) {
        crate::concrete::summations::sum_doit_with(&s, false, special_values)?
    } else {
        s
    };
    // (the native summation has its cases at the joint points of a parameter and the limit already)
    let native: bool = !has_sum(&result);
    if !native {
        result = karr_on_sums(&result, extensions, auto)?;
        if let (true, [(k, a, b)]) = (special_values, limits) {
            // (n*z*(z + 1)**(n - 1), the sum of k*binomial(n, k)*z**k from 1 to n, was nan at n = 0, z = -1)
            result = with_cases_at_zero_powers(&result, f, k, a, b)?;
        }
    }
    if !special_values {
        return Ok(result);
    }
    let indices: Vec<Basic> = limits.iter().map(|(k, _, _)| k.clone()).collect();
    let bounds: Vec<Basic> = limits.iter().flat_map(|(_, a, b)| [a.clone(), b.clone()]).collect();
    let at_point = |point: &SumPoint| -> R2 {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let at_limits: Vec<Limit> = limits
            .iter()
            .map(|(k, a, b)| (k.clone(), a.xreplace(&rule), b.xreplace(&rule)))
            .collect();
        Ok(Some(summation(&f.xreplace(&rule), &at_limits, extensions, auto, true)?))
    };
    let found: Basic = with_special_values_sum(&result, f, &indices, &bounds, &at_point, true, None)?;
    match limits {
        // (after the cases of the values of the parameters alone, which come first)
        [(k, a, b)] if !native => crate::concrete::sum_checks::with_cases_at_joint_points(&found, f, k, a, b),
        _ => Ok(found),
    }
}

/// The sums of `expr` with one limit evaluated by Karr's algorithm
/// (`_karr_on_sums`).
fn karr_on_sums(expr: &Basic, extensions: &[Basic], auto: bool) -> R {
    if !matches!(expr.head(), Head::Piecewise) {
        return karr_evaluated(expr, extensions, auto, false);
    }
    let mut branches: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in branches_of(expr) {
        branches.push((karr_evaluated(&value, extensions, auto, true)?, condition));
    }
    side_by_side(&branches)
}

/// The `Piecewise` of the branches, the cases of a branch which is one
/// itself beside the others, without those under a condition which one of the
/// cases before covers (`_side_by_side`).
fn side_by_side(branches: &[(Basic, Basic)]) -> R {
    use crate::core::basic::RelOp;
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in branches {
        let mut inner: Vec<(Basic, Basic)> = vec![(value.clone(), condition.clone())];
        if matches!(value.head(), Head::Piecewise) {
            let cases: Vec<(Basic, Basic)> = branches_of(value);
            if cases
                .last()
                .is_some_and(|(_, last)| matches!(last.head(), Head::BooleanTrue))
            {
                inner = cases
                    .into_iter()
                    .map(|(e, c)| (e, crate::core::logic::and_(&[condition.clone(), c])))
                    .collect();
            }
        }
        for (e, c) in inner {
            if found.iter().any(|(_, before)| covers(before, &c)) {
                continue;
            }
            if matches!(c.head(), Head::Relational(RelOp::Ge)) {
                // (the same value on the range of the sum: (z + 1)**n for re(n) >= 0, and not also for Abs(z) <= 1)
                found.retain(|(before, _)| *before != e);
            }
            found.push((e, c));
        }
    }
    crate::functions::elementary::piecewise::piecewise(&found)
}

/// Whether each conjunct of `weaker` is one of `stronger` or a smaller lower
/// bound of the same expression (`re(n) > -1` for `re(n) >= 0`)
/// (`_covers`).
fn covers(weaker: &Basic, stronger: &Basic) -> bool {
    use crate::core::basic::RelOp;
    let conjuncts = |c: &Basic| -> Vec<Basic> {
        if matches!(c.head(), Head::And) {
            c.args().to_vec()
        } else {
            vec![c.clone()]
        }
    };
    // (expression, bound) of a lower bound
    let lower = |c: &Basic| -> Option<(Basic, crate::numbers::Rat)> {
        if !matches!(c.head(), Head::Relational(RelOp::Ge | RelOp::Gt)) {
            return None;
        }
        Some((c.args()[0].clone(), c.args()[1].as_rational()?.clone()))
    };
    let given: Vec<Basic> = conjuncts(stronger);
    conjuncts(weaker).iter().all(|c| {
        given.contains(c)
            || lower(c).is_some_and(|(e, bound)| {
                given
                    .iter()
                    .filter_map(lower)
                    .any(|(other, larger)| other == e && larger > bound)
            })
    })
}

/// The sums inside `expr` evaluated; `by_cases` when it is a branch of a
/// value by cases.
fn karr_evaluated(expr: &Basic, extensions: &[Basic], auto: bool, by_cases: bool) -> R {
    if expr.args().is_empty() || expr.is_atom() {
        return Ok(expr.clone());
    }
    let mut args: Vec<Basic> = Vec::new();
    for a in expr.args() {
        args.push(karr_evaluated(a, extensions, auto, by_cases)?);
    }
    let rebuilt: Basic = if args.iter().zip(expr.args()).any(|(new, old)| new != old) {
        crate::core::function::rebuild_evaluated(expr, args)?
    } else {
        expr.clone()
    };
    if !matches!(rebuilt.head(), Head::Sum) {
        return Ok(rebuilt);
    }
    let lims = sum_limits(&rebuilt);
    if lims.len() != 1 {
        return Ok(rebuilt);
    }
    let (k, a, b) = &lims[0];
    let function: Basic = sum_function(&rebuilt);
    let mut value: Option<Basic> = match karr_sum(&function, k, Some((a, b)), extensions, auto, false) {
        Ok(v) => v,
        Err(PolyError::Value(_)) => None,
        Err(e) => return Err(e),
    };
    if value.is_none() {
        let mut limit_symbols: BTreeSet<Basic> = a.free_symbols();
        limit_symbols.extend(b.free_symbols());
        limit_symbols.remove(k);
        if function.free_symbols().iter().any(|s| limit_symbols.contains(s)) {
            // the summand depends on a limit: creative telescoping, within
            // the time limit of the settings
            let limits: [Basic; 3] = [k.clone(), a.clone(), b.clone()];
            value = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
                crate::concrete::creative::definite_sum(&function, &limits, None, 4, extensions, false)
            })?
            .flatten();
        }
    }
    let Some(value) = value.filter(|v| !has_nan_or_zoo(v)) else {
        // (zoo: 1/((k - 1)*(k + 1)) from 0 has a term 1/0 whatever the limit n >= 1)
        return Ok(rebuilt);
    };
    // (the sum in the case of a pole in the range stays: its closed form is no value of it; the closed form of a sum
    // up to n >= 0 was given for every n)
    // (beside a closed form on the range the sum may stay for the limits below it)
    let conditioned: Basic = with_range_condition(&value, &function, k, a, b, by_cases)?;
    with_pole_cases(&conditioned, &function, k, a, b, true)
}

// ----------------------------------------------------------------------
// the method of Sum.doit (`_sum_methods`)

/// Whether `atom` is a harmonic number of an argument in `k`, a sum or a
/// product with `k` in its limits, or a power or harmonic number of a
/// non-integer order ([`order_atom`]) (`_is_sequence_atom`).
fn is_sequence_atom(atom: &Basic, k: &Basic) -> PolyResult<bool> {
    if is_harmonic(atom) {
        return Ok(atom.args()[0].has(k));
    }
    if matches!(atom.head(), Head::Sum | Head::Product) {
        return Ok(sum_limits(atom).iter().any(|(_, a, b)| a.has(k) || b.has(k)));
    }
    Ok(order_atom(atom, k)?.is_some())
}

/// `(c, s, true)` for `harmonic(k + c, s)` and `(c, s, false)` for `(k +
/// c)**s`, `c` an integer and `s` free of `k` and no integer (a symbol, a
/// fraction), else `None`.
///
/// A power of a number exponent must be a negative fraction: the sum of
/// `sqrt(k)` from 1 to `n` is `harmonic(n, -1/2)` for `n >= -2` only, the
/// terms of the reversed ranges below (Karr's convention) being defined, `-I -
/// sqrt(2)*I` at `n = -3`, and `harmonic(-3, -1/2)` not (with a negative
/// exponent the term at `k + c = 0` is undefined, and so are the sums over the
/// ranges which reach it) (`_order_atom`).
fn order_atom(e: &Basic, k: &Basic) -> PolyResult<Option<(i64, Basic, bool)>> {
    use crate::core::expr::is_integer_class;
    if is_harmonic(e) && e.args().len() == 2 {
        let s: &Basic = &e.args()[1];
        if let Some(c) = linear_shift(&e.args()[0], k)? {
            if !s.has(k) && !is_integer_class(s) {
                return Ok(Some((c, s.clone(), true)));
            }
        }
    }
    if e.is_pow() {
        let s: &Basic = &e.args()[1];
        if let Some(c) = linear_shift(&e.args()[0], k)? {
            let negative: bool = s.is_rational_class() && s.as_rational().is_some_and(crate::numbers::rat_is_negative);
            if !s.has(k) && !is_integer_class(s) && (!s.free_symbols().is_empty() || negative) {
                return Ok(Some((c, s.clone(), false)));
            }
        }
    }
    Ok(None)
}

/// The atoms of a non-integer order with their weights, and the other terms.
type OrderTerms = (Vec<(Basic, Basic)>, Basic);

/// The terms of `f` with a power or a harmonic number of a non-integer order
/// ([`order_atom`]), as a polynomial weight in `k` for each such atom, and the
/// other terms; `None` when a term has two of them or a weight which is no
/// polynomial (`_order_terms`).
fn order_terms(f: &Basic, k: &Basic) -> PolyResult<Option<OrderTerms>> {
    let mut weights: Vec<(Basic, Basic)> = Vec::new();
    let mut rest: Basic = Basic::zero();
    for term in crate::core::expr::terms_of(&crate::core::function::expand_method(f)?) {
        let mut special: Vec<Basic> = Vec::new();
        let mut others: Vec<Basic> = Vec::new();
        for x in crate::core::expr::factors_of(&term) {
            if order_atom(&x, k)?.is_some() {
                special.push(x);
            } else {
                others.push(x);
            }
        }
        if special.is_empty() {
            rest = add(&[rest, term])?;
            continue;
        }
        if special.len() != 1 {
            return Ok(None);
        }
        let atom: Basic = special.remove(0);
        let weight: Basic = mul(&others)?;
        if !is_polynomial_in(&weight, k) {
            return Ok(None);
        }
        match weights.iter_mut().find(|(known, _)| *known == atom) {
            Some((_, total)) => *total = add(&[total.clone(), weight])?,
            None => weights.push((atom, weight)),
        }
    }
    Ok(Some((weights, rest)))
}

/// The coefficients of `polynomial`, a polynomial in `k`, in powers of `u = k +
/// c`, the highest first.
fn shifted_coefficients(polynomial: &Basic, k: &Basic, u: &Basic, c: i64) -> PolyResult<Vec<Basic>> {
    let moved: Basic = replaced(polynomial, &[(k.clone(), sub(u, &int(c))?)])?;
    crate::polys::polytools::Poly::new(&crate::core::function::expand_method(&moved)?, std::slice::from_ref(u))?
        .all_coeffs()
}

/// The sum from `a` (an integer) to `b` of the polynomials times powers or
/// harmonic numbers of a non-integer order `s` of [`order_terms`], in harmonic
/// numbers of the orders `s - m`: `sum_k P(k) (k + c)^s` with `P` in powers of
/// `k + c` from `H^{(-s-m)}_{b+c} - H^{(-s-m)}_{a-1+c}`, and `sum_k P(k)
/// H^{(s)}_{k+c}` by parts, `Q(k) H^{(s)}_{k-1+c} - sum_m q_m
/// H^{(s-m)}_{k-1+c}` being an antidifference for `Q(k + 1) - Q(k) = P(k)` and
/// `Q(k + 1) = sum_m q_m (k + 1 + c)^m`. `None` for a lower limit which is no
/// integer or below the first term at which the powers are defined
/// (`_order_sum`).
fn order_sum(weights: &[(Basic, Basic)], k: &Basic, a: &Basic, b: &Basic) -> R2 {
    use crate::functions::combinatorial::numbers::harmonic;
    if !crate::core::expr::is_integer_class(a) {
        return Ok(None);
    }
    let Some(low) = integer_of(a) else {
        return Ok(None);
    };
    let u: Basic = crate::core::Dummy::new("u", &[]).0;
    // the coefficient of each harmonic number of the value, and the rest
    let mut parts: Vec<(Basic, Basic)> = Vec::new();
    let mut constant: Basic = Basic::zero();
    let mut put = |coefficient: Basic, h: Basic| -> PolyResult<()> {
        if !is_harmonic(&h) {
            constant = add(&[constant.clone(), mul(&[coefficient, h])?])?;
            return Ok(());
        }
        match parts.iter_mut().find(|(known, _)| *known == h) {
            Some((_, total)) => *total = add(&[total.clone(), coefficient])?,
            None => parts.push((h, coefficient)),
        }
        Ok(())
    };
    for (atom, weight) in weights {
        let Some((c, s, of_harmonic)) = order_atom(atom, k)? else {
            return Ok(None);
        };
        let mut start: i64 = low;
        if start + c < 1 {
            if !(of_harmonic && start + c == 0) {
                return Ok(None);
            }
            // (the term at a is weight*harmonic(0, s) = 0)
            start += 1;
        }
        let first: Basic = int(start);
        if of_harmonic {
            let q: Basic = match karr_term(weight, k, &[], false, false)? {
                Some(q) if is_polynomial_in(&q, k) => crate::core::function::expand_method(&q)?,
                _ => return Ok(None),
            };
            let coefficients: Vec<Basic> = shifted_coefficients(&q, k, &u, c)?;
            let degree: i64 = coefficients.len() as i64 - 1;
            for (point, sign) in [(add(&[b.clone(), int(1)])?, 1i64), (first, -1)] {
                let at: Basic = add(&[point.clone(), int(c - 1)])?;
                let value: Basic = replaced(&q, &[(k.clone(), point)])?;
                put(mul(&[int(sign), value])?, harmonic(&at, Some(&s))?)?;
                for (m, q_m) in coefficients.iter().enumerate() {
                    let order: Basic = sub(&s, &int(degree - m as i64))?;
                    put(mul(&[int(-sign), q_m.clone()])?, harmonic(&at, Some(&order))?)?;
                }
            }
        } else {
            let coefficients: Vec<Basic> = shifted_coefficients(weight, k, &u, c)?;
            let degree: i64 = coefficients.len() as i64 - 1;
            for (m, p) in coefficients.iter().enumerate() {
                let order: Basic = sub(&crate::core::mul::neg(&s)?, &int(degree - m as i64))?;
                put(p.clone(), harmonic(&add(&[b.clone(), int(c)])?, Some(&order))?)?;
                put(
                    crate::core::mul::neg(p)?,
                    harmonic(&add(&[first.clone(), int(c - 1)])?, Some(&order))?,
                )?;
            }
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (h, coefficient) in &parts {
        let factored: Basic = factor(&crate::core::function::expand_method(coefficient)?)?;
        terms.push(mul(&[factored, h.clone()])?);
    }
    Ok(Some(add(&[add(&terms)?, constant])?))
}

/// The sum of [`difference_field_sum`], unchecked (`_value`).
fn unchecked_value(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    let Some((weights, rest)) = order_terms(f, i)? else {
        return Ok(None);
    };
    let mut total: Basic = Basic::zero();
    if !weights.is_empty() {
        let Some(found) = order_sum(&weights, i, a, b)? else {
            return Ok(None);
        };
        total = found;
    }
    if rest == Basic::zero() {
        return Ok(Some(total));
    }
    let mut value: Option<Basic> = karr_closed(&rest, i, a, b, true)?;
    if value.is_none() {
        let mut limit_symbols: BTreeSet<Basic> = symbols_of(a);
        limit_symbols.extend(symbols_of(b));
        if !symbols_of(&rest).is_disjoint(&limit_symbols) {
            // the summand depends on a limit: creative telescoping, before the
            // new sums of the reduction, whose sums may have a closed form
            // together only
            let limits: [Basic; 3] = [i.clone(), a.clone(), b.clone()];
            value = crate::concrete::creative::definite_sum(&rest, &limits, None, 4, &[], false)?;
        }
    }
    if value.is_none() {
        value = match karr_sum_with(&rest, i, Some((a, b)), &[], true, false, true) {
            Err(e) if conversion_failure(&e) => None,
            found => found?,
        };
    }
    value.map(|v| add(&[total, v])).transpose()
}

/// The values of the limits at which a value of [`difference_field_sum`] is
/// compared with the sum term by term (`_CONFIRMATIONS`).
const CONFIRMATIONS: usize = 7;
/// The fewest of them at which the two must be found equal (`_CONFIRMED`).
const CONFIRMED: usize = 4;

/// The values of the symbols of the limits (one or two), the first ones first,
/// at which the limits are integers with `b >= a - 1`, with the limits there
/// (`_limit_points`).
fn limit_points(symbols: &[Basic], a: &Basic, b: &Basic) -> PolyResult<Vec<(SumPoint, i64, i64)>> {
    let values: Vec<SumPoint> = match symbols {
        [s] => (-3..40).map(|v| vec![(s.clone(), int(v))]).collect(),
        [s, t] => (0..8)
            .flat_map(|u| (-1..4).map(move |d| (u, u + d)))
            .map(|(u, v)| vec![(s.clone(), int(u)), (t.clone(), int(v))])
            .collect(),
        _ => return Ok(Vec::new()),
    };
    let mut points: Vec<(SumPoint, i64, i64)> = Vec::new();
    for point in values {
        let (lower, upper) = (replaced(a, &point)?, replaced(b, &point)?);
        if let (Some(lower), Some(upper)) = (integer_of(&lower), integer_of(&upper)) {
            if upper >= lower - 1 {
                points.push((point, lower, upper));
            }
        }
    }
    Ok(points)
}

/// Whether two numbers are equal: exactly, else numerically
/// ([`crate::numeric::reliable_value`]); `None` when it cannot be told
/// (`_equal`).
fn equal_numbers(value: &Basic, direct: &Basic) -> PolyResult<Option<bool>> {
    if cancel(&sub(value, direct)?)? == Basic::zero() {
        return Ok(Some(true));
    }
    if value.is_rational_class() && direct.is_rational_class() {
        return Ok(Some(false));
    }
    let (Some(difference), Some(size)) = (magnitude(&sub(value, direct)?), magnitude(direct)) else {
        return Ok(None);
    };
    Ok(Some(difference <= TOLERANCE * (1.0 + size)))
}

/// `value` if it is the sum of `f` from `a` to `b` at the first
/// [`CONFIRMATIONS`] integers of the limits ([`limit_points`]), the parameters
/// at sample values: equal at [`CONFIRMED`] of them at least and different at
/// none (a point where the value or a term is undefined is left out and the
/// next one taken: the cases of the isolated values are added afterwards),
/// else `None`. Different at the empty range alone, a value of creative
/// telescoping, which holds for nonempty ranges, gets the case `0` there: the
/// sum of `(-1)**k*binomial(n, k)*harmonic(k)` from `0` to `n` is `-1/n` for
/// `n >= 1`, which is `1` at `n = -1` (`_confirmed`).
fn confirmed(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    let mut found: BTreeSet<Basic> = symbols_of(a);
    found.extend(symbols_of(b));
    found.remove(i);
    let mut others: BTreeSet<Basic> = symbols_of(f);
    others.extend(symbols_of(value));
    others.remove(i);
    others.retain(|s| !found.contains(s));
    let limit_symbols: Vec<Basic> = by_name(found);
    let mut samples: SumPoint = Vec::new();
    for (m, s) in by_name(others).into_iter().enumerate() {
        samples.push((s, sample(m)?));
    }
    let (mut agreed, mut compared): (usize, usize) = (0, 0);
    let mut empty: Vec<(Basic, Basic)> = Vec::new();
    for (point, lower, upper) in limit_points(&limit_symbols, a, b)? {
        if compared == CONFIRMATIONS {
            break;
        }
        let mut rule: SumPoint = point.clone();
        rule.extend(samples.iter().cloned());
        let term: Basic = replaced(f, &rule)?;
        let mut direct: Option<Basic> = Some(Basic::zero());
        for m in lower..=upper {
            let t: Basic = doit(&replaced(&term, &[(i.clone(), int(m))])?)?;
            direct = match direct {
                Some(total) if !has_bad(&t) => Some(add(&[total, t])?),
                _ => None,
            };
            if direct.is_none() {
                break;
            }
        }
        let Some(direct) = direct else {
            continue;
        };
        let at: Basic = doit(&replaced(value, &rule)?)?;
        if has_bad(&at) {
            continue;
        }
        compared += 1;
        match equal_numbers(&at, &direct)? {
            Some(false) => {
                let [(symbol, v)] = point.as_slice() else {
                    return Ok(None);
                };
                if upper != lower - 1 {
                    return Ok(None);
                }
                empty.push((Basic::zero(), crate::core::relational::eq(symbol, v)?));
            }
            Some(true) => agreed += 1,
            None => {}
        }
    }
    if agreed < CONFIRMED {
        return Ok(None);
    }
    if empty.is_empty() {
        return Ok(Some(value.clone()));
    }
    empty.extend(branches_of(value));
    crate::functions::elementary::piecewise::piecewise(&empty).map(Some)
}

/// The values of a limit at which [`cases_of_one_end`] looks for an undefined
/// value (`_ENDS`).
const ENDS: std::ops::Range<i64> = -3..4;
/// The most terms by which [`cases_of_one_end`] moves a limit to a point where
/// the value is defined (`_MOVES`).
const MOVES: i64 = 6;

/// The sum of `f` from `lower` to `upper` term by term, under Karr's
/// convention below `lower - 1`; `None` if a term is undefined
/// (`_karr_terms`).
fn karr_terms(f: &Basic, i: &Basic, lower: i64, upper: i64) -> R2 {
    if upper >= lower - 1 {
        return finite_terms(f, i, &int(lower), upper - lower + 1);
    }
    finite_terms(f, i, &int(upper + 1), lower - upper - 1)?
        .map(|found| crate::core::mul::neg(&found))
        .transpose()
}

/// `value`, the sum of `f` from `a` to `b`, two limits with a symbol each, with
/// a case for each value of the symbol of one limit (from -3 to 3) at which
/// `value` is undefined whatever the other limit, from the additivity of the
/// sums under Karr's convention: the sum up to `e` is the value up to `e + d`
/// minus the terms from `e + 1` to `e + d` (the sum from `e` the value from
/// `e + d` plus the terms from `e` to `e + d - 1`), the first `d` at which
/// those are defined. The sum of `harmonic(k)` from `m` to `n` is
/// `-m*harmonic(m) + m + (n + 1)*harmonic(n) - n`, undefined at `n = -1`, where
/// it is `-m*harmonic(m) + m`. The values of the other limit (from -3 to 3) at
/// which such a case is undefined get the sum term by term, and the empty
/// ranges, `b = a - 1`, the case `0` when `value` is undefined at one of them
/// (at `m = n + 1 = -1`, for instance). (With one limit with symbols
/// [`eval_sum`](crate::concrete::summations::eval_sum) adds those cases.)
/// (`_cases_of_one_end`)
fn cases_of_one_end(value: &Basic, f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R {
    use crate::core::relational::eq;
    let (mut lower_symbols, mut upper_symbols) = (symbols_of(a), symbols_of(b));
    lower_symbols.remove(i);
    upper_symbols.remove(i);
    if lower_symbols.len() != 1 || upper_symbols.len() != 1 || lower_symbols == upper_symbols {
        return Ok(value.clone());
    }
    let (Some(s), Some(t)) = (lower_symbols.into_iter().next(), upper_symbols.into_iter().next()) else {
        return Ok(value.clone());
    };
    let (Some(lower_shift), Some(upper_shift)) = (linear_shift(a, &s)?, linear_shift(b, &t)?) else {
        return Ok(value.clone());
    };
    let mut points: Vec<(Basic, Basic)> = Vec::new();
    let mut empty: Vec<(Basic, Basic)> = Vec::new();
    let mut ends: Vec<(Basic, Basic)> = Vec::new();
    for e in ENDS {
        let rule = [(s.clone(), int(e - lower_shift)), (t.clone(), int(e - 1 - upper_shift))];
        if has_nan_or_zoo(&replaced(value, &rule)?) {
            empty.push((Basic::zero(), eq(&t, &sub(a, &int(1 + upper_shift))?)?));
            break;
        }
    }
    for (symbol, shift, other, other_shift, upper) in [
        (&t, upper_shift, &s, lower_shift, true),
        (&s, lower_shift, &t, upper_shift, false),
    ] {
        for e in ENDS {
            let point: Basic = int(e - shift);
            if !has_nan_or_zoo(&replaced(value, &[(symbol.clone(), point.clone())])?) {
                continue;
            }
            for d in 1..=MOVES {
                let moved: Basic = replaced(value, &[(symbol.clone(), int(e - shift + d))])?;
                // (the terms from e + 1 to e + d above an upper end, from e to e + d - 1 from a lower one)
                let terms: Option<Basic> = finite_terms(f, i, &int(if upper { e + 1 } else { e }), d)?;
                let Some(terms) = terms.filter(|_| !has_nan_or_zoo(&moved)) else {
                    continue;
                };
                let case: Basic = if upper {
                    sub(&moved, &terms)?
                } else {
                    add(&[moved, terms])?
                };
                ends.push((case.clone(), eq(symbol, &point)?));
                for e2 in ENDS {
                    let other_point: Basic = int(e2 - other_shift);
                    if has_nan_or_zoo(&replaced(&case, &[(other.clone(), other_point.clone())])?) {
                        let direct: Option<Basic> = if upper {
                            karr_terms(f, i, e2, e)?
                        } else {
                            karr_terms(f, i, e, e2)?
                        };
                        if let Some(direct) = direct {
                            let both: Basic =
                                crate::core::logic::and_(&[eq(symbol, &point)?, eq(other, &other_point)?]);
                            points.push((direct, both));
                        }
                    }
                }
                break;
            }
        }
    }
    let mut cases: Vec<(Basic, Basic)> = points;
    cases.extend(empty);
    cases.extend(ends);
    if cases.is_empty() {
        return Ok(value.clone());
    }
    cases.extend(branches_of(value));
    crate::functions::elementary::piecewise::piecewise(&cases)
}

/// The sum of `f` from `a` to `b` for a summand with harmonic numbers, sums or
/// products with the index in their limits, or powers and harmonic numbers of
/// a non-integer order: the method of `Sum.doit` registered in
/// [`crate::concrete::sum_methods`]. `None` for any other summand (at once),
/// for an infinite limit and when no value is found.
///
/// - Powers `(k + c)^s` and harmonic numbers `H^{(s)}_{k+c}` of an order `s`
///   which is no integer (a symbol, a fraction; a negative one for a power, see
///   [`order_atom`]), times polynomials, sum to harmonic numbers of the orders
///   `s - m` ([`order_sum`]), from an integer lower limit at which they are
///   defined;
/// - the other terms by Karr's algorithm ([`karr_sum`]); when the summand
///   depends on a limit and Karr's algorithm finds no closed form, by creative
///   telescoping ([`definite_sum`](crate::concrete::creative::definite_sum)),
///   whose answer may carry new sums; else with `new_sums`: a sum without a
///   closed form in the ΠΣ-field may come with sums of a smaller nesting depth,
///   `Sum(h(j), (j, a, b))` over a new index.
///
/// The value is checked against the sum term by term at [`CONFIRMATIONS`]
/// values of the limits (the other parameters at sample values); a value
/// refuted at one of them is not returned. The cases of the isolated values of
/// the parameters are added by
/// [`eval_sum`](crate::concrete::summations::eval_sum), those of the values of
/// one of two limits with symbols here ([`cases_of_one_end`]). Limits without
/// symbols are summed with a symbolic upper limit, then substituted
/// (`difference_field_sum`).
pub fn difference_field_sum(f: &Basic, i: &Basic, a: &Basic, b: &Basic) -> R2 {
    let mut applies: bool = false;
    for atom in atoms(f, i) {
        if is_sequence_atom(&atom, i)? {
            applies = true;
            break;
        }
    }
    if !applies || has_bad(a) || has_bad(b) {
        return Ok(None);
    }
    let numeric: bool = symbols_of(a).is_empty() && symbols_of(b).is_empty();
    let upper: Basic = if numeric {
        // (the limits are integers far apart: eval_sum sums few terms directly)
        crate::core::Dummy::new("n", &[(crate::core::assumptions::Predicate::integer, true)]).0
    } else {
        b.clone()
    };
    let found: Option<Basic> =
        crate::timeout::attempt_within(crate::settings::settings().timeout, || unchecked_value(f, i, a, &upper))?
            .flatten();
    let Some(found) = found.filter(|v| !has_nan_or_zoo(v)) else {
        return Ok(None);
    };
    let Some(value) = confirmed(&found, f, i, a, &upper)? else {
        return Ok(None);
    };
    if numeric {
        return doit(&replaced(&value, &[(upper, b.clone())])?).map(Some);
    }
    cases_of_one_end(&value, f, i, a, b).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::printing::sstr;
    use crate::functions::combinatorial::numbers::harmonic;

    fn symbol(name: &str) -> Basic {
        crate::core::Symbol::new(name, &[]).0
    }

    fn shown(found: Option<Basic>) -> String {
        found.map_or_else(|| "None".to_string(), |value| sstr(&value))
    }

    /// The answers of `test_sum_round_SB.py`.
    #[test]
    fn sums_of_the_difference_field_method() {
        let (k, n, r): (Basic, Basic, Basic) = (symbol("k"), symbol("n"), symbol("r"));
        let one: Basic = int(1);
        let sum = |f: &Basic| shown(difference_field_sum(f, &k, &one, &n).unwrap());
        let h: Basic = harmonic(&k, None).unwrap();
        let hr: Basic = harmonic(&k, Some(&r)).unwrap();
        assert_eq!(sum(&h), "n*harmonic(n) - n + harmonic(n)");
        assert_eq!(sum(&hr), "(n + 1)*harmonic(n, r) - harmonic(n, r - 1)");
        let power: Basic = crate::core::power::pow(&k, &crate::core::mul::neg(&r).unwrap()).unwrap();
        assert_eq!(sum(&power), "harmonic(n, r)");
        let root: Basic = crate::core::power::pow(&k, &Basic::rational(1.into(), 2.into()).unwrap()).unwrap();
        assert_eq!(sum(&root), "None");
        let square: Basic = crate::core::power::pow(&k, &int(2)).unwrap();
        assert_eq!(sum(&crate::core::mul::div(&h, &square).unwrap()), "None");
        let doubled: Basic = crate::core::power::pow(&int(2), &k).unwrap();
        assert_eq!(
            sum(&mul(&[doubled.clone(), h]).unwrap()),
            "2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))"
        );
        assert_eq!(sum(&crate::core::mul::div(&doubled, &k).unwrap()), "None");
    }
}
