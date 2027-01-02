//! Port of `sympy_extras/integrals/residues.py`: definite integrals by the
//! residue theorem. Four families, each with the conditions under which
//! the contour integral equals the real one:
//!
//! 1. rational functions over the real line (`deg Q >= deg P + 2`, no real
//!    pole): `2*pi*I` times the residues in the upper half plane;
//! 2. Fourier integrals `R(x)*exp(I*k*x)` (and with `cos`, `sin`) over the
//!    real line or, for an even integrand, the half line, by Jordan's
//!    lemma;
//! 3. `x**alpha*log(x)**n*R(x)` over `(0, oo)` by the keyhole contour
//!    around the branch cut of `z**alpha` (`0 < arg z < 2*pi`);
//! 4. rational functions of `sin(x)` and `cos(x)` over `k` periods,
//!    through `z = exp(I*x)` and the residues inside the unit circle, split
//!    into the cases of the sign of a parameter (or into the intervals
//!    between the values where a pole crosses the circle) when the
//!    assumptions leave the place of a pole open.
//!
//! Rational functions with complex numbers for coefficients over a finite
//! range ([`finite_rational_integral`]) are no contour, but have the same
//! poles and principal parts: `x - r` keeps the sign of its imaginary part
//! along the real path when `r` is not real, so the principal logarithm is
//! continuous there and the difference of the two logarithms is the
//! logarithm of the quotient `(b - r)/(a - r)`.
//!
//! Products of oscillatory factors ([`oscillatory_integral`]): `R(x)` times
//! a product of `exp(I*k*x + c)`, `sin(k*x + c)`, `cos(k*x + c)` and their
//! powers is `R(x)*sum_k c_k exp(I*k*x)`; each term is closed in its own half
//! plane by Jordan's lemma (the constant term needs `deg Q >= deg P + 2`).
//! Real poles of `R` at which the whole integrand is regular are passed
//! above, so that every term is an integral along a path clear of its poles:
//! they count for the negative frequencies only. Frequencies of undecided
//! sign give cases.
//!
//! Poles which change half plane with the parameters
//! ([`crossing_poles_integral`]): with the trigonometric and hyperbolic
//! functions of the parameters written through `exp(I*v)`, the denominator
//! splits over `QQ(I)`, the imaginary part of each pole is a positive factor
//! times a real kernel, and each case of the signs of the kernels has its own
//! residues in the upper half plane.
//!
//! Fourier integrals whose poles change half plane
//! ([`crossing_oscillatory_integral`], gaps round, task IC): the two methods
//! combined, `x*sin(a*x)/(x**2 - b**2)` over `(0, oo)` for complex `b` off the
//! real line and real `a`; the isolated values of the parameters (a frequency
//! which makes the integrand vanish, two poles which meet) get cases of their
//! own.
//!
//! The logarithmic family of 3. with an integer power uses the keyhole with
//! `L(z)**(n + 1)` rather than the derivative of the power formula: a
//! triangular system for the integrals `I_j` with `log(x)**j`; and when `x ->
//! 1/x` maps the integrand to minus itself (`R(1/x)/x**2 = +-R(x)`) the
//! integral is `0` wherever it converges.
//!
//! The poles are the roots of the denominators (`roots`, the irrational
//! constants of the coefficients held by placeholders), their place
//! decided exactly for numbers, by `ask` under the assumptions for
//! parameters, or (with the numerical checks on) at a sample of the
//! parameters, the value then verified numerically.

#![allow(clippy::mutable_key_type)]
#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeSet, HashMap};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::integrals::conditions::ConditionalValue;
use crate::numbers::Rat;
use crate::random::PyRandom;

type R = PolyResult<Basic>;
type OptCV = PolyResult<Option<ConditionalValue>>;

/// The trigonometric functions (SymPy's `TrigonometricFunction`).
const TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];

/// The most values of a parameter at which a pole may cross the unit
/// circle for which the cases are written (`_MAX_CROSSINGS`).
const MAX_CROSSINGS: usize = 6;

/// The samples of the parameters at which a value placed by sampling is
/// checked (`_SAMPLES`).
const SAMPLES: usize = 2;

// -- small helpers

pub(crate) fn int(n: i64) -> Basic {
    Basic::int(n)
}
pub(crate) fn oo() -> Basic {
    Basic::atom(Head::Infinity)
}
pub(crate) fn neg_oo() -> Basic {
    Basic::atom(Head::NegativeInfinity)
}
pub(crate) fn i_unit() -> Basic {
    Basic::imaginary_unit()
}
pub(crate) fn pi() -> Basic {
    Basic::pi()
}
pub(crate) fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
pub(crate) fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
pub(crate) fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
pub(crate) fn inverse(a: &Basic) -> R {
    pow(a, &int(-1))
}
pub(crate) fn neg(a: &Basic) -> R {
    mul(&[int(-1), a.clone()])
}
pub(crate) fn sub(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), neg(b)?])
}
pub(crate) fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
pub(crate) fn lt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::lt(a, b)
}
fn ge(a: &Basic, b: &Basic) -> R {
    crate::core::relational::ge(a, b)
}
fn le(a: &Basic, b: &Basic) -> R {
    crate::core::relational::le(a, b)
}
pub(crate) fn eq(a: &Basic, b: &Basic) -> R {
    crate::core::relational::eq(a, b)
}
pub(crate) fn ne(a: &Basic, b: &Basic) -> R {
    crate::core::relational::ne(a, b)
}
pub(crate) fn and_(args: &[Basic]) -> Basic {
    crate::core::logic::and_(args)
}
pub(crate) fn or_(args: &[Basic]) -> Basic {
    crate::core::logic::or_(args)
}
pub(crate) fn true_() -> Basic {
    crate::core::logic::true_()
}
pub(crate) fn is_true(b: &Basic) -> bool {
    *b == true_()
}
pub(crate) fn is_false(b: &Basic) -> bool {
    *b == crate::core::logic::false_()
}
pub(crate) fn reals() -> Basic {
    Basic::atom(Head::Reals)
}
pub(crate) fn element(x: &Basic, domain: &Basic) -> R {
    crate::assumptions::facts::element(x, domain)
}
pub(crate) fn ask(query: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    crate::assumptions::ask::ask(query, assumptions, None)
}
pub(crate) fn has_head(e: &Basic, f: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| f(n.head()))
}
pub(crate) fn has_function(e: &Basic, fs: &[Function]) -> bool {
    has_head(e, &|h| matches!(h, Head::Function(f) if fs.contains(f)))
}
fn has_infinity(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::Infinity | Head::NegativeInfinity))
}
/// Whether `e` contains `nan` or `zoo` (`_is_bad`).
pub(crate) fn is_bad(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::NaN | Head::ComplexInfinity))
}
fn is_application(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(_) | Head::Undefined(_))
}
pub(crate) fn integer_of(e: &Basic) -> Option<i64> {
    let r = e.as_rational()?;
    if !r.is_int() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
pub(crate) fn is_number(e: &Basic) -> bool {
    crate::core::assumptions::is_number(e)
}
pub(crate) fn args_of(e: &Basic, sum: bool) -> Vec<Basic> {
    if (sum && e.is_add()) || (!sum && e.is_mul()) {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(crate) fn budget() -> Option<f64> {
    crate::settings::settings().timeout
}
fn eighth() -> Option<f64> {
    budget().map(|t| t / 8.0)
}
pub(crate) fn within<T>(seconds: Option<f64>, f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    crate::timeout::attempt_within(seconds, f)
}
/// The polynomial errors, `NotImplementedError`, `ValueError` and
/// `TypeError` which the Python code catches; a part of the port which is
/// missing goes through.
fn polynomial_failure(e: &PolyError) -> bool {
    match e {
        PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_) | PolyError::Value(_) | PolyError::Type(_) => true,
        _ => false,
    }
}
pub(crate) fn caught<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if polynomial_failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}
/// A dummy with a name of its own (`_fresh`).
pub(crate) fn fresh(name: &str, real: bool) -> Basic {
    let label: String = format!("{}_", name);
    if real {
        crate::integrals::definite::fresh(&label, &[(Predicate::real, true)])
    } else {
        crate::integrals::definite::fresh(&label, &[])
    }
}
pub(crate) fn dummy(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    crate::core::symbol::Dummy::new(name, assumptions).0
}
pub(crate) fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(data) | Head::Dummy(data, _) => data.name.clone(),
        _ => s.to_string(),
    }
}
/// `e` with the replacements made and the rebuilt nodes evaluated
/// (`_replace`, `_replace_boolean`).
pub(crate) fn replace(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, rule)
}
pub(crate) fn replace1(e: &Basic, old: &Basic, new: &Basic) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(old.clone(), new.clone());
    replace(e, &rule)
}
pub(crate) fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
pub(crate) fn expand_complex(e: &Basic) -> R {
    crate::core::function::expand_with(
        e,
        true,
        crate::core::function::Hints {
            complex: true,
            ..crate::core::function::Hints::DEFAULT
        },
    )
}
pub(crate) fn expand_trig(e: &Basic) -> R {
    crate::core::function::expand_with(
        e,
        true,
        crate::core::function::Hints {
            mul: false,
            multinomial: false,
            power_base: false,
            power_exp: false,
            log: false,
            force: false,
            complex: false,
            trig: true,
            func: false,
        },
    )
}
pub(crate) fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn simplify(e: &Basic) -> R {
    crate::simplify::simplify::simplify(e, &crate::simplify::simplify::Options::default())
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
pub(crate) fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::derivative(e, x)
}
fn rewrite_to(e: &Basic, target: &str) -> R {
    crate::core::rewriting::rewrite(e, &[], target, &crate::core::rewriting::RewriteHints::default())
}
fn size(e: &Basic) -> PolyResult<i64> {
    crate::core::function::count_ops(e)
}
fn atoms_pow(e: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|n: &Basic| n.is_pow()))
}
fn without(mut s: BTreeSet<Basic>, x: &Basic) -> BTreeSet<Basic> {
    s.remove(x);
    s
}

/// The symbols among `symbols`, sorted by name and by the order of
/// creation of the dummies of one name (`_sorted_symbols`).
pub(crate) fn sorted_symbols(symbols: &BTreeSet<Basic>) -> Vec<Basic> {
    let mut found: Vec<(String, i64, Basic)> = Vec::new();
    for s in symbols {
        match s.head() {
            Head::Symbol(data) => found.push((data.name.clone(), -1, s.clone())),
            Head::Dummy(data, index) => found.push((data.name.clone(), *index as i64, s.clone())),
            _ => {}
        }
    }
    found.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
    found.into_iter().map(|(_, _, s)| s).collect()
}

// ---------------------------------------------------------------------------
// Polynomials with irrational constants in their coefficients

/// The irrational constants of expressions replaced by dummies, so that
/// the typed polynomials take them as parameters (`_Placeholders`).
pub(crate) struct Placeholders {
    variable: Basic,
    gaussian: bool,
    forward: HashMap<Basic, Basic>,
    back: HashMap<Basic, Basic>,
}

impl Placeholders {
    pub(crate) fn new(variable: &Basic, gaussian: bool) -> Placeholders {
        Placeholders {
            variable: variable.clone(),
            gaussian,
            forward: HashMap::new(),
            back: HashMap::new(),
        }
    }

    pub(crate) fn hide(&mut self, e: &Basic) -> R {
        if e.as_rational().is_some() || e.is_symbol() {
            return Ok(e.clone());
        }
        if self.gaussian && *e == i_unit() {
            return Ok(e.clone());
        }
        if e.is_add() {
            let mut parts: Vec<Basic> = Vec::new();
            for a in e.args() {
                parts.push(self.hide(a)?);
            }
            return add(&parts);
        }
        if e.is_mul() {
            let mut parts: Vec<Basic> = Vec::new();
            for a in e.args() {
                parts.push(self.hide(a)?);
            }
            return mul(&parts);
        }
        if e.is_pow() && integer_of(&e.args()[1]).is_some() {
            let base: Basic = self.hide(&e.args()[0])?;
            return pow(&base, &e.args()[1]);
        }
        if e.has(&self.variable) {
            return Ok(e.clone());
        }
        if e.is_pow() {
            if let Some(r) = e.args()[1].as_rational() {
                let p = crate::numbers::numer(r);
                if p != crate::numbers::Int::from(1) {
                    // a**(p/q) is (a**(1/q))**p, as SymPy's generators are
                    let q = crate::numbers::denom(r);
                    let root: Basic = pow(&e.args()[0], &Basic::rational(crate::numbers::Int::from(1), q)?)?;
                    let held: Basic = self.placeholder(&root);
                    return pow(&held, &Basic::rational(p, crate::numbers::Int::from(1))?);
                }
            }
        }
        if e.is_function(Function::Exp) {
            // exp(k*t) is exp(t)**k for an integer k
            let (coefficient, rest) = crate::core::expr::as_coeff_mul(&e.args()[0]);
            if let Some(k) = integer_of(&coefficient) {
                if k != 0 && k != 1 {
                    let base: Basic = crate::functions::elementary::exponential::exp(&rest)?;
                    let held: Basic = self.placeholder(&base);
                    return pow(&held, &coefficient);
                }
            }
        }
        Ok(self.placeholder(e))
    }

    fn placeholder(&mut self, e: &Basic) -> Basic {
        if let Some(found) = self.forward.get(e) {
            return found.clone();
        }
        let found: Basic = fresh("c", false);
        self.forward.insert(e.clone(), found.clone());
        self.back.insert(found.clone(), e.clone());
        found
    }

    pub(crate) fn restore(&self, e: &Basic) -> R {
        replace(e, &self.back)
    }

    /// The constant which the symbol `g` holds, `g` itself when it holds
    /// none (`hidden.back.get(g, g)`).
    pub(crate) fn original(&self, g: &Basic) -> Basic {
        self.back.get(g).unwrap_or(g).clone()
    }
}

/// The coefficients of the polynomial `e` in `s` by degree, the zero ones
/// left out; `None` when `e` is not a polynomial in `s` (`_coefficients`).
pub(crate) fn coefficients(e: &Basic, s: &Basic) -> PolyResult<Option<Vec<(usize, Basic)>>> {
    let mut collected: Vec<(usize, Vec<Basic>)> = Vec::new();
    for term in args_of(&expand(e)?, true) {
        if term == Basic::zero() {
            continue;
        }
        let (coefficient, power) = crate::core::expr::as_independent(&term, s, false)?;
        let degree: usize = if power == Basic::one() {
            0
        } else if power == *s {
            1
        } else if power.is_pow() && power.args()[0] == *s && integer_of(&power.args()[1]).is_some_and(|k| k > 0) {
            integer_of(&power.args()[1]).unwrap_or(0) as usize
        } else {
            return Ok(None);
        };
        match collected.iter_mut().find(|(d, _)| *d == degree) {
            Some((_, parts)) => parts.push(coefficient),
            None => collected.push((degree, vec![coefficient])),
        }
    }
    let mut result: Vec<(usize, Basic)> = Vec::new();
    for (degree, parts) in collected {
        let total: Basic = add(&parts)?;
        if total != Basic::zero() {
            result.push((degree, total));
        }
    }
    Ok(Some(result))
}

/// A polynomial in `x` with coefficients free of `x`, dense, the highest
/// degree first and no leading zero (`_Polynomial`).
#[derive(Clone, Debug)]
pub struct Polynomial {
    pub coefficients: Vec<Basic>,
    pub x: Basic,
}

impl Polynomial {
    pub fn new(coefficients: Vec<Basic>, x: &Basic) -> Polynomial {
        let start: usize = coefficients
            .iter()
            .position(|c| *c != Basic::zero())
            .unwrap_or(coefficients.len());
        Polynomial {
            coefficients: coefficients[start..].to_vec(),
            x: x.clone(),
        }
    }

    /// The polynomial of an expression polynomial in `x` (`from_expr`).
    pub fn from_expr(e: &Basic, x: &Basic) -> PolyResult<Option<Polynomial>> {
        let Some(found) = coefficients(e, x)? else {
            return Ok(None);
        };
        if found.iter().any(|(_, c)| c.has(x)) {
            return Ok(None);
        }
        let Some(top) = found.iter().map(|(d, _)| *d).max() else {
            return Ok(Some(Polynomial::new(Vec::new(), x)));
        };
        let mut dense: Vec<Basic> = Vec::new();
        for d in (0..=top).rev() {
            dense.push(
                found
                    .iter()
                    .find(|(k, _)| *k == d)
                    .map(|(_, c)| c.clone())
                    .unwrap_or_else(Basic::zero),
            );
        }
        Ok(Some(Polynomial::new(dense, x)))
    }

    pub fn degree(&self) -> i64 {
        self.coefficients.len() as i64 - 1
    }

    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// The nonzero coefficients.
    pub fn coeffs(&self) -> Vec<Basic> {
        self.coefficients
            .iter()
            .filter(|c| **c != Basic::zero())
            .cloned()
            .collect()
    }

    pub fn as_expr(&self) -> R {
        let n: i64 = self.degree();
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in self.coefficients.iter().enumerate() {
            terms.push(mul(&[c.clone(), pow(&self.x, &int(n - i as i64))?])?);
        }
        add(&terms)
    }

    pub fn diff(&self) -> PolyResult<Polynomial> {
        let n: i64 = self.degree();
        let mut out: Vec<Basic> = Vec::new();
        for (i, c) in self
            .coefficients
            .iter()
            .take(self.coefficients.len().saturating_sub(1))
            .enumerate()
        {
            out.push(mul(&[int(n - i as i64), c.clone()])?);
        }
        Ok(Polynomial::new(out, &self.x))
    }

    /// The value at `value` (Horner's scheme).
    pub fn eval(&self, value: &Basic) -> R {
        let mut total: Basic = Basic::zero();
        for c in &self.coefficients {
            total = add(&[mul(&[total, value.clone()])?, c.clone()])?;
        }
        Ok(total)
    }

    /// The polynomial multiplied by `x**k`.
    pub fn times_power(&self, k: usize) -> Polynomial {
        let mut c: Vec<Basic> = self.coefficients.clone();
        c.extend(std::iter::repeat(Basic::zero()).take(k));
        Polynomial::new(c, &self.x)
    }

    /// The quotient by `(x - point)**m` by synthetic division for a root
    /// of multiplicity at least `m` (`quotient_by_root`).
    pub fn quotient_by_root(&self, point: &Basic, m: usize) -> PolyResult<Polynomial> {
        let mut current: Vec<Basic> = self.coefficients.clone();
        for _ in 0..m {
            let mut quotient: Vec<Basic> = Vec::new();
            let mut carry: Basic = Basic::zero();
            for c in current.iter().take(current.len().saturating_sub(1)) {
                carry = expand(&add(&[c.clone(), mul(&[point.clone(), carry])?])?)?;
                quotient.push(carry.clone());
            }
            current = quotient;
        }
        Ok(Polynomial::new(current, &self.x))
    }

    /// The typed `Poly` of the polynomial with its placeholders
    /// (`to_poly`); `None` when it does not take it.
    fn to_poly(&self) -> PolyResult<Option<(crate::polys::polytools::Poly, Placeholders)>> {
        let mut hidden: Placeholders = Placeholders::new(&self.x, false);
        let mut e: Basic = hidden.hide(&self.as_expr()?)?;
        if atoms_pow(&e)
            .iter()
            .any(|p| is(&p.args()[1], Predicate::negative) == Some(true))
        {
            // the negative powers of the placeholders cleared: a constant
            // factor, which leaves the roots alone
            e = numer_denom(&cancel(&e)?)?.0;
        }
        Ok(caught(crate::polys::polytools::Poly::new(&e, std::slice::from_ref(&self.x)))?.map(|p| (p, hidden)))
    }
}

/// A rational function `numerator/denominator` of `x` (`_Fraction`).
#[derive(Clone, Debug)]
pub struct Fraction {
    pub numerator: Polynomial,
    pub denominator: Polynomial,
    pub x: Basic,
}

impl Fraction {
    pub fn as_expr(&self) -> R {
        mul(&[self.numerator.as_expr()?, inverse(&self.denominator.as_expr()?)?])
    }

    /// `deg Q - deg P`.
    pub fn excess(&self) -> i64 {
        self.denominator.degree() - self.numerator.degree()
    }
}

/// `f` as a quotient of polynomials in `x` with coefficients free of `x`
/// and the common factors cancelled (`rational_function`).
pub fn rational_function(f: &Basic, x: &Basic) -> PolyResult<Option<Fraction>> {
    if !f.has(x) {
        return Ok(None);
    }
    if crate::core::expr::polynomial_like(f, std::slice::from_ref(x), crate::core::expr::PolynomialKind::Rational)
        != Some(true)
    {
        return Ok(None);
    }
    let mut hidden: Placeholders = Placeholders::new(x, true);
    let h: Basic = hidden.hide(f)?;
    let Some(reduced) = within(budget(), || cancel(&h))? else {
        return Ok(None);
    };
    let (numerator, denominator) = numer_denom(&reduced)?;
    let (Some(p), Some(q)) = (
        Polynomial::from_expr(&numerator, x)?,
        Polynomial::from_expr(&denominator, x)?,
    ) else {
        return Ok(None);
    };
    let mut pc: Vec<Basic> = Vec::new();
    for c in &p.coefficients {
        pc.push(hidden.restore(c)?);
    }
    let mut qc: Vec<Basic> = Vec::new();
    for c in &q.coefficients {
        qc.push(hidden.restore(c)?);
    }
    if pc.iter().chain(qc.iter()).any(|c| c.has(x)) {
        return Ok(None);
    }
    let p: Polynomial = Polynomial::new(pc, x);
    let q: Polynomial = Polynomial::new(qc, x);
    if q.is_zero() {
        return Ok(None);
    }
    Ok(Some(Fraction {
        numerator: p,
        denominator: q,
        x: x.clone(),
    }))
}

/// A pole with its multiplicity; `numeric` for a root of a numerical
/// polynomial found as a `CRootOf` (`_Pole`).
#[derive(Clone, Debug)]
pub struct Pole {
    pub point: Basic,
    pub multiplicity: usize,
    pub numeric: bool,
}

fn pole(point: Basic, multiplicity: usize, numeric: bool) -> Pole {
    Pole {
        point,
        multiplicity,
        numeric,
    }
}

/// `q` split into its factors over `ZZ_I` when `I` is among its
/// coefficients (`_gaussian_factors`).
fn gaussian_factors(q: &Polynomial) -> PolyResult<Vec<(Polynomial, usize)>> {
    let whole = || vec![(q.clone(), 1usize)];
    if !q.coefficients.iter().any(|c| c.has(&i_unit())) {
        return Ok(whole());
    }
    let e: Basic = q.as_expr()?;
    let Some(factored) = within(budget(), || crate::polys::polytools::factor(&e, &[], false, true))? else {
        return Ok(whole());
    };
    let mut result: Vec<(Polynomial, usize)> = Vec::new();
    for part in args_of(&factored, false) {
        let (mut base, mut multiplicity) = (part.clone(), 1usize);
        if part.is_pow() {
            if let Some(k) = integer_of(&part.args()[1]).filter(|k| *k > 0) {
                base = part.args()[0].clone();
                multiplicity = k as usize;
            }
        }
        if !base.has(&q.x) {
            continue;
        }
        let Some(p) = Polynomial::from_expr(&base, &q.x)? else {
            return Ok(whole());
        };
        result.push((p, multiplicity));
    }
    if result.iter().map(|(p, m)| p.degree() * *m as i64).sum::<i64>() != q.degree() {
        return Ok(whole());
    }
    Ok(result)
}

/// The roots of `q` with multiplicities by `roots` (`_roots_in_radicals`);
/// `None` when the polynomials do not take `q`.
fn roots_in_radicals(q: &Polynomial) -> PolyResult<Option<Vec<(Basic, usize)>>> {
    let mut result: Vec<(Basic, usize)> = Vec::new();
    for (part, multiplicity) in gaussian_factors(q)? {
        let Some((poly, hidden)) = part.to_poly()? else {
            return Ok(None);
        };
        let e: Basic = poly.as_expr()?;
        let Some(found) = caught(crate::polys::polyroots::roots(
            &e,
            std::slice::from_ref(&q.x),
            true,
            true,
            None,
        ))?
        else {
            return Ok(None);
        };
        for (r, m) in found.iter() {
            let point: Basic = hidden.restore(r)?;
            match result.iter_mut().find(|(p, _)| *p == point) {
                Some((_, k)) => *k += m * multiplicity,
                None => result.push((point, m * multiplicity)),
            }
        }
    }
    Ok(Some(result))
}

/// Whether a root in radicals is too large to work with (`_unwieldy`).
fn unwieldy(root: &Basic) -> PolyResult<bool> {
    Ok(size(root)? > 60)
}

/// The roots of `q` with multiplicities, or `None` when they cannot all
/// be found (`poles`).
pub fn poles(q: &Polynomial) -> PolyResult<Option<Vec<Pole>>> {
    if q.degree() <= 0 {
        return Ok(Some(Vec::new()));
    }
    let parametric: bool = q.coeffs().iter().any(|c| !c.free_symbols().is_empty());
    let found: Option<Vec<(Basic, usize)>> = within(budget(), || roots_in_radicals(q))?.flatten();
    if let Some(found) = &found {
        if found.iter().map(|(_, m)| *m as i64).sum::<i64>() == q.degree() {
            let mut wieldy: bool = true;
            if !parametric {
                for (r, _) in found {
                    if unwieldy(r)? {
                        wieldy = false;
                        break;
                    }
                }
            }
            if wieldy {
                return Ok(Some(found.iter().map(|(r, m)| pole(r.clone(), *m, false)).collect()));
            }
        }
    }
    if parametric {
        return Ok(None);
    }
    if !q.coefficients.iter().all(|c| c.as_rational().is_some()) {
        return algebraic_poles(q);
    }
    let Some(poly) = caught(crate::polys::polytools::Poly::new(
        &q.as_expr()?,
        std::slice::from_ref(&q.x),
    ))?
    else {
        return Ok(None);
    };
    let Some((_, factors)) = caught(poly.factor_list())? else {
        return Ok(None);
    };
    let mut result: Vec<Pole> = Vec::new();
    for (g, e) in factors {
        let degree: i64 = g.degree(0)?;
        if degree <= 0 {
            continue;
        }
        if degree <= 2 {
            let Some(low) = roots_in_radicals(&Polynomial::new(g.all_coeffs()?, &q.x))? else {
                return Ok(None);
            };
            result.extend(low.into_iter().map(|(r, m)| pole(r, m * e, false)));
            continue;
        }
        let Some(found_roots) = irreducible_roots(&g, &q.x)? else {
            return Ok(None);
        };
        result.extend(found_roots.into_iter().map(|r| pole(r, e, true)));
    }
    if result.iter().map(|p| p.multiplicity as i64).sum::<i64>() != q.degree() {
        return Ok(None);
    }
    Ok(Some(result))
}

/// The roots of the irreducible `g` with rational coefficients (the
/// `CRootOf`, radicals for a binomial), `None` when they are not found
/// within the budget (`_complex_roots`).
fn irreducible_roots(g: &crate::polys::polytools::Poly, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let e: Basic = g.as_expr()?;
    within(budget(), || crate::polys::complexrootof::all_roots(&e, Some(x), true))
}

/// The degree of the norm of a polynomial with algebraic coefficients
/// beyond which its roots are not looked for (`_MAX_NORM_DEGREE`).
const MAX_NORM_DEGREE: i64 = 32;

/// The roots of `q` whose coefficients are polynomials with rational
/// coefficients in `I` and in roots `b**(p/k)` of positive rational
/// numbers, as `CRootOf` of the irreducible factors of its norm over the
/// rationals (the resultants with `y**k - b**p` for each root `y`, a
/// multiple of `q`), each kept where `q` vanishes at it, with the
/// multiplicity the number of the derivatives of `q` which vanish there by
/// the same test, at most the exponent of the factor in the norm; `None`
/// when the multiplicities of the roots kept do not add up to the degree
/// of `q`, or the norm is too large (the bugs: `x/(x**4 + sqrt(2)*x + 3)`
/// over `(-oo, oo)`, whose roots in radicals are unwieldy, stayed
/// unevaluated; so did `1/((x**2 + sqrt(2)*x + 3)**2*(x**4 + sqrt(2)*x +
/// 3))`, whose double roots were refused) (`_algebraic_poles`).
pub fn algebraic_poles(q: &Polynomial) -> PolyResult<Option<Vec<Pole>>> {
    use crate::polys::polytools::Poly;
    let x: &Basic = &q.x;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    let mut ys: Vec<Basic> = Vec::new();
    let mut minimal: Vec<Basic> = Vec::new();
    for c in &q.coefficients {
        for node in atoms_pow(c) {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            let Some(exponent) = exponent.as_rational().filter(|r| !r.is_int()) else {
                continue;
            };
            if base.as_rational().is_none() || is(base, Predicate::positive) != Some(true) {
                return Ok(None);
            }
            if rule.contains_key(&node) {
                continue;
            }
            let y: Basic = fresh("y", false);
            let k: Basic = Basic::integer(crate::numbers::denom(exponent));
            let p: Basic = Basic::integer(crate::numbers::numer(exponent));
            minimal.push(sub(&pow(&y, &k)?, &pow(base, &p)?)?);
            rule.insert(node.clone(), y.clone());
            ys.push(y);
        }
    }
    // the imaginary unit as a root of y**2 + 1 (the roots of x**3 + x + I in radicals are nested cube roots of
    // complex numbers)
    if q.coefficients.iter().any(|c| c.has(&i_unit())) {
        let unit: Basic = fresh("y", false);
        rule.insert(i_unit(), unit.clone());
        minimal.push(add(&[pow(&unit, &int(2))?, Basic::one()])?);
        ys.push(unit);
    }
    if ys.is_empty() {
        return Ok(None);
    }
    let mut norm: Basic = replace(&q.as_expr()?, &rule)?;
    if norm.free_symbols().iter().any(|s| s != x && !ys.contains(s)) {
        return Ok(None);
    }
    let mut factors_of_norm = || -> PolyResult<Option<Vec<(Poly, usize)>>> {
        for (y, relation) in ys.iter().zip(&minimal) {
            let mut gens: Vec<Basic> = vec![y.clone(), x.clone()];
            gens.extend(ys.iter().filter(|v| *v != y).cloned());
            norm = crate::polys::polytools::resultant_expr(&norm, relation, &gens)?;
        }
        if norm.free_symbols().iter().any(|s| s != x) {
            return Ok(None);
        }
        let polynomial: Poly = Poly::new(&norm, std::slice::from_ref(x))?;
        let degree: i64 = polynomial.degree(0)?;
        if !(1..=MAX_NORM_DEGREE).contains(&degree) {
            return Ok(None);
        }
        Ok(Some(polynomial.factor_list()?.1))
    };
    let factors: Vec<(Poly, usize)> = match factors_of_norm() {
        Ok(Some(factors)) => factors,
        Ok(None) | Err(PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) if polynomial_failure(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut derivatives: Vec<Polynomial> = vec![q.clone()];
    while derivatives[derivatives.len() - 1].degree() > 0 {
        let next: Polynomial = derivatives[derivatives.len() - 1].diff()?;
        derivatives.push(next);
    }
    let mut result: Vec<Pole> = Vec::new();
    for (g, power) in factors {
        if g.degree(0)? <= 0 {
            continue;
        }
        let Some(found_roots) = irreducible_roots(&g, x)? else {
            return Ok(None);
        };
        for r in found_roots {
            let mut multiplicity: usize = 0;
            for derivative in derivatives.iter().take(power + 1) {
                match vanishes_at(derivative, &r)? {
                    None => return Ok(None),
                    Some(false) => break,
                    Some(true) => multiplicity += 1,
                }
            }
            if multiplicity > power {
                return Ok(None);
            }
            if multiplicity > 0 {
                result.push(pole(r, multiplicity, true));
            }
        }
    }
    if result.iter().map(|p| p.multiplicity as i64).sum::<i64>() != q.degree() {
        return Ok(None);
    }
    Ok(Some(result))
}

/// Whether `q` vanishes at the algebraic number `r`: at 60 digits, a value
/// below `1e-40` of the size of the terms is zero, one above `1e-20` is
/// not, one between decides nothing (`None`) (`_vanishes_at`).
fn vanishes_at(q: &Polynomial, r: &Basic) -> PolyResult<Option<bool>> {
    let abs_ = crate::functions::elementary::complexes::abs_;
    let prec: usize = crate::numeric::dps_to_prec(60);
    let at: Basic = replace1(&q.as_expr()?, &q.x, r)?;
    let sizes: Vec<Basic> = q.coefficients.iter().map(abs_).collect::<PolyResult<_>>()?;
    let growth: Basic = pow(&add(&[Basic::one(), abs_(r)?])?, &int(q.degree()))?;
    let terms: Basic = mul(&[add(&sizes)?, growth])?;
    let modulus = |e: &Basic| -> Option<f64> {
        let (a, b) = crate::core::evalf::parts(&crate::core::evalf::numeric_value(e, prec)?);
        Some(a.to_f64().value().hypot(b.to_f64().value()))
    };
    let (Some(value), Some(scale)) = (modulus(&at), modulus(&terms)) else {
        return Ok(None);
    };
    Ok(if value < 1e-40 * scale {
        Some(true)
    } else if value < 1e-20 * scale {
        None
    } else {
        Some(false)
    })
}

// ---------------------------------------------------------------------------
// Deciding where a pole lies

/// Answers questions about a pole: exactly, under the assumptions, or
/// (with the numerical checks on) at a sample of the parameters
/// (`_Locator`).
pub(crate) struct Locator {
    assumptions: Vec<Basic>,
    sampled: bool,
    sample: Option<Vec<(Basic, Basic)>>,
    no_sample: bool,
    slow: bool,
}

impl Locator {
    pub(crate) fn new(assumptions: &[Basic]) -> Locator {
        Locator {
            assumptions: assumptions.to_vec(),
            sampled: false,
            sample: None,
            no_sample: false,
            slow: false,
        }
    }

    pub(crate) fn decide(&mut self, query: &Basic) -> PolyResult<Option<bool>> {
        if is_true(query) {
            return Ok(Some(true));
        }
        if is_false(query) {
            return Ok(Some(false));
        }
        if query.free_symbols().is_empty() {
            if let Some(verdict) = numerically(query)? {
                return Ok(Some(verdict));
            }
        }
        let checks: bool = crate::settings::settings().numerical_checks;
        if checks && has_radicals(query) {
            if let Some(verdict) = self.at_sample(query)? {
                return Ok(Some(verdict));
            }
        }
        if self.slow {
            return Ok(None);
        }
        let assumptions: Vec<Basic> = self.assumptions.clone();
        let Some(verdict) = within(budget(), || ask(query, &assumptions))? else {
            self.slow = true;
            return Ok(None);
        };
        if verdict.is_some() {
            return Ok(verdict);
        }
        if !checks {
            return Ok(None);
        }
        self.at_sample(query)
    }

    fn at_sample(&mut self, q: &Basic) -> PolyResult<Option<bool>> {
        let Some(sample) = self.sample_of(&sorted_symbols(&q.free_symbols()))? else {
            return Ok(None);
        };
        let rule: HashMap<Basic, Basic> = sample.into_iter().collect();
        let at: Basic = replace(q, &rule)?;
        if is_true(&at) {
            self.sampled = true;
            return Ok(Some(true));
        }
        if is_false(&at) {
            self.sampled = true;
            return Ok(Some(false));
        }
        let verdict: Option<bool> = ask(&at, &[])?;
        if verdict.is_some() {
            self.sampled = true;
        }
        Ok(verdict)
    }

    /// A point of the parameter space satisfying the assumptions
    /// (`sample`).
    fn sample_of(&mut self, symbols: &[Basic]) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
        if self.no_sample {
            return Ok(None);
        }
        if let Some(found) = &self.sample {
            if symbols.iter().all(|s| found.iter().any(|(k, _)| k == s)) {
                return Ok(Some(found.clone()));
            }
        }
        let facts = crate::assumptions::facts::Facts::new(&self.assumptions, None, symbols)?;
        let mut all: BTreeSet<Basic> = symbols.iter().cloned().collect();
        all.extend(facts.formula.free_symbols());
        let wanted: Vec<Basic> = sorted_symbols(&all);
        let names: Vec<String> = wanted.iter().map(symbol_name).collect();
        let distinct: bool = names.iter().collect::<BTreeSet<_>>().len() == names.len();
        let mut plain: HashMap<Basic, Basic> = HashMap::new();
        for (s, name) in wanted.iter().zip(&names) {
            plain.insert(s.clone(), if distinct { dummy(name, &[]) } else { fresh(name, false) });
        }
        let mut items: Vec<Basic> = vec![replace(&facts.formula, &plain)?];
        for s in &wanted {
            let p: &Basic = &plain[s];
            if is(s, Predicate::positive) == Some(true) {
                items.push(gt(p, &Basic::zero())?);
            } else if is(s, Predicate::negative) == Some(true) {
                items.push(lt(p, &Basic::zero())?);
            } else if is(s, Predicate::nonnegative) == Some(true) {
                items.push(ge(p, &Basic::zero())?);
            } else if is(s, Predicate::nonzero) == Some(true) {
                items.push(ne(p, &Basic::zero())?);
            }
        }
        let formula: Basic = and_(&items);
        if is_true(&formula) {
            // nothing constrains the parameters: a sample says nothing
            self.no_sample = true;
            return Ok(None);
        }
        let variables: Vec<Basic> = wanted.iter().map(|s| plain[s].clone()).collect();
        let witnesses = crate::assumptions::sat::find_instance(&formula, &variables, Some(&reals()), &[], 1)?;
        let Some(first) = witnesses.and_then(|w| w.into_iter().next()) else {
            // irrational bounds (c > sqrt(3), an interval between two
            // crossings) are beyond the solver: the sampler of the checks
            // shrinks the region to rational bounds
            let mut rng = crate::random::PyRandom::from_int(&crate::numbers::Int::from(0));
            let shrunk = crate::integrals::conditions::sample_values(&wanted, &self.assumptions, &mut rng)?;
            let Some(shrunk) = shrunk else {
                self.no_sample = true;
                return Ok(None);
            };
            self.sample = Some(shrunk.clone());
            return Ok(Some(shrunk));
        };
        let mut sample: Vec<(Basic, Basic)> = Vec::new();
        for s in &wanted {
            let value: Basic = first
                .iter()
                .find(|(k, _)| *k == plain[s])
                .map(|(_, v)| v.clone())
                .unwrap_or(Basic::rational(3.into(), 2.into())?);
            sample.push((s.clone(), value));
        }
        self.sample = Some(sample.clone());
        Ok(Some(sample))
    }

    /// The sign of the imaginary part of a pole: `1`, `-1`, `0` (real) or
    /// `None` (`imaginary_sign`).
    pub(crate) fn imaginary_sign(&mut self, p: &Pole) -> PolyResult<Option<i32>> {
        let point: &Basic = &p.point;
        if p.numeric {
            if is(point, Predicate::extended_real) == Some(true) {
                return Ok(Some(0));
            }
            let Some(value) = crate::core::evalf::numeric_value(point, 100) else {
                return Ok(None);
            };
            let (_, imaginary) = crate::core::evalf::parts(&value);
            return Ok(Some(if imaginary > crate::core::evalf::Real::ZERO {
                1
            } else {
                -1
            }));
        }
        let imaginary: Basic = crate::functions::elementary::complexes::im(point)?;
        if self.decide(&gt(&imaginary, &Basic::zero())?)? == Some(true) {
            return Ok(Some(1));
        }
        if self.decide(&lt(&imaginary, &Basic::zero())?)? == Some(true) {
            return Ok(Some(-1));
        }
        if self.decide(&element(point, &reals())?)? == Some(true) {
            return Ok(Some(0));
        }
        Ok(None)
    }

    /// Whether `|point| < 1`; `None` on the circle or undecided
    /// (`inside_unit_circle`).
    fn inside_unit_circle(&mut self, p: &Pole) -> PolyResult<Option<bool>> {
        let point: &Basic = &p.point;
        if p.numeric || point.free_symbols().is_empty() {
            let Some(value) = crate::numeric::reliable_value(point, 30, &[]) else {
                return Ok(None);
            };
            let (a, b) = crate::core::evalf::parts(&value);
            let a = a.with_precision(120).value();
            let b = b.with_precision(120).value();
            let modulus = (&a * &a + &b * &b).sqrt();
            let distance: f64 = (modulus - crate::core::evalf::Real::ONE).to_f64().value();
            if distance.abs() < 1e-20 {
                return Ok(None);
            }
            return Ok(Some(distance < 0.0));
        }
        let modulus: Basic = crate::functions::elementary::complexes::abs_(point)?;
        match self.decide(&lt(&modulus, &Basic::one())?)? {
            Some(true) => return Ok(Some(true)),
            Some(false) => {
                return Ok(if self.decide(&gt(&modulus, &Basic::one())?)? == Some(true) {
                    Some(false)
                } else {
                    None
                })
            }
            None => {}
        }
        if self.decide(&element(point, &reals())?)? == Some(true) {
            let square: Basic = pow(point, &int(2))?;
            if self.decide(&lt(&square, &Basic::one())?)? == Some(true) {
                return Ok(Some(true));
            }
            if self.decide(&gt(&square, &Basic::one())?)? == Some(true) {
                return Ok(Some(false));
            }
        }
        Ok(None)
    }
}

/// A relation between numbers decided by evaluation; an equality is never
/// confirmed this way, only refuted (`_numerically`).
pub(crate) fn numerically(q: &Basic) -> PolyResult<Option<bool>> {
    let Head::Relational(op) = q.head() else {
        return Ok(None);
    };
    let (lhs, rhs) = (&q.args()[0], &q.args()[1]);
    let difference: Basic = sub(lhs, rhs)?;
    let Some(value) = crate::numeric::reliable_value(&difference, 50, &[]) else {
        return Ok(None);
    };
    let (real, imaginary) = crate::core::evalf::parts(&value);
    if !imaginary.repr().significand().is_zero() {
        return Ok(None);
    }
    let r: f64 = real.to_f64().value();
    if r.abs() < 1e-40 {
        return Ok(None);
    }
    let positive: bool = r > 0.0;
    Ok(match op {
        RelOp::Gt | RelOp::Ge => Some(positive),
        RelOp::Lt | RelOp::Le => Some(!positive),
        RelOp::Eq => Some(false),
        RelOp::Ne => Some(true),
    })
}

/// Whether the question involves non-polynomial functions of the
/// parameters (`_has_radicals`).
fn has_radicals(q: &Basic) -> bool {
    if atoms_pow(q).iter().any(|n| integer_of(&n.args()[1]).is_none()) {
        return true;
    }
    !q.atoms(Some(&is_application)).is_empty()
}

// ---------------------------------------------------------------------------
// Residues

/// `dh/dx`, the symbol `branch` standing for `log(x)` (`_derivative`).
fn derivative(h: &Basic, x: &Basic, branch: Option<&Basic>) -> R {
    let mut found: Basic = diff(h, x)?;
    if let Some(b) = branch {
        if h.has(b) {
            found = add(&[found, mul(&[diff(h, b)?, inverse(x)?])?])?;
        }
    }
    Ok(found)
}

/// The residue of `fraction(z)*factor(z)` at the pole, `factor`
/// holomorphic there (`_residue`).
pub(crate) fn residue(
    fraction: &Fraction,
    p: &Pole,
    factor: &Basic,
    z: &Basic,
    branch: Option<&Basic>,
) -> PolyResult<Option<Basic>> {
    let x: &Basic = &fraction.x;
    let point: &Basic = &p.point;
    let g: Basic = replace1(factor, z, x)?;
    if p.multiplicity == 1 {
        let slope: Basic = fraction.denominator.diff()?.eval(point)?;
        let at: Basic = replace1(&g, x, point)?;
        return Ok(Some(mul(&[fraction.numerator.eval(point)?, at, inverse(&slope)?])?));
    }
    let m: usize = p.multiplicity;
    let quotient: Polynomial = fraction.denominator.quotient_by_root(point, m)?;
    let mut h: Basic = mul(&[fraction.numerator.as_expr()?, inverse(&quotient.as_expr()?)?, g])?;
    for _ in 0..m - 1 {
        h = derivative(&h, x, branch)?;
    }
    let scale: Basic = inverse(&crate::functions::combinatorial::factorials::factorial(&int(
        m as i64 - 1
    ))?)?;
    let mut value: Basic = mul(&[replace1(&h, x, point)?, scale.clone()])?;
    if is_bad(&value) {
        let found: Option<Basic> = within(budget(), || crate::core::limits::limit(&h, x, point, "+"))?;
        let Some(found) = found else {
            return Ok(None);
        };
        if matches!(found.head(), Head::Limit) || is_bad(&found) || has_infinity(&found) {
            return Ok(None);
        }
        value = mul(&[found, scale])?;
    }
    Ok(Some(value))
}

/// `log|point| + I*theta` with `0 < theta < 2*pi` (`_branch_log`).
pub(crate) fn branch_log(point: &Basic, imaginary_sign: i32) -> R {
    use crate::functions::elementary::exponential::log;
    if imaginary_sign == 0 {
        return add(&[log(&neg(point)?)?, mul(&[i_unit(), pi()])?]);
    }
    let mut theta: Basic = crate::functions::elementary::argument::arg(point)?;
    if imaginary_sign < 0 {
        theta = add(&[theta, mul(&[int(2), pi()])?])?;
    }
    add(&[
        log(&crate::functions::elementary::complexes::abs_(point)?)?,
        mul(&[i_unit(), theta])?,
    ])
}

fn known_real(s: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    Ok(is(s, Predicate::extended_real) == Some(true) || ask(&element(s, &reals())?, assumptions)? == Some(true))
}

/// The value simplified, with the imaginary parts which cancel for real
/// parameters removed, each simplification under an eighth of the time
/// limit (`_tidy`).
pub(crate) fn tidy(value: &Basic, assumptions: &[Basic]) -> R {
    let mut result: Basic = value.clone();
    let parameters: Vec<Basic> = sorted_symbols(&result.free_symbols());
    let mut reals_rule: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for s in &parameters {
        if known_real(s, assumptions)? {
            let d: Basic = fresh(&symbol_name(s), true);
            reals_rule.insert(s.clone(), d.clone());
            back.insert(d, s.clone());
        }
    }
    let unit: Basic = i_unit();
    if !reals_rule.is_empty() && result.has(&unit) {
        let replaced: Basic = replace(&result, &reals_rule)?;
        if let Some(expanded) = within(eighth(), || expand_complex(&replaced))? {
            if !expanded.has(&unit) {
                result = replace(&expanded, &back)?;
            }
        }
    }
    let current: Basic = result.clone();
    if let Some(simpler) = within(eighth(), || simplify(&cancel(&current)?))? {
        if size(&simpler)? <= size(&result)? {
            result = simpler;
        }
    }
    if result.has(&unit) {
        // the half-integer powers of a base negative under the assumptions
        // written through the positive one
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        for node in atoms_pow(&result) {
            let (base, exponent) = (&node.args()[0], &node.args()[1]);
            let Some(r) = exponent.as_rational() else {
                continue;
            };
            if crate::numbers::denom(r) == crate::numbers::Int::from(2)
                && !base.free_symbols().is_empty()
                && ask(&lt(base, &Basic::zero())?, assumptions)? == Some(true)
            {
                let p: Basic = Basic::rational(crate::numbers::numer(r), crate::numbers::Int::from(1))?;
                rule.insert(node.clone(), mul(&[pow(&unit, &p)?, pow(&neg(base)?, exponent)?])?);
            }
        }
        if !rule.is_empty() {
            let rewritten: Basic = replace(&result, &rule)?;
            let simpler: Option<Basic> = within(eighth(), || simplify(&rewritten))?;
            result = match simpler {
                Some(s) if size(&s)? <= size(&rewritten)? => s,
                _ => rewritten,
            };
        }
    }
    let radical_of_parameters: bool = atoms_pow(&result).iter().any(|node| {
        node.args()[1].as_rational().is_some_and(|r| !r.is_int()) && !node.args()[0].free_symbols().is_empty()
    });
    if radical_of_parameters {
        // radicals of the parameters in a denominator rationalised first
        let current: Basic = result.clone();
        if let Some(rationalised) = within(eighth(), || {
            simplify(&crate::simplify::radsimp::radsimp(&current, true, 4)?)
        })? {
            if size(&rationalised)? < size(&result)? {
                result = rationalised;
            }
        }
    }
    if result.has(&unit) && reals_rule.is_empty() && parameters.is_empty() {
        let current: Basic = result.clone();
        if let Some(simpler) = within(eighth(), || simplify(&expand_complex(&current)?))? {
            if !simpler.has(&unit) {
                result = simpler;
            }
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// 1. and 2.: the real line

/// The sum of the residues of `fraction*factor` in the upper (or lower)
/// half plane; `None` with a real pole or an undecided one
/// (`_sum_residues`).
fn sum_residues(fraction: &Fraction, factor: &Basic, z: &Basic, locator: &mut Locator, upper: bool) -> R2 {
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let mut total: Basic = Basic::zero();
    for p in &found {
        let s: i32 = match locator.imaginary_sign(p)? {
            None | Some(0) => return Ok(None),
            Some(s) => s,
        };
        if (s > 0) == upper {
            let Some(value) = residue(fraction, p, factor, z, None)? else {
                return Ok(None);
            };
            total = add(&[total, value])?;
        }
    }
    Ok(Some(total))
}

type R2 = PolyResult<Option<Basic>>;

fn two_pi_i(e: &Basic) -> R {
    mul(&[int(2), pi(), i_unit(), e.clone()])
}

/// `Integral(R(x), (x, -oo, oo))` for a rational function with `deg Q >=
/// deg P + 2` and no real poles (`real_line_integral`).
pub fn real_line_integral(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptCV {
    let Some(fraction) = rational_function(f, x)? else {
        return Ok(None);
    };
    if fraction.excess() < 2 {
        return Ok(None);
    }
    let mut locator: Locator = Locator::new(assumptions);
    let z: Basic = fresh("z", false);
    let Some(total) = sum_residues(&fraction, &Basic::one(), &z, &mut locator, true)? else {
        return Ok(None);
    };
    let value: Basic = tidy(&two_pi_i(&total)?, assumptions)?;
    checked(
        ConditionalValue::new(value, true_()),
        f,
        x,
        &neg_oo(),
        &oo(),
        assumptions,
        &locator,
        Some(&fraction.denominator),
        false,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Exp,
    Cos,
    Sin,
}

/// `(R, k, kind)` when `f == R(x)*g(k*x)` with `g` one of `exp(I*.)`,
/// `cos`, `sin` (`_fourier_factor`).
fn fourier_factor(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Kind)>> {
    let mut rest: Vec<Basic> = Vec::new();
    let mut found: Option<(Basic, Kind)> = None;
    for e in args_of(f, false) {
        let kind: Option<Kind> = if e.is_function(Function::Exp) {
            Some(Kind::Exp)
        } else if e.is_function(Function::Cos) {
            Some(Kind::Cos)
        } else if e.is_function(Function::Sin) {
            Some(Kind::Sin)
        } else {
            None
        };
        let Some(kind) = kind.filter(|_| found.is_none() && e.has(x)) else {
            rest.push(e);
            continue;
        };
        let (coefficient, variable) = crate::core::expr::as_independent(&e.args()[0], x, false)?;
        if variable != *x {
            return Ok(None);
        }
        let mut k: Basic = coefficient;
        if kind == Kind::Exp {
            k = mul(&[k, inverse(&i_unit())?])?;
            let real_number: bool = is_number(&k)
                && crate::functions::elementary::complexes::im(&k)? == Basic::zero()
                && k != Basic::zero();
            if is(&k, Predicate::extended_real) != Some(true) && !real_number {
                return Ok(None);
            }
        }
        found = Some((k, kind));
    }
    let Some((k, kind)) = found else {
        return Ok(None);
    };
    Ok(Some((mul(&rest)?, k, kind)))
}

/// Real dummies for the parameters of `e`, or `None` when one is not
/// known to be real (`_real_parameters`).
fn real_parameters(e: &Basic, assumptions: &[Basic]) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for s in sorted_symbols(&e.free_symbols()) {
        if known_real(&s, assumptions)? {
            let d: Basic = fresh(&symbol_name(&s), true);
            found.push((s, d));
        } else {
            return Ok(None);
        }
    }
    Ok(Some(found))
}

/// The real (or imaginary) part of `e` for real parameters, when it comes
/// out free of `re`, `im` and `I` (`_part`).
pub(crate) fn part(e: &Basic, real: bool, assumptions: &[Basic]) -> R2 {
    let Some(pairs) = real_parameters(e, assumptions)? else {
        return Ok(None);
    };
    let forward: HashMap<Basic, Basic> = pairs.iter().cloned().collect();
    let back: HashMap<Basic, Basic> = pairs.iter().map(|(s, d)| (d.clone(), s.clone())).collect();
    let replaced: Basic = replace(e, &forward)?;
    let found: Option<Basic> = within(budget(), || {
        let projected: Basic = if real {
            crate::functions::elementary::complexes::re(&replaced)?
        } else {
            crate::functions::elementary::complexes::im(&replaced)?
        };
        expand_complex(&projected)
    })?;
    let Some(found) = found else {
        return Ok(None);
    };
    if has_function(&found, &[Function::Re, Function::Im]) || found.has(&i_unit()) {
        return Ok(None);
    }
    Ok(Some(replace(&found, &back)?))
}

/// Whether the coefficients of the numerator and the denominator of
/// `fraction` are real for the real values of the parameters
/// (`_real_fraction`).
fn real_fraction(fraction: &Fraction, assumptions: &[Basic]) -> PolyResult<bool> {
    for c in fraction
        .numerator
        .coefficients
        .iter()
        .chain(&fraction.denominator.coefficients)
    {
        if is(c, Predicate::extended_real) != Some(true) && part(c, false, assumptions)? != Some(Basic::zero()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `Integral(R(x)*exp(I*k*x), (x, -oo, oo))`, and with `cos(k*x)` or
/// `sin(k*x)`, by Jordan's lemma; with `half` the integral over `(0, oo)`
/// of an even integrand (`fourier_integral`).
pub fn fourier_integral(f: &Basic, x: &Basic, assumptions: &[Basic], half: bool) -> OptCV {
    let Some((r, k, kind)) = fourier_factor(f, x)? else {
        return Ok(None);
    };
    let Some(fraction) = rational_function(&r, x)? else {
        return Ok(None);
    };
    if fraction.excess() < 1 {
        return Ok(None);
    }
    if half {
        let mirrored: Basic = replace1(f, x, &neg(x)?)?;
        let even: Option<Basic> = within(budget(), || cancel(&sub(f, &mirrored)?))?;
        if even != Some(Basic::zero()) {
            return Ok(None);
        }
    }
    let mut locator: Locator = Locator::new(assumptions);
    let z: Basic = fresh("z", false);
    let mut condition: Basic = true_();
    let sign_k: i32 = if is(&k, Predicate::positive) == Some(true) {
        1
    } else if is(&k, Predicate::negative) == Some(true) {
        -1
    } else {
        match ask(&gt(&k, &Basic::zero())?, assumptions)? {
            Some(true) => 1,
            Some(false) if ask(&lt(&k, &Basic::zero())?, assumptions)? == Some(true) => -1,
            None => {
                condition = gt(&k, &Basic::zero())?;
                1
            }
            Some(false) => return Ok(None),
        }
    };
    let kappa: Basic = if sign_k > 0 { k.clone() } else { neg(&k)? };
    let exp = crate::functions::elementary::exponential::exp;
    let Some(upper) = sum_residues(
        &fraction,
        &exp(&mul(&[i_unit(), kappa.clone(), z.clone()])?)?,
        &z,
        &mut locator,
        true,
    )?
    else {
        return Ok(None);
    };
    let plus: Basic = two_pi_i(&upper)?;
    let lower_factor: Basic = exp(&mul(&[int(-1), i_unit(), kappa.clone(), z.clone()])?)?;
    let mut value: Basic;
    if kind == Kind::Exp {
        if sign_k > 0 {
            value = plus;
        } else {
            let Some(lower) = sum_residues(&fraction, &lower_factor, &z, &mut locator, false)? else {
                return Ok(None);
            };
            value = mul(&[int(-2), pi(), i_unit(), lower])?;
        }
    } else {
        // the real and imaginary parts of E(kappa) when the coefficients are real (the bug: the integral of
        // (1 + I*x**2)*cos(3*x)/((x**2 + 3)*(x**2 + 4)) over the real line was its real part)
        let projected: Option<Basic> = if real_fraction(&fraction, assumptions)? {
            part(&plus, kind == Kind::Cos, assumptions)?
        } else {
            None
        };
        match projected {
            Some(v) => value = v,
            None => {
                let Some(lower) = sum_residues(&fraction, &lower_factor, &z, &mut locator, false)? else {
                    return Ok(None);
                };
                let minus: Basic = mul(&[int(-2), pi(), i_unit(), lower])?;
                value = if kind == Kind::Cos {
                    mul(&[add(&[plus.clone(), minus])?, Basic::half()])?
                } else {
                    mul(&[sub(&plus, &minus)?, inverse(&mul(&[int(2), i_unit()])?)?])?
                };
            }
        }
        if kind == Kind::Sin && sign_k < 0 {
            value = neg(&value)?;
        }
    }
    if half {
        value = mul(&[value, Basic::half()])?;
    }
    let lower_bound: Basic = if half { Basic::zero() } else { neg_oo() };
    checked(
        ConditionalValue::new(tidy(&value, assumptions)?, condition),
        f,
        x,
        &lower_bound,
        &oo(),
        assumptions,
        &locator,
        Some(&fraction.denominator),
        false,
    )
}

// ---------------------------------------------------------------------------
// 3.: the keyhole contour

/// `(alpha, n, R)` when `f == x**alpha*log(x)**n*R(x)` (`_power_and_logs`).
pub(crate) fn power_and_logs(f: &Basic, x: &Basic) -> PolyResult<(Basic, usize, Basic)> {
    let mut alpha: Basic = Basic::zero();
    let mut n: usize = 0;
    let mut rest: Vec<Basic> = Vec::new();
    for e in args_of(f, false) {
        if e == *x {
            alpha = add(&[alpha, Basic::one()])?;
        } else if e.is_pow() && e.args()[0] == *x && !e.args()[1].has(x) {
            alpha = add(&[alpha, e.args()[1].clone()])?;
        } else if e.is_function(Function::Log) && e.args()[0] == *x {
            n += 1;
        } else if e.is_pow()
            && e.args()[0].is_function(Function::Log)
            && e.args()[0].args()[0] == *x
            && integer_of(&e.args()[1]).is_some_and(|k| k > 0)
        {
            n += integer_of(&e.args()[1]).unwrap_or(0) as usize;
        } else {
            rest.push(e);
        }
    }
    Ok((alpha, n, mul(&rest)?))
}

/// The sign of the imaginary part of a pole which is neither 0 nor on the
/// positive real axis (`_place_off_axis`).
fn place_off_axis(p: &Pole, locator: &mut Locator) -> PolyResult<Option<i32>> {
    if p.point == Basic::zero() {
        return Ok(None);
    }
    let Some(s) = locator.imaginary_sign(p)? else {
        return Ok(None);
    };
    if s == 0 {
        let real: Basic = crate::functions::elementary::complexes::re(&p.point)?;
        if locator.decide(&gt(&real, &Basic::zero())?)? != Some(false) {
            return Ok(None);
        }
    }
    Ok(Some(s))
}

/// `sum Res z**alpha*R(z)` over the poles off the positive real axis
/// (`_keyhole_sum`, `factor` `None`), or `-sum Res R(z)*L(z)`
/// (`_log_sum`, `alpha` `None`).
fn branch_sum(fraction: &Fraction, alpha: Option<&Basic>, locator: &mut Locator, z: &Basic) -> R2 {
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let branch: Basic = fresh("L", false);
    let factor: Basic = match alpha {
        Some(a) => crate::functions::elementary::exponential::exp(&mul(&[a.clone(), branch.clone()])?)?,
        None => branch.clone(),
    };
    let mut total: Basic = Basic::zero();
    for p in &found {
        let Some(s) = place_off_axis(p, locator)? else {
            return Ok(None);
        };
        let Some(value) = residue(fraction, p, &factor, z, Some(&branch))? else {
            return Ok(None);
        };
        total = add(&[total, replace1(&value, &branch, &branch_log(&p.point, s)?)?])?;
    }
    if alpha.is_none() {
        return Ok(Some(neg(&total)?));
    }
    Ok(Some(total))
}

/// The factor `x**m` of the numerator or the denominator moved into the
/// power (`_absorb_zero`).
pub(crate) fn absorb_zero(fraction: &Fraction, alpha: &Basic) -> PolyResult<(Fraction, Basic)> {
    let x: &Basic = &fraction.x;
    let mut alpha: Basic = alpha.clone();
    let mut p: Polynomial = fraction.numerator.clone();
    let mut q: Polynomial = fraction.denominator.clone();
    while p.degree() > 0 && p.coefficients[p.coefficients.len() - 1] == Basic::zero() {
        p = Polynomial::new(p.coefficients[..p.coefficients.len() - 1].to_vec(), x);
        alpha = add(&[alpha, Basic::one()])?;
    }
    while q.degree() > 0 && q.coefficients[q.coefficients.len() - 1] == Basic::zero() {
        q = Polynomial::new(q.coefficients[..q.coefficients.len() - 1].to_vec(), x);
        alpha = add(&[alpha, int(-1)])?;
    }
    Ok((
        Fraction {
            numerator: p,
            denominator: q,
            x: x.clone(),
        },
        alpha,
    ))
}

fn keyhole_factor(total: &Basic, alpha: &Basic) -> R {
    let rotation: Basic =
        crate::functions::elementary::exponential::exp(&mul(&[int(2), pi(), i_unit(), alpha.clone()])?)?;
    mul(&[
        int(2),
        pi(),
        i_unit(),
        total.clone(),
        inverse(&sub(&Basic::one(), &rotation)?)?,
    ])
}

/// `Integral(x**alpha*log(x)**n*R(x), (x, 0, oo))` for a rational `R`
/// without poles on the positive real axis, by the keyhole contour
/// (`keyhole_integral`).
pub fn keyhole_integral(f: &Basic, x: &Basic, assumptions: &[Basic]) -> OptCV {
    let (alpha, n, r) = power_and_logs(f, x)?;
    let Some(fraction) = rational_function(&r, x)? else {
        return Ok(None);
    };
    let (fraction, alpha) = absorb_zero(&fraction, &alpha)?;
    let mut locator: Locator = Locator::new(assumptions);
    let z: Basic = fresh("z", false);
    let lower_bound: Basic = gt(&alpha, &int(-1))?;
    let upper_bound: Basic = lt(&alpha, &int(fraction.excess() - 1))?;
    let condition: Basic = and_(&[lower_bound, upper_bound]);
    if is_false(&condition) {
        return Ok(None);
    }
    if let Some(shift) = integer_of(&alpha).filter(|shift| *shift >= 0) {
        // an integer power: the substitution x -> 1/x, then the keyhole
        // with log(z)**(n + 1) (integration round 32, task CR1)
        let folded: Fraction = Fraction {
            numerator: fraction.numerator.times_power(shift as usize),
            denominator: fraction.denominator.clone(),
            x: x.clone(),
        };
        let found_logs = integer_power_logs(&folded, n, &mut locator, &z, f, x, assumptions)?;
        if found_logs.is_some() {
            return Ok(found_logs);
        }
    }
    if n > 0 {
        return keyhole_with_logs(&fraction, &alpha, n, &mut locator, &z, &condition, f, x, assumptions);
    }
    if is(&alpha, Predicate::integer) == Some(true) {
        let Some(shift) = integer_of(&alpha) else {
            return Ok(None);
        };
        let (mut p, mut q) = (fraction.numerator.clone(), fraction.denominator.clone());
        if shift >= 0 {
            p = p.times_power(shift as usize);
        } else {
            q = q.times_power((-shift) as usize);
        }
        let folded: Fraction = Fraction {
            numerator: p,
            denominator: q,
            x: x.clone(),
        };
        if folded.excess() < 2 || shift < 0 {
            return Ok(None);
        }
        let Some(total) = branch_sum(&folded, None, &mut locator, &z)? else {
            return Ok(None);
        };
        return checked(
            ConditionalValue::new(tidy(&total, assumptions)?, true_()),
            f,
            x,
            &Basic::zero(),
            &oo(),
            assumptions,
            &locator,
            Some(&folded.denominator),
            true,
        );
    }
    let Some(total) = branch_sum(&fraction, Some(&alpha), &mut locator, &z)? else {
        return Ok(None);
    };
    let value: Basic = keyhole_factor(&total, &alpha)?;
    checked(
        ConditionalValue::new(tidy(&value, assumptions)?, condition),
        f,
        x,
        &Basic::zero(),
        &oo(),
        assumptions,
        &locator,
        Some(&fraction.denominator),
        true,
    )
}

/// `e` with `R(1/x)/x**2 == e*R(x)`, `1` or `-1`; `None` when there is none
/// (`_inversion_parity`).
fn inversion_parity(fraction: &Fraction) -> PolyResult<Option<i32>> {
    let x: &Basic = &fraction.x;
    let r: Basic = fraction.as_expr()?;
    let inverted: Basic = mul(&[replace1(&r, x, &inverse(x)?)?, pow(x, &int(-2))?])?;
    for parity in [1i32, -1] {
        let difference: Option<Basic> = within(budget(), || {
            cancel(&add(&[inverted.clone(), mul(&[int(-i64::from(parity)), r.clone()])?])?)
        })?;
        if difference == Some(Basic::zero()) {
            return Ok(Some(parity));
        }
    }
    Ok(None)
}

/// Whether every parameter of the coefficients of `q` is known to be real.
fn real_coefficient_parameters(q: &Polynomial, assumptions: &[Basic]) -> PolyResult<bool> {
    for c in &q.coefficients {
        for s in c.free_symbols() {
            if !known_real(&s, assumptions)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether the assumptions describe a convex (hence connected) region of
/// real parameters in which `q` has no root on the real line (on `[0, oo)`
/// with `half_line`): the poles then never reach the path, and a place read
/// at one sample holds on the whole region (`_crossing_excluded`).
fn crossing_excluded(q: &Polynomial, half_line: bool, assumptions: &[Basic]) -> PolyResult<bool> {
    if q.coefficients.iter().any(|c| c.has(&i_unit())) || !convex_region(assumptions)? {
        return Ok(false);
    }
    if half_line {
        return no_root_on_half_line(q, assumptions);
    }
    if !real_coefficient_parameters(q, assumptions)? {
        return Ok(false);
    }
    let t: Basic = fresh("t", true);
    let formula: Basic = eq(&replace1(&q.as_expr()?, &q.x, &t)?, &Basic::zero())?;
    refuted(&formula, assumptions)
}

/// Whether `satisfiable` proves within the budget that the formula holds
/// nowhere under the assumptions.
fn refuted(formula: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let verdict = within(budget(), || {
        crate::assumptions::sat::satisfiable(formula, assumptions, None)
    })?;
    Ok(matches!(verdict, Some(crate::assumptions::sat::Sat::Unsatisfiable)))
}

/// Whether `q` has no root in `[0, oo)` for any real value of the
/// parameters allowed by the assumptions (all of them real): the formula
/// `q(t) = 0 & t >= 0` refuted by `satisfiable` (a cylindrical
/// decomposition for polynomial coefficients) (`_no_root_on_half_line`).
fn no_root_on_half_line(q: &Polynomial, assumptions: &[Basic]) -> PolyResult<bool> {
    if !real_coefficient_parameters(q, assumptions)? {
        return Ok(false);
    }
    let t: Basic = fresh("t", true);
    let formula: Basic = and_(&[
        eq(&replace1(&q.as_expr()?, &q.x, &t)?, &Basic::zero())?,
        ge(&t, &Basic::zero())?,
    ]);
    refuted(&formula, assumptions)
}

/// `Integral(F(x)*log(x)**n, (x, 0, oo))` for a rational `F` regular at `0`
/// with `deg Q >= deg P + 2` and no pole on the positive real axis, by the
/// keyhole contour with `L(z)**(n + 1)`, `L` the logarithm with `0 < arg z <
/// 2 pi`: the two edges of the cut give `-sum_{j <= n} C(n + 1, j) (2 pi
/// i)**(n + 1 - j) I_j = 2 pi i S_{n + 1}` with `S_m` the sum of the residues
/// of `F L**m` and `I_j` the integral with `log(x)**j`, a triangular system
/// solved from `I_0 = -S_1`; no limit in the exponent is taken, unlike
/// [`keyhole_with_logs`] (`_log_keyhole`).
fn log_keyhole(fraction: &Fraction, n: usize, locator: &mut Locator, z: &Basic) -> R2 {
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let mut placed: Vec<(Pole, Basic)> = Vec::new();
    for p in found {
        let mut parts: Option<(Basic, Basic)> = None;
        let s: Option<i32> = if !p.point.free_symbols().is_empty() {
            // the side of the axis proved from the imaginary part, never
            // read at a sample: a sample of the parameters can miss the
            // values where a pole reaches the positive axis and the integral
            // diverges (log(x)/(x**2 - b*x + 1) under -2 < b < 3 got a value
            // for every b, checked at two samples below 2)
            parts = cartesian(&p.point, locator)?;
            match &parts {
                None => None,
                Some((_, v)) => proved_sign(v, locator)?.filter(|s| *s != 0),
            }
        } else {
            place_off_axis(&p, locator)?
        };
        let Some(s) = s else {
            return Ok(None);
        };
        let logarithm: Basic = keyhole_log(&p.point, s, parts.as_ref())?;
        placed.push((p, logarithm));
    }
    let branch: Basic = fresh("L", false);
    let mut sums: Vec<Basic> = Vec::new();
    for m in 1..=n + 1 {
        let mut total: Basic = Basic::zero();
        for (p, logarithm) in &placed {
            let Some(value) = residue(fraction, p, &pow(&branch, &int(m as i64))?, z, Some(&branch))? else {
                return Ok(None);
            };
            total = add(&[total, replace1(&value, &branch, logarithm)?])?;
        }
        sums.push(total);
    }
    let turn: Basic = mul(&[int(2), pi(), i_unit()])?;
    let mut integrals: Vec<Basic> = Vec::new();
    for (j, sum) in sums.iter().enumerate() {
        let mut accumulated: Basic = neg(sum)?;
        for (i, lower) in integrals.iter().enumerate() {
            accumulated = add(&[
                accumulated,
                mul(&[
                    int(-1),
                    binomial(j + 1, i)?,
                    pow(&turn, &int((j - i) as i64))?,
                    lower.clone(),
                ])?,
            ])?;
        }
        integrals.push(mul(&[accumulated, Basic::rational(1.into(), (j as i64 + 1).into())?])?);
    }
    Ok(integrals.pop())
}

fn binomial(n: usize, k: usize) -> R {
    crate::functions::combinatorial::factorials::binomial(&int(n as i64), &int(k as i64))
}

/// `(u, v)` with `value == u + I*v`, `I` read as a symbol with `I**2 = -1`;
/// `None` when `value` is not a polynomial in it.
fn unit_split(value: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let w: Basic = fresh("w", false);
    let Some(found) = coefficients(&expand(&replace1(value, &i_unit(), &w)?)?, &w)? else {
        return Ok(None);
    };
    if found.iter().any(|(_, c)| c.has(&i_unit())) {
        return Ok(None);
    }
    let mut u: Basic = Basic::zero();
    let mut v: Basic = Basic::zero();
    for (k, c) in found {
        let term: Basic = mul(&[int(if matches!(k % 4, 2 | 3) { -1 } else { 1 }), c])?;
        if k % 2 == 0 {
            u = add(&[u, term])?;
        } else {
            v = add(&[v, term])?;
        }
    }
    Ok(Some((u, v)))
}

/// `(u, v)` with `point == u + I*v` and `u`, `v` proved real under the
/// assumptions, the square roots of bases negative under them written
/// through the positive ones first (`sqrt(b**2 - 4)` is `I*sqrt(4 - b**2)`
/// for `-2 < b < 2`); `None` otherwise (`_cartesian`).
fn cartesian(point: &Basic, locator: &Locator) -> PolyResult<Option<(Basic, Basic)>> {
    let Some((u, v)) = unit_split(&positive_radicands(point, &locator.assumptions)?)? else {
        return Ok(None);
    };
    for part in [&u, &v] {
        if part.free_symbols().is_empty() {
            if !real_number(part)? {
                return Ok(None);
            }
        } else if ask(&element(part, &reals())?, &locator.assumptions)? != Some(true) {
            return Ok(None);
        }
    }
    Ok(Some((u, v)))
}

/// `e` with the half-integer powers of bases negative under the assumptions
/// written through the positive ones: `sqrt(b**2 - 4)` is `I*sqrt(4 -
/// b**2)` for `-2 < b < 2` (`_positive_radicands`).
fn positive_radicands(e: &Basic, assumptions: &[Basic]) -> R {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in atoms_pow(e) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let Some(r) = exponent.as_rational() else {
            continue;
        };
        if crate::numbers::denom(r) == crate::numbers::Int::from(2)
            && !base.free_symbols().is_empty()
            && ask(&lt(base, &Basic::zero())?, assumptions)? == Some(true)
        {
            let p: Basic = Basic::integer(crate::numbers::numer(r));
            rule.insert(node.clone(), mul(&[pow(&i_unit(), &p)?, pow(&neg(base)?, exponent)?])?);
        }
    }
    replace(e, &rule)
}

/// The sign of the real `e` proved without a sample: factor by factor, a
/// square root of a base `ask` proves positive being positive (`ask` on the
/// root itself took seconds), `ask` on the whole otherwise
/// (`_proved_sign`).
fn proved_sign(e: &Basic, locator: &Locator) -> PolyResult<Option<i32>> {
    let zero: Basic = Basic::zero();
    if *e == zero {
        return Ok(Some(0));
    }
    let mut sign: i32 = 1;
    for part in args_of(e, false) {
        if is_number(&part) {
            if is(&part, Predicate::positive) == Some(true) {
                continue;
            }
            if is(&part, Predicate::negative) == Some(true) {
                sign = -sign;
                continue;
            }
            return Ok(None);
        }
        if part.is_pow()
            && part.args()[1]
                .as_rational()
                .is_some_and(|r| crate::numbers::denom(r) == crate::numbers::Int::from(2))
            && ask(&gt(&part.args()[0], &zero)?, &locator.assumptions)? == Some(true)
        {
            continue;
        }
        if ask(&gt(&part, &zero)?, &locator.assumptions)? == Some(true) {
            continue;
        }
        if ask(&lt(&part, &zero)?, &locator.assumptions)? == Some(true) {
            sign = -sign;
            continue;
        }
        return Ok(None);
    }
    Ok(Some(sign))
}

/// `u` when `value == u + I*v` (`I` read as a symbol with `I**2 = -1`) with
/// `v` expanding to zero; `value` otherwise. No assumption is needed: the
/// identity is algebraic (`_without_imaginary_unit`).
fn without_imaginary_unit(value: &Basic) -> R {
    let Some((u, v)) = unit_split(value)? else {
        return Ok(value.clone());
    };
    Ok(if expand(&v)? == Basic::zero() { u } else { value.clone() })
}

/// `log|point| + i theta` with `0 < theta < 2 pi` as [`branch_log`] gives
/// it, but for a pole `u + I*v` of the parameters with `u` and `v` proved
/// real, as `log(u**2 + v**2)/2` and `theta = acos(u/sqrt(u**2 + v**2))` (or
/// `2*pi` minus it below the axis), which simplify where `Abs` and `arg` of
/// the radicals do not (`|p| = 1` and `theta = acos(b/2)` for the roots of
/// `x**2 - b*x + 1` with `-2 < b < 2`) (`_keyhole_log`).
fn keyhole_log(point: &Basic, imaginary_sign: i32, parts: Option<&(Basic, Basic)>) -> R {
    let Some((u, v)) =
        parts.filter(|(_, v)| imaginary_sign != 0 && !point.free_symbols().is_empty() && *v != Basic::zero())
    else {
        return branch_log(point, imaginary_sign);
    };
    let squared: Option<Basic> = within(budget(), || {
        cancel(&expand(&add(&[pow(u, &int(2))?, pow(v, &int(2))?])?)?)
    })?;
    let Some(squared) = squared else {
        return branch_log(point, imaginary_sign);
    };
    let root: Basic = pow(&squared, &Basic::rational((-1).into(), 2.into())?)?;
    let mut theta: Basic = crate::functions::elementary::inverse::acos(&mul(&[u.clone(), root])?)?;
    if imaginary_sign < 0 {
        theta = add(&[mul(&[int(2), pi()])?, neg(&theta)?])?;
    }
    add(&[
        mul(&[crate::functions::elementary::exponential::log(&squared)?, Basic::half()])?,
        mul(&[i_unit(), theta])?,
    ])
}

/// `Integral(F(x)*log(x)**n, (x, 0, oo))` for a rational `F` (the integer
/// power of `x` folded in) regular at `0` and decaying like `x**-2`: `0` when
/// `x -> 1/x` maps the integrand to minus itself (`F(1/x)/x**2 = e*F(x)` with
/// `e*(-1)**n = -1`: `log(x)/(x**2 - b*x + 1)` for `-2 < b < 2`) and `F` is
/// proved to have no pole on `[0, oo)`; the keyhole with `log(z)**(n + 1)`
/// ([`log_keyhole`]) for `n > 0` otherwise (`_integer_power_logs`).
fn integer_power_logs(
    fraction: &Fraction,
    n: usize,
    locator: &mut Locator,
    z: &Basic,
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
) -> OptCV {
    if fraction.excess() < 2
        || fraction.denominator.is_zero()
        || fraction.denominator.coefficients.last() == Some(&Basic::zero())
    {
        return Ok(None);
    }
    let alternating: i32 = if n % 2 == 0 { 1 } else { -1 };
    let parity: Option<i32> = inversion_parity(fraction)?;
    if parity.is_some_and(|p| p * alternating == -1) && no_root_on_half_line(&fraction.denominator, assumptions)? {
        return Ok(Some(ConditionalValue::new(Basic::zero(), true_())));
    }
    if n == 0 {
        return Ok(None);
    }
    let Some(total) = log_keyhole(fraction, n, locator, z)?.filter(|t| !is_bad(t)) else {
        return Ok(None);
    };
    // the imaginary unit of the logarithms cancels algebraically: the
    // expansion of the real part with acos(b/2) and the radicals as real
    // symbols took most of the time limit in tidy
    let total: Basic = without_imaginary_unit(&positive_radicands(&total, assumptions)?)?;
    checked(
        ConditionalValue::new(tidy(&total, assumptions)?, true_()),
        f,
        x,
        &Basic::zero(),
        &oo(),
        assumptions,
        locator,
        Some(&fraction.denominator),
        true,
    )
}

/// The power formula with a symbolic exponent differentiated `n` times,
/// the limit at an integer exponent (`_keyhole_with_logs`).
fn keyhole_with_logs(
    fraction: &Fraction,
    alpha: &Basic,
    n: usize,
    locator: &mut Locator,
    z: &Basic,
    condition: &Basic,
    f: &Basic,
    x: &Basic,
    assumptions: &[Basic],
) -> OptCV {
    let a: Basic = fresh("alpha", true);
    let Some(total) = branch_sum(fraction, Some(&a), locator, z)? else {
        return Ok(None);
    };
    let mut value: Basic = keyhole_factor(&total, &a)?;
    for _ in 0..n {
        value = diff(&value, &a)?;
    }
    if is(alpha, Predicate::integer) == Some(true) {
        let current: Basic = value.clone();
        let at: Option<Basic> = within(budget(), || crate::core::limits::limit(&current, &a, alpha, "+"))?;
        let Some(at) = at else {
            return Ok(None);
        };
        if matches!(at.head(), Head::Limit) || has_infinity(&at) {
            return Ok(None);
        }
        value = at;
    } else {
        value = replace1(&value, &a, alpha)?;
    }
    checked(
        ConditionalValue::new(tidy(&value, assumptions)?, condition.clone()),
        f,
        x,
        &Basic::zero(),
        &oo(),
        assumptions,
        locator,
        Some(&fraction.denominator),
        true,
    )
}

// ---------------------------------------------------------------------------
// 4.: a period

/// `Integral(f, (x, a, b))` over `k` periods, `b - a = 2*pi*k`, for a
/// rational function of `sin(x)` and `cos(x)` (`period_integral`).
pub fn period_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let Some(k) = crate::integrals::definite::periods(a, b)? else {
        return Ok(None);
    };
    if !has_function(f, &TRIGONOMETRIC) {
        return Ok(None);
    }
    period_cases(f, x, a, b, k, assumptions, 2)
}

/// `period_integral` under the assumptions, with at most `splits`
/// parameters split by their signs (`_period_cases`).
fn period_cases(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
    splits: usize,
) -> OptCV {
    let (found, undecided) = period_value(e, x, lower, upper, k, assumptions)?;
    if found.is_some() || splits == 0 {
        return Ok(found);
    }
    for s in &undecided {
        if ask(&gt(s, &Basic::zero())?, assumptions)?.is_some() || ask(&lt(s, &Basic::zero())?, assumptions)?.is_some()
        {
            continue;
        }
        if let Some(split) = sign_cases(e, x, lower, upper, k, assumptions, splits, s)? {
            return Ok(Some(split));
        }
    }
    let parameters: Vec<Basic> = sorted_symbols(&without(e.free_symbols(), x));
    if parameters.len() == 1 && undecided.contains(&parameters[0]) {
        return interval_cases(e, x, lower, upper, k, assumptions, &parameters[0]);
    }
    if parameters.len() >= 2 && splits == SPLITS {
        return guard_cases(e, x, lower, upper, k, assumptions, &parameters);
    }
    Ok(None)
}

/// The parameters split by their signs by `period_integral` (`_SPLITS`).
const SPLITS: usize = 2;

/// The most linear factors of the crossing polynomials whose signs are
/// enumerated by `guard_cases` (`_MAX_GUARD_FACTORS`).
const MAX_GUARD_FACTORS: usize = 4;

fn unevaluated_eq(a: &Basic, b: &Basic) -> Basic {
    Basic::new(Head::Relational(RelOp::Eq), vec![a.clone(), b.clone()])
}

/// The integral with two or more parameters in the cases of the signs of
/// the linear factors of the crossing polynomials which the assumptions
/// leave open; neighbouring cells with one value joined across their
/// hyperplane when the value holds there, the hyperplane a case of its own
/// otherwise (`_guard_cases`).
fn guard_cases(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
    parameters: &[Basic],
) -> OptCV {
    if !convex_region(assumptions)? {
        return Ok(None);
    }
    let Some(guards) = crossing_guards(e, x, parameters)? else {
        return Ok(None);
    };
    let mut factors: Vec<Basic> = Vec::new();
    for alternatives in &guards {
        for polynomial in alternatives {
            for base in factors_of_polynomial(polynomial)? {
                if base.free_symbols().is_empty() || !linear(&base, parameters)? {
                    continue;
                }
                let mut repeated: bool = false;
                for g in &factors {
                    if base == *g || expand(&add(&[base.clone(), g.clone()])?)? == Basic::zero() {
                        repeated = true;
                        break;
                    }
                }
                if repeated {
                    continue;
                }
                if !nonzero_polynomial(&base, assumptions)? {
                    factors.push(base);
                }
            }
        }
    }
    if factors.is_empty() || factors.len() > MAX_GUARD_FACTORS {
        return Ok(None);
    }
    let mut cells: Vec<(Vec<i64>, Basic)> = Vec::new();
    for mask in 0..(1usize << factors.len()) {
        // itertools.product((1, -1), repeat=n): the first factor varies slowest
        let signs: Vec<i64> = (0..factors.len())
            .map(|i| {
                if mask >> (factors.len() - 1 - i) & 1 == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        let facts: Vec<Basic> = sign_facts(&factors, &signs)?;
        if !feasible(&facts, assumptions)? {
            continue;
        }
        let (found, _) = period_value(e, x, lower, upper, k, &with_facts(assumptions, &facts))?;
        if let Some(found) = found {
            if is_true(&found.condition) {
                cells.push((signs, found.value));
            }
        }
    }
    if cells.is_empty() {
        return Ok(None);
    }
    // the hyperplanes between two cells with values: one case with them
    // when the three values agree, a case of its own otherwise
    let mut planes: Vec<(Basic, Basic)> = Vec::new();
    let mut tried: BTreeSet<(usize, Vec<i64>)> = BTreeSet::new();
    let mut joined: bool = true;
    while joined {
        joined = false;
        'pairs: for i in 0..cells.len() {
            for j in (i + 1)..cells.len() {
                let differing: Vec<usize> = (0..factors.len()).filter(|&n| cells[i].0[n] != cells[j].0[n]).collect();
                if differing.len() != 1 || cells[i].0[differing[0]] == 0 || cells[j].0[differing[0]] == 0 {
                    continue;
                }
                let n: usize = differing[0];
                let mut common: Vec<i64> = cells[i].0.clone();
                common[n] = 0;
                if !tried.insert((n, common.clone())) {
                    continue;
                }
                let Some((value, rule, there)) =
                    plane_value(e, x, lower, upper, k, assumptions, parameters, &factors, &common, n)?
                else {
                    continue;
                };
                let facts: Vec<Basic> = sign_facts(&factors, &common)?;
                let at_plane: Basic = replace(&cells[i].1, &rule)?;
                if same(&cells[i].1, &cells[j].1, &with_facts(assumptions, &facts))?
                    && !is_bad(&at_plane)
                    && same(&at_plane, &value, &there)?
                {
                    let kept: Basic = cells[i].1.clone();
                    cells[i] = (common, kept);
                    cells.remove(j);
                    joined = true;
                    break 'pairs;
                }
                let on_plane: Basic = unevaluated_eq(&factors[n], &Basic::zero());
                let mut condition: Vec<Basic> = vec![on_plane.clone()];
                condition.extend(independent(
                    &facts,
                    &with_facts(assumptions, std::slice::from_ref(&on_plane)),
                )?);
                planes.push((value, and_(&condition)));
            }
        }
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (signs, value) in &cells {
        let mut facts: Vec<Basic> = independent(&sign_facts(&factors, signs)?, assumptions)?;
        // a parameter which no remaining fact makes real is said to be
        for p in parameters {
            if is(p, Predicate::extended_real) != Some(true)
                && ask(&element(p, &reals())?, &with_facts(assumptions, &facts))? != Some(true)
            {
                facts.push(element(p, &reals())?);
            }
        }
        cases.push((value.clone(), and_(&facts)));
    }
    cases.extend(planes);
    grouped_cases(cases)
}

/// The facts without those which the others imply under the assumptions
/// (`_independent`).
fn independent(facts: &[Basic], assumptions: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut kept: Vec<Basic> = facts.to_vec();
    for fact in facts {
        let others: Vec<Basic> = kept.iter().filter(|other| !other.ptr_eq(fact)).cloned().collect();
        if ask(fact, &with_facts(assumptions, &others))? == Some(true) {
            kept = others;
        }
    }
    Ok(kept)
}

/// `g > 0` or `g < 0` for the factors with the sign `1` or `-1` (`0`: no
/// statement) (`_sign_facts`).
fn sign_facts(factors: &[Basic], signs: &[i64]) -> PolyResult<Vec<Basic>> {
    let mut facts: Vec<Basic> = Vec::new();
    for (g, sign) in factors.iter().zip(signs) {
        if *sign > 0 {
            facts.push(gt(g, &Basic::zero())?);
        } else if *sign < 0 {
            facts.push(lt(g, &Basic::zero())?);
        }
    }
    Ok(facts)
}

type PlaneValue = (Basic, HashMap<Basic, Basic>, Vec<Basic>);

/// The integral on the hyperplane `factors[n] = 0` under the signs
/// `common` of the other factors: its value, the rule which puts a point
/// on the hyperplane and the assumptions there (`_plane_value`).
#[allow(clippy::too_many_arguments)]
fn plane_value(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
    parameters: &[Basic],
    factors: &[Basic],
    common: &[i64],
    n: usize,
) -> PolyResult<Option<PlaneValue>> {
    let g: Basic = expand(&factors[n])?;
    for p in parameters {
        let coefficient: Basic = crate::core::expr::coeff(&g, p)?;
        if coefficient == Basic::zero() {
            continue;
        }
        let rest: Basic = add(&[g.clone(), mul(&[int(-1), coefficient.clone(), p.clone()])?])?;
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        rule.insert(p.clone(), mul(&[int(-1), rest, pow(&coefficient, &int(-1))?])?);
        let on_plane: Basic = replace(e, &rule)?;
        let mut there: Vec<Basic> = Vec::new();
        for item in with_facts(assumptions, &sign_facts(factors, common)?) {
            there.push(replace(&item, &rule)?);
        }
        if is_bad(&on_plane) || ask(&and_(&there), &[])? == Some(false) {
            return Ok(None);
        }
        if !on_plane.has(x) {
            let value: Basic = mul(&[on_plane, add(&[upper.clone(), mul(&[int(-1), lower.clone()])?])?])?;
            return Ok(Some((value, rule, there)));
        }
        let (found, _) = period_value(&on_plane, x, lower, upper, k, &there)?;
        let Some(found) = found else {
            return Ok(None);
        };
        if !is_true(&found.condition) {
            return Ok(None);
        }
        return Ok(Some((found.value, rule, there)));
    }
    Ok(None)
}

/// The irreducible factors of a polynomial in the parameters (itself when
/// it cannot be factored) (`_factors`).
fn factors_of_polynomial(polynomial: &Basic) -> PolyResult<Vec<Basic>> {
    match crate::polys::polytools::factor_list(polynomial, &[]) {
        Ok((_, parts)) => Ok(parts.into_iter().map(|(base, _)| base).collect()),
        Err(e) if polynomial_failure(&e) || matches!(e, PolyError::NotImplemented(_)) => Ok(vec![polynomial.clone()]),
        Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => Ok(vec![polynomial.clone()]),
        Err(e) => Err(e),
    }
}

/// Whether `e` is a polynomial of degree at most one in the symbols with
/// real numbers as coefficients (`_linear`).
fn linear(e: &Basic, symbols: &[Basic]) -> PolyResult<bool> {
    if symbols.is_empty() {
        return Ok(false);
    }
    let expanded: Basic = expand(e)?;
    for term in args_of(&expanded, true) {
        // as_independent(*symbols, as_Add=False)
        let (constant, rest): (Basic, Basic) = if term.is_mul() {
            let (free, bound): (Vec<Basic>, Vec<Basic>) = term
                .args()
                .iter()
                .cloned()
                .partition(|f| !symbols.iter().any(|s| f.has(s)));
            (mul(&free)?, mul(&bound)?)
        } else if symbols.iter().any(|s| term.has(s)) {
            (Basic::one(), term.clone())
        } else {
            (term.clone(), Basic::one())
        };
        if !constant.free_symbols().is_empty() || is(&constant, Predicate::extended_real) != Some(true) {
            return Ok(false);
        }
        if rest != Basic::one() && !matches!(rest.head(), Head::Symbol(_) | Head::Dummy(..)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the assumptions are a conjunction of linear equations and
/// inequalities between real numbers (and statements that a symbol is
/// real): the set where they hold is then convex (`_convex_region`).
fn convex_region(assumptions: &[Basic]) -> PolyResult<bool> {
    let mut pending: Vec<Basic> = with_facts(assumptions, &[]);
    while let Some(item) = pending.pop() {
        if is_true(&item) {
            continue;
        }
        if matches!(item.head(), Head::And) {
            pending.extend(item.args().iter().cloned());
            continue;
        }
        let symbols: Vec<Basic> = sorted_symbols(&item.free_symbols());
        if symbols.len() == 1 && item == element(&symbols[0], &reals())? {
            continue;
        }
        if !matches!(
            item.head(),
            Head::Relational(RelOp::Gt | RelOp::Ge | RelOp::Lt | RelOp::Le | RelOp::Eq)
        ) {
            return Ok(false);
        }
        let (lhs, rhs) = (&item.args()[0], &item.args()[1]);
        if !linear(&add(&[lhs.clone(), mul(&[int(-1), rhs.clone()])?])?, &symbols)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the parameter ranges over the reals, or over a half-line, as
/// far as its own flags go, and is real under the assumptions
/// (`_real_parameter`).
fn real_parameter(s: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is(s, Predicate::integer) == Some(true)
        || is(s, Predicate::rational) == Some(true)
        || is(s, Predicate::irrational) == Some(true)
    {
        return Ok(false);
    }
    if is(s, Predicate::nonzero) == Some(true)
        && !(is(s, Predicate::positive) == Some(true) || is(s, Predicate::negative) == Some(true))
    {
        return Ok(false);
    }
    Ok(is(s, Predicate::extended_real) == Some(true) || ask(&element(s, &reals())?, assumptions)? == Some(true))
}

/// Whether every factor of the real polynomial in the parameters is proved
/// positive, negative or without a real zero under the assumptions
/// (`_nonzero`).
fn nonzero_polynomial(polynomial: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let stated: Vec<Basic> = with_facts(assumptions, &[]);
    for base in factors_of_polynomial(polynomial)? {
        if base.free_symbols().is_empty() {
            if is(&base, Predicate::zero) != Some(false) {
                return Ok(false);
            }
            continue;
        }
        let opposite: Basic = expand(&mul(&[int(-1), base.clone()])?)?;
        let zero: Basic = Basic::zero();
        let candidates: Vec<Basic> = vec![
            gt(&base, &zero)?,
            lt(&base, &zero)?,
            gt(&opposite, &zero)?,
            lt(&opposite, &zero)?,
        ];
        if candidates.iter().any(|fact| stated.contains(fact)) {
            // the sign is one of the assumptions (the cell of a case)
            continue;
        }
        if ask(&gt(&base, &zero)?, assumptions)? == Some(true) || ask(&lt(&base, &zero)?, assumptions)? == Some(true) {
            continue;
        }
        // beyond ask: no real zero where the assumptions hold, by the
        // decision procedure for polynomial relations
        if feasible(&[unevaluated_eq(&base, &zero)], assumptions)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `false` when the facts are proved to hold nowhere under the
/// assumptions (`_feasible`).
fn feasible(facts: &[Basic], assumptions: &[Basic]) -> PolyResult<bool> {
    let formula: Basic = and_(facts);
    let mut all: BTreeSet<Basic> = formula.free_symbols();
    all.extend(and_(&with_facts(assumptions, &[])).free_symbols());
    let symbols: Vec<Basic> = sorted_symbols(&all);
    let plain: Vec<(Basic, Basic)> = crate::integrals::conditions::plain_symbols(&symbols);
    let rule: HashMap<Basic, Basic> = plain.iter().cloned().collect();
    let given: Vec<Basic> = crate::integrals::conditions::with_symbol_facts(assumptions, &symbols, &plain)?;
    let verdict = crate::assumptions::sat::satisfiable(&replace(&formula, &rule)?, &given, None)?;
    Ok(!matches!(verdict, crate::assumptions::sat::Sat::Unsatisfiable))
}

/// Whether the expression in the real parameters (a pole in radicals) is
/// proved a continuous function of them where the assumptions hold (with
/// `real`, a real-valued one) (`_continuous`).
fn continuous(e: &Basic, assumptions: &[Basic], real: bool) -> PolyResult<bool> {
    if e.free_symbols().is_empty() {
        return Ok(!is_bad(e) && (!real || is(e, Predicate::extended_real) == Some(true)));
    }
    if matches!(e.head(), Head::Symbol(_) | Head::Dummy(..)) {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        for part in e.args() {
            if !continuous(part, assumptions, real)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if let Some(q) = exponent.as_rational() {
            if crate::numbers::rat_is_negative(q) {
                // a denominator: its real or its imaginary part never zero
                let Some((re_part, im_part)) = real_and_imaginary(base)? else {
                    return Ok(false);
                };
                let mut either: bool = false;
                for part in [&re_part, &im_part] {
                    if *part != Basic::zero() && nonzero_polynomial(part, assumptions)? {
                        either = true;
                        break;
                    }
                }
                if !either {
                    return Ok(false);
                }
            }
            if exponent.is_integer_value() {
                return continuous(base, assumptions, real);
            }
            if !continuous(base, assumptions, true)? {
                return Ok(false);
            }
            return Ok(!real || ask(&ge(base, &Basic::zero())?, assumptions)? == Some(true));
        }
    }
    Ok(false)
}

/// Whether the places of the poles against the unit circle, read at one
/// sample of the parameters, are proved for every value satisfying the
/// assumptions (`_placement_proved`).
fn placement_proved(
    e: &Basic,
    x: &Basic,
    found: &[Pole],
    parameters: &[Basic],
    assumptions: &[Basic],
) -> PolyResult<bool> {
    if !convex_region(assumptions)? {
        return Ok(false);
    }
    for p in parameters {
        if !real_parameter(p, assumptions)? {
            return Ok(false);
        }
    }
    let Some(guards) = crossing_guards(e, x, parameters)? else {
        return Ok(false);
    };
    let proved = within(budget(), || {
        for alternatives in &guards {
            let mut any: bool = false;
            for polynomial in alternatives {
                if nonzero_polynomial(polynomial, assumptions)? {
                    any = true;
                    break;
                }
            }
            if !any {
                return Ok(false);
            }
        }
        for pole in found {
            if !continuous(&pole.point, assumptions, false)? {
                return Ok(false);
            }
        }
        Ok(true)
    })?;
    Ok(proved == Some(true))
}

/// A piece of the real line of the parameter: `(lower end, upper end,
/// value)`, a point being a piece whose ends are equal.
type Piece = (Basic, Basic, Option<Basic>);

/// The integral in the cases of the only parameter `s`, the real line cut
/// where a pole may cross the unit circle, neighbouring cases with equal
/// values joined (`_interval_cases`).
fn interval_cases(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
    s: &Basic,
) -> OptCV {
    let Some(points) = crossings(e, x, s)? else {
        return Ok(None);
    };
    let mut pieces: Vec<Piece> = Vec::new();
    let mut ends: Vec<Basic> = vec![neg_oo()];
    ends.extend(points);
    ends.push(oo());
    for i in 0..ends.len() - 1 {
        let (lo, hi) = (&ends[i], &ends[i + 1]);
        if i > 0 {
            pieces.push((
                lo.clone(),
                lo.clone(),
                value_at(e, x, lower, upper, k, assumptions, s, lo)?,
            ));
        }
        let mut interval: Vec<Basic> = Vec::new();
        if *lo != neg_oo() {
            interval.push(gt(s, lo)?);
        }
        if *hi != oo() {
            interval.push(lt(s, hi)?);
        }
        let mut value: Option<Basic> = None;
        if ask(&and_(&interval), assumptions)? != Some(false) {
            let (found, _) = period_value(e, x, lower, upper, k, &with_facts(assumptions, &interval))?;
            if let Some(found) = found {
                if is_true(&found.condition) {
                    value = Some(found.value);
                }
            }
        }
        pieces.push((lo.clone(), hi.clone(), value));
    }
    joined_pieces(&pieces, s, assumptions)
}

/// The cases of the parameter `s` from the pieces of its real line in
/// order, a cut being a piece whose ends are equal and the value `None`
/// where there is none: the neighbouring pieces with equal values joined,
/// the pieces with one value one case (`_joined_pieces`).
fn joined_pieces(pieces: &[Piece], s: &Basic, assumptions: &[Basic]) -> OptCV {
    let pieces: Vec<Piece> = pieces.to_vec();
    // (start, start closed, end, end closed, value)
    let mut joined: Vec<(Basic, bool, Basic, bool, Basic)> = Vec::new();
    let mut adjacent: bool = false;
    for (lo, hi, value) in pieces {
        let Some(value) = value else {
            adjacent = false;
            continue;
        };
        if adjacent {
            let (start, start_closed, end, end_closed, current) = joined[joined.len() - 1].clone();
            let last: usize = joined.len() - 1;
            if lo == hi {
                let at_cut: Basic = replace1(&current, s, &lo)?;
                if !is_bad(&at_cut) && same(&at_cut, &value, &with_facts(assumptions, &[eq(s, &lo)?]))? {
                    joined[last] = (start, start_closed, lo.clone(), true, current);
                    continue;
                }
            } else if start == end {
                let at_cut: Basic = replace1(&value, s, &lo)?;
                if !is_bad(&at_cut) && same(&at_cut, &current, &with_facts(assumptions, &[eq(s, &lo)?]))? {
                    joined[last] = (start, true, hi.clone(), false, value);
                    continue;
                }
            } else if end_closed {
                let interval: Vec<Basic> = if hi == oo() {
                    vec![gt(s, &lo)?]
                } else {
                    vec![gt(s, &lo)?, lt(s, &hi)?]
                };
                if same(&value, &current, &with_facts(assumptions, &interval))? {
                    joined[last] = (start, start_closed, hi.clone(), false, current);
                    continue;
                }
            }
        }
        let point: bool = lo == hi;
        joined.push((lo, point, hi, point, value));
        adjacent = true;
    }
    if joined.is_empty() {
        return Ok(None);
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (start, start_closed, end, end_closed, value) in joined {
        if start == end {
            cases.push((value, eq(s, &start)?));
            continue;
        }
        let mut bounds: Vec<Basic> = Vec::new();
        if start != neg_oo() {
            bounds.push(if start_closed { ge(s, &start)? } else { gt(s, &start)? });
        }
        if end != oo() {
            bounds.push(if end_closed { le(s, &end)? } else { lt(s, &end)? });
        }
        cases.push((value, and_(&bounds)));
    }
    grouped_cases(cases)
}

/// One case for the pieces with one value which are not neighbours, the
/// cases in their order; a `Piecewise` of them unless there is one
/// (the end of `_joined_pieces` and of `_guard_cases`).
fn grouped_cases(cases: Vec<(Basic, Basic)>) -> OptCV {
    let mut grouped: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in cases {
        match grouped.iter().position(|(other, _)| *other == value) {
            Some(n) => {
                let joined: Basic = or_(&[grouped[n].1.clone(), condition]);
                grouped[n].1 = joined;
            }
            None => grouped.push((value, condition)),
        }
    }
    if grouped.len() == 1 {
        let (value, condition) = grouped.remove(0);
        return Ok(Some(ConditionalValue::new(value, condition)));
    }
    let conditions: Vec<Basic> = grouped.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&grouped)?,
        or_(&conditions),
    )))
}

/// The integral at `s = point`; `None` when it has no value found or the
/// problem is not defined there (`_value_at`).
fn value_at(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
    s: &Basic,
    point: &Basic,
) -> R2 {
    if ask(&eq(s, point)?, assumptions)? == Some(false) {
        return Ok(None);
    }
    let at_point: Basic = replace1(e, s, point)?;
    if is_bad(&at_point) {
        return Ok(None);
    }
    if !at_point.has(x) {
        return Ok(Some(mul(&[at_point, sub(upper, lower)?])?));
    }
    let (found, _) = period_value(&at_point, x, lower, upper, k, assumptions)?;
    Ok(found.filter(|f| is_true(&f.condition)).map(|f| f.value))
}

/// The assumptions with more facts (`_with_facts`).
pub(crate) fn with_facts(assumptions: &[Basic], facts: &[Basic]) -> Vec<Basic> {
    let mut items: Vec<Basic> = assumptions.to_vec();
    items.extend(facts.iter().cloned());
    items
}

/// The integral in the cases `s > 0`, `s < 0` and `s = 0` of the real
/// parameter `s`, joined when they agree (`_sign_cases`).
fn sign_cases(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
    splits: usize,
    s: &Basic,
) -> OptCV {
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (condition, sign) in [(gt(s, &Basic::zero())?, 1), (lt(s, &Basic::zero())?, -1)] {
        if ask(&condition, assumptions)? == Some(false) {
            continue;
        }
        let Some(value) = period_cases(
            e,
            x,
            lower,
            upper,
            k,
            &with_fact(assumptions, s, &condition, sign)?,
            splits - 1,
        )?
        else {
            return Ok(None);
        };
        if !is_true(&value.condition) {
            return Ok(None);
        }
        cases.push((value.value, condition));
    }
    let mut complete: bool = true;
    let at_zero: Basic = replace1(e, s, &Basic::zero())?;
    let zero_case: Basic = eq(s, &Basic::zero())?;
    if ask(&zero_case, assumptions)? == Some(false) {
    } else if !at_zero.has(x) {
        if is_bad(&at_zero) {
            // the problem is not defined at s = 0: no case there
            complete = false;
        } else {
            cases.push((mul(&[at_zero, sub(upper, lower)?])?, zero_case.clone()));
        }
    } else {
        let Some(value) = period_cases(&at_zero, x, lower, upper, k, assumptions, splits - 1)? else {
            return Ok(None);
        };
        if !is_true(&value.condition) {
            return Ok(None);
        }
        cases.push((value.value, zero_case.clone()));
    }
    if cases.is_empty() {
        return Ok(None);
    }
    let mut covered: Basic = if complete { true_() } else { ne(s, &Basic::zero())? };
    if !known_real(s, assumptions)? {
        covered = and_(&[covered, element(s, &reals())?]);
    }
    let first: Basic = cases[0].0.clone();
    let mut all_same: bool = true;
    for (value, c) in &cases[1..] {
        let other: Basic = if matches!(c.head(), Head::Relational(RelOp::Eq)) {
            replace1(&first, s, &Basic::zero())?
        } else {
            first.clone()
        };
        if !same(value, &other, &with_fact(assumptions, s, c, 1)?)? {
            all_same = false;
            break;
        }
    }
    if all_same {
        return Ok(Some(ConditionalValue::new(first, covered)));
    }
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&cases)?,
        covered,
    )))
}

/// The assumptions with the sign `fact` of `s` added, and `Abs(s)` in
/// them written `sign*s` (`_with_fact`).
fn with_fact(assumptions: &[Basic], s: &Basic, fact: &Basic, sign: i64) -> PolyResult<Vec<Basic>> {
    let absolute: Basic = crate::functions::elementary::complexes::abs_(s)?;
    let signed: Basic = mul(&[int(sign), s.clone()])?;
    let mut items: Vec<Basic> = Vec::new();
    for item in assumptions {
        items.push(replace1(item, &absolute, &signed)?);
    }
    items.push(fact.clone());
    Ok(items)
}

/// Whether the two values are equal by `simplify`, the parameters the
/// assumptions make positive, negative or real taken as such (`_same`).
fn same(value: &Basic, other: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let mut symbols: BTreeSet<Basic> = value.free_symbols();
    symbols.extend(other.free_symbols());
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for p in sorted_symbols(&symbols) {
        if is(&p, Predicate::positive) == Some(true) || is(&p, Predicate::negative) == Some(true) {
            continue;
        }
        let name: String = symbol_name(&p);
        if ask(&gt(&p, &Basic::zero())?, assumptions)? == Some(true) {
            rule.insert(p, dummy(&name, &[(Predicate::positive, true)]));
        } else if ask(&lt(&p, &Basic::zero())?, assumptions)? == Some(true) {
            rule.insert(p, dummy(&name, &[(Predicate::negative, true)]));
        } else if known_real(&p, assumptions)? {
            rule.insert(p, dummy(&name, &[(Predicate::real, true)]));
        }
    }
    let difference: Basic = replace(&sub(value, other)?, &rule)?;
    let simplified: Option<Basic> = within(eighth(), || simplify(&difference))?;
    Ok(simplified == Some(Basic::zero()))
}

/// `e` with its trigonometric functions rewritten through `sin` and
/// `cos` and expanded; `None` when one of another argument than `x` is
/// left.
fn trigonometric_form(e: &Basic, x: &Basic) -> R2 {
    let g: Basic = expand_trig(&rewrite_to(&rewrite_to(e, "cos")?, "sin")?)?;
    for node in g.atoms(Some(
        &|n: &Basic| matches!(n.head(), Head::Function(f) if TRIGONOMETRIC.contains(f)),
    )) {
        let plain: bool = (node.is_function(Function::Sin) || node.is_function(Function::Cos)) && node.args()[0] == *x;
        if node.has(x) && !plain {
            return Ok(None);
        }
    }
    Ok(Some(g))
}

fn sin_cos_rule(x: &Basic, sine: Basic, cosine: Basic) -> PolyResult<HashMap<Basic, Basic>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(crate::functions::elementary::trigonometric::sin(x)?, sine);
    rule.insert(crate::functions::elementary::trigonometric::cos(x)?, cosine);
    Ok(rule)
}

/// The integrand over a period as a rational function of `z = exp(I*x)`,
/// `dx = dz/(I*z)` included (`_period_fraction`).
fn period_fraction(e: &Basic, x: &Basic, z: &Basic) -> PolyResult<Option<Fraction>> {
    let Some(g) = trigonometric_form(e, x)? else {
        return Ok(None);
    };
    let reciprocal: Basic = inverse(z)?;
    let rule = sin_cos_rule(
        x,
        mul(&[sub(z, &reciprocal)?, inverse(&mul(&[int(2), i_unit()])?)?])?,
        mul(&[add(&[z.clone(), reciprocal])?, Basic::half()])?,
    )?;
    let substituted: Basic = mul(&[replace(&g, &rule)?, inverse(&mul(&[i_unit(), z.clone()])?)?])?;
    if substituted.has(x) {
        return Ok(None);
    }
    rational_function(&substituted, z)
}

/// The value over `k` periods; with `None`, the parameters of the poles
/// whose place against the unit circle was undecided (`_period_value`).
fn period_value(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    k: i64,
    assumptions: &[Basic],
) -> PolyResult<(Option<ConditionalValue>, Vec<Basic>)> {
    let z: Basic = fresh("z", false);
    let Some(fraction) = period_fraction(e, x, &z)? else {
        return Ok((None, Vec::new()));
    };
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok((None, Vec::new()));
    };
    let mut locator: Locator = Locator::new(assumptions);
    let mut total: Basic = Basic::zero();
    for p in &found {
        let Some(inside) = locator.inside_unit_circle(p)? else {
            return Ok((None, sorted_symbols(&p.point.free_symbols())));
        };
        if inside {
            let Some(value) = residue(&fraction, p, &Basic::one(), &z, None)? else {
                return Ok((None, Vec::new()));
            };
            total = add(&[total, value])?;
        }
    }
    let parameters: Vec<Basic> = sorted_symbols(&without(e.free_symbols(), x));
    if locator.sampled && parameters.len() == 1 {
        // a place decided at a sample holds where the poles do not cross
        // the unit circle: the assumptions must keep the parameter on one
        // side of every value where one may
        let s: &Basic = &parameters[0];
        let Some(points) = crossings(e, x, s)? else {
            return Ok((None, Vec::new()));
        };
        for c in &points {
            if ask(&gt(s, c)?, assumptions)?.is_none() && ask(&lt(s, c)?, assumptions)?.is_none() {
                return Ok((None, vec![s.clone()]));
            }
        }
    }
    let proved: bool = locator.sampled && parameters.len() > 1;
    if proved && !placement_proved(e, x, &found, &parameters, assumptions)? {
        // with two or more parameters the places read at a sample are kept
        // only when they are proved for the whole set of the assumptions
        // (1/(c + d*cos(x)) under c > 1 was 2*pi/sqrt(c**2 - d**2) for
        // every real d; for Abs(d) >= c a pole is on the circle)
        return Ok((None, parameters));
    }
    let value: Basic = mul(&[int(2), pi(), i_unit(), int(k), total])?;
    let result: ConditionalValue = ConditionalValue::new(tidy(&value, assumptions)?, true_());
    if proved {
        // and the value must agree with a quadrature (not only not
        // disagree): a pole on the circle at the sample which a rounding
        // error placed diverges, and nothing is then checked
        let kept: bool = confirmed(&result.value, e, x, lower, upper, assumptions)?;
        return Ok((if kept { Some(result) } else { None }, Vec::new()));
    }
    let result = checked(result, e, x, lower, upper, assumptions, &locator, None, false)?;
    Ok((result, Vec::new()))
}

/// The real values of the only parameter `s` at which a pole in `z =
/// exp(I*x)` may meet the unit circle, sorted; `None` when they are not
/// found in radicals: the real roots of the crossing polynomials
/// (`crossing_guards`, a superset of the crossings) (`_crossings`).
fn crossings(e: &Basic, x: &Basic, s: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(guards) = crossing_guards(e, x, std::slice::from_ref(s))? else {
        return Ok(None);
    };
    let mut points: Vec<(f64, Basic)> = Vec::new();
    for alternatives in &guards {
        let found = caught((|| {
            let mut product: Basic = alternatives[0].clone();
            for other in &alternatives[1..] {
                // the common real roots
                product = crate::polys::polytools::gcd_expr(&product, other, std::slice::from_ref(s))?;
            }
            if !product.has(s) {
                return Ok(None);
            }
            let polynomial = crate::polys::polytools::Poly::new(&product, std::slice::from_ref(s))?;
            let degree: i64 = polynomial.degree(0)?;
            let found = crate::polys::polyroots::roots(&product, std::slice::from_ref(s), true, true, None)?;
            Ok(Some((degree, found)))
        })())?;
        let Some(found) = found else {
            return Ok(None);
        };
        let Some((degree, found)) = found else {
            continue;
        };
        if found.iter().map(|(_, m)| *m as i64).sum::<i64>() != degree {
            return Ok(None);
        }
        for (root, _) in found.iter() {
            let real: Option<bool> = is(root, Predicate::extended_real);
            if !root.free_symbols().is_empty() || real == Some(false) {
                continue;
            }
            let Some(value) = crate::core::evalf::numeric_value(root, 120) else {
                return Ok(None);
            };
            let (re_part, im_part) = crate::core::evalf::parts(&value);
            if real != Some(true) {
                if im_part.to_f64().value().abs() > 1e-30 {
                    continue;
                }
                if !im_part.repr().significand().is_zero() {
                    // a real root which evaluates with a rounding error in
                    // the imaginary part, or a complex one close to the line
                    return Ok(None);
                }
            }
            if points.iter().all(|(_, other)| other != root) {
                points.push((re_part.to_f64().value(), root.clone()));
            }
        }
    }
    if points.len() > MAX_CROSSINGS {
        return Ok(None);
    }
    points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(Some(points.into_iter().map(|(_, r)| r).collect()))
}

/// The crossing polynomials of the rational function `e` of `sin(x)` and
/// `cos(x)`: lists of real polynomials in the real `parameters` such that
/// a pole in `z = exp(I*x)` can meet the unit circle, or leave to
/// infinity, only where every polynomial of one of the lists vanishes;
/// `None` when they are not found (`_crossing_guards`).
fn crossing_guards(e: &Basic, x: &Basic, parameters: &[Basic]) -> PolyResult<Option<Vec<Vec<Basic>>>> {
    let Some(g) = trigonometric_form(e, x)? else {
        return Ok(None);
    };
    let t: Basic = fresh("t", true);
    let square: Basic = add(&[int(1), pow(&t, &int(2))?])?;
    let rule = sin_cos_rule(
        x,
        mul(&[int(2), t.clone(), inverse(&square)?])?,
        mul(&[sub(&int(1), &pow(&t, &int(2))?)?, inverse(&square)?])?,
    )?;
    let substituted: Basic = replace(&g, &rule)?;
    let mut free: BTreeSet<Basic> = substituted.free_symbols();
    free.remove(&t);
    for p in parameters {
        free.remove(p);
    }
    if substituted.has(x) || !free.is_empty() {
        return Ok(None);
    }
    let Some(reduced) = within(budget(), || cancel(&substituted))? else {
        return Ok(None);
    };
    let Some((u, v)) = real_and_imaginary(&numer_denom(&reduced)?.1)? else {
        return Ok(None);
    };
    let zero: Basic = Basic::zero();
    let mut guards: Vec<Vec<Basic>> = Vec::new();
    let ts = std::slice::from_ref(&t);
    let gathered: PolyResult<Option<()>> = (|| {
        use crate::polys::polytools::Poly;
        if u != zero && v != zero {
            if u.has(&t) && v.has(&t) {
                let common: Basic = crate::polys::polytools::resultant_expr(&u, &v, ts)?;
                if common == zero {
                    return Ok(None);
                }
                guards.push(vec![common]);
            } else {
                guards.push([&u, &v].iter().filter(|p| !p.has(&t)).map(|p| (*p).clone()).collect());
            }
            let (first, second) = (Poly::new(&u, ts)?, Poly::new(&v, ts)?);
            let top: i64 = first.degree(0)?.max(second.degree(0)?);
            if top > 0 {
                let mut leading: Vec<Basic> = Vec::new();
                for polynomial in [&first, &second] {
                    if polynomial.degree(0)? == top {
                        leading.push(polynomial.LC()?);
                    }
                }
                guards.push(leading);
            }
        } else {
            let (content, factors) = crate::polys::polytools::sqf_list(&add(&[u.clone(), v.clone()])?, ts)?;
            guards.push(vec![content]);
            for (part, _) in factors {
                let polynomial = Poly::new(&part, ts)?;
                guards.push(vec![polynomial.LC()?]);
                if polynomial.degree(0)? >= 2 {
                    guards.push(vec![crate::polys::polytools::discriminant_expr(&part, ts)?]);
                }
            }
        }
        Ok(Some(()))
    })();
    match caught(gathered)? {
        Some(Some(())) => {}
        _ => return Ok(None),
    }
    let Some(fraction) = period_fraction(e, x, &fresh("z", false))? else {
        return Ok(None);
    };
    let coefficients: &[Basic] = &fraction.denominator.coefficients;
    for coefficient in [&coefficients[0], &coefficients[coefficients.len() - 1]] {
        let Some((re_part, im_part)) = real_and_imaginary(coefficient)? else {
            return Ok(None);
        };
        if re_part != zero || im_part != zero {
            // (identically zero: a pole which stays at 0)
            guards.push(vec![re_part, im_part]);
        }
    }
    // and where two poles may exchange their expressions in radicals: a
    // root jumps where its radicand crosses the negative real axis, hence
    // where the imaginary part of a complex radicand vanishes
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let parameter_set: BTreeSet<Basic> = parameters.iter().cloned().collect();
    for p in &found {
        for node in atoms_pow(&p.point) {
            if node.args()[1].is_integer_value() || node.args()[0].free_symbols().is_empty() {
                continue;
            }
            let Some((re_part, im_part)) = real_and_imaginary(&node.args()[0])? else {
                continue;
            };
            let mut symbols: BTreeSet<Basic> = re_part.free_symbols();
            symbols.extend(im_part.free_symbols());
            if im_part.free_symbols().is_empty() || !symbols.is_subset(&parameter_set) {
                // a real radicand, one which is never real, or a nested one
                continue;
            }
            guards.push(vec![im_part]);
        }
    }
    let mut cleaned: Vec<Vec<Basic>> = Vec::new();
    for alternatives in guards {
        let mut polynomials: Vec<Basic> = Vec::new();
        for polynomial in &alternatives {
            let expanded: Basic = expand(polynomial)?;
            if expanded != zero {
                polynomials.push(expanded);
            }
        }
        if polynomials.iter().any(|p| !p.free_symbols().is_subset(&parameter_set)) {
            return Ok(None);
        }
        if polynomials.iter().any(|p| p.free_symbols().is_empty()) {
            // a nonzero constant: never zero
            continue;
        }
        if polynomials.is_empty() {
            // identically zero: a pole on the circle for every value
            return Ok(None);
        }
        cleaned.push(polynomials);
    }
    Ok(Some(cleaned))
}

/// The real and the imaginary part, for real values of the symbols, of a
/// polynomial with Gaussian rational coefficients (`I` written as a
/// symbol `w` and reduced by `w**2 = -1`); `None` when `c` is not such a
/// polynomial (`_real_and_imaginary`).
fn real_and_imaginary(c: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let w: Basic = fresh("w", false);
    let written: Basic = expand(&replace1(c, &i_unit(), &w)?)?;
    if written.has(&i_unit()) {
        return Ok(None);
    }
    if !written.has(&w) {
        return Ok(Some((written, Basic::zero())));
    }
    let Some(coefficients) =
        caught(crate::polys::polytools::Poly::new(&written, std::slice::from_ref(&w)).and_then(|p| p.all_coeffs()))?
    else {
        return Ok(None);
    };
    let mut real: Vec<Basic> = Vec::new();
    let mut imaginary: Vec<Basic> = Vec::new();
    for (k, coefficient) in coefficients.iter().rev().enumerate() {
        let sign: Basic = int(if k % 4 == 2 || k % 4 == 3 { -1 } else { 1 });
        let term: Basic = mul(&[sign, coefficient.clone()])?;
        if k % 2 == 0 {
            real.push(term);
        } else {
            imaginary.push(term);
        }
    }
    Ok(Some((expand(&add(&real)?)?, expand(&add(&imaginary)?)?)))
}

// ---------------------------------------------------------------------------
// 5. Rational functions of sin and cos over a part of a period

// PORTED FROM SYMPY: none; through sympy_extras/integrals/residues.py
// (partial_period_integral and its helpers, original)

/// The most quarter periods into which the range of
/// `partial_period_integral` is cut (`_MAX_QUARTERS`).
const MAX_QUARTERS: i64 = 4;

/// The integrand of a piece of the range in `t = tan(y/2)`, in partial
/// fractions: polynomial terms `c*t**j`, the terms `c*t**j/(t**2 + 1)**m`
/// with `j` 0 or 1, and at most one fraction
/// `(alpha*t + beta)/(p*t**2 + q*t + r)` whose denominator has the
/// parameter; the ends in `t` and the halves of the ends in `y`
/// (`_HalfAngleForm`).
struct HalfAngleForm {
    t: Basic,
    lower: Basic,
    upper: Basic,
    lower_angle: Basic,
    upper_angle: Basic,
    polynomial: Vec<(Basic, usize)>,
    fixed: Vec<(Basic, usize, usize)>,
    numerator: (Basic, Basic),
    denominator: Option<(Basic, Basic, Basic)>,
}

impl HalfAngleForm {
    fn finite(&self) -> bool {
        self.lower != neg_oo() && self.upper != oo()
    }

    /// Whether every term has an antiderivative with a limit at infinity.
    fn decays(&self) -> bool {
        self.polynomial.is_empty()
            && self.numerator.0 == Basic::zero()
            && !self.fixed.iter().any(|(_, j, m)| *j == 1 && *m == 1)
            && self.denominator.as_ref().is_none_or_nonzero()
    }
}

trait NoneOrNonzero {
    fn is_none_or_nonzero(&self) -> bool;
}

impl NoneOrNonzero for Option<&(Basic, Basic, Basic)> {
    fn is_none_or_nonzero(&self) -> bool {
        match self {
            None => true,
            Some((p, _, _)) => *p != Basic::zero(),
        }
    }
}

fn half() -> Basic {
    Basic::half()
}

fn square_root(e: &Basic) -> R {
    pow(e, &half())
}

fn coefficient_at(cs: &[(usize, Basic)], degree: usize) -> Basic {
    cs.iter()
        .find(|(d, _)| *d == degree)
        .map(|(_, c)| c.clone())
        .unwrap_or_else(Basic::zero)
}

fn half_tangent(angle: &Basic) -> R {
    if *angle == pi() {
        return Ok(oo());
    }
    if *angle == neg(&pi())? {
        return Ok(neg_oo());
    }
    crate::functions::elementary::trigonometric::tan(&mul(&[angle.clone(), half()])?)
}

fn half_angle_rule(y: &Basic, t: &Basic) -> PolyResult<HashMap<Basic, Basic>> {
    let square: Basic = add(&[int(1), pow(t, &int(2))?])?;
    sin_cos_rule(
        y,
        mul(&[int(2), t.clone(), inverse(&square)?])?,
        mul(&[sub(&int(1), &pow(t, &int(2))?)?, inverse(&square)?])?,
    )
}

/// The rational function `e` of `sin(y)` and `cos(y)` over `(lower,
/// upper)`, a range inside `[-pi, pi]`, as a `HalfAngleForm` (`dy = 2
/// dt/(1 + t**2)` included); `None` when its partial fractions are not of
/// that form (`_half_angle_form`).
fn half_angle_form(e: &Basic, y: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<Option<HalfAngleForm>> {
    let t: Basic = fresh("t", true);
    let square: Basic = add(&[int(1), pow(&t, &int(2))?])?;
    let rule = half_angle_rule(y, &t)?;
    let h: Basic = mul(&[replace(e, &rule)?, int(2), inverse(&square)?])?;
    if h.has(y) {
        return Ok(None);
    }
    let decomposed = match caught(within(budget(), || {
        crate::polys::partfrac::apart(&cancel(&h)?, Some(&t), false)
    })) {
        Ok(Some(Some(d))) => d,
        Ok(_) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut form = HalfAngleForm {
        t: t.clone(),
        lower: half_tangent(lower)?,
        upper: half_tangent(upper)?,
        lower_angle: mul(&[lower.clone(), half()])?,
        upper_angle: mul(&[upper.clone(), half()])?,
        polynomial: Vec::new(),
        fixed: Vec::new(),
        numerator: (Basic::zero(), Basic::zero()),
        denominator: None,
    };
    for term in args_of(&decomposed, true) {
        let (numerator, denominator) = numer_denom(&term)?;
        let (constant, rest) = crate::core::expr::as_independent(&denominator, &t, false)?;
        let (Some(top), Some(bottom)) = (coefficients(&numerator, &t)?, coefficients(&rest, &t)?) else {
            return Ok(None);
        };
        if top.is_empty() || bottom.is_empty() {
            return Ok(None);
        }
        let degree: usize = bottom.iter().map(|(d, _)| *d).max().unwrap_or(0);
        let top_degree: usize = top.iter().map(|(d, _)| *d).max().unwrap_or(0);
        let scale: Basic = inverse(&mul(&[constant.clone(), coefficient_at(&bottom, degree)])?)?;
        if degree == 0 {
            for (j, c) in &top {
                form.polynomial.push((mul(&[c.clone(), scale.clone()])?, *j));
            }
        } else if degree % 2 == 0
            && expand(&add(&[
                rest.clone(),
                mul(&[
                    int(-1),
                    coefficient_at(&bottom, degree),
                    pow(&square, &int((degree / 2) as i64))?,
                ])?,
            ])?)?
                == Basic::zero()
        {
            if top_degree > 1 {
                return Ok(None);
            }
            for (j, c) in &top {
                form.fixed.push((mul(&[c.clone(), scale.clone()])?, *j, degree / 2));
            }
        } else if degree <= 2 && top_degree <= 1 && form.denominator.is_none() {
            let inv: Basic = inverse(&constant)?;
            form.numerator = (
                mul(&[coefficient_at(&top, 1), inv.clone()])?,
                mul(&[coefficient_at(&top, 0), inv])?,
            );
            form.denominator = Some((
                coefficient_at(&bottom, 2),
                coefficient_at(&bottom, 1),
                coefficient_at(&bottom, 0),
            ));
        } else {
            return Ok(None);
        }
    }
    Ok(Some(form))
}

type Chart = (Basic, Basic, Basic);

/// The range cut at the multiples of `pi/2` inside it and each piece moved
/// onto a part of `(0, pi/2)` by `x = y + j*pi/2`; `None` for more than
/// `MAX_QUARTERS` pieces (`_quarter_charts`).
fn quarter_charts(g: &Basic, x: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<Option<Vec<Chart>>> {
    use crate::functions::elementary::integers::{ceiling, floor};
    use crate::functions::elementary::trigonometric::{cos, sin};
    let quarter: Basic = mul(&[pi(), half()])?;
    let first = integer_of(&floor(&mul(&[lower.clone(), inverse(&quarter)?])?)?);
    let last = integer_of(&ceiling(&mul(&[upper.clone(), inverse(&quarter)?])?)?);
    let (Some(first), Some(last)) = (first, last) else {
        return Ok(None);
    };
    if !(0 < last - first && last - first <= MAX_QUARTERS) {
        return Ok(None);
    }
    let (sine, cosine) = (sin(x)?, cos(x)?);
    let turns: Vec<(Basic, Basic)> = vec![
        (sine.clone(), cosine.clone()),
        (cosine.clone(), neg(&sine)?),
        (neg(&sine)?, neg(&cosine)?),
        (neg(&cosine)?, sine.clone()),
    ];
    let mut charts: Vec<Chart> = Vec::new();
    for j in first..last {
        let shift: Basic = mul(&[int(j), quarter.clone()])?;
        let lo: Basic = if j > first { Basic::zero() } else { sub(lower, &shift)? };
        let hi: Basic = if j < last - 1 {
            quarter.clone()
        } else {
            sub(upper, &shift)?
        };
        let turn = &turns[j.rem_euclid(4) as usize];
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        rule.insert(sine.clone(), turn.0.clone());
        rule.insert(cosine.clone(), turn.1.clone());
        charts.push((replace(g, &rule)?, lo, hi));
    }
    Ok(Some(charts))
}

/// The forms of the pieces of the range (`_half_angle_forms`).
fn half_angle_forms(g: &Basic, x: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<Option<Vec<HalfAngleForm>>> {
    if is(&add(&[lower.clone(), pi()])?, Predicate::nonnegative) == Some(true)
        && is(&sub(&pi(), upper)?, Predicate::nonnegative) == Some(true)
    {
        if let Some(whole) = half_angle_form(g, x, lower, upper)? {
            if whole.finite() || whole.decays() {
                return Ok(Some(vec![whole]));
            }
        }
    }
    let Some(charts) = quarter_charts(g, x, lower, upper)? else {
        return Ok(None);
    };
    let mut forms: Vec<HalfAngleForm> = Vec::new();
    for (integrand, lo, hi) in &charts {
        let Some(form) = half_angle_form(integrand, x, lo, hi)? else {
            return Ok(None);
        };
        forms.push(form);
    }
    Ok(Some(forms))
}

/// `Integral(1/(t**2 + 1)**m, t)` as a rational function of `t` which
/// vanishes at infinity and a multiple of `atan(t)` (`_arctangent_power`).
fn arctangent_power(m: usize, t: &Basic) -> PolyResult<(Basic, Basic)> {
    let mut rational: Basic = Basic::zero();
    let mut angle: Basic = Basic::one();
    let square: Basic = add(&[int(1), pow(t, &int(2))?])?;
    for k in 1..m {
        let ratio: Basic = Basic::rational(int_of(2 * k as i64 - 1), int_of(2 * k as i64))?;
        rational = add(&[
            mul(&[
                t.clone(),
                inverse(&mul(&[int(2 * k as i64), pow(&square, &int(k as i64))?])?)?,
            ])?,
            mul(&[ratio.clone(), rational])?,
        ])?;
        angle = mul(&[ratio, angle])?;
    }
    Ok((rational, angle))
}

fn int_of(n: i64) -> crate::numbers::Int {
    crate::numbers::Int::from(n)
}

/// The sign of the real number `e` at the sample; `None` when it is zero,
/// not real or not computed reliably (`_sign_at`).
fn sign_at(e: &Basic, sample: &[(Basic, Basic)]) -> PolyResult<Option<i64>> {
    let rule: HashMap<Basic, Basic> = sample.iter().cloned().collect();
    let Some(value) = crate::numeric::reliable_value(&replace(e, &rule)?, 30, &[]) else {
        return Ok(None);
    };
    let (re_part, im_part) = crate::core::evalf::parts(&value);
    let (r, i) = (re_part.to_f64().value(), im_part.to_f64().value());
    if i.abs() > 1e-25 || r.abs() < 1e-25 {
        return Ok(None);
    }
    Ok(Some(if r > 0.0 { 1 } else { -1 }))
}

/// The real number `e` at the sample, the infinities kept (`_real_at`).
fn real_at(e: &Basic, sample: &[(Basic, Basic)]) -> PolyResult<Option<f64>> {
    if *e == oo() {
        return Ok(Some(f64::INFINITY));
    }
    if *e == neg_oo() {
        return Ok(Some(f64::NEG_INFINITY));
    }
    let rule: HashMap<Basic, Basic> = sample.iter().cloned().collect();
    let Some(number) = crate::core::evalf::numeric_value(&replace(e, &rule)?, 120) else {
        return Ok(None);
    };
    let (re_part, im_part) = crate::core::evalf::parts(&number);
    if im_part.to_f64().value().abs() > 1e-25 {
        return Ok(None);
    }
    Ok(Some(re_part.to_f64().value()))
}

/// `Integral((alpha*t + beta)/(p*t**2 + q*t + r), (t, T0, T1))` in its
/// real form, for the values of the parameter with the signs which `p`
/// and the discriminant have at the sample; `None` when a zero of the
/// denominator lies in the closed range there or the integral does not
/// converge at an infinite end (`_fraction_value`).
fn fraction_value(form: &HalfAngleForm, sample: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::exponential::log;
    use crate::functions::elementary::inverse::atan;
    let (alpha, beta) = (&form.numerator.0, &form.numerator.1);
    let Some((p, q, r)) = &form.denominator else {
        return Ok(Some(Basic::zero()));
    };
    let (lower, upper) = (&form.lower, &form.upper);
    let (Some(low), Some(high)) = (real_at(lower, sample)?, real_at(upper, sample)?) else {
        return Ok(None);
    };
    let tolerance: f64 = 1e-20;
    let outside = |root: &Basic| -> PolyResult<bool> {
        Ok(match real_at(root, sample)? {
            Some(number) => number < low - tolerance || number > high + tolerance,
            None => false,
        })
    };
    let q_at = |point: &Basic| -> R {
        add(&[
            mul(&[p.clone(), pow(point, &int(2))?])?,
            mul(&[q.clone(), point.clone()])?,
            r.clone(),
        ])
    };
    let zero: Basic = Basic::zero();
    if *p == zero {
        if *q == zero || !form.finite() || !outside(&mul(&[int(-1), r.clone(), inverse(q)?])?)? {
            return Ok(None);
        }
        let inv: Basic = inverse(q)?;
        return Ok(Some(add(&[
            mul(&[alpha.clone(), inv.clone(), sub(upper, lower)?])?,
            mul(&[
                add(&[beta.clone(), mul(&[int(-1), alpha.clone(), r.clone(), inv.clone()])?])?,
                inv,
                log(&mul(&[q_at(upper)?, inverse(&q_at(lower)?)?])?)?,
            ])?,
        ])?));
    }
    let discriminant: Basic = expand(&add(&[pow(q, &int(2))?, mul(&[int(-4), p.clone(), r.clone()])?])?)?;
    let (Some(sign), Some(leading)) = (sign_at(&discriminant, sample)?, sign_at(p, sample)?) else {
        return Ok(None);
    };
    let halved: Basic = inverse(&mul(&[int(2), p.clone()])?)?;
    let mut logarithms: Basic = zero.clone();
    if *alpha != zero {
        if !form.finite() {
            return Ok(None);
        }
        logarithms = mul(&[
            alpha.clone(),
            halved.clone(),
            log(&mul(&[q_at(upper)?, inverse(&q_at(lower)?)?])?)?,
        ])?;
    }
    let weight: Basic = add(&[beta.clone(), mul(&[int(-1), alpha.clone(), q.clone(), halved.clone()])?])?;
    let linear_at = |point: &Basic| -> R { add(&[mul(&[int(2), p.clone(), point.clone()])?, q.clone()]) };
    if sign < 0 {
        let width: Basic = square_root(&mul(&[int(-1), discriminant.clone()])?)?;
        let angle = |point: &Basic| -> R {
            if *point == oo() {
                return mul(&[int(leading), pi(), half()]);
            }
            if *point == neg_oo() {
                return mul(&[int(-leading), pi(), half()]);
            }
            atan(&mul(&[linear_at(point)?, inverse(&width)?])?)
        };
        return Ok(Some(add(&[
            logarithms,
            mul(&[int(2), weight, inverse(&width)?, sub(&angle(upper)?, &angle(lower)?)?])?,
        ])?));
    }
    let width: Basic = square_root(&discriminant)?;
    for k in [1i64, -1] {
        let root: Basic = mul(&[add(&[neg(q)?, mul(&[int(k), width.clone()])?])?, halved.clone()])?;
        if !outside(&root)? {
            return Ok(None);
        }
    }
    let quotient = |point: &Basic| -> R {
        mul(&[
            sub(&linear_at(point)?, &width)?,
            inverse(&add(&[linear_at(point)?, width.clone()])?)?,
        ])
    };
    let term: Basic = if form.finite() {
        log(&mul(&[quotient(upper)?, inverse(&quotient(lower)?)?])?)?
    } else {
        // at an infinite end the quotient tends to 1
        add(&[
            if *upper == oo() {
                zero.clone()
            } else {
                log(&quotient(upper)?)?
            },
            if *lower == neg_oo() {
                zero.clone()
            } else {
                neg(&log(&quotient(lower)?)?)?
            },
        ])?
    };
    Ok(Some(add(&[logarithms, mul(&[weight, inverse(&width)?, term])?])?))
}

/// The integral of the form over its range, for the values of the
/// parameter around the sample; `None` when it diverges or is not found
/// (`_half_angle_value`).
fn half_angle_value(form: &HalfAngleForm, sample: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::exponential::log;
    let (t, lower, upper) = (&form.t, &form.lower, &form.upper);
    if !form.finite() && !form.decays() {
        return Ok(None);
    }
    let difference = |antiderivative: &Basic| -> R {
        // (the rational antiderivatives vanish at infinity)
        let high: Basic = if *upper == oo() {
            Basic::zero()
        } else {
            replace1(antiderivative, t, upper)?
        };
        let low: Basic = if *lower == neg_oo() {
            Basic::zero()
        } else {
            replace1(antiderivative, t, lower)?
        };
        sub(&high, &low)
    };
    let square: Basic = add(&[int(1), pow(t, &int(2))?])?;
    let mut total: Vec<Basic> = Vec::new();
    for (c, j) in &form.polynomial {
        let antiderivative: Basic = mul(&[
            pow(t, &int(*j as i64 + 1))?,
            Basic::rational(int_of(1), int_of(*j as i64 + 1))?,
        ])?;
        total.push(mul(&[c.clone(), difference(&antiderivative)?])?);
    }
    for (c, j, m) in &form.fixed {
        if *j == 1 && *m == 1 {
            total.push(mul(&[
                c.clone(),
                half(),
                log(&mul(&[
                    add(&[int(1), pow(upper, &int(2))?])?,
                    inverse(&add(&[int(1), pow(lower, &int(2))?])?)?,
                ])?)?,
            ])?);
        } else if *j == 1 {
            let antiderivative: Basic = mul(&[
                Basic::rational(int_of(-1), int_of(2 * (*m as i64 - 1)))?,
                pow(&square, &int(1 - *m as i64))?,
            ])?;
            total.push(mul(&[c.clone(), difference(&antiderivative)?])?);
        } else {
            let (rational, angle) = arctangent_power(*m, t)?;
            total.push(mul(&[
                c.clone(),
                add(&[
                    difference(&rational)?,
                    mul(&[angle, sub(&form.upper_angle, &form.lower_angle)?])?,
                ])?,
            ])?);
        }
    }
    let Some(fraction) = fraction_value(form, sample)? else {
        return Ok(None);
    };
    total.push(fraction);
    Ok(Some(add(&total)?))
}

/// Polynomials in the parameter between whose real zeros the form and the
/// shape of its integral stay the same (`_half_angle_guards`).
fn half_angle_guards(form: &HalfAngleForm) -> PolyResult<Vec<Basic>> {
    let mut coefficients: Vec<Basic> = form.polynomial.iter().map(|(c, _)| c.clone()).collect();
    coefficients.extend(form.fixed.iter().map(|(c, _, _)| c.clone()));
    coefficients.push(form.numerator.0.clone());
    coefficients.push(form.numerator.1.clone());
    let mut guards: Vec<Basic> = Vec::new();
    for c in &coefficients {
        guards.push(numer_denom(c)?.1);
    }
    if let Some((p, q, r)) = &form.denominator {
        guards.push(if *p == Basic::zero() { q.clone() } else { p.clone() });
        if *p != Basic::zero() {
            guards.push(add(&[pow(q, &int(2))?, mul(&[int(-4), p.clone(), r.clone()])?])?);
        }
        for end in [&form.lower, &form.upper] {
            if *end != oo() && *end != neg_oo() {
                guards.push(add(&[
                    mul(&[p.clone(), pow(end, &int(2))?])?,
                    mul(&[q.clone(), end.clone()])?,
                    r.clone(),
                ])?);
            }
        }
    }
    Ok(guards)
}

/// The real roots of a polynomial in `s` with real numbers as
/// coefficients; `None` when they are not found (`_real_roots`).
fn real_roots_of(polynomial: &Basic, s: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let Some(cs) = coefficients(polynomial, s)? else {
        return Ok(None);
    };
    if cs.is_empty() || cs.iter().any(|(_, c)| !c.free_symbols().is_empty()) {
        return Ok(None);
    }
    let degree: usize = cs.iter().map(|(d, _)| *d).max().unwrap_or(0);
    if degree == 0 {
        return Ok(Some(Vec::new()));
    }
    let (c0, c1) = (coefficient_at(&cs, 0), coefficient_at(&cs, 1));
    if degree == 1 {
        return Ok(Some(vec![mul(&[int(-1), c0, inverse(&c1)?])?]));
    }
    if degree == 2 {
        let c2: Basic = coefficient_at(&cs, 2);
        let halved: Basic = inverse(&mul(&[int(2), c2.clone()])?)?;
        let inner: Basic = add(&[pow(&c1, &int(2))?, mul(&[int(-4), c2, c0])?])?;
        if let Some(proved) = crate::numeric::reliable_value(&inner, 30, &[]) {
            let (re_part, im_part) = crate::core::evalf::parts(&proved);
            if re_part.repr().significand().is_zero() && im_part.repr().significand().is_zero() {
                return Ok(Some(vec![mul(&[int(-1), c1, halved])?]));
            }
        }
        let relation: Basic = gt(&inner, &Basic::zero())?;
        let positive: Option<bool> = if matches!(relation.head(), Head::Relational(_)) {
            numerically(&relation)?
        } else {
            Some(is_true(&relation))
        };
        let Some(positive) = positive else {
            return Ok(None);
        };
        if !positive {
            return Ok(Some(Vec::new()));
        }
        let mut found: Vec<Basic> = Vec::new();
        for k in [-1i64, 1] {
            found.push(mul(&[
                add(&[neg(&c1)?, mul(&[int(k), square_root(&inner)?])?])?,
                halved.clone(),
            ])?);
        }
        return Ok(Some(found));
    }
    let expanded: Basic = expand(polynomial)?;
    let found = caught((|| {
        let typed = crate::polys::polytools::Poly::new(&expanded, std::slice::from_ref(s))?;
        let degree: i64 = typed.degree(0)?;
        let found = crate::polys::polyroots::roots(&expanded, std::slice::from_ref(s), true, true, None)?;
        Ok((degree, found))
    })())?;
    let Some((degree, found)) = found else {
        return Ok(None);
    };
    if found.iter().map(|(_, m)| *m as i64).sum::<i64>() != degree {
        return Ok(None);
    }
    let mut real: Vec<Basic> = Vec::new();
    for (root, _) in found.iter() {
        let known: Option<bool> = is(root, Predicate::extended_real);
        if known == Some(false) {
            continue;
        }
        let Some(value) = crate::core::evalf::numeric_value(root, 120) else {
            return Ok(None);
        };
        let (_, im_part) = crate::core::evalf::parts(&value);
        if known != Some(true) {
            if im_part.to_f64().value().abs() > 1e-30 {
                continue;
            }
            if !im_part.repr().significand().is_zero() {
                return Ok(None);
            }
        }
        real.push(root.clone());
    }
    Ok(Some(real))
}

/// The roots of the polynomial with the complex coefficients (the highest
/// degree first), by the Durand-Kerner iteration and Newton steps
/// (mpmath's `polyroots` in the Python); `None` without convergence.
fn complex_roots(coefficients: &[(f64, f64)]) -> Option<Vec<(f64, f64)>> {
    type C = (f64, f64);
    let mul_c = |a: C, b: C| -> C { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) };
    let div_c = |a: C, b: C| -> Option<C> {
        let d: f64 = b.0 * b.0 + b.1 * b.1;
        if d == 0.0 {
            return None;
        }
        Some(((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d))
    };
    let lead: C = coefficients[0];
    let monic: Vec<C> = coefficients
        .iter()
        .map(|c| div_c(*c, lead))
        .collect::<Option<Vec<C>>>()?;
    let n: usize = monic.len() - 1;
    let eval = |z: C| -> C {
        let mut v: C = (0.0, 0.0);
        for c in &monic {
            v = mul_c(v, z);
            v = (v.0 + c.0, v.1 + c.1);
        }
        v
    };
    let mut roots: Vec<C> = (0..n)
        .map(|k| {
            let angle: f64 = 0.4 + 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            (0.9 * angle.cos(), 0.9 * angle.sin())
        })
        .collect();
    for _ in 0..500 {
        let mut moved: f64 = 0.0;
        for i in 0..n {
            let mut denominator: C = (1.0, 0.0);
            for j in 0..n {
                if i != j {
                    denominator = mul_c(denominator, (roots[i].0 - roots[j].0, roots[i].1 - roots[j].1));
                }
            }
            let step: C = div_c(eval(roots[i]), denominator)?;
            roots[i] = (roots[i].0 - step.0, roots[i].1 - step.1);
            moved = moved.max(step.0.hypot(step.1));
        }
        if moved < 1e-15 {
            return Some(roots);
        }
    }
    None
}

/// Whether the rational function `e` of `sin(x)` and `cos(x)`, free of
/// parameters, has a pole in the closed range (or within `1e-9` of it in
/// `tan` of the half angle); `None` when the zeros of a denominator are
/// not found (`_pole_in_range`).
fn pole_in_range(e: &Basic, x: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<Option<bool>> {
    let Some(charts) = quarter_charts(e, x, lower, upper)? else {
        return Ok(None);
    };
    let t: Basic = fresh("t", true);
    let rule = half_angle_rule(x, &t)?;
    for (integrand, lo, hi) in &charts {
        let reduced = match caught(within(budget(), || cancel(&replace(integrand, &rule)?))) {
            Ok(Some(Some(r))) => r,
            Ok(_) => return Ok(None),
            Err(e) => return Err(e),
        };
        if reduced.has(x) {
            return Ok(None);
        }
        let cs = coefficients(&numer_denom(&reduced)?.1, &t)?;
        let (low, high) = (real_at(&half_tangent(lo)?, &[])?, real_at(&half_tangent(hi)?, &[])?);
        let (Some(cs), Some(low), Some(high)) = (cs, low, high) else {
            return Ok(None);
        };
        if cs.is_empty() {
            return Ok(None);
        }
        let top: usize = cs.iter().map(|(d, _)| *d).max().unwrap_or(0);
        let mut numbers: Vec<(f64, f64)> = Vec::new();
        for degree in (0..=top).rev() {
            let Some(number) = crate::core::evalf::numeric_value(&coefficient_at(&cs, degree), 120) else {
                return Ok(None);
            };
            let (re_part, im_part) = crate::core::evalf::parts(&number);
            numbers.push((re_part.to_f64().value(), im_part.to_f64().value()));
        }
        if numbers.len() == 1 {
            continue;
        }
        let Some(zeros) = complex_roots(&numbers) else {
            return Ok(None);
        };
        let margin: f64 = 1e-9;
        if zeros
            .iter()
            .any(|z| z.1.abs() < margin && low - margin <= z.0 && z.0 <= high + margin)
        {
            return Ok(Some(true));
        }
    }
    Ok(Some(false))
}

/// The integral at `s = point`, a value of the parameter where the form of
/// the integrand changes: by the definite driver on the integrand without
/// parameter, when it has no pole in the range and a quadrature agrees;
/// `None` otherwise (`_partial_value_at`).
#[allow(clippy::too_many_arguments)]
fn partial_value_at(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    s: &Basic,
    point: &Basic,
    assumptions: &[Basic],
) -> OptBasic {
    if ask(&unevaluated_eq(s, point), assumptions)? == Some(false) {
        return Ok(None);
    }
    let at_point: Basic = replace1(e, s, point)?;
    if is_bad(&at_point) {
        return Ok(None);
    }
    if !at_point.has(x) {
        return Ok(Some(mul(&[at_point, sub(upper, lower)?])?));
    }
    if pole_in_range(&at_point, x, lower, upper)? != Some(false) {
        return Ok(None);
    }
    let quarter: Option<f64> = crate::settings::settings().timeout.map(|t| t / 4.0);
    let found = within(quarter, || {
        crate::integrals::definite::conditional_integral(&at_point, x, lower, upper, &[], false, false, false)
    })?
    .flatten();
    let Some(found) = found else {
        return Ok(None);
    };
    if !is_true(&found.condition)
        || is_bad(&found.value)
        || found.value.has(&oo())
        || found.value.has(&neg_oo())
        || !found.value.free_symbols().is_empty()
    {
        return Ok(None);
    }
    if crate::settings::settings().numerical_checks && !confirmed(&found.value, &at_point, x, lower, upper, &[])? {
        return Ok(None);
    }
    Ok(Some(found.value))
}

type OptBasic = PolyResult<Option<Basic>>;

/// `Integral(f, (x, a, b))` for a rational function of `sin(x)` and
/// `cos(x)` with one real parameter over a finite range between numbers
/// which is not a whole number of periods, in a real form, with the cases
/// of the parameter (`partial_period_integral`).
pub fn partial_period_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let (e, lower, upper) = (f, a, b);
    let parameters: Vec<Basic> = sorted_symbols(&without(e.free_symbols(), x));
    if parameters.len() != 1
        || !lower.free_symbols().is_empty()
        || !upper.free_symbols().is_empty()
        || !has_function(e, &TRIGONOMETRIC)
    {
        return Ok(None);
    }
    if is(lower, Predicate::extended_real) != Some(true)
        || is(upper, Predicate::extended_real) != Some(true)
        || is(&sub(upper, lower)?, Predicate::positive) != Some(true)
        || is(lower, Predicate::finite) != Some(true)
        || is(upper, Predicate::finite) != Some(true)
        || crate::integrals::definite::periods(lower, upper)?.is_some()
    {
        return Ok(None);
    }
    let s: &Basic = &parameters[0];
    let Some(g) = trigonometric_form(e, x)? else {
        return Ok(None);
    };
    for node in g.atoms(Some(
        &|n: &Basic| matches!(n.head(), Head::Function(f) if TRIGONOMETRIC.contains(f)),
    )) {
        let plain: bool = matches!(node.head(), Head::Function(Function::Sin | Function::Cos)) && node.args()[0] == *x;
        if node.has(x) && !plain {
            return Ok(None);
        }
    }
    let Some(forms) = half_angle_forms(&g, x, lower, upper)? else {
        return Ok(None);
    };
    let mut cuts: Vec<(f64, Basic)> = Vec::new();
    for form in &forms {
        for guard in half_angle_guards(form)? {
            let product: Basic = expand(&guard)?;
            if !product.has(s) {
                if product == Basic::zero() {
                    return Ok(None);
                }
                continue;
            }
            let Some(found) = real_roots_of(&product, s)? else {
                return Ok(None);
            };
            for root in found {
                let Some(number) = crate::core::evalf::numeric_value(&root, 120) else {
                    return Ok(None);
                };
                let real: f64 = crate::core::evalf::parts(&number).0.to_f64().value();
                if cuts.iter().all(|(other, _)| (real - other).abs() > 1e-25) {
                    cuts.push((real, simpler_number(&root)?));
                }
            }
        }
    }
    cuts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if cuts.len() > 2 * MAX_CROSSINGS {
        return Ok(None);
    }
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {})", e, lower, upper));
    let mut pieces: Vec<Piece> = Vec::new();
    let mut ends: Vec<Basic> = vec![neg_oo()];
    ends.extend(cuts.iter().map(|(_, root)| root.clone()));
    ends.push(oo());
    for i in 0..ends.len() - 1 {
        let (lo, hi) = (&ends[i], &ends[i + 1]);
        if i > 0 {
            pieces.push((
                lo.clone(),
                lo.clone(),
                partial_value_at(e, x, lower, upper, s, lo, assumptions)?,
            ));
        }
        let mut interval: Vec<Basic> = Vec::new();
        if *lo != neg_oo() {
            interval.push(gt(s, lo)?);
        }
        if *hi != oo() {
            interval.push(lt(s, hi)?);
        }
        let mut value: Option<Basic> = None;
        if ask(&and_(&interval), assumptions)? != Some(false) {
            let facts: Vec<Basic> = with_facts(assumptions, &interval);
            if let Some(sample) =
                crate::integrals::conditions::sample_values(std::slice::from_ref(s), &facts, &mut rng)?
            {
                let mut parts: Vec<Basic> = Vec::new();
                let mut complete: bool = true;
                for form in &forms {
                    match half_angle_value(form, &sample)? {
                        Some(part) => parts.push(part),
                        None => complete = false,
                    }
                }
                let total: Basic = add(&parts)?;
                if complete && !is_bad(&total) {
                    let total: Basic = smaller(&total)?;
                    if !crate::settings::settings().numerical_checks || confirmed(&total, e, x, lower, upper, &facts)? {
                        value = Some(total);
                    }
                }
            }
        }
        pieces.push((lo.clone(), hi.clone(), value));
    }
    let Some(result) = joined_pieces(&pieces, s, assumptions)? else {
        return Ok(None);
    };
    if is_true(&result.condition)
        && !(is(s, Predicate::extended_real) == Some(true) || ask(&element(s, &reals())?, assumptions)? == Some(true))
    {
        // no cut on the real line: the value holds for the real values of
        // the parameter, which a condition on an interval would say
        return Ok(Some(result.with_condition(&element(s, &reals())?)));
    }
    if result.cases().is_none() && ask(&result.condition, assumptions)? == Some(true) {
        return Ok(Some(ConditionalValue::new(result.value, true_())));
    }
    Ok(Some(result))
}

/// The value simplified under an eighth of the time limit, when that makes
/// it smaller (`_smaller`).
fn smaller(value: &Basic) -> R {
    let simpler = within(eighth(), || simplify(value))?;
    if let Some(simpler) = simpler {
        if !is_bad(&simpler) && size(&simpler)? < size(value)? {
            return Ok(simpler);
        }
    }
    Ok(value.clone())
}

/// A cut written in a smaller form when `trigsimp` finds one which is the
/// same number (`_simpler_number`).
fn simpler_number(root: &Basic) -> R {
    use crate::functions::elementary::trigonometric::{cos, sin};
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for node in root.atoms(Some(&|n: &Basic| {
        n.is_function(Function::Tan) || n.is_function(Function::Cot)
    })) {
        let argument: &Basic = &node.args()[0];
        let written: Basic = if node.is_function(Function::Tan) {
            mul(&[sin(argument)?, inverse(&cos(argument)?)?])?
        } else {
            mul(&[cos(argument)?, inverse(&sin(argument)?)?])?
        };
        rule.insert(node.clone(), written);
    }
    let written: Basic = replace(root, &rule)?;
    let simpler = within(eighth(), || {
        crate::simplify::trigsimp::trigsimp(&cancel(&written)?, crate::simplify::trigsimp::Method::Matching)
    })?;
    let Some(simpler) = simpler else {
        return Ok(root.clone());
    };
    if is_bad(&simpler) || size(&simpler)? >= size(root)? {
        return Ok(root.clone());
    }
    // cancel and trigsimp are identities; the numbers compared all the same
    let close: bool = match crate::core::evalf::numeric_value(&sub(&simpler, root)?, 300) {
        Some(difference) => {
            let (re_part, im_part) = crate::core::evalf::parts(&difference);
            re_part.to_f64().value().hypot(im_part.to_f64().value()) < 1e-60
        }
        None => false,
    };
    Ok(if close { simpler } else { root.clone() })
}

// ---------------------------------------------------------------------------
// 6. Rational functions with complex coefficients over a finite range

/// The degree of the polynomials of the `CRootOf` poles beyond which
/// [`finite_rational_integral`] does not tidy the coefficients
/// (`_MAX_ROOT_DEGREE`).
const MAX_ROOT_DEGREE: usize = 8;

/// The quotient and the remainder of `p` by `q` (long division, the
/// coefficients expanded) (`_divide`).
pub(crate) fn divide(p: &Polynomial, q: &Polynomial) -> PolyResult<(Polynomial, Polynomial)> {
    let mut remainder: Vec<Basic> = p.coefficients.clone();
    let mut quotient: Vec<Basic> = Vec::new();
    let lead: Basic = inverse(&q.coefficients[0])?;
    let n: usize = q.coefficients.len() - 1;
    while remainder.len() > n {
        let c: Basic = expand(&mul(&[remainder[0].clone(), lead.clone()])?)?;
        for (r, below) in remainder.iter_mut().zip(&q.coefficients) {
            *r = expand(&sub(r, &mul(&[c.clone(), below.clone()])?)?)?;
        }
        quotient.push(c);
        remainder.remove(0);
    }
    Ok((Polynomial::new(quotient, &p.x), Polynomial::new(remainder, &p.x)))
}

/// Whether a numerical pole is real: exactly when the core says so, by its
/// reliable value otherwise; `None` when undecided (`_pole_is_real`).
fn pole_is_real(point: &Basic) -> Option<bool> {
    if let Some(verdict) = is(point, Predicate::extended_real) {
        return Some(verdict);
    }
    match crate::numeric::reliable_complex(point, 30, &[]) {
        Some((_, imaginary)) if imaginary != 0.0 => Some(false),
        _ => None,
    }
}

/// A number tidied by `cancel` and `radsimp` (the denominators
/// rationalised) when that is smaller: `simplify` on the whole value spent
/// seconds on sums of a few logarithms (`_light`).
pub(crate) fn light(c: &Basic) -> R {
    let found: Option<Basic> = within(budget(), || crate::simplify::radsimp::radsimp(&cancel(c)?, true, 4))?;
    Ok(match found {
        Some(found) if !is_bad(&found) && size(&found)? <= size(c)? => found,
        _ => c.clone(),
    })
}

/// Whether a root in radicals has a radical of index above 2
/// (`_cube_or_higher_root`).
fn cube_or_higher_root(point: &Basic) -> bool {
    atoms_pow(point).iter().any(|node| {
        node.args()[1]
            .as_rational()
            .is_some_and(|r| crate::numbers::denom(r) > crate::numbers::Int::from(2))
    })
}

/// The coefficients `c_1, ..., c_m` of `sum c_j/(x - r)**j`, the principal
/// part of `fraction` at the pole `r` of multiplicity `m`: `c_j` is the
/// `(m - j)`-th Taylor coefficient of `(x - r)**m fraction` at `r`
/// (`_principal_part`).
pub(crate) fn principal_part(fraction: &Fraction, p: &Pole) -> PolyResult<Vec<Basic>> {
    let x: &Basic = &fraction.x;
    let m: usize = p.multiplicity;
    let quotient: Polynomial = fraction.denominator.quotient_by_root(&p.point, m)?;
    let mut h: Basic = mul(&[fraction.numerator.as_expr()?, inverse(&quotient.as_expr()?)?])?;
    let mut found: Vec<Basic> = Vec::new();
    for k in 0..m {
        let factorial: Basic = crate::functions::combinatorial::factorials::factorial(&int(k as i64))?;
        found.push(mul(&[replace1(&h, x, &p.point)?, inverse(&factorial)?])?);
        h = diff(&h, x)?;
    }
    // found[k] is c_{m - k}
    found.reverse();
    Ok(found)
}

/// `Integral(R(x), (x, a, b))` for a rational function `R` whose
/// coefficients are numbers, some of them not real, between real numbers
/// `a` and `b`, by its partial fractions at the poles: a sum of
/// `c_1*log((b - r)/(a - r))` and of powers, with the principal parts of `R`. `None`
/// when a real pole lies on the closed range (the integral diverges there
/// or is a principal value), when the poles cannot all be found, or when
/// the integrand is not of this form; the coefficients real, the other
/// methods have the real forms, but for rational coefficients and ends with
/// a factor of degree three or more in the denominator, whose sum over its
/// roots is a `RootSum` ([`root_sum_rational_integral`]).
///
/// Real parameters may be among the coefficients (`I` among them too): the
/// formula holds at every value of the parameters at which no pole is on
/// the range, which are found exactly ([`parametric_rational_integral`]);
/// the isolated values which put a pole on the range get cases computed at
/// the point, `oo` or `-oo` where the integral diverges to an infinity of
/// one sign (`finite_rational_integral`).
pub fn finite_rational_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let symbols: BTreeSet<Basic> = f.free_symbols();
    if !symbols.contains(x) || !a.free_symbols().is_empty() || !b.free_symbols().is_empty() {
        return Ok(None);
    }
    for end in [a, b] {
        if is(end, Predicate::extended_real) != Some(true) || is(end, Predicate::finite) != Some(true) {
            return Ok(None);
        }
    }
    let parameters: Vec<Basic> = sorted_symbols(&without(symbols, x));
    if parameters
        .iter()
        .any(|s| is(s, Predicate::extended_real) == Some(false))
    {
        return Ok(None);
    }
    let Some(fraction) = rational_function(f, x)? else {
        return Ok(None);
    };
    let coefficients = || {
        fraction
            .numerator
            .coefficients
            .iter()
            .chain(&fraction.denominator.coefficients)
    };
    if !parameters.is_empty() {
        if !coefficients().any(|c| c.has(&i_unit())) {
            return Ok(None);
        }
        return parametric_rational_integral(f, &fraction, x, a, b, &parameters, assumptions);
    }
    if coefficients().all(|c| c.as_rational().is_some()) {
        return root_sum_rational_integral(f, x, a, b, assumptions);
    }
    if coefficients().any(|c| !is_number(c)) || coefficients().all(|c| is(c, Predicate::extended_real) == Some(true)) {
        return Ok(None);
    }
    let gaussian: Option<ConditionalValue> = gaussian_root_sum_integral(&fraction, x, a, b, assumptions)?;
    if gaussian.is_some() {
        return Ok(gaussian);
    }
    let Some(mut found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    if found.iter().any(|p| cube_or_higher_root(&p.point)) {
        // Cardano's roots of complex numbers (those of x**3 + x + I) made values of thousands of operations: the
        // CRootOf of the norm
        if let Some(better) = algebraic_poles(&fraction.denominator)?.filter(|l| !l.is_empty()) {
            found = better;
        }
    }
    let of_high_degree = |n: &Basic| match n.head() {
        Head::ComplexRootOf(data) => data.coefficients.len() > MAX_ROOT_DEGREE + 1,
        _ => false,
    };
    // (radsimp of the coefficients at the CRootOf of a high degree spent ten seconds rationalising nothing: those
    // are left as they are)
    let large: bool = found.iter().any(|p| p.point.preorder().iter().any(of_high_degree));
    let Some((low, high)) = span(a, b) else {
        return Ok(None);
    };
    if !poles_off_the_path(&found, low, high) {
        return Ok(None);
    }
    Ok(partial_fractions_value(&fraction, &found, a, b, !large)?.map(|v| ConditionalValue::new(v, true_())))
}

/// [`caught`] with the divisions by zero.
fn caught_division<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Err(PolyError::ZeroDivision(_)) => Ok(None),
        other => caught(other),
    }
}

/// The dense coefficients of a polynomial over the rationals, `None` for
/// others.
fn rational_dense(p: &Basic, x: &Basic) -> PolyResult<Option<Vec<Rat>>> {
    let poly = crate::polys::polytools::Poly::new(p, std::slice::from_ref(x))?;
    let found: Option<Vec<Rat>> = poly.all_coeffs()?.iter().map(|c| c.as_rational().cloned()).collect();
    Ok(found.map(|f| crate::polys::densebasic::dup_strip(&f, &crate::polys::domains::QQ)))
}

/// The expression at `v` of a dense polynomial over the rationals.
fn rational_expr(f: &[Rat], v: &Basic) -> R {
    let to_expr = |c: &Rat| -> R { Ok(Basic::from_rational(c.clone())) };
    crate::polys::partfrac::expr_of(f, v, &crate::polys::domains::QQ, &to_expr)
}

/// (`risch.rationaltools.ratint`)
fn ratint(f: &Basic, x: &Basic) -> R {
    use crate::integrals::risch::rationaltools::{ratint, Integrand};
    let symbol: Basic = crate::core::symbol::Symbol::new("t", &[]).0;
    ratint(&Integrand::of(f)?, x, &symbol, None)
}

/// [`finite_rational_integral`] for rational coefficients and rational ends
/// when the denominator has an irreducible factor of degree three or more:
/// Hermite's reduction for the rational part, and the logarithmic part `A/D`
/// split over the irreducible factors `d` of `D`: those of degree two by
/// their real antiderivative, the others as the sum over the roots `r` of `d`
/// of `c(r)*log((b - r)/(a - r))` with `c = A_d/d'` reduced modulo `d` (a
/// `RootSum` for degree three or more), the principal logarithm being
/// continuous along the range as in [`finite_rational_integral`]. `None` when
/// a pole lies on the closed range, when no factor has degree three or more,
/// or when the value is not confirmed by a quadrature
/// (`_root_sum_rational_integral`).
fn root_sum_rational_integral(e: &Basic, x: &Basic, lower: &Basic, upper: &Basic, assumptions: &[Basic]) -> OptCV {
    use crate::polys::densearith::{dup_mul, dup_quo, dup_rem};
    use crate::polys::densetools::{dup_diff, dup_eval};
    use crate::polys::domains::QQ;
    use crate::polys::polytools::Poly;
    let (Some(a), Some(b)) = (lower.as_rational(), upper.as_rational()) else {
        return Ok(None);
    };
    if a == b {
        return Ok(None);
    }
    let (lo, hi): (&Rat, &Rat) = if a < b { (a, b) } else { (b, a) };
    let xs: &[Basic] = std::slice::from_ref(x);
    let between = |f: &Basic| -> R { sub(&replace1(f, x, upper)?, &replace1(f, x, lower)?) };
    let compute = || -> R2 {
        let (numerator, denominator) = numer_denom(&cancel(e)?)?;
        let (Some(p), Some(q)) = (rational_dense(&numerator, x)?, rational_dense(&denominator, x)?) else {
            return Ok(None);
        };
        if q.len() < 4
            || dup_eval(&q, lo, &QQ) == Rat::ZERO
            || crate::polys::rootisolation::dup_count_real_roots(&q, Some(lo), Some(hi)) > 0
        {
            return Ok(None);
        }
        let (_, factors) = Poly::new(&denominator, xs)?.factor_list()?;
        let mut largest: i64 = 0;
        for (f, _) in &factors {
            largest = largest.max(f.degree(0)?);
        }
        if largest < 3 {
            return Ok(None);
        }
        let polynomial: Vec<Rat> = dup_quo(&p, &q, &QQ)?;
        let remainder: Vec<Rat> = dup_rem(&p, &q, &QQ)?;
        let (rational, logarithmic) = crate::integrals::risch::rationaltools::ratint_ratpart(
            &rational_expr(&remainder, x)?,
            &rational_expr(&q, x)?,
            x,
        )?;
        let (a_expr, d_expr) = numer_denom(&cancel(&logarithmic)?)?;
        let (Some(big_a), Some(big_d)) = (rational_dense(&a_expr, x)?, rational_dense(&d_expr, x)?) else {
            return Ok(None);
        };
        let primitive: Basic = if polynomial.is_empty() {
            Basic::zero()
        } else {
            ratint(&rational_expr(&polynomial, x)?, x)?
        };
        let mut terms: Vec<Basic> = vec![between(&primitive)?, between(&rational)?];
        if !big_a.is_empty() {
            let t: Basic = fresh("t", false);
            for (factor, _) in &Poly::new(&d_expr, xs)?.factor_list()?.1 {
                crate::timeout::check()?;
                let Some(d) = rational_dense(&factor.as_expr()?, x)? else {
                    return Ok(None);
                };
                let cofactor: Vec<Rat> = dup_quo(&big_d, &d, &QQ)?;
                let slope: Vec<Rat> = dup_diff(&d, 1, &QQ);
                // the numerator of A/D at the factor d, A/(D/d) modulo d, over d' (the residue at a root)
                let inverted: Vec<Rat> =
                    crate::polys::euclidtools::dup_invert(&dup_mul(&cofactor, &slope, &QQ), &d, &QQ)?;
                let c: Vec<Rat> = dup_rem(&dup_mul(&big_a, &inverted, &QQ), &d, &QQ)?;
                if c.is_empty() {
                    continue;
                }
                if d.len() == 3 {
                    let numerator: Vec<Rat> = dup_rem(&dup_mul(&c, &slope, &QQ), &d, &QQ)?;
                    let part: Basic = mul(&[rational_expr(&numerator, x)?, inverse(&rational_expr(&d, x)?)?])?;
                    terms.push(between(&ratint(&part, x)?)?);
                    continue;
                }
                let quotient: Basic = mul(&[sub(upper, &t)?, inverse(&sub(lower, &t)?)?])?;
                let body: Basic = mul(&[
                    rational_expr(&c, &t)?,
                    crate::functions::elementary::exponential::log(&quotient)?,
                ])?;
                terms.push(crate::polys::rootoftools::root_sum(
                    &rational_expr(&d, &t)?,
                    Some((&t, &body)),
                    Some(&t),
                    true,
                    false,
                )?);
            }
        }
        add(&terms).map(Some)
    };
    let Some(value) = caught_division(compute())?.flatten() else {
        return Ok(None);
    };
    if is_bad(&value) || !confirmed(&value, e, x, lower, upper, assumptions)? {
        return Ok(None);
    }
    Ok(Some(ConditionalValue::new(value, true_())))
}

/// [`finite_rational_integral`] for coefficients in `QQ(I)`, not all real,
/// and rational ends when the denominator has an irreducible factor of degree
/// three or more over `QQ(I)`: the full partial fraction decomposition over
/// `QQ(I)` ([`crate::polys::partfrac::full_decomposition`]), each term
/// `c(r)/(x - r)**k` integrated over the range and summed over the roots `r`
/// of its factor (a `RootSum`), `c(r)*log((b - r)/(a - r))` for `k = 1`, the
/// principal logarithm being continuous along the range. The poles are not
/// isolated. `None` when a pole lies on the closed range (the real roots of
/// the gcd of the real and the imaginary parts of the denominator), when no
/// factor has degree three or more, or when the value is not confirmed by a
/// quadrature (`_gaussian_root_sum_integral`).
fn gaussian_root_sum_integral(
    fraction: &Fraction,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    assumptions: &[Basic],
) -> OptCV {
    use crate::polys::densearith::{dup_div, dup_quo};
    use crate::polys::densebasic::{dup_degree, dup_strip};
    use crate::polys::densetools::{dup_diff, dup_eval, dup_monic};
    use crate::polys::domains::{AlgebraicField, Domain, QQ};
    use crate::polys::euclidtools::dup_gcd;
    use crate::polys::partfrac::{expr_of, full_decomposition};
    type Element = Vec<Rat>;
    let (Some(a), Some(b)) = (lower.as_rational(), upper.as_rational()) else {
        return Ok(None);
    };
    if a == b {
        return Ok(None);
    }
    let (lo, hi): (&Rat, &Rat) = if a < b { (a, b) } else { (b, a) };
    let k: AlgebraicField = AlgebraicField::new(vec![Rat::ONE, Rat::ZERO, Rat::ONE], i_unit())?;
    let to_expr = |c: &Element| -> R { k.to_expr(c) };
    let compute = || -> PolyResult<Option<(Basic, Option<(f64, f64)>)>> {
        let elements = |p: &Polynomial| -> PolyResult<Vec<Element>> {
            let found: Vec<Element> = p
                .coefficients
                .iter()
                .map(|c| k.from_expr(c))
                .collect::<PolyResult<_>>()?;
            Ok(dup_strip(&found, &k))
        };
        let p: Vec<Element> = elements(&fraction.numerator)?;
        let q: Vec<Element> = elements(&fraction.denominator)?;
        if dup_degree(&q) < 3 {
            return Ok(None);
        }
        // a pole on the closed range: a common real root of the real and the imaginary parts of Q
        let (real, imaginary): (Vec<Rat>, Vec<Rat>) = q.iter().map(|c| gaussian_parts(c)).unzip();
        let common: Vec<Rat> = dup_gcd(&dup_strip(&real, &QQ), &dup_strip(&imaginary, &QQ), &QQ);
        if dup_degree(&common) >= 1
            && (dup_eval(&common, lo, &QQ) == Rat::ZERO
                || dup_eval(&common, hi, &QQ) == Rat::ZERO
                || crate::polys::rootisolation::dup_count_real_roots(&common, Some(lo), Some(hi)) > 0)
        {
            return Ok(None);
        }
        let (_, factors) = k.factor_dense(&q)?;
        if factors.iter().all(|(g, _)| dup_degree(g) < 3) {
            return Ok(None);
        }
        let expected: Option<(f64, f64)> = gaussian_quadrature(&p, &q, a, b);
        let h: Vec<Element> = dup_gcd(&p, &q, &k);
        let (p, q) = (dup_quo(&p, &h, &k)?, dup_quo(&q, &h, &k)?);
        let (polynomial, p) = dup_div(&p, &q, &k)?;
        let p: Vec<Element> = p.iter().map(|c| k.quo(c, &q[0])).collect::<PolyResult<_>>()?;
        let q: Vec<Element> = dup_monic(&q, &k)?;
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in polynomial.iter().enumerate() {
            let n: Basic = int((polynomial.len() - i) as i64);
            terms.push(mul(&[
                k.to_expr(c)?,
                inverse(&n)?,
                sub(&pow(upper, &n)?, &pow(lower, &n)?)?,
            ])?);
        }
        let integrated = |c: &Basic, r: &Basic, multiplicity: usize| -> R {
            let (to_upper, to_lower): (Basic, Basic) = (sub(upper, r)?, sub(lower, r)?);
            if multiplicity == 1 {
                let argument: Basic = mul(&[to_upper, inverse(&to_lower)?])?;
                return mul(&[c.clone(), crate::functions::elementary::exponential::log(&argument)?]);
            }
            let power: Basic = int(1 - multiplicity as i64);
            mul(&[
                c.clone(),
                inverse(&power)?,
                sub(&pow(&to_upper, &power)?, &pow(&to_lower, &power)?)?,
            ])
        };
        if !p.is_empty() {
            if factors.iter().all(|(_, m)| *m == 1) {
                // (simple poles: the residue P(r)/Q'(r), not reduced modulo Q, whose coefficients have hundreds of
                // digits for 1/(x**16 + x + I))
                let r: Basic = fresh("r", false);
                let derivative: Vec<Element> = dup_diff(&q, 1, &k);
                let residue: Basic = mul(&[
                    expr_of(&p, &r, &k, &to_expr)?,
                    inverse(&expr_of(&derivative, &r, &k, &to_expr)?)?,
                ])?;
                terms.push(crate::polys::rootoftools::root_sum(
                    &expr_of(&q, &r, &k, &to_expr)?,
                    Some((&r, &integrated(&residue, &r, 1)?)),
                    Some(&r),
                    true,
                    false,
                )?);
            } else {
                terms.push(full_decomposition(
                    &p,
                    &q,
                    x,
                    &k,
                    &to_expr,
                    Some(&integrated),
                    None,
                    false,
                    None,
                )?);
            }
        }
        Ok(Some((add(&terms)?, expected)))
    };
    let Some((value, expected)) = caught_division(compute())?.flatten() else {
        return Ok(None);
    };
    if is_bad(&value) {
        return Ok(None);
    }
    match expected {
        Some((re, im)) => {
            let Some(ours) = crate::numeric::reliable_complex(&value, 20, &[]) else {
                return Ok(None);
            };
            if (ours.0 - re).hypot(ours.1 - im) > 1e-9 * (1.0 + re.hypot(im)) {
                return Ok(None);
            }
        }
        None => {
            if !confirmed(&value, &fraction.as_expr()?, x, lower, upper, assumptions)? {
                return Ok(None);
            }
        }
    }
    Ok(Some(ConditionalValue::new(value, true_())))
}

/// The real and the imaginary parts of an element of `QQ(I)`.
fn gaussian_parts(c: &[Rat]) -> (Rat, Rat) {
    let real: Rat = c.last().cloned().unwrap_or(Rat::ZERO);
    let imaginary: Rat = if c.len() == 2 { c[0].clone() } else { Rat::ZERO };
    (real, imaginary)
}

/// The integral of `P/Q`, `P` and `Q` over `QQ(I)`, over a finite range by the
/// tanh-sinh and Gauss-Legendre rules at 20 digits, the integrand evaluated by
/// Horner's scheme; `None` when the two rules differ by more than `10**-12`
/// (`_gaussian_quadrature`).
fn gaussian_quadrature(p: &[Vec<Rat>], q: &[Vec<Rat>], lower: &Rat, upper: &Rat) -> Option<(f64, f64)> {
    use crate::core::evalf::{complex, parts, real_rat, Complex, Real};
    use crate::integrals::quadrature::{quad_rule, Point, Rule, Value};
    let prec: usize = crate::numeric::dps_to_prec(20);
    let wp: usize = prec + 20;
    let values = |f: &[Vec<Rat>]| -> Vec<Complex> {
        f.iter()
            .map(|c| {
                let (re, im) = gaussian_parts(c);
                complex(real_rat(&re, wp), real_rat(&im, wp))
            })
            .collect()
    };
    let (numerator, denominator) = (values(p), values(q));
    let horner = |f: &[Complex], t: &Complex| -> Complex {
        let zero: Real = real_rat(&Rat::ZERO, wp);
        f.iter().fold(complex(zero.clone(), zero), |total, c| &(&total * t) + c)
    };
    let mut g = |t: &Real| -> Option<Value> {
        let t: Complex = complex(t.clone(), real_rat(&Rat::ZERO, wp));
        let bottom: Complex = horner(&denominator, &t);
        let (re, im) = parts(&bottom);
        if re == Real::ZERO && im == Real::ZERO {
            return None;
        }
        Some(parts(&(&horner(&numerator, &t) / &bottom)))
    };
    let points: [Point; 2] = [Point::Finite(real_rat(lower, wp)), Point::Finite(real_rat(upper, wp))];
    let (first, _) = quad_rule(&mut g, &points, prec, Rule::TanhSinh)?;
    let (second, _) = quad_rule(&mut g, &points, prec, Rule::GaussLegendre)?;
    let float = |v: &Real| -> f64 { v.to_f64().value() };
    let (re, im) = (float(&first.0), float(&first.1));
    let difference: f64 = float(&(&first.0 - &second.0)).hypot(float(&(&first.1 - &second.1)));
    if difference > 1e-12 * (1.0 + re.hypot(im)) {
        return None;
    }
    Some((re, im))
}

/// `(A, B)` with `q = A + I*B` and `A`, `B` polynomials in `x` with real
/// coefficients for real values of the parameters; `None` when the
/// coefficients of `q` are not polynomials in `I` with real parts of that
/// kind (`_real_and_imaginary_parts`).
fn real_and_imaginary_parts(q: &Polynomial, parameters: &[Basic]) -> PolyResult<Option<(Basic, Basic)>> {
    let j: Basic = dummy("j", &[]);
    let real: HashMap<Basic, Basic> = parameters
        .iter()
        .map(|s| (s.clone(), dummy(&symbol_name(s), &[(Predicate::real, true)])))
        .collect();
    let mut real_terms: Vec<Basic> = Vec::new();
    let mut imaginary_terms: Vec<Basic> = Vec::new();
    let n: i64 = q.degree();
    for (i, c) in q.coefficients.iter().enumerate() {
        let Some(found) = coefficients(&replace1(c, &i_unit(), &j)?, &j)? else {
            return Ok(None);
        };
        let mut parts: [Basic; 2] = [Basic::zero(), Basic::zero()];
        for (d, v) in found {
            let sign: Basic = int(if d % 4 >= 2 { -1 } else { 1 });
            parts[d % 2] = add(&[parts[d % 2].clone(), mul(&[sign, v])?])?;
        }
        for part in &parts {
            if part.has(&i_unit())
                || part.has(&j)
                || (*part != Basic::zero() && is(&replace(part, &real)?, Predicate::extended_real) != Some(true))
            {
                return Ok(None);
            }
        }
        let power: Basic = pow(&q.x, &int(n - i as i64))?;
        real_terms.push(mul(&[parts[0].clone(), power.clone()])?);
        imaginary_terms.push(mul(&[parts[1].clone(), power])?);
    }
    Ok(Some((add(&real_terms)?, add(&imaginary_terms)?)))
}

/// Where the poles of a fraction with real parameters can be real:
/// `values`, the values of the one parameter at which a pole may be real
/// (isolated), and `conditions`, under which the poles which are real at
/// every value of the parameters (those of the real factor `x - r`) lie off
/// the range (`_RealPoles`).
struct RealPoles {
    values: Vec<Basic>,
    conditions: Vec<Basic>,
}

/// The generators `x`, then the parameters.
fn generators(x: &Basic, parameters: &[Basic]) -> Vec<Basic> {
    let mut gens: Vec<Basic> = vec![x.clone()];
    gens.extend(parameters.iter().cloned());
    gens
}

/// (`_resultant`)
fn resultant(f: &Basic, g: &Basic, x: &Basic, parameters: &[Basic]) -> R2 {
    let gens: Vec<Basic> = generators(x, parameters);
    let found: Option<Option<Basic>> = caught(within(budget(), || {
        crate::polys::polytools::resultant_expr(f, g, &gens)
    }))?;
    found.flatten().map(|r| expand(&r)).transpose()
}

/// The values of the one parameter at which `q` may have a real root,
/// which the assumptions allow: the real roots of the resultant of the real
/// and the imaginary parts of `q` (a real root of `q` is a common root of
/// both). When the two parts have a common factor `x - r` (`x - a` in `(x -
/// a)*(x - I)`), its root is real at every value of the parameters, and the
/// condition that it lies off the range is returned, the resultant being
/// that of the cofactors. The values are empty when the assumptions keep
/// every other root off the real axis; `None` when this cannot be told (a
/// common factor of another kind, the roots of the resultant not found,
/// several parameters with a resultant whose sign the assumptions do not
/// settle) (`_real_pole_parameters`).
fn real_pole_parameters(
    q: &Polynomial,
    parameters: &[Basic],
    lower: &Basic,
    upper: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<RealPoles>> {
    let Some((mut real_part, mut imaginary_part)) = real_and_imaginary_parts(q, parameters)? else {
        return Ok(None);
    };
    if imaginary_part == Basic::zero() {
        return Ok(None);
    }
    let x: &Basic = &q.x;
    let mut conditions: Vec<Basic> = Vec::new();
    let mut r: Option<Basic> = resultant(&real_part, &imaginary_part, x, parameters)?;
    if r.as_ref() == Some(&Basic::zero()) {
        let gens: Vec<Basic> = generators(x, parameters);
        let Some(common) = within(budget(), || {
            crate::polys::polytools::gcd_expr(&real_part, &imaginary_part, &gens)
        })?
        else {
            return Ok(None);
        };
        let Some(factor) = Polynomial::from_expr(&common, x)? else {
            return Ok(None);
        };
        if factor.degree() != 1 || !is_number(&factor.coefficients[0]) || factor.coefficients[0] == Basic::zero() {
            return Ok(None);
        }
        let root: Basic = mul(&[
            int(-1),
            factor.coefficients[1].clone(),
            inverse(&factor.coefficients[0])?,
        ])?;
        let (left, right) = if ask(&lt(lower, upper)?, &[])? == Some(true) {
            (lower, upper)
        } else {
            (upper, lower)
        };
        let off: Basic = or_(&[lt(&root, left)?, gt(&root, right)?]);
        match ask(&off, assumptions)? {
            Some(false) => return Ok(None),
            None => conditions.push(off),
            Some(true) => {}
        }
        real_part = cancel(&mul(&[real_part, inverse(&common)?])?)?;
        imaginary_part = cancel(&mul(&[imaginary_part, inverse(&common)?])?)?;
        r = resultant(&real_part, &imaginary_part, x, parameters)?;
    }
    let Some(r) = r.filter(|r| *r != Basic::zero()) else {
        return Ok(None);
    };
    let none = |conditions: Vec<Basic>| {
        Ok(Some(RealPoles {
            values: Vec::new(),
            conditions,
        }))
    };
    if r.free_symbols().is_empty() {
        return none(conditions);
    }
    if parameters.len() > 1 {
        return if ask(&ne(&r, &Basic::zero())?, assumptions)? == Some(true) {
            none(conditions)
        } else {
            Ok(None)
        };
    }
    let p: &Basic = &parameters[0];
    let Some(degrees) = coefficients(&r, p)? else {
        return Ok(None);
    };
    let degree: usize = degrees.iter().map(|(d, _)| *d).max().unwrap_or(0);
    let zeros = caught(within(budget(), || {
        crate::polys::polyroots::roots(&r, std::slice::from_ref(p), true, true, None)
    }))?
    .flatten();
    let Some(zeros) = zeros.filter(|z| z.values().sum::<usize>() == degree) else {
        return Ok(None);
    };
    let mut values: Vec<Basic> = Vec::new();
    for zero in zeros.keys() {
        if !zero.free_symbols().is_empty() {
            return Ok(None);
        }
        let known: Option<bool> = is(zero, Predicate::extended_real);
        if known != Some(true) {
            let Some((_, imaginary)) = crate::numeric::reliable_complex(zero, 30, &[]) else {
                return Ok(None);
            };
            if imaginary != 0.0 || known == Some(false) {
                continue;
            }
        }
        if ask(&ne(p, zero)?, assumptions)? == Some(true) {
            continue;
        }
        values.push(zero.clone());
    }
    values.sort_by_key(crate::core::printing::sstr);
    Ok(Some(RealPoles { values, conditions }))
}

/// [`finite_rational_integral`] with real parameters in the coefficients:
/// the formula holds wherever no pole lies on the range, so at every value
/// of the parameters except those at which a pole is real
/// ([`real_pole_parameters`]); at those which put a pole on the range the
/// integral is computed again at the point, a case of its own (`1/(x - 1/2 -
/// a*I)` at `a = 0`, where the integral diverges and the formula gives
/// `I*pi`), the point being left out of the condition when it has no value
/// (`_parametric_rational_integral`).
fn parametric_rational_integral(
    e: &Basic,
    fraction: &Fraction,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    parameters: &[Basic],
    assumptions: &[Basic],
) -> OptCV {
    let Some(real_poles) = real_pole_parameters(&fraction.denominator, parameters, lower, upper, assumptions)? else {
        return Ok(None);
    };
    let Some((low, high)) = span(lower, upper) else {
        return Ok(None);
    };
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let radicals: bool = found.iter().any(|pole| {
        atoms_pow(&pole.point)
            .iter()
            .any(|node| integer_of(&node.args()[1]).is_none() && !node.free_symbols().is_empty())
    });
    let Some(generic) = partial_fractions_value(fraction, &found, lower, upper, !radicals)? else {
        return Ok(None);
    };
    // (sampled where the real poles which move with the parameters are off
    // the range: x/((x - a)*(x - I)) over (-1, 3) holds for a > 3 only)
    let mut inside: Vec<Basic> = assumptions.to_vec();
    inside.extend(real_poles.conditions.iter().cloned());
    if crate::settings::settings().numerical_checks
        && !rational_samples_agree(&generic, fraction, parameters, lower, upper, &inside)?
    {
        return Ok(None);
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let mut parts: Vec<Basic> = real_poles.conditions.clone();
    for v in &real_poles.values {
        let p: &Basic = &parameters[0];
        let mut all_off: bool = true;
        for pole in &found {
            let at: Basic = replace1(&pole.point, p, v)?;
            if !off_the_path(crate::numeric::reliable_complex(&at, 30, &[]), low, high) {
                all_off = false;
                break;
            }
        }
        if all_off {
            continue;
        }
        match value_at_point(&replace1(e, p, v)?, x, lower, upper, low, high)? {
            None => parts.push(ne(p, v)?),
            Some(value) => cases.push((value, eq(p, v)?)),
        }
    }
    let condition: Basic = and_(&parts);
    if cases.is_empty() {
        return Ok(Some(ConditionalValue::new(generic, condition)));
    }
    let mut conditions: Vec<Basic> = cases.iter().map(|(_, c)| c.clone()).collect();
    conditions.push(condition.clone());
    cases.push((generic, condition));
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&cases)?,
        or_(&conditions),
    )))
}

/// Whether `value` agrees with a quadrature of the fraction at two samples
/// of the parameters, the range cut at the real parts of the poles near it;
/// `true` also when no sample could be had or evaluated (nothing refutes the
/// value) (`_rational_samples_agree`).
fn rational_samples_agree(
    value: &Basic,
    fraction: &Fraction,
    parameters: &[Basic],
    lower: &Basic,
    upper: &Basic,
    assumptions: &[Basic],
) -> PolyResult<bool> {
    let whole: Basic = fraction.as_expr()?;
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {})", whole, lower, upper));
    let Some((low, high)) = span(lower, upper) else {
        return Ok(true);
    };
    for _ in 0..2 {
        let Some(values) = crate::integrals::conditions::sample_values(parameters, assumptions, &mut rng)? else {
            return Ok(true);
        };
        let rule: HashMap<Basic, Basic> = values.iter().cloned().collect();
        let mut bottom: Vec<(f64, f64)> = Vec::new();
        for c in &fraction.denominator.coefficients {
            if let Some(v) = crate::numeric::reliable_complex(&replace(c, &rule)?, 30, &[]) {
                bottom.push(v);
            }
        }
        let Some(ours) = crate::numeric::reliable_complex(value, 20, &values) else {
            continue;
        };
        if bottom.len() < fraction.denominator.coefficients.len() || bottom[0] == (0.0, 0.0) {
            continue;
        }
        let Some(roots) = complex_roots(&bottom) else { continue };
        let mut cuts: Vec<Basic> = Vec::new();
        for (re_part, _) in roots {
            if low < re_part && re_part < high {
                if let Ok(cut) = Rat::try_from(re_part) {
                    cuts.push(Basic::from_rational(cut));
                }
            }
        }
        let integrand: Basic = replace(&whole, &rule)?;
        // (mpmath's quad on the cut range in the Python, a tolerance of 1e-8)
        let Some(expected) = crate::integrals::definite::quadrature(&integrand, &fraction.x, lower, upper, &cuts)?
        else {
            continue;
        };
        let distance: f64 = (ours.0 - expected.0).hypot(ours.1 - expected.1);
        if distance > 1e-8 * (1.0 + expected.0.hypot(expected.1)) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `Integral(e, (x, lower, upper))` for a rational function `e` with
/// numbers for coefficients, at a value of the parameters which may put a
/// pole on the range: `oo` or `-oo` when it diverges to an infinity of one
/// sign (the poles on the range at an end, or inside with an even order, the
/// highest coefficients of their principal parts real and the infinities of
/// one sign), the value when no pole remains on the range (a factor
/// cancelled there), `None` otherwise (`_value_at_point`).
fn value_at_point(e: &Basic, x: &Basic, lower: &Basic, upper: &Basic, low: f64, high: f64) -> R2 {
    let Some(fraction) = rational_function(e, x)? else {
        return Ok(None);
    };
    let Some(found) = poles(&fraction.denominator)? else {
        return Ok(None);
    };
    let mut on: Vec<&Pole> = Vec::new();
    for pole in &found {
        if off_the_path(crate::numeric::reliable_complex(&pole.point, 30, &[]), low, high) {
            continue;
        }
        if is(&pole.point, Predicate::extended_real) != Some(true) {
            return Ok(None);
        }
        on.push(pole);
    }
    if on.is_empty() {
        let mut computed: Option<ConditionalValue> = finite_rational_integral(e, x, lower, upper, &[])?;
        if computed.is_none() {
            computed = within(budget(), || {
                crate::integrals::definite::conditional_integral(e, x, lower, upper, &[], false, false, false)
            })?
            .flatten();
        }
        return Ok(computed
            .filter(|c| is_true(&c.condition) && !is_bad(&c.value))
            .map(|c| c.value));
    }
    let (_, remainder) = divide(&fraction.numerator, &fraction.denominator)?;
    let proper: Fraction = Fraction {
        numerator: remainder,
        denominator: fraction.denominator.clone(),
        x: x.clone(),
    };
    let Some((lower_value, _)) = crate::numeric::reliable_complex(lower, 30, &[]) else {
        return Ok(None);
    };
    let ordered: bool = lower_value == low;
    let (left, right) = if ordered { (lower, upper) } else { (upper, lower) };
    let mut signs: BTreeSet<i32> = BTreeSet::new();
    for pole in on {
        let odd: bool = pole.multiplicity % 2 == 1;
        let part: Vec<Basic> = principal_part(&proper, pole)?;
        let Some(leading) = part
            .last()
            .and_then(|c| crate::numeric::reliable_complex(c, 30, &[]))
            .filter(|v| v.1 == 0.0 && v.0 != 0.0)
        else {
            return Ok(None);
        };
        let sign: i32 = if leading.0 > 0.0 { 1 } else { -1 };
        if sub(&pole.point, left)? == Basic::zero() {
            signs.insert(sign);
        } else if sub(&pole.point, right)? == Basic::zero() {
            signs.insert(if odd { -sign } else { sign });
        } else if !odd {
            match crate::numeric::reliable_complex(&pole.point, 30, &[]) {
                Some((z, _)) if low + 1e-20 < z && z < high - 1e-20 => {}
                _ => return Ok(None),
            }
            signs.insert(sign);
        } else {
            return Ok(None);
        }
    }
    if signs.len() != 1 {
        return Ok(None);
    }
    Ok(Some(if signs.contains(&1) == ordered { oo() } else { neg_oo() }))
}

/// The ends of the range as floats, in increasing order (`_span`).
fn span(lower: &Basic, upper: &Basic) -> Option<(f64, f64)> {
    let (first, _) = crate::numeric::reliable_complex(lower, 30, &[])?;
    let (second, _) = crate::numeric::reliable_complex(upper, 30, &[])?;
    Some((first.min(second), first.max(second)))
}

/// Whether a pole of value `z` is clearly off the closed segment `[low,
/// high]` of the real axis (the margin of the reliable values: a pole at an
/// end is not separated from it) (`_off_the_path`).
fn off_the_path(z: Option<(f64, f64)>, low: f64, high: f64) -> bool {
    z.is_some_and(|(re_part, im_part)| im_part.abs() > 1e-20 || !(low - 1e-20 <= re_part && re_part <= high + 1e-20))
}

/// Whether every pole, a number, is off the range (`_poles_off_the_path`).
fn poles_off_the_path(found: &[Pole], low: f64, high: f64) -> bool {
    found.iter().all(|pole| match pole_is_real(&pole.point) {
        None => false,
        Some(false) => true,
        Some(true) => off_the_path(crate::numeric::reliable_complex(&pole.point, 30, &[]), low, high),
    })
}

/// The integral of the fraction over `(lower, upper)` by its partial
/// fractions at the poles `found`, none of which lies on the range: the
/// formula of [`finite_rational_integral`]; with `tidy` the numbers
/// rationalised by [`light`] (with parameters under the radicals of the
/// poles it spent seconds on each term: the value is left as it is, the
/// caller tidying it) (`_partial_fractions_value`).
fn partial_fractions_value(fraction: &Fraction, found: &[Pole], lower: &Basic, upper: &Basic, tidy: bool) -> R2 {
    let lightened = |e: &Basic| -> R {
        if tidy {
            light(e)
        } else {
            Ok(e.clone())
        }
    };
    let (quotient, remainder) = divide(&fraction.numerator, &fraction.denominator)?;
    let mut terms: Vec<Basic> = Vec::new();
    let n: i64 = quotient.degree();
    for (i, c) in quotient.coefficients.iter().enumerate() {
        let k: Basic = int(n - i as i64 + 1);
        terms.push(mul(&[
            c.clone(),
            inverse(&k)?,
            sub(&pow(upper, &k)?, &pow(lower, &k)?)?,
        ])?);
    }
    if !remainder.is_zero() {
        let proper: Fraction = Fraction {
            numerator: remainder,
            denominator: fraction.denominator.clone(),
            x: fraction.x.clone(),
        };
        for p in found {
            let r: &Basic = &p.point;
            let (to_upper, to_lower): (Basic, Basic) = (sub(upper, r)?, sub(lower, r)?);
            for (i, raw) in principal_part(&proper, p)?.iter().enumerate() {
                let c: Basic = lightened(raw)?;
                if c == Basic::zero() {
                    continue;
                }
                if i == 0 {
                    let argument: Basic = lightened(&mul(&[to_upper.clone(), inverse(&to_lower)?])?)?;
                    terms.push(mul(&[c, crate::functions::elementary::exponential::log(&argument)?])?);
                } else {
                    let power: Basic = int(-(i as i64));
                    terms.push(mul(&[
                        c,
                        inverse(&power)?,
                        sub(&pow(&to_upper, &power)?, &pow(&to_lower, &power)?)?,
                    ])?);
                }
            }
        }
    }
    let value: Basic = lightened(&add(&terms)?)?;
    Ok(if is_bad(&value) { None } else { Some(value) })
}

// ---------------------------------------------------------------------------
// Verification and the entry point

/// `Integral(f, (x, a, b))` of an integrand free of parameters with an
/// error bound: mpmath's two rules when they agree to ten digits, else
/// the validated quadrature (`_quadrature`).
fn quadrature(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> PolyResult<Option<((f64, f64), f64)>> {
    let rough = within(budget(), || crate::integrals::recognize::quadrature(f, x, a, b, 15))?.flatten();
    if let Some(rough) = rough {
        let r: f64 = rough.to_f64().value();
        return Ok(Some(((r, 0.0), 1e-10 * (1.0 + r.abs()))));
    }
    let quarter: Option<f64> = budget().map(|t| t / 4.0);
    let Some(Some((value, error))) = within(quarter, || {
        crate::integrals::validated::validated_integral(f, x, a, b, 8)
    })?
    else {
        return Ok(None);
    };
    let double = |v: &Basic| -> f64 { v.exact_value().map_or(f64::NAN, |v| v.to_f64().value()) };
    let center: f64 = double(&value);
    let bound: f64 = double(&error).abs();
    Ok(Some(((center, 0.0), bound)))
}

/// Whether `value` agrees with a quadrature at samples of the parameters
/// satisfying the assumptions; `None` when nothing could be checked
/// (`_verified`).
fn verified(
    value: &Basic,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
) -> PolyResult<Option<bool>> {
    let mut symbols: BTreeSet<Basic> = f.free_symbols();
    symbols.extend(a.free_symbols());
    symbols.extend(b.free_symbols());
    let parameters: Vec<Basic> = sorted_symbols(&without(symbols, x));
    let mut rng: PyRandom = PyRandom::from_string(&format!("({}, {}, {})", f, a, b));
    let mut verdict: Option<bool> = None;
    for _ in 0..(if parameters.is_empty() { 1 } else { SAMPLES }) {
        let Some(values) = crate::integrals::conditions::sample_values(&parameters, assumptions, &mut rng)? else {
            return Ok(None);
        };
        let rule: HashMap<Basic, Basic> = values.iter().cloned().collect();
        let integrand: Basic = replace(f, &rule)?;
        let lower: Basic = replace(a, &rule)?;
        let upper: Basic = replace(b, &rule)?;
        if !without(integrand.free_symbols(), x).is_empty()
            || !lower.free_symbols().is_empty()
            || !upper.free_symbols().is_empty()
        {
            return Ok(None);
        }
        let Some((center, error)) = quadrature(&integrand, x, &lower, &upper)? else {
            return Ok(None);
        };
        let Some(ours) = crate::numeric::reliable_complex(value, 20, &values) else {
            return Ok(None);
        };
        let distance: f64 = (ours.0 - center.0).hypot(ours.1 - center.1);
        if distance > error + 1e-6 * (1.0 + center.0.hypot(center.1)) {
            return Ok(Some(false));
        }
        verdict = Some(true);
    }
    Ok(verdict)
}

/// The result, verified numerically when a pole was placed by sampling. With
/// the `denominator` of the rational part, a placement read at a sample also
/// needs the proof that no pole reaches the real line (the half line `[0,
/// oo)` with `half_line`) for any value of the parameters in a convex region
/// of the assumptions ([`crossing_excluded`]): two samples can miss the values
/// where a pole crosses and the integral diverges (the bug: `1/(x**2 - b*x +
/// 1)` over `(0, oo)` under `-2 < b < 3` had a value for every `b`, the
/// samples below `b = 2`) (`_checked`).
fn checked(
    result: ConditionalValue,
    f: &Basic,
    x: &Basic,
    a: &Basic,
    b: &Basic,
    assumptions: &[Basic],
    locator: &Locator,
    denominator: Option<&Polynomial>,
    half_line: bool,
) -> OptCV {
    if !locator.sampled {
        return Ok(Some(result));
    }
    if let Some(q) = denominator {
        if q.coefficients.iter().any(|c| !c.free_symbols().is_empty()) && !crossing_excluded(q, half_line, assumptions)?
        {
            return Ok(None);
        }
    }
    let mut verdict: Option<bool> = verified(&result.value, f, x, a, b, assumptions)?;
    if verdict.is_none() {
        verdict = crate::integrals::definite::verify_numerically(&result.value, f, x, a, b, assumptions, 2, &[])?;
    }
    if verdict == Some(false) {
        return Ok(None);
    }
    Ok(Some(result))
}

/// Whether a quadrature at samples of the parameters agrees with the
/// value (`false` also when nothing could be checked) (`_confirmed`).
fn confirmed(value: &Basic, f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    let mut verdict: Option<bool> = verified(value, f, x, a, b, assumptions)?;
    if verdict.is_none() {
        verdict = crate::integrals::definite::verify_numerically(value, f, x, a, b, assumptions, 2, &[])?;
    }
    Ok(verdict == Some(true))
}

// ---------------------------------------------------------------------------
// 7.: products of oscillatory factors (integration round 32, task CR1)

/// The most frequencies of undecided sign split into cases
/// (`_MAX_FREQUENCY_SPLITS`).
const MAX_FREQUENCY_SPLITS: usize = 2;

/// The depth of the cases where a frequency is zero, each substituted and
/// integrated again (`_MAX_FREQUENCY_DEPTH`).
const MAX_FREQUENCY_DEPTH: usize = 2;

/// A sum `sum_k c_k exp(I*k*x)` as `{k: c_k}`, in the order of insertion.
type Spectrum = Vec<(Basic, Basic)>;

fn coefficient_of(spectrum: &Spectrum, k: &Basic) -> Basic {
    spectrum
        .iter()
        .find(|(key, _)| key == k)
        .map_or_else(Basic::zero, |(_, c)| c.clone())
}

fn set_coefficient(spectrum: &mut Spectrum, k: Basic, c: Basic) {
    match spectrum.iter_mut().find(|(key, _)| *key == k) {
        Some((_, old)) => *old = c,
        None => spectrum.push((k, c)),
    }
}

fn add_coefficient(spectrum: &mut Spectrum, k: Basic, c: Basic) -> PolyResult<()> {
    let total: Basic = add(&[coefficient_of(spectrum, &k), c])?;
    set_coefficient(spectrum, k, total);
    Ok(())
}

/// `(alpha, beta)` with `u == alpha*x + beta`, both free of `x`
/// (`_affine`).
fn affine(u: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let alpha: Basic = expand(&diff(u, x)?)?;
    if alpha.has(x) {
        return Ok(None);
    }
    let beta: Basic = expand(&add(&[u.clone(), mul(&[int(-1), alpha.clone(), x.clone()])?])?)?;
    if beta.has(x) {
        return Ok(None);
    }
    Ok(Some((alpha, beta)))
}

/// The product of two sums `sum_k c_k exp(I*k*x)` given as `{k: c_k}`
/// (`_times`).
fn times(first: &Spectrum, second: &Spectrum) -> PolyResult<Spectrum> {
    let mut product: Spectrum = Vec::new();
    for (k1, c1) in first {
        for (k2, c2) in second {
            let k: Basic = expand(&add(&[k1.clone(), k2.clone()])?)?;
            add_coefficient(&mut product, k, mul(&[c1.clone(), c2.clone()])?)?;
        }
    }
    Ok(product)
}

/// The factor `e` -- `exp`, `sin` or `cos` of an affine function of `x`, a
/// positive integer power of one, or a sum of products of those with
/// polynomials in `x` -- as a sum `sum_k c_k exp(I*k*x)`, `{k: c_k}`, the
/// `c_k` polynomials in `x`; `None` for another factor (`_spectrum`).
fn spectrum_of(e: &Basic, x: &Basic) -> PolyResult<Option<Spectrum>> {
    let one: Spectrum = vec![(Basic::zero(), Basic::one())];
    if e.is_add() {
        // a sum of products of oscillatory factors and constants: 1 - cos(x)
        let mut total: Spectrum = Vec::new();
        for term in e.args() {
            let mut current: Spectrum = one.clone();
            for part in args_of(term, false) {
                let polynomial: bool = crate::core::expr::polynomial_like(
                    &part,
                    std::slice::from_ref(x),
                    crate::core::expr::PolynomialKind::Polynomial,
                ) == Some(true);
                if !part.has(x) || polynomial {
                    // a constant, or a polynomial coefficient: x - sin(x)
                    for (_, c) in current.iter_mut() {
                        *c = mul(&[c.clone(), part.clone()])?;
                    }
                    continue;
                }
                let Some(inner) = spectrum_of(&part, x)? else {
                    return Ok(None);
                };
                current = times(&current, &inner)?;
            }
            for (k, c) in current {
                add_coefficient(&mut total, k, c)?;
            }
        }
        return Ok(Some(total));
    }
    if e.is_pow() {
        if let Some(n) = integer_of(&e.args()[1]).filter(|n| *n > 0) {
            let Some(base) = spectrum_of(&e.args()[0], x)? else {
                return Ok(None);
            };
            let mut result: Spectrum = one;
            for _ in 0..n {
                result = times(&result, &base)?;
            }
            return Ok(Some(result));
        }
    }
    let (exponential, cosine) = (e.is_function(Function::Exp), e.is_function(Function::Cos));
    if !exponential && !cosine && !e.is_function(Function::Sin) {
        return Ok(None);
    }
    let Some((alpha, beta)) = affine(&e.args()[0], x)? else {
        return Ok(None);
    };
    let exp = crate::functions::elementary::exponential::exp;
    if exponential {
        let k: Basic = expand(&mul(&[int(-1), i_unit(), alpha])?)?;
        return Ok(Some(vec![(k, exp(&beta)?)]));
    }
    let plus: Basic = exp(&mul(&[i_unit(), beta.clone()])?)?;
    let minus: Basic = exp(&mul(&[int(-1), i_unit(), beta])?)?;
    let negative: Basic = expand(&neg(&alpha)?)?;
    let (first, second): (Basic, Basic) = if cosine {
        (mul(&[plus, Basic::half()])?, mul(&[minus, Basic::half()])?)
    } else {
        let half_i: Basic = inverse(&mul(&[int(2), i_unit()])?)?;
        (mul(&[plus, half_i.clone()])?, mul(&[int(-1), minus, half_i])?)
    };
    let mut found: Spectrum = Vec::new();
    set_coefficient(&mut found, alpha, first);
    set_coefficient(&mut found, negative, second);
    Ok(Some(found))
}

/// `(spectrum, R, oscillating)` with `f == R(x) * sum_k c_k exp(I*k*x)`, the
/// spectrum `{k: c_k}` without the zero coefficients, and whether `f` had an
/// oscillatory factor at all (`_oscillation`).
fn oscillation(f: &Basic, x: &Basic) -> PolyResult<(Spectrum, Basic, bool)> {
    let mut spectrum: Spectrum = vec![(Basic::zero(), Basic::one())];
    let mut oscillating: bool = false;
    let mut rest: Vec<Basic> = Vec::new();
    for part in args_of(f, false) {
        let found: Option<Spectrum> = if part.has(x) { spectrum_of(&part, x)? } else { None };
        match found {
            None => rest.push(part),
            Some(found) => {
                oscillating = true;
                spectrum = times(&spectrum, &found)?;
            }
        }
    }
    let mut cleaned: Spectrum = Vec::new();
    for (k, c) in spectrum {
        let coefficient: Basic = expand(&c)?;
        if coefficient != Basic::zero() {
            cleaned.push((k, coefficient));
        }
    }
    Ok((cleaned, mul(&rest)?, oscillating))
}

/// Whether `c` is a real number (`_real_number`).
fn real_number(c: &Basic) -> PolyResult<bool> {
    if !c.free_symbols().is_empty() || !is_number(c) {
        return Ok(false);
    }
    if c.as_rational().is_some() || is(c, Predicate::extended_real) == Some(true) {
        return Ok(true);
    }
    Ok(crate::functions::elementary::complexes::im(c)? == Basic::zero())
}

/// `(constant, [(s, c_s)])`: the linear form `constant + sum c_s*s`.
type LinearForm = (Basic, Vec<(Basic, Basic)>);

/// `(constant, [(s, c_s)])` with `k == constant + sum c_s*s` for real
/// numbers `constant` and `c_s`; `None` when `k` is not of this form
/// (`_linear_form`).
fn linear_form(k: &Basic) -> PolyResult<Option<LinearForm>> {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let mut rest: Basic = k.clone();
    for s in sorted_symbols(&k.free_symbols()) {
        let c: Basic = expand(&diff(k, &s)?)?;
        if !real_number(&c)? {
            return Ok(None);
        }
        rest = add(&[rest, mul(&[int(-1), c.clone(), s.clone()])?])?;
        pairs.push((s, c));
    }
    let constant: Basic = expand(&rest)?;
    if !real_number(&constant)? {
        return Ok(None);
    }
    Ok(Some((constant, pairs)))
}

/// The rank of a matrix of rationals (Gaussian elimination) (`_rank`).
fn rank_of(rows: &[Vec<Rat>]) -> usize {
    let mut matrix: Vec<Vec<Rat>> = rows.to_vec();
    let mut rank: usize = 0;
    let columns: usize = matrix.first().map_or(0, Vec::len);
    for column in 0..columns {
        let Some(pivot) = (rank..matrix.len()).find(|i| !matrix[*i][column].is_zero()) else {
            continue;
        };
        matrix.swap(rank, pivot);
        let leading: Vec<Rat> = matrix[rank].clone();
        for (i, row) in matrix.iter_mut().enumerate() {
            if i != rank && !row[column].is_zero() {
                let factor: Rat = row[column].clone() / leading[column].clone();
                for (u, v) in row.iter_mut().zip(&leading) {
                    *u = u.clone() - factor.clone() * v.clone();
                }
            }
        }
        rank += 1;
    }
    rank
}

/// The facts `element(s, Reals)` for the parameters of the frequencies not
/// known to be real, when every frequency is a real linear form in the
/// parameters and all of them are real exactly when these parameters are
/// (the rational coefficients of the parameters not known to be real have
/// full rank); empty when every frequency is known to be real, `None`
/// otherwise (`_reality`).
fn reality_of(spectrum: &Spectrum, assumptions: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let mut forms: Vec<Vec<(Basic, Basic)>> = Vec::new();
    for (k, _) in spectrum {
        let Some((_, pairs)) = linear_form(k)? else {
            return Ok(None);
        };
        forms.push(pairs);
    }
    let mut unknown: Vec<Basic> = Vec::new();
    for (s, _) in forms.iter().flatten() {
        if !unknown.contains(s) && !known_real(s, assumptions)? {
            unknown.push(s.clone());
        }
    }
    if unknown.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut rows: Vec<Vec<Rat>> = Vec::new();
    for pairs in &forms {
        let mut row: Vec<Rat> = Vec::new();
        for s in &unknown {
            match coefficient_of(pairs, s).as_rational() {
                Some(c) => row.push(c.clone()),
                None => return Ok(None),
            }
        }
        rows.push(row);
    }
    if rank_of(&rows) != unknown.len() {
        return Ok(None);
    }
    let symbols: BTreeSet<Basic> = unknown.into_iter().collect();
    let mut facts: Vec<Basic> = Vec::new();
    for s in sorted_symbols(&symbols) {
        facts.push(element(&s, &reals())?);
    }
    Ok(Some(facts))
}

/// The sign of the real frequency `k` under the assumptions, or `None`
/// (`_frequency_sign`).
fn frequency_sign(k: &Basic, assumptions: &[Basic]) -> PolyResult<Option<i32>> {
    let zero: Basic = Basic::zero();
    if *k == zero {
        return Ok(Some(0));
    }
    if k.free_symbols().is_empty() {
        if is(k, Predicate::positive) == Some(true) {
            return Ok(Some(1));
        }
        if is(k, Predicate::negative) == Some(true) {
            return Ok(Some(-1));
        }
        return Ok(numerically(&gt(k, &zero)?)?.map(|positive| if positive { 1 } else { -1 }));
    }
    if ask(&gt(k, &zero)?, assumptions)? == Some(true) {
        return Ok(Some(1));
    }
    if ask(&lt(k, &zero)?, assumptions)? == Some(true) {
        return Ok(Some(-1));
    }
    if ask(&unevaluated_eq(k, &zero), assumptions)? == Some(true) {
        return Ok(Some(0));
    }
    Ok(None)
}

/// The first parameter (by name) of a frequency which is a linear form of
/// parameters, with its coefficient.
fn leading_parameter(k: &Basic) -> PolyResult<(Basic, Basic)> {
    linear_form(k)?
        .and_then(|(_, pairs)| pairs.into_iter().next())
        .ok_or_else(|| PolyError::Value("a frequency which is a linear form of parameters is expected".to_string()))
}

/// `(c, lambda)` with `k == c*lambda`, `lambda` a linear form whose first
/// parameter (by name) has the coefficient 1 (`_monic`).
fn monic(k: &Basic) -> PolyResult<(Basic, Basic)> {
    let (_, c) = leading_parameter(k)?;
    let normal: Basic = expand(&mul(&[k.clone(), inverse(&c)?])?)?;
    Ok((c, normal))
}

/// Whether `e` is identically zero (expansion, then `simplify` under an
/// eighth of the time limit) (`_vanishes`).
fn vanishes(e: &Basic) -> PolyResult<bool> {
    let expanded: Basic = expand(e)?;
    if expanded == Basic::zero() {
        return Ok(true);
    }
    Ok(within(eighth(), || simplify(&expanded))? == Some(Basic::zero()))
}

/// Whether `R(x) sum_k c_k(x) exp(I*k*x)` is even, the coefficients
/// polynomials in `x`: `R(-x) c_{-k}(-x) = R(x) c_k(x)` for every `k`
/// (`_even_spectrum`).
fn even_spectrum(spectrum: &Spectrum, fraction: &Fraction) -> PolyResult<bool> {
    let x: &Basic = &fraction.x;
    let minus_x: Basic = neg(x)?;
    let r: Basic = fraction.as_expr()?;
    let mirrored: Basic = replace1(&r, x, &minus_x)?;
    for (k, c) in spectrum {
        let opposite: Basic = coefficient_of(spectrum, &expand(&neg(k)?)?);
        let other: Basic = replace1(&opposite, x, &minus_x)?;
        let difference: Basic = add(&[mul(&[mirrored.clone(), other])?, mul(&[int(-1), r.clone(), c.clone()])?])?;
        let Some(cancelled) = within(budget(), || cancel(&difference))? else {
            return Ok(false);
        };
        if !vanishes(&cancelled)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The signs of the frequencies.
type Signs = Vec<(Basic, i32)>;

/// `Integral(R(x) sum_k c_k exp(I*k*x), (x, -oo, oo))` for frequencies of the
/// given signs, along the real line indented above the real poles of `R`:
/// closed upwards for `k >= 0`, downwards for `k < 0` (Jordan's lemma), so
/// that a real pole counts for the negative frequencies only. `None` when
/// the integrand is singular at a real pole (the sum does not vanish there
/// to the order of the pole), when it does not decay (`deg Q - deg P` below
/// 1, or below 2 with a constant term), or a pole cannot be placed
/// (`_spectrum_value`).
fn spectrum_value(spectrum: &Spectrum, fraction: &Fraction, signs: &Signs, locator: &mut Locator) -> R2 {
    let x: &Basic = &fraction.x;
    let zero: Basic = Basic::zero();
    let exp = crate::functions::elementary::exponential::exp;
    let denominator: &Polynomial = &fraction.denominator;
    // the numerator of each frequency over the common denominator
    let mut numerators: Vec<(Basic, Polynomial)> = Vec::new();
    for (k, c) in spectrum {
        let product: Basic = expand(&mul(&[c.clone(), fraction.numerator.as_expr()?])?)?;
        let Some(numerator) = Polynomial::from_expr(&product, x)? else {
            return Ok(None);
        };
        if numerator.is_zero() {
            continue;
        }
        let excess: i64 = denominator.degree() - numerator.degree();
        if excess < 1 || (*k == zero && excess < 2) {
            return Ok(None);
        }
        numerators.push((k.clone(), numerator));
    }
    if numerators.is_empty() {
        return Ok(Some(zero));
    }
    let Some(found) = poles(denominator)? else {
        return Ok(None);
    };
    let mut placed: Vec<(Pole, i32)> = Vec::new();
    for p in found {
        let Some(s) = locator.imaginary_sign(&p)? else {
            return Ok(None);
        };
        if s == 0 && !regular_at(&numerators, &p)? {
            return Ok(None);
        }
        placed.push((p, s));
    }
    let z: Basic = fresh("z", false);
    let mut total: Basic = zero.clone();
    for (k, numerator) in &numerators {
        // (every frequency of the spectrum has its sign)
        let direction: i32 = signs.iter().find(|(key, _)| key == k).map_or(0, |(_, s)| *s);
        if direction == 0 && *k != zero {
            return Ok(None);
        }
        let term: Fraction = Fraction {
            numerator: numerator.clone(),
            denominator: denominator.clone(),
            x: x.clone(),
        };
        let factor: Basic = exp(&mul(&[i_unit(), k.clone(), z.clone()])?)?;
        let mut part: Basic = zero.clone();
        for (p, s) in &placed {
            if (direction >= 0 && *s > 0) || (direction < 0 && *s <= 0) {
                let Some(value) = residue(&term, p, &factor, &z, None)?.filter(|v| !is_bad(v)) else {
                    return Ok(None);
                };
                part = add(&[part, value])?;
            }
        }
        total = add(&[total, if direction >= 0 { part } else { neg(&part)? }])?;
    }
    Ok(Some(two_pi_i(&total)?))
}

/// Whether the integrand `sum_k P_k(x) exp(I*k*x)/Q(x)` is regular at the real
/// pole: `g(x) = sum_k P_k(x) exp(I*k*x)` vanishes there to the order of the
/// pole (`_regular_at`).
fn regular_at(numerators: &[(Basic, Polynomial)], p: &Pole) -> PolyResult<bool> {
    let exp = crate::functions::elementary::exponential::exp;
    for j in 0..p.multiplicity {
        let mut terms: Vec<Basic> = Vec::new();
        for (k, numerator) in numerators {
            let ik: Basic = mul(&[i_unit(), k.clone()])?;
            let phase: Basic = exp(&mul(&[i_unit(), k.clone(), p.point.clone()])?)?;
            let mut derived: Polynomial = numerator.clone();
            for i in 0..=j {
                terms.push(mul(&[
                    binomial(j, i)?,
                    derived.eval(&p.point)?,
                    pow(&ik, &int((j - i) as i64))?,
                    phase.clone(),
                ])?);
                derived = derived.diff()?;
            }
        }
        if !vanishes(&add(&terms)?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `Integral(R(x) * g(x), (x, -oo, oo))` for a rational `R` and a product `g`
/// of factors `exp(I*k*x + c)`, `sin(k*x + c)`, `cos(k*x + c)` and their
/// powers, or of sums of such products with polynomial coefficients (`x -
/// sin(x)`), with real frequencies; over `(0, oo)` for an even integrand. A
/// sum is first put over a common denominator (`1/x**2 - cos(x)/x**2`
/// converges, its terms do not).
///
/// The product is the sum `sum_k P_k(x) exp(I*k*x)` of its frequencies and
/// each term `R(x) P_k(x) exp(I*k*x)` is closed in its own half plane by
/// Jordan's lemma: the upper one for `k > 0` (and for the constant term,
/// which must decay at least like `1/x**2`), the lower one for `k < 0`;
/// every other term must decay at least like `1/x`. Real poles of `R` are
/// allowed where the whole integrand is regular (as for `sin(x)**2/x**2`):
/// the real line is then indented above them, which leaves the integral of
/// the regular integrand unchanged, so the real poles count for the negative
/// frequencies only (no principal values are involved).
///
/// A frequency whose sign the assumptions do not settle splits the integral
/// into the cases `k > 0`, `k < 0` and `k = 0` (the last one by
/// substitution), joined into `sign` and `Abs` when the values are odd or
/// even in the parameter. A parameter of a frequency which is not known to
/// be real must be real for the integral to converge: it gets the condition
/// `element(s, Reals)` (`oscillatory_integral`).
pub fn oscillatory_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let half: bool = *a == Basic::zero();
    if !(half || *a == neg_oo()) || *b != oo() {
        return Ok(None);
    }
    let mut e: Basic = f.clone();
    if e.is_add() {
        // the terms over a common denominator: 1/x**2 - cos(x)/x**2 converges,
        // its terms do not
        let Some(joined) = within(budget(), || crate::polys::rationaltools::together(f, false, true))? else {
            return Ok(None);
        };
        e = joined;
    }
    if !oscillation(&e, x)?.2 {
        return Ok(None);
    }
    let value = oscillatory(&e, x, half, assumptions, 0)?;
    if value.is_some() {
        return Ok(value);
    }
    // poles which change half plane with the parameters (gaps round, task IC)
    crossing_oscillatory_integral(&e, x, a, b, assumptions)
}

/// The words of length `n` over `values`, the last letter running fastest
/// (`itertools.product(values, repeat=n)`).
fn words(values: &[i32], n: usize) -> Vec<Vec<i32>> {
    let mut found: Vec<Vec<i32>> = vec![Vec::new()];
    for _ in 0..n {
        found = found
            .iter()
            .flat_map(|w| {
                values.iter().map(move |v| {
                    let mut longer: Vec<i32> = w.clone();
                    longer.push(*v);
                    longer
                })
            })
            .collect();
    }
    found
}

/// [`oscillatory_integral`] at the depth `depth` of the cases of a zero
/// frequency (`_oscillatory`).
fn oscillatory(e: &Basic, x: &Basic, half: bool, assumptions: &[Basic], depth: usize) -> OptCV {
    let nothing = || ConditionalValue::new(Basic::zero(), true_());
    if *e == Basic::zero() {
        return Ok(Some(nothing()));
    }
    let (spectrum, r, _) = oscillation(e, x)?;
    let Some(fraction) = rational_function(&r, x)? else {
        return Ok(None);
    };
    if spectrum.is_empty() {
        return Ok(Some(nothing()));
    }
    let Some(reality) = reality_of(&spectrum, assumptions)? else {
        return Ok(None);
    };
    if half && !even_spectrum(&spectrum, &fraction)? {
        return Ok(None);
    }
    let facts: Vec<Basic> = with_facts(assumptions, &reality);
    let mut signs: Signs = Vec::new();
    let mut undecided: Vec<Basic> = Vec::new();
    for (k, _) in &spectrum {
        if let Some(direction) = frequency_sign(k, &facts)? {
            signs.push((k.clone(), direction));
            continue;
        }
        if k.free_symbols().is_empty() {
            return Ok(None);
        }
        let (_, normal) = monic(k)?;
        if !undecided.contains(&normal) {
            undecided.push(normal);
        }
    }
    if undecided.len() > MAX_FREQUENCY_SPLITS {
        return Ok(None);
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for choice in words(&[1, -1, 0], undecided.len()) {
        let mut case_items: Vec<Basic> = reality.clone();
        for (normal, direction) in undecided.iter().zip(&choice) {
            case_items.push(frequency_condition(normal, *direction)?);
        }
        let condition: Basic = and_(&case_items);
        if is_false(&condition) {
            continue;
        }
        if !undecided.is_empty() && refuted(&condition, assumptions)? {
            continue;
        }
        let case_facts: Vec<Basic> = with_facts(assumptions, &case_items);
        let value: Option<Basic> = if choice.contains(&0) {
            zero_frequency_case(e, x, half, &undecided, &choice, case_facts, depth)?
        } else {
            signed_case(
                &spectrum,
                &fraction,
                &undecided,
                &choice,
                &signs,
                half,
                &case_facts,
                e,
                x,
            )?
        };
        let Some(value) = value else {
            if choice.contains(&0) {
                // an isolated value of the parameters left out: the integral
                // stays unevaluated there
                continue;
            }
            return Ok(None);
        };
        cases.push((value, pruned(&condition, assumptions)?));
    }
    if cases.is_empty() {
        return Ok(None);
    }
    joined_cases(&cases, &undecided, &reality, assumptions).map(Some)
}

/// The conjunction without the relations which the others imply under the
/// assumptions (`a > 1` for `a > -1 & a > 1`); the memberships in the reals
/// are kept, which the relations imply for the assumptions but which say
/// that a complex value is outside the case (`_pruned`).
fn pruned(condition: &Basic, assumptions: &[Basic]) -> R {
    if !matches!(condition.head(), Head::And) {
        return Ok(condition.clone());
    }
    let mut kept: Vec<Basic> = condition.args().to_vec();
    for part in condition.args() {
        if !matches!(part.head(), Head::Relational(_)) {
            continue;
        }
        let others: Vec<Basic> = kept.iter().filter(|q| *q != part).cloned().collect();
        if !others.is_empty() && ask(part, &with_facts(assumptions, &others))? == Some(true) {
            kept = others;
        }
    }
    Ok(and_(&kept))
}

/// `lambda > 0`, `< 0` or `= 0` for the linear form `lambda = s + rest`,
/// written `s > -rest` (`a > b` rather than `a - b > 0`)
/// (`_frequency_condition`).
fn frequency_condition(normal: &Basic, direction: i32) -> R {
    let (s, _) = leading_parameter(normal)?;
    let other: Basic = expand(&sub(&s, normal)?)?;
    match direction {
        1 => gt(&s, &other),
        -1 => lt(&s, &other),
        _ => Ok(unevaluated_eq(&s, &other)),
    }
}

/// The value in the case where the undecided frequencies have the signs
/// `choice` (none of them zero) (`_signed_case`).
fn signed_case(
    spectrum: &Spectrum,
    fraction: &Fraction,
    undecided: &[Basic],
    choice: &[i32],
    signs: &Signs,
    half: bool,
    facts: &[Basic],
    e: &Basic,
    x: &Basic,
) -> R2 {
    let mut case_signs: Signs = signs.clone();
    for (k, _) in spectrum {
        if case_signs.iter().any(|(key, _)| key == k) {
            continue;
        }
        let (c, normal) = monic(k)?;
        let Some(index) = undecided.iter().position(|u| *u == normal) else {
            return Ok(None);
        };
        let direction: i32 = if is(&c, Predicate::positive) == Some(true) {
            choice[index]
        } else {
            -choice[index]
        };
        case_signs.push((k.clone(), direction));
    }
    let mut locator: Locator = Locator::new(facts);
    let Some(mut value) = spectrum_value(spectrum, fraction, &case_signs, &mut locator)? else {
        return Ok(None);
    };
    if half {
        value = mul(&[value, Basic::half()])?;
    }
    let lower: Basic = if half { Basic::zero() } else { neg_oo() };
    let result = checked(
        ConditionalValue::new(tidy(&value, facts)?, true_()),
        e,
        x,
        &lower,
        &oo(),
        facts,
        &locator,
        Some(&fraction.denominator),
        false,
    )?;
    Ok(result.map(|r| r.value))
}

/// The value in a case where some undecided frequencies are zero: each
/// solved for its first parameter, substituted, and the integral computed
/// again (the other signs of the case among the facts)
/// (`_zero_frequency_case`).
fn zero_frequency_case(
    e: &Basic,
    x: &Basic,
    half: bool,
    undecided: &[Basic],
    choice: &[i32],
    facts: Vec<Basic>,
    depth: usize,
) -> R2 {
    if depth >= MAX_FREQUENCY_DEPTH {
        return Ok(None);
    }
    let mut current: Basic = e.clone();
    let mut facts: Vec<Basic> = facts;
    for (normal, direction) in undecided.iter().zip(choice) {
        if *direction != 0 {
            continue;
        }
        let Some(s) = linear_form(normal)?.and_then(|(_, pairs)| pairs.into_iter().next().map(|(s, _)| s)) else {
            return Ok(None);
        };
        let solution: Basic = expand(&sub(&s, normal)?)?;
        current = replace1(&current, &s, &solution)?;
        for fact in facts.iter_mut() {
            *fact = replace1(fact, &s, &solution)?;
        }
    }
    if is_bad(&current) {
        return Ok(None);
    }
    if !current.has(x) {
        return Ok(Some(current).filter(|c| *c == Basic::zero()));
    }
    let value = oscillatory(&current, x, half, &facts, depth + 1)?;
    Ok(value.filter(|v| is_true(&v.condition)).map(|v| v.value))
}

/// The cases of the signs of the frequencies as one value: `V(|s|)` when the
/// frequency is one parameter `s` and the value is even in it,
/// `sign(s)*V(|s|)` when it is odd, a `Piecewise` otherwise
/// (`_joined_cases`).
fn joined_cases(
    cases: &[(Basic, Basic)],
    undecided: &[Basic],
    reality: &[Basic],
    assumptions: &[Basic],
) -> PolyResult<ConditionalValue> {
    use crate::functions::elementary::complexes::{abs_, sign};
    use crate::functions::elementary::piecewise::piecewise;
    let mut merged: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in cases {
        match merged.iter_mut().find(|(other, _)| other == value) {
            // one case for one value: a >= b rather than a > b and a = b
            Some((_, other_condition)) => *other_condition = union(other_condition, condition)?,
            None => merged.push((value.clone(), condition.clone())),
        }
    }
    if merged.len() == 1 {
        // (one case, or several of one value)
        let (value, condition) = merged.remove(0);
        return Ok(ConditionalValue::new(value, condition));
    }
    if undecided.len() == 1 && undecided[0].is_symbol() && cases.len() == 3 {
        let s: &Basic = &undecided[0];
        let zero: Basic = Basic::zero();
        // the cases s > 0, s < 0 and s = 0
        let (positive, negative, null) = (&cases[0].0, &cases[1].0, &cases[2].0);
        let mirrored: Basic = replace1(positive, s, &neg(s)?)?;
        let at_zero: Basic = replace1(positive, s, &zero)?;
        let facts: Vec<Basic> = with_facts(assumptions, reality);
        if !is_bad(&at_zero) {
            let negative_facts: Vec<Basic> = with_facts(&facts, &[lt(s, &zero)?]);
            let zero_facts: Vec<Basic> = with_facts(&facts, &[unevaluated_eq(s, &zero)]);
            let of_absolute = || -> R { replace1(positive, s, &abs_(s)?) };
            if same(negative, &mirrored, &negative_facts)? && same(null, &at_zero, &zero_facts)? {
                return Ok(ConditionalValue::new(of_absolute()?, and_(reality)));
            }
            if same(negative, &neg(&mirrored)?, &negative_facts)? && same(null, &zero, &zero_facts)? {
                return Ok(ConditionalValue::new(mul(&[sign(s)?, of_absolute()?])?, and_(reality)));
            }
        }
    }
    let chosen: &[(Basic, Basic)] = if merged.len() < cases.len() { &merged } else { cases };
    let conditions: Vec<Basic> = chosen.iter().map(|(_, c)| c.clone()).collect();
    Ok(ConditionalValue::new(piecewise(chosen)?, or_(&conditions)))
}

/// `first | second`, with `s > t | Eq(s, t)` (inside conjunctions with the
/// same other members) written `s >= t` (`_union`).
fn union(first: &Basic, second: &Basic) -> R {
    let members = |c: &Basic| -> Vec<Basic> {
        if matches!(c.head(), Head::And) {
            c.args().to_vec()
        } else {
            vec![c.clone()]
        }
    };
    let (first_parts, second_parts) = (members(first), members(second));
    let mut common: Vec<Basic> = first_parts
        .iter()
        .filter(|p| second_parts.contains(p))
        .cloned()
        .collect();
    let one: Vec<&Basic> = first_parts.iter().filter(|p| !common.contains(p)).collect();
    let other: Vec<&Basic> = second_parts.iter().filter(|p| !common.contains(p)).collect();
    if let ([one], [other]) = (one.as_slice(), other.as_slice()) {
        let equation = |c: &Basic| matches!(c.head(), Head::Relational(RelOp::Eq));
        let (strict, equal) = if equation(other) { (one, other) } else { (other, one) };
        if equation(equal) && equal.args() == strict.args() {
            let (lhs, rhs) = (&strict.args()[0], &strict.args()[1]);
            let joined: Option<Basic> = match strict.head() {
                Head::Relational(RelOp::Gt) => Some(ge(lhs, rhs)?),
                Head::Relational(RelOp::Lt) => Some(le(lhs, rhs)?),
                _ => None,
            };
            if let Some(joined) = joined {
                common.push(joined);
                return Ok(and_(&common));
            }
        }
    }
    Ok(or_(&[first.clone(), second.clone()]))
}

// ---------------------------------------------------------------------------
// 8.: poles which change half plane with the parameters (round 32, task CR1)

/// The most distinct signs of imaginary parts of poles split into cases
/// (`_MAX_KERNELS`).
const MAX_KERNELS: usize = 2;

/// The trigonometric and hyperbolic functions of the parameters in the
/// coefficients of a rational function written through `W = exp(I*g*v)` (`H =
/// exp(g*v)` for the hyperbolic ones), `g` the greatest common rational
/// divisor of the multiples of one argument `v`: `cos(2*a)` is `(W**2 +
/// W**-2)/2` with `W = exp(I*a)`, so that the polynomials factor over
/// `QQ(I)[W]` where their roots in `cos(2*a)` are nested radicals
/// (`_Angles`).
struct Angles {
    forward: HashMap<Basic, Basic>,
    back: HashMap<Basic, Basic>,
}

/// The multiples of one argument `v` of the trigonometric (`true`) or
/// hyperbolic functions.
struct AngleBase {
    trigonometric: bool,
    v: Basic,
    multiples: Vec<Rat>,
}

impl Angles {
    /// (`_Angles.of`)
    fn of(coefficients: &[&Basic]) -> PolyResult<Option<Angles>> {
        use crate::numbers::{denom, gcd, numer, rat_from_parts, Int};
        let of_angle = |n: &Basic| {
            matches!(
                n.head(),
                Head::Function(Function::Sin | Function::Cos | Function::Sinh | Function::Cosh)
            )
        };
        let mut nodes: Vec<Basic> = Vec::new();
        for c in coefficients {
            for node in c.atoms(Some(&of_angle)) {
                if !nodes.contains(&node) {
                    nodes.push(node);
                }
            }
        }
        let mut bases: Vec<AngleBase> = Vec::new();
        // the function, the index of its base, its multiple
        let mut parts: Vec<(Basic, usize, Rat)> = Vec::new();
        for node in nodes {
            let (coefficient, v) = crate::core::expr::as_coeff_mul(&node.args()[0]);
            let Some(multiple) = coefficient.as_rational().filter(|c| !c.is_zero()).cloned() else {
                return Ok(None);
            };
            if v.free_symbols().is_empty() || v.has(&i_unit()) {
                return Ok(None);
            }
            let trigonometric: bool = matches!(node.head(), Head::Function(Function::Sin | Function::Cos));
            let index: usize = match bases.iter().position(|b| b.trigonometric == trigonometric && b.v == v) {
                Some(index) => index,
                None => {
                    bases.push(AngleBase {
                        trigonometric,
                        v,
                        multiples: Vec::new(),
                    });
                    bases.len() - 1
                }
            };
            bases[index].multiples.push(multiple.clone());
            parts.push((node, index, multiple));
        }
        let mut angles: Angles = Angles {
            forward: HashMap::new(),
            back: HashMap::new(),
        };
        let mut generators: Vec<(Basic, Rat)> = Vec::new();
        for base in &bases {
            let mut g: Rat = Rat::ZERO;
            for multiple in &base.multiples {
                g = rat_from_parts(
                    gcd(&(numer(&g) * denom(multiple)), &(numer(multiple) * denom(&g))),
                    denom(&g) * denom(multiple),
                );
            }
            // half the common angle: the roots of x**4 + 2*x**2*cos(2*a) + 1
            // are I*exp(I*a) and its relatives, rational in exp(I*a) but not
            // in exp(2*I*a)
            g /= Rat::from(Int::from(2));
            let w: Basic = fresh("w", false);
            let exponent: Basic = mul(&[Basic::from_rational(g.clone()), base.v.clone()])?;
            let argument: Basic = if base.trigonometric {
                mul(&[i_unit(), exponent])?
            } else {
                exponent
            };
            angles
                .back
                .insert(w.clone(), crate::functions::elementary::exponential::exp(&argument)?);
            generators.push((w, g));
        }
        for (node, index, multiple) in parts {
            let (w, g) = &generators[index];
            // (an integer: g divides every multiple)
            let n: Int = numer(&(multiple / g.clone()));
            let up: Basic = pow(w, &Basic::integer(n.clone()))?;
            let down: Basic = pow(w, &Basic::integer(-n))?;
            let written: Basic = if matches!(node.head(), Head::Function(Function::Cos | Function::Cosh)) {
                mul(&[add(&[up, down])?, Basic::half()])?
            } else if node.is_function(Function::Sin) {
                mul(&[sub(&up, &down)?, inverse(&mul(&[int(2), i_unit()])?)?])?
            } else {
                mul(&[sub(&up, &down)?, Basic::half()])?
            };
            angles.forward.insert(node, written);
        }
        Ok(Some(angles))
    }
}

/// The roots of `q` from its factors over `QQ(I)` with the parameters among
/// the coefficients: linear factors and quadratics (whose discriminant is
/// left under a square root); `None` for a higher factor or when the
/// factorisation fails (`_split_poles`).
fn split_poles(q: &Polynomial) -> PolyResult<Option<Vec<Pole>>> {
    let x: &Basic = &q.x;
    let e: Basic = q.as_expr()?;
    let Some(factored) = within(budget(), || {
        crate::polys::polytools::factor_ext(
            &e,
            &[],
            false,
            true,
            &crate::polys::numberfieldpolys::Extension::None,
            true,
        )
    })?
    else {
        return Ok(None);
    };
    let mut found: Vec<Pole> = Vec::new();
    for part in args_of(&factored, false) {
        let (mut base, mut multiplicity) = (part.clone(), 1usize);
        if part.is_pow() {
            if let Some(k) = integer_of(&part.args()[1]).filter(|k| *k > 0) {
                base = part.args()[0].clone();
                multiplicity = k as usize;
            }
        }
        if !base.has(x) {
            continue;
        }
        let Some(p) = Polynomial::from_expr(&base, x)? else {
            return Ok(None);
        };
        match p.coefficients.as_slice() {
            [c1, c0] => {
                let point: Basic = cancel(&mul(&[int(-1), c0.clone(), inverse(c1)?])?)?;
                found.push(pole(point, multiplicity, false));
            }
            [c2, c1, c0] => {
                let discriminant: Basic =
                    expand(&add(&[pow(c1, &int(2))?, mul(&[int(-4), c2.clone(), c0.clone()])?])?)?;
                let root: Basic = square_root(&discriminant)?;
                for s in [1, -1] {
                    let numerator: Basic = add(&[neg(c1)?, mul(&[int(s), root.clone()])?])?;
                    let point: Basic = cancel(&mul(&[numerator, inverse(&mul(&[int(2), c2.clone()])?)?])?)?;
                    found.push(pole(point, multiplicity, false));
                }
            }
            _ => return Ok(None),
        }
    }
    if found.iter().map(|p| p.multiplicity as i64).sum::<i64>() != q.degree() {
        return Ok(None);
    }
    Ok(Some(found))
}

/// Whether `e` is free of `I`, of `arg` and `atan2` (the sign of the
/// imaginary part of `sqrt(b**2 - 1)` came out as `sin(atan2(0, b**2 -
/// 1)/2)`, undefined at `b = 1`) and of `re`/`im` of anything but a symbol
/// (`_clean`).
fn clean(e: &Basic) -> bool {
    if e.has(&i_unit()) || has_function(e, &[Function::Arg, Function::Atan2]) {
        return false;
    }
    e.atoms(Some(&|n: &Basic| {
        n.is_function(Function::Re) || n.is_function(Function::Im)
    }))
    .iter()
    .all(|node| node.args()[0].is_symbol())
}

/// Whether the factor `e` of a product is positive for every value of the
/// parameters: a positive number, the exponential of a real expression, or
/// proved so by `ask` (`_positive_factor`).
fn positive_factor(e: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is_number(e) {
        return Ok(is(e, Predicate::positive) == Some(true));
    }
    if e.is_function(Function::Exp) && clean(&e.args()[0]) {
        return Ok(true);
    }
    Ok(ask(&gt(e, &Basic::zero())?, assumptions)? == Some(true))
}

/// `(s, kappa)` with `Im(point) = s * kappa * (a positive factor)`, `kappa` a
/// real expression of the parameters (the real ones as they are, the others
/// through `re` and `im`) or `1`; `None` when no such form is found
/// (`_imaginary_kernel`).
fn imaginary_kernel(point: &Basic, angles: &Angles, assumptions: &[Basic]) -> PolyResult<Option<(i32, Basic)>> {
    let value: Basic = replace(point, &angles.back)?;
    let mut reals_rule: HashMap<Basic, Basic> = HashMap::new();
    let mut back: HashMap<Basic, Basic> = HashMap::new();
    for s in sorted_symbols(&value.free_symbols()) {
        if known_real(&s, assumptions)? {
            let d: Basic = fresh(&symbol_name(&s), true);
            back.insert(d.clone(), s.clone());
            reals_rule.insert(s, d);
        }
    }
    let replaced: Basic = replace(&value, &reals_rule)?;
    let found: Option<Basic> = within(eighth(), || {
        expand_complex(&crate::functions::elementary::complexes::im(&replaced)?)
    })?;
    let Some(mut imaginary) = found.filter(clean) else {
        return Ok(None);
    };
    let simpler: Option<Basic> = within(eighth(), || {
        simplify(&crate::simplify::trigsimp::trigsimp(
            &imaginary,
            crate::simplify::trigsimp::Method::Matching,
        )?)
    })?;
    if let Some(simpler) = simpler {
        if size(&simpler)? <= size(&imaginary)? {
            imaginary = simpler;
        }
    }
    if !clean(&imaginary) {
        return Ok(None);
    }
    if imaginary == Basic::zero() {
        return Ok(Some((0, Basic::one())));
    }
    let (numerator, denominator) = numer_denom(&imaginary)?;
    let mut sign: i32 = 1;
    let mut kept: Vec<Basic> = Vec::new();
    for factor in args_of(&numerator, false)
        .into_iter()
        .chain(args_of(&denominator, false))
    {
        if is_number(&factor) {
            if is(&factor, Predicate::negative) == Some(true) {
                sign = -sign;
            } else if is(&factor, Predicate::positive) != Some(true) {
                return Ok(None);
            }
            continue;
        }
        if positive_factor(&factor, assumptions)? {
            continue;
        }
        kept.push(factor);
    }
    let mut kernel: Basic = replace(&mul(&kept)?, &back)?;
    if crate::core::printing::could_extract_minus_sign(&kernel) {
        kernel = neg(&kernel)?;
        sign = -sign;
    }
    Ok(Some((sign, kernel)))
}

/// The value back in the parameters, the exponentials of the angles
/// rewritten as trigonometric functions when that is smaller
/// (`_angle_value`).
fn angle_value(value: &Basic, angles: &Angles, assumptions: &[Basic]) -> R {
    let mut restored: Basic = replace(value, &angles.back)?;
    if angles.back.is_empty() {
        return tidy(&restored, assumptions);
    }
    if let Some(rewritten) = within(eighth(), || simplify(&rewrite_to(&restored, "cos")?))? {
        if size(&rewritten)? <= size(&restored)? {
            restored = rewritten;
        }
    }
    tidy(&restored, assumptions)
}

/// `Integral(R(x), (x, -oo, oo))` for a rational `R` with `deg Q >= deg P +
/// 2` whose poles move between the half planes with the parameters (which
/// may be complex), as cases of the signs of the imaginary parts of the
/// poles; over `(0, oo)` for an even `R`.
///
/// The trigonometric and hyperbolic functions of the parameters in the
/// coefficients are written through `W = exp(I*v)` first, so that the
/// denominator splits over `QQ(I)[W]` (`x**4 + 2*x**2*cos(2*a) + 1` is `(x -
/// I*W)*(x + I*W)*(W*x - I)*(W*x + I)`). The imaginary part of each pole is a
/// positive factor times a real kernel (`cos(re(a))` for `I*exp(I*a)`), and
/// in each case of the signs of the kernels the poles of the upper half
/// plane are known: the value there is `2*pi*I` times the sum of their
/// residues. The cases cover every value of the parameters except those
/// where a pole is real, where the integral diverges (the condition is
/// exactly the convergence of the integral) (`crossing_poles_integral`).
pub fn crossing_poles_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let half: bool = *a == Basic::zero() && *b == oo();
    if !half && !(*a == neg_oo() && *b == oo()) {
        return Ok(None);
    }
    let Some(fraction) = rational_function(f, x)? else {
        return Ok(None);
    };
    if fraction.excess() < 2 || fraction.denominator.coeffs().is_empty() {
        return Ok(None);
    }
    if fraction
        .denominator
        .coefficients
        .iter()
        .all(|c| c.free_symbols().is_empty())
    {
        return Ok(None);
    }
    if half {
        let r: Basic = fraction.as_expr()?;
        let mirrored: Basic = replace1(&r, x, &neg(x)?)?;
        let even: Option<Basic> = within(budget(), || cancel(&sub(&mirrored, &r)?))?;
        if even != Some(Basic::zero()) {
            return Ok(None);
        }
    }
    let of_both: Vec<&Basic> = fraction
        .numerator
        .coefficients
        .iter()
        .chain(&fraction.denominator.coefficients)
        .collect();
    let Some(angles) = Angles::of(&of_both)? else {
        return Ok(None);
    };
    let Some(converted) = rational_function(&replace(&fraction.as_expr()?, &angles.forward)?, x)? else {
        return Ok(None);
    };
    let Some(found) = split_poles(&converted.denominator)? else {
        return Ok(None);
    };
    let mut kernels: Vec<Basic> = Vec::new();
    // the pole, the sign of its imaginary part over that of its kernel, the
    // index of the kernel (`None` for the kernel 1)
    let mut placed: Vec<(Pole, i32, Option<usize>)> = Vec::new();
    for p in found {
        let Some((s, kappa)) = imaginary_kernel(&p.point, &angles, assumptions)? else {
            return Ok(None);
        };
        if s == 0 {
            // a pole on the real line for every value of the parameters
            return Ok(None);
        }
        if kappa == Basic::one() {
            placed.push((p, s, None));
            continue;
        }
        let index: usize = match kernels.iter().position(|k| *k == kappa) {
            Some(index) => index,
            None => {
                kernels.push(kappa);
                kernels.len() - 1
            }
        };
        placed.push((p, s, Some(index)));
    }
    if kernels.len() > MAX_KERNELS || kernels.is_empty() {
        return Ok(None);
    }
    let z: Basic = fresh("z", false);
    let mut residues: Vec<Basic> = Vec::new();
    for (p, _, _) in &placed {
        let Some(value) = residue(&converted, p, &Basic::one(), &z, None)?.filter(|v| !is_bad(v)) else {
            return Ok(None);
        };
        residues.push(value);
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for choice in words(&[1, -1], kernels.len()) {
        let mut conditions: Vec<Basic> = Vec::new();
        for (k, c) in kernels.iter().zip(&choice) {
            conditions.push(if *c > 0 {
                gt(k, &Basic::zero())?
            } else {
                lt(k, &Basic::zero())?
            });
        }
        let condition: Basic = and_(&conditions);
        if is_false(&condition) || ask(&condition, assumptions)? == Some(false) {
            continue;
        }
        let mut total: Basic = Basic::zero();
        for ((_, s, index), value) in placed.iter().zip(&residues) {
            if s * index.map_or(1, |i| choice[i]) > 0 {
                total = add(&[total, value.clone()])?;
            }
        }
        let mut value: Basic = two_pi_i(&total)?;
        if half {
            value = mul(&[value, Basic::half()])?;
        }
        if let Some(cancelled) = within(budget(), || cancel(&value))? {
            value = cancelled;
        }
        cases.push((
            angle_value(&value, &angles, &with_facts(assumptions, &conditions))?,
            condition,
        ));
    }
    if cases.is_empty() {
        return Ok(None);
    }
    let conditions: Vec<Basic> = cases.iter().map(|(_, c)| c.clone()).collect();
    let covered: Basic = or_(&conditions);
    if cases[1..].iter().all(|(value, _)| *value == cases[0].0) {
        return Ok(Some(ConditionalValue::new(cases[0].0.clone(), covered)));
    }
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&cases)?,
        covered,
    )))
}

// ---------------------------------------------------------------------------
// 9.: oscillatory integrals whose poles change half plane with the parameters
// (gaps round, task IC)

/// A pole with the sign `sign` and the kernel `index` of its imaginary part,
/// `Im(point) = sign * kernel * (a positive factor)`; `index` `None` for a pole
/// whose half plane is fixed (the kernel `1`) (`_PlacedPole`).
struct PlacedPole {
    pole: Pole,
    sign: i32,
    index: Option<usize>,
}

impl PlacedPole {
    /// The sign of the imaginary part in the case `choice` of the signs of the
    /// kernels (`side`).
    fn side(&self, choice: &[i32]) -> i32 {
        self.sign * self.index.map_or(1, |i| choice[i])
    }
}

/// The rational function with the trigonometric functions of the parameters
/// written through `angles`, its poles placed by the kernels of their imaginary
/// parts ([`imaginary_kernel`]; the sign `0` for a pole on the real line for
/// every value of the parameters), and the kernels; `None` when a kernel is not
/// found, or there are no kernels or too many (`_crossing_placements`).
fn crossing_placements(
    fraction: &Fraction,
    angles: &Angles,
    assumptions: &[Basic],
) -> PolyResult<Option<(Fraction, Vec<PlacedPole>, Vec<Basic>)>> {
    let Some(converted) = rational_function(&replace(&fraction.as_expr()?, &angles.forward)?, &fraction.x)? else {
        return Ok(None);
    };
    let Some(found) = split_poles(&converted.denominator)? else {
        return Ok(None);
    };
    let mut kernels: Vec<Basic> = Vec::new();
    let mut placed: Vec<PlacedPole> = Vec::new();
    for pole in found {
        let Some((sign, kappa)) = imaginary_kernel(&pole.point, angles, assumptions)? else {
            return Ok(None);
        };
        if sign == 0 || kappa == Basic::one() {
            // a pole on the real line for every value of the parameters (the
            // integrand must be regular there), or one whose half plane is
            // fixed
            placed.push(PlacedPole {
                pole,
                sign,
                index: None,
            });
            continue;
        }
        let index: usize = match kernels.iter().position(|k| *k == kappa) {
            Some(index) => index,
            None => {
                kernels.push(kappa);
                kernels.len() - 1
            }
        };
        placed.push(PlacedPole {
            pole,
            sign,
            index: Some(index),
        });
    }
    if kernels.is_empty() || kernels.len() > MAX_KERNELS {
        return Ok(None);
    }
    Ok(Some((converted, placed, kernels)))
}

/// `Integral(R(x) sum_k c_k exp(I*k*x), (x, -oo, oo))` in the case `choice` of
/// the signs of the kernels: each frequency closed in its own half plane
/// (Jordan's lemma, the upper one for `k >= 0`), the poles on the real line for
/// every value of the parameters passed above, as in [`spectrum_value`]; `None`
/// when a term does not decay, the integrand is singular at such a pole, or a
/// residue is not found (`_crossing_spectrum_value`).
fn crossing_spectrum_value(
    spectrum: &Spectrum,
    fraction: &Fraction,
    placed: &[PlacedPole],
    choice: &[i32],
    signs: &Signs,
) -> R2 {
    let x: &Basic = &fraction.x;
    let zero: Basic = Basic::zero();
    let denominator: &Polynomial = &fraction.denominator;
    let mut numerators: Vec<(Basic, Polynomial)> = Vec::new();
    for (k, c) in spectrum {
        let product: Basic = expand(&mul(&[c.clone(), fraction.numerator.as_expr()?])?)?;
        let Some(numerator) = Polynomial::from_expr(&product, x)? else {
            return Ok(None);
        };
        if numerator.is_zero() {
            continue;
        }
        let excess: i64 = denominator.degree() - numerator.degree();
        if excess < 1 || (*k == zero && excess < 2) {
            return Ok(None);
        }
        numerators.push((k.clone(), numerator));
    }
    for p in placed {
        // a real pole: the integrand regular there, and the path indented
        // above it, so that it counts for the negative frequencies only
        if p.sign == 0 && !regular_at(&numerators, &p.pole)? {
            return Ok(None);
        }
    }
    let z: Basic = fresh("z", false);
    let mut total: Basic = zero.clone();
    for (k, numerator) in &numerators {
        // (every frequency of the spectrum has its sign)
        let direction: i32 = signs.iter().find(|(key, _)| key == k).map_or(0, |(_, s)| *s);
        if direction == 0 && *k != zero {
            return Ok(None);
        }
        let term: Fraction = Fraction {
            numerator: numerator.clone(),
            denominator: denominator.clone(),
            x: x.clone(),
        };
        let factor: Basic = crate::functions::elementary::exponential::exp(&mul(&[i_unit(), k.clone(), z.clone()])?)?;
        let mut part: Basic = zero.clone();
        for p in placed {
            let side: i32 = p.side(choice);
            if (direction >= 0 && side > 0) || (direction < 0 && side <= 0) {
                let Some(value) = residue(&term, &p.pole, &factor, &z, None)?.filter(|v| !is_bad(v)) else {
                    return Ok(None);
                };
                part = add(&[part, value])?;
            }
        }
        total = add(&[total, if direction >= 0 { part } else { neg(&part)? }])?;
    }
    Ok(Some(two_pi_i(&total)?))
}

/// The spectrum in a case where some undecided frequencies are zero: each
/// solved for its first parameter and substituted, the equal frequencies
/// merged; `None` when that parameter is in the rational function too
/// (`_zero_frequency_spectrum`).
fn zero_frequency_spectrum(
    spectrum: &Spectrum,
    undecided: &[Basic],
    choice: &[i32],
    fraction: &Fraction,
) -> PolyResult<Option<Spectrum>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (normal, direction) in undecided.iter().zip(choice) {
        if *direction != 0 {
            continue;
        }
        let Some(s) = linear_form(normal)?.and_then(|(_, pairs)| pairs.into_iter().next().map(|(s, _)| s)) else {
            return Ok(None);
        };
        if fraction.as_expr()?.has(&s) {
            return Ok(None);
        }
        let solution: Basic = expand(&sub(&s, normal)?)?;
        rule.insert(s, solution);
    }
    let mut merged: Spectrum = Vec::new();
    for (k, c) in spectrum {
        let key: Basic = expand(&replace(k, &rule)?)?;
        add_coefficient(&mut merged, key, replace(c, &rule)?)?;
    }
    let mut cleaned: Spectrum = Vec::new();
    for (k, c) in merged {
        if expand(&c)? != Basic::zero() {
            cleaned.push((k, c));
        }
    }
    Ok(Some(cleaned))
}

/// The value in the case `kernel_choice` of the kernels and `choice` of the
/// undecided frequencies (`_crossing_case`).
fn crossing_case(
    spectrum: &Spectrum,
    converted: &Fraction,
    placed: &[PlacedPole],
    kernel_choice: &[i32],
    undecided: &[Basic],
    choice: &[i32],
    signs: &Signs,
    facts: &[Basic],
) -> R2 {
    let mut current: Spectrum = spectrum.clone();
    if choice.contains(&0) {
        let Some(zeroed) = zero_frequency_spectrum(spectrum, undecided, choice, converted)? else {
            return Ok(None);
        };
        current = zeroed;
    }
    let mut case_signs: Signs = Vec::new();
    for (k, _) in &current {
        if let Some((_, direction)) = signs.iter().find(|(key, _)| key == k) {
            case_signs.push((k.clone(), *direction));
            continue;
        }
        if !k.free_symbols().is_empty() && !choice.contains(&0) {
            let (c, normal) = monic(k)?;
            if let Some(index) = undecided.iter().position(|u| *u == normal) {
                let positive: bool = is(&c, Predicate::positive) == Some(true);
                case_signs.push((k.clone(), if positive { choice[index] } else { -choice[index] }));
                continue;
            }
        }
        let Some(decided) = frequency_sign(k, facts)? else {
            return Ok(None);
        };
        case_signs.push((k.clone(), decided));
    }
    crossing_spectrum_value(&current, converted, placed, kernel_choice, &case_signs)
}

/// `Integral(R(x) * g(x), (x, -oo, oo))` for `g` as in [`oscillatory_integral`]
/// (products of `exp(I*k*x + c)`, `sin(k*x + c)`, `cos(k*x + c)`) and a rational
/// `R` whose poles change half plane with the parameters, which may be complex;
/// over `(0, oo)` for an even integrand.
///
/// The two methods combined: the frequencies of undecided sign split into cases
/// (their parameters must be real, the condition `element(s, Reals)`: a
/// frequency with a nonzero imaginary part makes the integrand grow
/// exponentially at one end), and the imaginary part of each pole is a positive
/// factor times a real kernel ([`crossing_poles_integral`]), whose signs give
/// further cases (`None` when the assumptions decide them all: no pole changes
/// half plane, the case of [`oscillatory_integral`]). In each case no pole is
/// real and each frequency is closed in its own half plane by Jordan's lemma:
/// `2*pi*I` times the residues of `R(z)*exp(I*k*z)` in the upper half plane for
/// `k > 0`, `-2*pi*I` times those in the lower one for `k < 0`. The cases cover
/// every value of the parameters where the integral converges absolutely or by
/// Dirichlet's test, except the values where a kernel vanishes: a pole is real
/// there, and the integral diverges unless the integrand is regular at it
/// (`x*sin(a*x)/(x**2 - b**2)` at real `b` with `sin(a*b) = 0`); those values are
/// left out of the condition (the principal value covers the real poles). The
/// isolated values of the parameters come first, as cases of their own: a
/// frequency whose zero makes the integrand vanish (`Eq(a, 0)`), and the values
/// at which two poles meet (`Eq(b, 0)`), computed there ([`isolated_cases`])
/// (`crossing_oscillatory_integral`).
pub fn crossing_oscillatory_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let half: bool = *a == Basic::zero() && *b == oo();
    if !half && !(*a == neg_oo() && *b == oo()) {
        return Ok(None);
    }
    let mut e: Basic = f.clone();
    if e.is_add() {
        let Some(joined) = within(budget(), || crate::polys::rationaltools::together(f, false, true))? else {
            return Ok(None);
        };
        e = joined;
    }
    let (spectrum, r, oscillating) = oscillation(&e, x)?;
    if !oscillating {
        return Ok(None);
    }
    let Some(fraction) = rational_function(&r, x)? else {
        return Ok(None);
    };
    if fraction
        .denominator
        .coefficients
        .iter()
        .all(|c| c.free_symbols().is_empty())
    {
        return Ok(None);
    }
    if spectrum.is_empty() {
        return Ok(Some(ConditionalValue::new(Basic::zero(), true_())));
    }
    let Some(reality) = reality_of(&spectrum, assumptions)? else {
        return Ok(None);
    };
    if half && !even_spectrum(&spectrum, &fraction)? {
        return Ok(None);
    }
    let facts: Vec<Basic> = with_facts(assumptions, &reality);
    let of_both: Vec<&Basic> = fraction
        .numerator
        .coefficients
        .iter()
        .chain(&fraction.denominator.coefficients)
        .collect();
    let Some(angles) = Angles::of(&of_both)? else {
        return Ok(None);
    };
    let Some((converted, placed, kernels)) = crossing_placements(&fraction, &angles, &facts)? else {
        return Ok(None);
    };
    let mut signs: Signs = Vec::new();
    let mut undecided: Vec<Basic> = Vec::new();
    for (k, _) in &spectrum {
        if let Some(direction) = frequency_sign(k, &facts)? {
            signs.push((k.clone(), direction));
            continue;
        }
        if k.free_symbols().is_empty() {
            return Ok(None);
        }
        let (_, normal) = monic(k)?;
        if !undecided.contains(&normal) {
            undecided.push(normal);
        }
    }
    if undecided.len() > MAX_FREQUENCY_SPLITS {
        return Ok(None);
    }
    // the signs of the kernels, their conditions, and the conjunction
    let mut choices: Vec<(Vec<i32>, Vec<Basic>, Basic)> = Vec::new();
    for kernel_choice in words(&[1, -1], kernels.len()) {
        let mut kernel_conditions: Vec<Basic> = Vec::new();
        for (k, c) in kernels.iter().zip(&kernel_choice) {
            kernel_conditions.push(if *c > 0 {
                gt(k, &Basic::zero())?
            } else {
                lt(k, &Basic::zero())?
            });
        }
        let kernel_condition: Basic = and_(&kernel_conditions);
        if is_false(&kernel_condition) || ask(&kernel_condition, &facts)? == Some(false) {
            continue;
        }
        choices.push((kernel_choice, kernel_conditions, kernel_condition));
    }
    if choices.len() < 2 {
        // no pole changes half plane under the assumptions: the case of
        // oscillatory_integral
        return Ok(None);
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (kernel_choice, kernel_conditions, kernel_condition) in &choices {
        let kernel_facts: Vec<Basic> = with_facts(&facts, kernel_conditions);
        let mut frequency_cases: Vec<(Basic, Basic)> = Vec::new();
        for choice in words(&[1, -1, 0], undecided.len()) {
            let mut conditions: Vec<Basic> = Vec::new();
            for (normal, direction) in undecided.iter().zip(&choice) {
                conditions.push(frequency_condition(normal, *direction)?);
            }
            let all: Vec<Basic> = reality.iter().chain(&conditions).cloned().collect();
            let condition: Basic = and_(&all);
            if is_false(&condition) {
                continue;
            }
            let case_facts: Vec<Basic> = with_facts(&kernel_facts, &conditions);
            let found: Option<Basic> = crossing_case(
                &spectrum,
                &converted,
                &placed,
                kernel_choice,
                &undecided,
                &choice,
                &signs,
                &case_facts,
            )?;
            let Some(mut value) = found else {
                if choice.contains(&0) {
                    continue;
                }
                return Ok(None);
            };
            if half {
                value = mul(&[value, Basic::half()])?;
            }
            if let Some(cancelled) = within(budget(), || cancel(&value))? {
                value = cancelled;
            }
            let tidied: Basic = angle_value(&value, &angles, &case_facts)?;
            frequency_cases.push((tidied, pruned(&condition, assumptions)?));
        }
        if frequency_cases.is_empty() {
            continue;
        }
        let joined: ConditionalValue = joined_cases(&frequency_cases, &undecided, &reality, &kernel_facts)?;
        for (value, condition) in branches_of(joined) {
            cases.push((value, and_(&[condition, kernel_condition.clone()])));
        }
    }
    if cases.is_empty() {
        return Ok(None);
    }
    let Some(cases) = isolated_cases(&e, x, a, b, &fraction, &undecided, cases, assumptions)? else {
        return Ok(None);
    };
    if let [(value, condition)] = cases.as_slice() {
        return Ok(Some(ConditionalValue::new(value.clone(), condition.clone())));
    }
    let conditions: Vec<Basic> = cases.iter().map(|(_, c)| c.clone()).collect();
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&cases)?,
        or_(&conditions),
    )))
}

/// The cases of a value, or the value with its condition as the only one.
fn branches_of(found: ConditionalValue) -> Vec<(Basic, Basic)> {
    match found.cases() {
        Some(branches) => branches,
        None => vec![(found.value, found.condition)],
    }
}

/// The most isolated values of the parameters with cases of their own
/// (`_MAX_ISOLATED`).
const MAX_ISOLATED: usize = 6;

/// The only symbol of an expression, if it has one.
fn only_symbol(e: &Basic) -> Option<Basic> {
    let mut symbols = e.free_symbols().into_iter();
    match (symbols.next(), symbols.next()) {
        (Some(s), None) if s.is_symbol() => Some(s),
        _ => None,
    }
}

/// `(s, v)` when `k == c*(s - v)` for a parameter `s` and numbers `c != 0` and
/// `v` (`_single_root`).
fn single_root(k: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let Some(s) = only_symbol(k) else {
        return Ok(None);
    };
    let slope: Basic = expand(&diff(k, &s)?)?;
    let offset: Basic = expand(&add(&[k.clone(), mul(&[int(-1), slope.clone(), s.clone()])?])?)?;
    if !slope.free_symbols().is_empty() || !offset.free_symbols().is_empty() || slope == Basic::zero() {
        return Ok(None);
    }
    let value: Basic = mul(&[int(-1), offset, inverse(&slope)?])?;
    Ok(Some((s, value)))
}

/// The values of a parameter alone at which two poles of the fraction meet: the
/// roots of the factors of one parameter of the discriminant of its squarefree
/// denominator; `None` when there are too many, or a root is not found exactly
/// (`_merging_values`).
fn merging_values(fraction: &Fraction, x: &Basic) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    use crate::polys::polytools::{degree, discriminant_expr, factor_list, sqf_list};
    let of_x: &[Basic] = std::slice::from_ref(x);
    let denominator: Basic = fraction.denominator.as_expr()?;
    let Some((_, factors)) = within(budget(), || sqf_list(&denominator, of_x))? else {
        return Ok(None);
    };
    let mut found: Vec<(Basic, Basic)> = Vec::new();
    for (factor, _) in &factors {
        if degree(factor, x)? < 2 {
            continue;
        }
        let Some(d) = within(budget(), || discriminant_expr(factor, of_x))? else {
            return Ok(None);
        };
        let Some((_, listed)) = within(budget(), || factor_list(&d, &[]))? else {
            return Ok(None);
        };
        for (part, _) in &listed {
            let Some(s) = only_symbol(part) else {
                continue;
            };
            let values = crate::polys::polyroots::roots(part, std::slice::from_ref(&s), true, true, None)?;
            let count: i64 = values.values().map(|k| *k as i64).sum();
            if count != degree(part, &s)? {
                return Ok(None);
            }
            for v in values.keys() {
                let pair: (Basic, Basic) = (s.clone(), v.clone());
                if !found.contains(&pair) {
                    found.push(pair);
                }
            }
        }
    }
    if found.len() > MAX_ISOLATED {
        return Ok(None);
    }
    Ok(Some(found))
}

/// The cases of [`crossing_oscillatory_integral`] with those of the isolated
/// values of the parameters first: a frequency `c*(s - v)` whose value `s = v`
/// makes the integrand vanish (`0` for every value of the others), and the
/// values of a parameter at which two poles meet (the discriminant of the
/// denominator), the integral there by [`oscillatory_integral`] of the integrand
/// at that value. Where such a value is not found and the generic value divides
/// by zero at it, the value is left out of the conditions of those cases (`Ne`)
/// (`_isolated_cases`).
fn isolated_cases(
    e: &Basic,
    x: &Basic,
    lower: &Basic,
    upper: &Basic,
    fraction: &Fraction,
    undecided: &[Basic],
    cases: Vec<(Basic, Basic)>,
    assumptions: &[Basic],
) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let mut first: Vec<(Basic, Basic)> = Vec::new();
    let mut kept: Vec<(Basic, Basic)> = cases;
    for normal in undecided {
        let Some((s, v)) = single_root(normal)? else {
            continue;
        };
        if replace1(e, &s, &v)? == Basic::zero() {
            first.push((Basic::zero(), eq(&s, &v)?));
        }
    }
    let Some(merging) = merging_values(fraction, x)? else {
        return Ok(None);
    };
    for (s, v) in &merging {
        let merged: Basic = replace1(e, s, v)?;
        let found: Option<ConditionalValue> =
            within(budget(), || oscillatory_integral(&merged, x, lower, upper, assumptions))?.flatten();
        if let Some(found) = found {
            for (value, condition) in branches_of(found) {
                first.push((value, and_(&[eq(s, v)?, condition])));
            }
            continue;
        }
        for (value, condition) in kept.iter_mut() {
            if !covers_regularly(value, condition, s, v)? {
                *condition = and_(&[condition.clone(), ne(s, v)?]);
            }
        }
    }
    first.extend(kept);
    Ok(Some(first))
}

/// Whether the case `(value, condition)` may stand at `s = v`: the condition
/// does not hold there, or the value does not divide by zero there
/// (`_covers_regularly`).
fn covers_regularly(value: &Basic, condition: &Basic, s: &Basic, v: &Basic) -> PolyResult<bool> {
    if is_false(&replace1(condition, s, v)?) {
        return Ok(true);
    }
    Ok(!is_bad(&replace1(value, s, v)?))
}

/// `Integral(f, (x, a, b))` by the residue theorem when `f` is one of the
/// families of the module documentation (`residue_integral`).
pub fn residue_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if !f.has(x) {
        return Ok(None);
    }
    let (constant, rest) = crate::core::expr::as_independent(f, x, false)?;
    if constant != Basic::one() {
        let found: Option<ConditionalValue> = residue_integral(&rest, x, a, b, assumptions)?;
        return match found {
            None => Ok(None),
            Some(found) => Ok(Some(found.scaled(&constant)?)),
        };
    }
    let oscillating: bool = rest
        .atoms(Some(&|n: &Basic| {
            matches!(n.head(), Head::Function(Function::Exp | Function::Sin | Function::Cos))
        }))
        .iter()
        .any(|node| node.has(x));
    let half: bool = *a == Basic::zero();
    if (half || *a == neg_oo()) && *b == oo() {
        if oscillating {
            let found = fourier_integral(&rest, x, assumptions, half)?;
            if found.is_some() {
                return Ok(found);
            }
            return oscillatory_integral(&rest, x, a, b, assumptions);
        }
        if half && has_function(&rest, &TRIGONOMETRIC) {
            // trigonometric functions of the parameters only: poles which
            // change half plane with them
            let rational: Option<bool> = crate::core::expr::polynomial_like(
                &rest,
                std::slice::from_ref(x),
                crate::core::expr::PolynomialKind::Rational,
            );
            if rational != Some(true) {
                return Ok(None);
            }
            return crossing_poles_integral(&rest, x, a, b, assumptions);
        }
        let found = if half {
            keyhole_integral(&rest, x, assumptions)?
        } else {
            real_line_integral(&rest, x, assumptions)?
        };
        if found.is_some() {
            return Ok(found);
        }
        return crossing_poles_integral(&rest, x, a, b, assumptions);
    }
    if is_number(a)
        && is_number(b)
        && is(a, Predicate::finite) == Some(true)
        && is(b, Predicate::finite) == Some(true)
        && crate::core::expr::polynomial_like(
            &rest,
            std::slice::from_ref(x),
            crate::core::expr::PolynomialKind::Rational,
        ) == Some(true)
    {
        return finite_rational_integral(&rest, x, a, b, assumptions);
    }
    if is_number(a) && is_number(b) && crate::integrals::definite::periods(a, b)?.is_some() {
        return period_integral(&rest, x, a, b, assumptions);
    }
    Ok(None)
}
