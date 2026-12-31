//! Port of `sympy_extras/integrals/_ellipticfractions.py`: partial
//! fractions over a typed field of constants, for the reduction of
//! elliptic integrals ([`crate::integrals::elliptic`]).
//!
//! The reduction to Legendre's integrals needs the partial fractions of a
//! rational function `Q(s)` whose coefficients are constants of the
//! integral: rational numbers, algebraic numbers (the real root of the
//! cubic, the radical `A = sqrt((a - p)**2 + q**2)` of the cosine map),
//! parameters. Done on expressions, with a symbol standing for every
//! irrational constant and `cancel` after every step, the constants are
//! taken for independent variables: the intermediate fractions grow with
//! the number of constants, and the relations between them (`c**3 = 2`,
//! `A**2 = 3 r**2 + 1`) are applied at the end, if at all. Here the
//! constants are elements of a typed field `K` of the polynomial layer
//! ([`crate::polys::domains`]), in which every element has one reduced
//! form:
//!
//! * `QQ` ([`RationalConstants`]);
//! * the number field `QQ(theta)` of the radicals of rational numbers and
//!   `I` among the constants, through a primitive element
//!   ([`AlgebraicConstants`], [`AlgebraicField`]);
//! * `K_0(r)`, the rational functions of one parameter over one of these
//!   ([`FunctionConstants`], the dense [`FractionField`]);
//! * `QQ(y_1, ..., y_k)`, the rational functions of several symbols, the
//!   constants which are not algebraic numbers (`pi`, the root of a
//!   parameter) among them as independent symbols ([`SymbolConstants`],
//!   [`SparseFractionField`]);
//! * `K_0[A]/(A**2 - N)` for a symbol `A` standing for the positive square
//!   root of an element `N` of one of the fields above
//!   ([`RadicalConstants`], [`QuotientField`]). When `N` is a square in
//!   `K_0` this ring has zero divisors: the identities computed in it hold
//!   for both square roots, and a division by a zero divisor raises (no
//!   value is given then).
//!
//! The rational functions of the variable are quotients of dense
//! polynomials over `K`; [`decompose`] computes the partial fractions from
//! the roots of the denominator in `K`: the Taylor coefficients at a root
//! `p` of multiplicity `k` of `Q (s - p)**k`, by the division of two power
//! series, are the numerators of `1/(s - p)**(k - n)` [1]. The roots are
//! looked for among *candidates* which the caller knows (the images of the
//! poles of the integrand under the substitution), by exact division, then
//! by the factorisation of the field (over `QQ` and number fields the typed
//! ones, otherwise that of the expression with the constants as symbols,
//! each root checked by division in `K`). The quotients are made coprime
//! by dividing out the linear factors at these roots: the Euclidean
//! algorithm over a field of rational functions, whose coefficients grow
//! at every step, is only used when a factor of a denominator is left.
//!
//! [`Fractions`] is the interface on expressions which the reduction uses;
//! [`constant_field`] chooses the field from the expressions.
//!
//! The fields are generic over the type of their elements, as in Python;
//! the square roots adjoined in turn (Python's recursion on the type of
//! the field) are spelled out for one and two of them, all the reduction
//! makes (`A` and `B` of the cosine map); more of them are the levels of
//! one [`TowerConstants`].
//!
//! References
//! ==========
//!
//! 1. K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
//!    Algebra*, Kluwer, 1992, Section 2.8 (quotient fields), 8.8
//!    (algebraic extensions) and 11.5 (partial fractions).
//! 2. M. Bronstein, *Symbolic Integration I*, 2nd ed., Springer, 2005,
//!    Section 2.7 (the full partial fraction decomposition).

#![allow(clippy::type_complexity, clippy::mutable_key_type)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::evalf::{numeric_value, parts};
use crate::error::{value_error, zero_division, PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::{denom, numer, Int, Rat};
use crate::polys::densearith::{dup_add, dup_div, dup_mul, dup_mul_ground, dup_pow, dup_sub};
use crate::polys::densebasic::{dup_degree, dup_strip};
use crate::polys::densetools::{dup_diff, dup_eval, dup_mirror, dup_shift};
use crate::polys::domains::algebraicfield::{AlgebraicElement, AlgebraicField};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::fractionfield::{FracElement, FractionField};
use crate::polys::domains::polynomialring::PolynomialRing;
use crate::polys::domains::quotientfield::QuotientField;
use crate::polys::domains::rationalfield::{RationalField, QQ};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;
use crate::polys::domains::towerfield::{TowerElement, TowerField};
use crate::polys::euclidtools::dup_gcd;
use crate::polys::factortools::{dup_ext_factor, dup_qq_factor};
use crate::polys::numberfields::qqbar::{primitive_element, Algebraic};
use crate::polys::rings::Terms;
use crate::polys::rootisolation::{dup_count_real_roots, dup_isolate_real_roots_sqf, dup_refine_real_root};

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn rational(q: &Rat) -> Basic {
    Basic::from_rational(q.clone())
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn pwi(a: &Basic, k: i64) -> R {
    pw(a, &int(k))
}
fn add_all(v: &[Basic]) -> R {
    crate::core::add::add(v)
}
fn mul_all(v: &[Basic]) -> R {
    crate::core::mul::mul(v)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn replaced(e: &Basic, rule: &HashMap<Basic, Basic>) -> R {
    if rule.is_empty() {
        return Ok(e.clone());
    }
    crate::core::function::xreplace_evaluated(e, rule)
}
fn free(e: &Basic) -> BTreeSet<Basic> {
    e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect()
}
fn symbol_name(e: &Basic) -> String {
    match e.head() {
        Head::Symbol(data) | Head::Dummy(data, _) => data.name.clone(),
        _ => e.to_string(),
    }
}
/// The integer value of an exponent (`Value` beyond the machine integers).
fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| value_error(format!("the exponent {} is too large", n)))
}

/// The errors of `factor_list` and of the root finders which mean "no
/// answer" (Python's `BasePolynomialError`, `NotImplementedError`,
/// `ValueError`, `TypeError`), not a gap of the port.
pub(crate) fn gives_up(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_))
        || matches!(e, PolyError::NotImplemented(m) if !m.starts_with("not ported"))
}

/// What the arithmetic of a field raises on an expression which is not one
/// of its elements, a division by zero or by a zero divisor (`_FAILURES`:
/// `ValueError`, `ZeroDivisionError`, `BasePolynomialError`,
/// `NotImplementedError`, `TypeError`; a gap of the port is not one).
pub(crate) fn failure(e: &PolyError) -> bool {
    match e {
        PolyError::Value(_)
        | PolyError::ZeroDivision(_)
        | PolyError::Polys(..)
        | PolyError::HeuristicGCDFailed(_)
        | PolyError::Type(_) => true,
        PolyError::NotImplemented(m) => !m.starts_with(NOT_PORTED_PREFIX),
        _ => false,
    }
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A dummy with a name of its own: the typed polynomials map their symbols
/// by name, so two dummies `A` (the radicals `A` and `B` of the cosine map)
/// or a dummy `y` beside a parameter `y` would be taken for one symbol
/// (`_fresh`).
pub(crate) fn fresh(name: &str, assumptions: &[(Predicate, bool)]) -> Basic {
    let k: usize = COUNTER.fetch_add(1, Ordering::Relaxed);
    crate::core::symbol::Dummy::new(&format!("{}{}", name, k), assumptions).0
}

// ---------------------------------------------------------------------------
// Polynomials with irrational constants in their coefficients

/// The irrational constants of expressions (`sqrt(3)`, `pi`, an indexed
/// root) replaced by dummies, so that the typed polynomials, which have no
/// domain `EX`, take them as parameters (SymPy's `cancel` takes them as
/// generators too); [`Placeholders::restore`] puts them back, the rebuilt
/// nodes evaluated. With a `variable`, every subexpression free of it which
/// is not a polynomial in symbols (`sqrt(a)`) is a placeholder too, a
/// parameter of the polynomials in the variable (`_Placeholders`).
pub(crate) struct Placeholders {
    variable: Option<Basic>,
    pub(crate) forward: Vec<(Basic, Basic)>,
    back: Vec<(Basic, Basic)>,
}

impl Placeholders {
    pub(crate) fn new(variable: Option<&Basic>) -> Placeholders {
        Placeholders {
            variable: variable.cloned(),
            forward: Vec::new(),
            back: Vec::new(),
        }
    }

    pub(crate) fn hide(&mut self, e: &Basic) -> R {
        if e.is_rational_class() || e.is_symbol() {
            return Ok(e.clone());
        }
        if e.is_add() {
            let v: Vec<Basic> = e.args().iter().map(|a| self.hide(a)).collect::<PolyResult<_>>()?;
            return add_all(&v);
        }
        if e.is_mul() {
            let v: Vec<Basic> = e.args().iter().map(|a| self.hide(a)).collect::<PolyResult<_>>()?;
            return mul_all(&v);
        }
        if e.is_pow() && e.args()[1].is_integer_value() {
            let base: Basic = self.hide(&e.args()[0])?;
            return pw(&base, &e.args()[1]);
        }
        let depends: bool = match &self.variable {
            Some(v) => e.has(v),
            None => !free(e).is_empty(),
        };
        if depends {
            return Ok(e.clone());
        }
        if e.is_pow() {
            if let Some(r) = e.args()[1].as_rational() {
                let p: Int = numer(r);
                if p != Int::from(1) {
                    // a**(p/q) is (a**(1/q))**p, as SymPy's generators are
                    let root: Basic = pw(
                        &e.args()[0],
                        &Basic::from_rational(Rat::from(Int::from(1)) / Rat::from(denom(r))),
                    )?;
                    let placeholder: Basic = self.placeholder(&root);
                    return pw(&placeholder, &Basic::from_rational(Rat::from(p)));
                }
            }
        }
        Ok(self.placeholder(e))
    }

    fn placeholder(&mut self, e: &Basic) -> Basic {
        if let Some((_, d)) = self.forward.iter().find(|(k, _)| k == e) {
            return d.clone();
        }
        let d: Basic = fresh("c", &[]);
        self.forward.push((e.clone(), d.clone()));
        self.back.push((d.clone(), e.clone()));
        d
    }

    pub(crate) fn restore(&self, e: &Basic) -> R {
        let rule: HashMap<Basic, Basic> = self.back.iter().cloned().collect();
        replaced(e, &rule)
    }
}

/// The coefficients of a polynomial by degree.
pub(crate) type Coefficients = BTreeMap<i64, Basic>;

/// The coefficients of the polynomial `e` in `s` by degree, read from its
/// expansion (`None` when `e` is not a polynomial in `s`); the zero
/// coefficients are left out (`_coefficients`).
pub(crate) fn coefficients(e: &Basic, s: &Basic) -> PolyResult<Option<Coefficients>> {
    let mut collected: BTreeMap<i64, Vec<Basic>> = BTreeMap::new();
    for term in crate::core::expr::terms_of(&expand(e)?) {
        if term == int(0) {
            continue;
        }
        let (coefficient, power) = crate::core::expr::as_independent(&term, s, false)?;
        let degree: i64 = if power == int(1) {
            0
        } else if power == *s {
            1
        } else if power.is_pow()
            && power.args()[0] == *s
            && power.args()[1].is_integer_value()
            && power.args()[1].as_rational().is_some_and(|r| *r > Rat::ZERO)
        {
            i64::try_from(&numer(power.args()[1].as_rational().expect("an integer"))).unwrap_or(i64::MAX)
        } else {
            return Ok(None);
        };
        collected.entry(degree).or_default().push(coefficient);
    }
    let mut result: Coefficients = Coefficients::new();
    for (degree, parts_) in collected {
        let total: Basic = add_all(&parts_)?;
        if total != int(0) {
            result.insert(degree, total);
        }
    }
    Ok(Some(result))
}

/// The coefficient of degree `k` (`0` when it is missing).
pub(crate) fn get(c: &Coefficients, k: i64) -> Basic {
    c.get(&k).cloned().unwrap_or_else(|| int(0))
}

/// The degree (`-1` for no coefficient).
pub(crate) fn top(c: &Coefficients) -> i64 {
    c.keys().next_back().copied().unwrap_or(-1)
}

/// `factor_list(e, s)` over the integers and the polynomial rings of the
/// parameters, the irrational constants held by placeholders; `None` when
/// the native factorisation does not take `e` (`_factor_list`).
pub(crate) fn factor_list_(e: &Basic, s: &Basic) -> PolyResult<Option<(Basic, Vec<(Basic, i64)>)>> {
    let mut hidden: Placeholders = Placeholders::new(Some(s));
    let hid: Basic = hidden.hide(e)?;
    let (coefficient, factors) = match crate::polys::polytools::factor_list(&hid, std::slice::from_ref(s)) {
        Ok(found) => found,
        Err(err) if gives_up(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let mut result: Vec<(Basic, i64)> = Vec::new();
    for (factor, multiplicity) in factors {
        if !multiplicity.is_integer_value() {
            return Ok(None);
        }
        let k: i64 = i64::try_from(&numer(multiplicity.as_rational().expect("an integer"))).unwrap_or(1);
        result.push((hidden.restore(&factor)?, k));
    }
    Ok(Some((hidden.restore(&coefficient)?, result)))
}

// ---------------------------------------------------------------------------
// The number field of the algebraic constants

/// The largest degree of the number field of the constants (beyond it they
/// are independent symbols).
const MAX_FIELD_DEGREE: usize = 32;

/// The algebraic number `atom` (`I` or a radical `r**(p/q)` of a rational
/// number), checked against its numerical value; `None` for another
/// constant (`_algebraic`).
fn algebraic(atom: &Basic) -> PolyResult<Option<Algebraic>> {
    let value: Option<Algebraic> = if matches!(atom.head(), Head::ImaginaryUnit) {
        Some(Algebraic::imaginary_unit())
    } else if atom.is_pow() {
        match (atom.args()[0].as_rational(), atom.args()[1].as_rational()) {
            (Some(b), Some(e)) if denom(e) > Int::from(1) => {
                let q: usize = usize::try_from(&denom(e)).unwrap_or(1);
                let p: i64 = i64::try_from(&numer(e)).unwrap_or(1);
                Some(Algebraic::from_rational(b).nth_root(q)?.pow(p)?)
            }
            _ => None,
        }
    } else {
        None
    };
    let Some(value) = value else { return Ok(None) };
    let Some(number) = numeric_value(atom, 100) else {
        return Ok(None);
    };
    let (re, im) = parts(&number);
    let (nr, ni) = (re.to_f64().value(), im.to_f64().value());
    let (vr, vi) = value.to_complex()?;
    let size: f64 = (nr * nr + ni * ni).sqrt();
    if ((vr - nr).powi(2) + (vi - ni).powi(2)).sqrt() > 1e-9 * (1.0 + size) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// The polynomial (rational coefficients, highest degree first) at the
/// element `point` of `k` (`_horner`).
fn horner(coefficients_: &[Rat], point: &AlgebraicElement, k: &AlgebraicField) -> AlgebraicElement {
    let mut result: AlgebraicElement = k.zero();
    for c in coefficients_ {
        result = k.add(&k.mul(&result, point), &k.from_rational(c));
    }
    result
}

fn monic(minpoly: &[Int]) -> Vec<Rat> {
    let lead: Rat = Rat::from(minpoly[0].clone());
    minpoly.iter().map(|c| Rat::from(c.clone()) / lead.clone()).collect()
}

/// `QQ(theta)` generated by algebraic constants, each one an element of the
/// field (`coordinates`) and `theta` an expression in them (`theta_expr`,
/// `a_1 + c_2 a_2 + ...`, the primitive elements of
/// [`primitive_element`]); `Arithmetic` beyond [`MAX_FIELD_DEGREE`]
/// (`_NumberField`).
pub(crate) struct NumberField {
    pub(crate) field: AlgebraicField,
    theta_expr: Basic,
    coordinates: Vec<(Basic, AlgebraicElement)>,
    /// the powers of theta expanded in the constants, as the rational
    /// coefficients of their terms
    powers: RefCell<Vec<Vec<(Basic, Rat)>>>,
}

impl NumberField {
    fn new(atoms: &[Basic], values: &[Algebraic]) -> PolyResult<NumberField> {
        let theta: Basic = fresh("theta", &[]);
        let mut gamma: Algebraic = values[0].clone();
        let mut gamma_expr: Basic = atoms[0].clone();
        let mut coordinates: Vec<AlgebraicElement> = vec![vec![Rat::from(Int::from(1)), Rat::ZERO]];
        for (atom, value) in atoms[1..].iter().zip(values[1..].iter()) {
            let (new, p, q) = primitive_element(&gamma, value)?;
            if new.degree() > MAX_FIELD_DEGREE {
                return Err(PolyError::Arithmetic(
                    "the field of the constants is too large".to_string(),
                ));
            }
            let k: AlgebraicField = AlgebraicField::new(monic(&new.minpoly()), theta.clone())?;
            let gamma_in_new: AlgebraicElement = horner(&p, &k.alpha(), &k);
            let mut next: Vec<AlgebraicElement> = coordinates.iter().map(|c| horner(c, &gamma_in_new, &k)).collect();
            next.push(horner(&q, &k.alpha(), &k));
            coordinates = next;
            let limit: i64 = (4 * gamma.degree() * value.degree() + 2) as i64;
            let mut found: i64 = 0;
            for c in 1..limit {
                let shifted: Algebraic = gamma.add(&Algebraic::from_rational(&Rat::from(Int::from(c))).mul(value)?)?;
                if shifted.equals(&new)? {
                    found = c;
                    break;
                }
            }
            if found == 0 {
                return Err(PolyError::Arithmetic(
                    "no primitive element of the expected form".to_string(),
                ));
            }
            gamma = new;
            gamma_expr = crate::core::add::add(&[gamma_expr, m2(&int(found), atom)?])?;
        }
        let field: AlgebraicField = AlgebraicField::new(monic(&gamma.minpoly()), theta)?;
        Ok(NumberField {
            field,
            theta_expr: gamma_expr,
            coordinates: atoms.iter().cloned().zip(coordinates).collect(),
            powers: RefCell::new(Vec::new()),
        })
    }

    fn power(&self, k: usize) -> PolyResult<Vec<(Basic, Rat)>> {
        loop {
            let n: usize = self.powers.borrow().len();
            if n > k {
                break;
            }
            let mut terms: Vec<(Basic, Rat)> = Vec::new();
            for term in crate::core::expr::terms_of(&expand(&pwi(&self.theta_expr, n as i64)?)?) {
                let (c, rest) = crate::core::expr::as_coeff_mul(&term);
                let (c, rest) = match c.as_rational() {
                    Some(r) => (r.clone(), rest),
                    None => (Rat::from(Int::from(1)), term.clone()),
                };
                match terms.iter_mut().find(|(t, _)| *t == rest) {
                    Some(entry) => entry.1 = entry.1.clone() + c,
                    None => terms.push((rest, c)),
                }
            }
            self.powers.borrow_mut().push(terms);
        }
        Ok(self.powers.borrow()[k].clone())
    }

    /// An element of the field written in the constants (expanded).
    fn expression(&self, element: &AlgebraicElement) -> R {
        let n: usize = element.len().saturating_sub(1);
        let mut terms: Vec<(Basic, Rat)> = Vec::new();
        for (i, c) in element.iter().enumerate() {
            if *c == Rat::ZERO {
                continue;
            }
            for (term, d) in self.power(n - i)? {
                let value: Rat = c.clone() * d;
                match terms.iter_mut().find(|(t, _)| *t == term) {
                    Some(entry) => entry.1 = entry.1.clone() + value,
                    None => terms.push((term, value)),
                }
            }
        }
        let parts_: Vec<Basic> = terms
            .into_iter()
            .filter(|(_, c)| *c != Rat::ZERO)
            .map(|(t, c)| m2(&rational(&c), &t))
            .collect::<PolyResult<_>>()?;
        add_all(&parts_)
    }
}

thread_local! {
    /// the number fields of the constants met, by their generators (`_FIELDS`)
    static FIELDS: RefCell<HashMap<Vec<Basic>, Option<Rc<NumberField>>>> = RefCell::new(HashMap::new());
}

/// The number field of the constants `atoms`, remembered; `None` when one
/// of them is not an algebraic number this module knows or the field is
/// too large (`_number_field`).
pub(crate) fn number_field(atoms: &[Basic]) -> PolyResult<Option<Rc<NumberField>>> {
    let key: Vec<Basic> = atoms.to_vec();
    if let Some(found) = FIELDS.with(|f| f.borrow().get(&key).cloned()) {
        return Ok(found);
    }
    let mut values: Vec<Algebraic> = Vec::new();
    let mut field: Option<Rc<NumberField>> = None;
    for atom in atoms {
        match algebraic(atom)? {
            Some(value) => values.push(value),
            None => break,
        }
    }
    if !atoms.is_empty() && values.len() == atoms.len() {
        field = match NumberField::new(atoms, &values) {
            Ok(found) => Some(Rc::new(found)),
            // (ArithmeticError, ZeroDivisionError among its subclasses)
            Err(PolyError::Arithmetic(_) | PolyError::ZeroDivision(_)) => None,
            Err(err) => return Err(err),
        };
    }
    FIELDS.with(|f| {
        let mut fields = f.borrow_mut();
        if fields.len() > 64 {
            fields.clear();
        }
        fields.insert(key, field.clone());
    });
    Ok(field)
}

// ---------------------------------------------------------------------------
// The fields of constants

/// The memory of the conversions of a field: the elements found and the
/// expressions which are not elements.
pub struct Memo<T> {
    memo: RefCell<HashMap<Basic, T>>,
    refused: RefCell<HashSet<Basic>>,
}

impl<T> Memo<T> {
    fn new() -> Memo<T> {
        Memo {
            memo: RefCell::new(HashMap::new()),
            refused: RefCell::new(HashSet::new()),
        }
    }
}

/// A quotient of two polynomials with rational coefficients in the one
/// parameter of a field (`Constants.fraction`).
#[derive(Debug, Clone)]
pub struct RationalFraction {
    pub numer: Vec<Rat>,
    pub denom: Vec<Rat>,
}

/// The elements of the field of constants `C`.
pub type El<C> = <<C as Constants>::D as Domain>::Elem;

/// A field `K` of constants: the typed `domain` and the translation of
/// expressions into its elements ([`Constants::element`]) and back
/// ([`Constants::expression`]) (`Constants`).
pub trait Constants {
    type D: Domain;

    fn domain(&self) -> &Self::D;

    fn memo(&self) -> &Memo<<Self::D as Domain>::Elem>;

    fn rational(&self, q: &Rat) -> <Self::D as Domain>::Elem;

    /// The element of an expression which the field takes whole (a symbol,
    /// a constant), `None` for another expression.
    fn generator(&self, _e: &Basic) -> Option<<Self::D as Domain>::Elem> {
        None
    }

    /// The element as an expression, whose element is kept: the values
    /// written here are read again by the next step of the reduction (half
    /// of the time of a reduction with a parameter went into the two
    /// translations).
    fn expression(&self, a: &<Self::D as Domain>::Elem) -> R {
        let e: Basic = self.expression_(a)?;
        self.memo()
            .memo
            .borrow_mut()
            .entry(e.clone())
            .or_insert_with(|| a.clone());
        Ok(e)
    }

    /// Python's `_expression`, which the fields override.
    fn expression_(&self, a: &<Self::D as Domain>::Elem) -> R;

    /// Whether the linear factors `s - p` are written with integer
    /// coefficients, `alpha*s + beta` (as the factorisation of an
    /// expression writes them).
    fn integral_forms(&self) -> bool {
        false
    }

    /// Whether the reduced forms of the field are the short ones (a number
    /// field, one parameter). Over several symbols the reduced form is one
    /// fraction, larger than the nested forms it comes from.
    fn compact(&self) -> bool {
        true
    }

    /// Whether the generators of the field satisfy relations (an algebraic
    /// number, a radical): the values are then collected in the reduced
    /// forms, when these are the short ones. In a field of independent
    /// symbols the values stay as the reduction builds them.
    fn related(&self) -> bool {
        false
    }

    /// Python's `_convert`, which the fields override: by default the
    /// rational numbers, the generators, sums, products and powers.
    fn convert_(&self, e: &Basic) -> PolyResult<<Self::D as Domain>::Elem> {
        convert_default(self, e)
    }

    /// The element as a rational number, `None` when it is not one (or the
    /// field does not tell).
    fn number(&self, _a: &<Self::D as Domain>::Elem) -> Option<Rat> {
        None
    }

    /// The element as a quotient of two polynomials with rational
    /// coefficients in the one parameter of the field, `None` when it is
    /// not one (or the field does not tell).
    fn fraction(&self, _a: &<Self::D as Domain>::Elem) -> Option<RationalFraction> {
        None
    }

    /// For a field of functions of one real parameter: polynomials with
    /// rational coefficients in the parameter whose real roots hold every
    /// point at which the element `a` (not zero) vanishes or is not
    /// defined, or a square root of the field is not that of a positive
    /// number. `None` when the field is not of this kind.
    fn critical(&self, _a: &<Self::D as Domain>::Elem) -> PolyResult<Option<Vec<Vec<Rat>>>> {
        Ok(None)
    }

    /// Roots in the field of the polynomial `f` (those which the
    /// factorisation at hand finds: the caller divides by them). Here from
    /// the factorisation of the expression with the constants as symbols.
    fn linear_roots(&self, f: &[<Self::D as Domain>::Elem]) -> PolyResult<Vec<<Self::D as Domain>::Elem>> {
        linear_roots_default(self, f)
    }

    /// `e` as an element of the field, `None` when it is not one (or a
    /// denominator vanishes).
    fn element(&self, e: &Basic) -> PolyResult<Option<<Self::D as Domain>::Elem>> {
        if self.memo().refused.borrow().contains(e) {
            return Ok(None);
        }
        match self.convert(e) {
            Ok(found) => Ok(Some(found)),
            Err(err) if failure(&err) => {
                self.memo().refused.borrow_mut().insert(e.clone());
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    /// [`Constants::element`], raising `Value` (`ZeroDivision` for a
    /// vanishing denominator).
    fn convert(&self, e: &Basic) -> PolyResult<<Self::D as Domain>::Elem> {
        let known: Option<<Self::D as Domain>::Elem> = self.memo().memo.borrow().get(e).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let found = self.convert_(e)?;
        self.memo().memo.borrow_mut().insert(e.clone(), found.clone());
        Ok(found)
    }

    fn power(&self, base: &<Self::D as Domain>::Elem, n: i64) -> PolyResult<<Self::D as Domain>::Elem> {
        let k: &Self::D = self.domain();
        if n >= 0 {
            Ok(k.pow(base, n as u64))
        } else {
            Ok(k.pow(&k.invert(base)?, n.unsigned_abs()))
        }
    }

    /// The polynomial with the coefficients `f` (highest degree first) as an
    /// expression in `s`.
    fn polynomial(&self, f: &[<Self::D as Domain>::Elem], s: &Basic) -> R {
        let n: usize = f.len().saturating_sub(1);
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in f.iter().enumerate() {
            if !self.domain().is_zero(c) {
                terms.push(m2(&self.expression(c)?, &pwi(s, (n - i) as i64)?)?);
            }
        }
        if terms.is_empty() {
            return Ok(int(0));
        }
        add_all(&terms)
    }
}

/// `Constants._convert`: the rational numbers, the generators, and the
/// sums, products and powers of elements.
fn convert_default<C: Constants + ?Sized>(c: &C, e: &Basic) -> PolyResult<El<C>> {
    let k: &C::D = c.domain();
    if let Some(q) = e.as_rational() {
        return Ok(c.rational(q));
    }
    if let Some(generator) = c.generator(e) {
        return Ok(generator);
    }
    if e.is_add() {
        let mut total: El<C> = k.zero();
        for a in e.args() {
            total = k.add(&total, &c.convert(a)?);
        }
        return Ok(total);
    }
    if e.is_mul() {
        let mut product: El<C> = k.one();
        for a in e.args() {
            product = k.mul(&product, &c.convert(a)?);
        }
        return Ok(product);
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if exponent.is_integer_value() {
            let n: i64 = small(&numer(exponent.as_rational().expect("an integer")))?;
            return c.power(&c.convert(base)?, n);
        }
        if let Some(r) = exponent.as_rational() {
            if numer(r) != Int::from(1) && free(base).is_empty() {
                // a**(p/q) is (a**(1/q))**p
                let root: Basic = pw(
                    base,
                    &Basic::from_rational(Rat::from(Int::from(1)) / Rat::from(denom(r))),
                )?;
                return c.power(&c.convert(&root)?, small(&numer(r))?);
            }
        }
    }
    Err(value_error(format!("{} is not an element of {}", e, k.name())))
}

/// `Constants.linear_roots`: from the factorisation of the expression with
/// the constants as symbols, each root checked by conversion.
fn linear_roots_default<C: Constants + ?Sized>(c: &C, f: &[El<C>]) -> PolyResult<Vec<El<C>>> {
    let s: Basic = fresh("s", &[]);
    let Some((_, factors)) = factor_list_(&c.polynomial(f, &s)?, &s)? else {
        return Ok(Vec::new());
    };
    let mut found: Vec<El<C>> = Vec::new();
    for (factor, _multiplicity) in factors {
        if !factor.has(&s) {
            continue;
        }
        let Some(coefficients_) = coefficients(&factor, &s)? else {
            continue;
        };
        if top(&coefficients_) != 1 {
            continue;
        }
        let root: Basic = d2(&neg(&get(&coefficients_, 0))?, &coefficients_[&1])?;
        if let Some(element) = c.element(&root)? {
            found.push(element);
        }
    }
    Ok(found)
}

/// The rational numbers (`RationalConstants`).
pub struct RationalConstants {
    memo: Memo<Rat>,
}

impl RationalConstants {
    pub fn new() -> RationalConstants {
        RationalConstants { memo: Memo::new() }
    }
}

impl Default for RationalConstants {
    fn default() -> RationalConstants {
        RationalConstants::new()
    }
}

impl Constants for RationalConstants {
    type D = RationalField;

    fn domain(&self) -> &RationalField {
        &QQ
    }

    fn memo(&self) -> &Memo<Rat> {
        &self.memo
    }

    fn rational(&self, q: &Rat) -> Rat {
        q.clone()
    }

    fn expression_(&self, a: &Rat) -> R {
        Ok(rational(a))
    }

    fn integral_forms(&self) -> bool {
        true
    }

    fn number(&self, a: &Rat) -> Option<Rat> {
        Some(a.clone())
    }

    fn linear_roots(&self, f: &[Rat]) -> PolyResult<Vec<Rat>> {
        let (_, factors) = dup_qq_factor(f, &QQ)?;
        Ok(factors
            .iter()
            .filter(|(g, _)| g.len() == 2)
            .map(|(g, _)| -g[1].clone() / g[0].clone())
            .collect())
    }
}

/// The number field of algebraic constants (radicals of rational numbers,
/// `I`) (`AlgebraicConstants`).
pub struct AlgebraicConstants {
    number_field: Rc<NumberField>,
    memo: Memo<AlgebraicElement>,
}

impl AlgebraicConstants {
    pub(crate) fn new(field: Rc<NumberField>) -> AlgebraicConstants {
        AlgebraicConstants {
            number_field: field,
            memo: Memo::new(),
        }
    }
}

impl Constants for AlgebraicConstants {
    type D = AlgebraicField;

    fn domain(&self) -> &AlgebraicField {
        &self.number_field.field
    }

    fn memo(&self) -> &Memo<AlgebraicElement> {
        &self.memo
    }

    fn related(&self) -> bool {
        true
    }

    fn rational(&self, q: &Rat) -> AlgebraicElement {
        self.number_field.field.from_rational(q)
    }

    fn generator(&self, e: &Basic) -> Option<AlgebraicElement> {
        self.number_field
            .coordinates
            .iter()
            .find(|(atom, _)| atom == e)
            .map(|(_, element)| element.clone())
    }

    fn expression_(&self, a: &AlgebraicElement) -> R {
        self.number_field.expression(a)
    }

    fn linear_roots(&self, f: &[AlgebraicElement]) -> PolyResult<Vec<AlgebraicElement>> {
        let k: &AlgebraicField = &self.number_field.field;
        let (_, factors) = dup_ext_factor(f, k)?;
        let mut found: Vec<AlgebraicElement> = Vec::new();
        for (g, _multiplicity) in &factors {
            if g.len() == 2 {
                found.push(k.neg(&k.exquo(&g[1], &g[0])?));
            }
        }
        Ok(found)
    }
}

/// `QQ(r)` for a symbol `r` standing for a root of the monic irreducible
/// polynomial `minimal` (dense, highest degree first): the real root of a
/// cubic under the square root (`RootConstants`).
pub struct RootConstants {
    symbol: Basic,
    field: AlgebraicField,
    memo: Memo<AlgebraicElement>,
}

impl RootConstants {
    pub fn new(symbol: &Basic, minimal: &[Rat]) -> PolyResult<RootConstants> {
        Ok(RootConstants {
            symbol: symbol.clone(),
            field: AlgebraicField::new(minimal.to_vec(), symbol.clone())?,
            memo: Memo::new(),
        })
    }
}

impl Constants for RootConstants {
    type D = AlgebraicField;

    fn domain(&self) -> &AlgebraicField {
        &self.field
    }

    fn memo(&self) -> &Memo<AlgebraicElement> {
        &self.memo
    }

    fn related(&self) -> bool {
        true
    }

    fn rational(&self, q: &Rat) -> AlgebraicElement {
        self.field.from_rational(q)
    }

    fn generator(&self, e: &Basic) -> Option<AlgebraicElement> {
        if *e == self.symbol {
            Some(self.field.alpha())
        } else {
            None
        }
    }

    fn expression_(&self, a: &AlgebraicElement) -> R {
        self.field.to_expr(a)
    }

    fn linear_roots(&self, f: &[AlgebraicElement]) -> PolyResult<Vec<AlgebraicElement>> {
        let k: &AlgebraicField = &self.field;
        let (_, factors) = dup_ext_factor(f, k)?;
        let mut found: Vec<AlgebraicElement> = Vec::new();
        for (g, _multiplicity) in &factors {
            if g.len() == 2 {
                found.push(k.neg(&k.exquo(&g[1], &g[0])?));
            }
        }
        Ok(found)
    }
}

/// `QQ(y1, ..., yk)`: the rational functions of the `generators`, symbols
/// and constants which stand for independent variables
/// (`SymbolConstants`).
pub struct SymbolConstants {
    field: SparseFractionField<RationalField>,
    generators: Vec<(Basic, SparseFracElement<RationalField>)>,
    written: RefCell<HashMap<(Terms<Rat>, Terms<Rat>), Basic>>,
    memo: Memo<SparseFracElement<RationalField>>,
}

impl SymbolConstants {
    pub fn new(generators: &[Basic]) -> SymbolConstants {
        let names: Vec<String> = (0..generators.len()).map(|i| format!("y{}", i)).collect();
        let field: SparseFractionField<RationalField> =
            SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names));
        let gens: Vec<SparseFracElement<RationalField>> = field.gens();
        SymbolConstants {
            field,
            generators: generators.iter().cloned().zip(gens).collect(),
            written: RefCell::new(HashMap::new()),
            memo: Memo::new(),
        }
    }

    fn written_polynomial(&self, terms: &Terms<Rat>) -> R {
        let mut parts_: Vec<Basic> = Vec::new();
        for (monomial, c) in terms {
            let mut factors: Vec<Basic> = vec![rational(c)];
            for ((generator, _), k) in self.generators.iter().zip(monomial) {
                if *k > 0 {
                    factors.push(pwi(generator, i64::from(*k))?);
                }
            }
            parts_.push(mul_all(&factors)?);
        }
        add_all(&parts_)
    }
}

impl Constants for SymbolConstants {
    type D = SparseFractionField<RationalField>;

    fn domain(&self) -> &SparseFractionField<RationalField> {
        &self.field
    }

    fn memo(&self) -> &Memo<SparseFracElement<RationalField>> {
        &self.memo
    }

    fn rational(&self, q: &Rat) -> SparseFracElement<RationalField> {
        if q.is_zero() {
            return self.field.zero();
        }
        self.field.from_ring(&self.field.ring.ring.ground(q.clone()))
    }

    fn generator(&self, e: &Basic) -> Option<SparseFracElement<RationalField>> {
        self.generators
            .iter()
            .find(|(generator, _)| generator == e)
            .map(|(_, element)| element.clone())
    }

    fn expression_(&self, a: &SparseFracElement<RationalField>) -> R {
        let key: (Terms<Rat>, Terms<Rat>) = (a.numer.terms.clone(), a.denom.terms.clone());
        let known: Option<Basic> = self.written.borrow().get(&key).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let mut found: Basic = self.written_polynomial(&a.numer.terms)?;
        if !self.field.ring.is_one(&a.denom) {
            found = m2(&found, &pwi(&self.written_polynomial(&a.denom.terms)?, -1)?)?;
        }
        self.written.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn compact(&self) -> bool {
        self.generators.len() <= 1
    }

    fn integral_forms(&self) -> bool {
        true
    }
}

/// `K(r)`: the rational functions of the symbol `variable` over the field
/// `base` (`FunctionConstants`).
pub struct FunctionConstants<C: Constants> {
    base: C,
    variable: Basic,
    field: FractionField<C::D>,
    memo: Memo<FracElement<El<C>>>,
}

impl<C: Constants> FunctionConstants<C> {
    pub fn new(base: C, variable: &Basic) -> FunctionConstants<C> {
        let field: FractionField<C::D> =
            FractionField::new(PolynomialRing::new(base.domain().clone(), &symbol_name(variable)));
        FunctionConstants {
            base,
            variable: variable.clone(),
            field,
            memo: Memo::new(),
        }
    }

    fn lift(&self, c: El<C>) -> FracElement<El<C>> {
        let k: &C::D = self.base.domain();
        FracElement {
            numer: if k.is_zero(&c) { Vec::new() } else { vec![c] },
            denom: vec![k.one()],
        }
    }
}

impl<C: Constants> Constants for FunctionConstants<C> {
    type D = FractionField<C::D>;

    fn domain(&self) -> &FractionField<C::D> {
        &self.field
    }

    fn memo(&self) -> &Memo<FracElement<El<C>>> {
        &self.memo
    }

    fn rational(&self, q: &Rat) -> FracElement<El<C>> {
        self.lift(self.base.rational(q))
    }

    fn convert_(&self, e: &Basic) -> PolyResult<FracElement<El<C>>> {
        if *e == self.variable {
            let k: &C::D = self.base.domain();
            return Ok(FracElement {
                numer: vec![k.one(), k.zero()],
                denom: vec![k.one()],
            });
        }
        if !e.free_symbols().contains(&self.variable) {
            return Ok(self.lift(self.base.convert(e)?));
        }
        convert_default(self, e)
    }

    fn compact(&self) -> bool {
        self.base.compact()
    }

    fn related(&self) -> bool {
        self.base.related()
    }

    fn fraction(&self, a: &FracElement<El<C>>) -> Option<RationalFraction> {
        let mut found: Vec<Vec<Rat>> = Vec::new();
        for polynomial in [&a.numer, &a.denom] {
            let mut coefficients_: Vec<Rat> = Vec::new();
            for c in polynomial {
                coefficients_.push(self.base.number(c)?);
            }
            found.push(coefficients_);
        }
        let denom_: Vec<Rat> = found.pop().expect("two polynomials");
        let numer_: Vec<Rat> = found.pop().expect("two polynomials");
        Some(RationalFraction {
            numer: numer_,
            denom: denom_,
        })
    }

    fn critical(&self, a: &FracElement<El<C>>) -> PolyResult<Option<Vec<Vec<Rat>>>> {
        // the zeros and the poles: the roots of the numerator and of the
        // denominator, when the coefficients are rational numbers
        Ok(self.fraction(a).map(|found| vec![found.numer, found.denom]))
    }

    fn expression_(&self, a: &FracElement<El<C>>) -> R {
        let numerator: Basic = self.base.polynomial(&a.numer, &self.variable)?;
        if a.denom.len() == 1 && self.base.domain().is_one(&a.denom[0]) {
            return Ok(numerator);
        }
        d2(&numerator, &self.base.polynomial(&a.denom, &self.variable)?)
    }
}

/// `K[A]/(A**2 - N)`: the field `base` with the square root `A` (a symbol)
/// of its element `square` (`RadicalConstants`).
pub struct RadicalConstants<C: Constants> {
    base: C,
    symbol: Basic,
    square: El<C>,
    field: QuotientField<C::D>,
    memo: Memo<Vec<El<C>>>,
}

impl<C: Constants> RadicalConstants<C> {
    pub fn new(base: C, symbol: &Basic, square: El<C>) -> PolyResult<RadicalConstants<C>> {
        let k: &C::D = base.domain();
        let field: QuotientField<C::D> = QuotientField::new(k.clone(), vec![k.one(), k.zero(), k.neg(&square)])?;
        Ok(RadicalConstants {
            base,
            symbol: symbol.clone(),
            square,
            field,
            memo: Memo::new(),
        })
    }
}

impl<C: Constants> Constants for RadicalConstants<C> {
    type D = QuotientField<C::D>;

    fn domain(&self) -> &QuotientField<C::D> {
        &self.field
    }

    fn memo(&self) -> &Memo<Vec<El<C>>> {
        &self.memo
    }

    fn critical(&self, a: &Vec<El<C>>) -> PolyResult<Option<Vec<Vec<Rat>>>> {
        // u + v A vanishes where its norm u**2 - v**2 N does; it is
        // defined where u and v are, and A is the root where N > 0
        let k: &C::D = self.base.domain();
        let u: El<C> = a.last().cloned().unwrap_or_else(|| k.zero());
        let v: El<C> = if a.len() > 1 { a[a.len() - 2].clone() } else { k.zero() };
        let (first, second, square) = (
            self.base.fraction(&u),
            self.base.fraction(&v),
            self.base.fraction(&self.square),
        );
        if let (Some(first), Some(second), Some(square)) = (first, second, square) {
            // over the functions of the parameter: the numerator of the
            // norm over the product of the denominators, which takes no
            // greatest common divisor
            let (p, d) = (first.numer, first.denom);
            let (q, e) = (second.numer, second.denom);
            let (n, m) = (square.numer, square.denom);
            let numerator: Vec<Rat> = dup_sub(
                &dup_mul(&dup_mul(&p, &p, &QQ), &dup_mul(&dup_mul(&e, &e, &QQ), &m, &QQ), &QQ),
                &dup_mul(&dup_mul(&q, &q, &QQ), &dup_mul(&dup_mul(&d, &d, &QQ), &n, &QQ), &QQ),
                &QQ,
            );
            return Ok(Some(vec![numerator, d, e, n, m]));
        }
        let norm: El<C> = k.sub(&k.mul(&u, &u), &k.mul(&k.mul(&v, &v), &self.square));
        let mut found: Vec<Vec<Rat>> = Vec::new();
        for part in [&norm, &u, &v, &self.square] {
            if k.is_zero(part) {
                continue;
            }
            let Some(below) = self.base.critical(part)? else {
                return Ok(None);
            };
            found.extend(below);
        }
        Ok(Some(found))
    }

    fn rational(&self, q: &Rat) -> Vec<El<C>> {
        self.field.from_ground(&self.base.rational(q))
    }

    fn convert_(&self, e: &Basic) -> PolyResult<Vec<El<C>>> {
        if *e == self.symbol {
            return Ok(self.field.generator());
        }
        if !e.free_symbols().contains(&self.symbol) {
            return Ok(self.field.from_ground(&self.base.convert(e)?));
        }
        convert_default(self, e)
    }

    fn compact(&self) -> bool {
        self.base.compact()
    }

    fn related(&self) -> bool {
        true
    }

    fn expression_(&self, a: &Vec<El<C>>) -> R {
        self.base.polynomial(a, &self.symbol)
    }
}

/// The level of a [`TowerConstants`]: the field at the bottom, or a square
/// root over the tower below.
enum Level<C: Constants> {
    Base(C),
    Radical(Box<RadicalConstants<TowerConstants<C>>>),
}

/// A field with any number of square roots adjoined in turn: in Python
/// `RadicalConstants` over `RadicalConstants` over ..., whose types grow
/// with their number.
pub struct TowerConstants<C: Constants> {
    level: Level<C>,
    field: TowerField<C::D>,
    memo: Memo<TowerElement<El<C>>>,
}

impl<C: Constants> TowerConstants<C> {
    fn base(base: C) -> TowerConstants<C> {
        TowerConstants {
            field: TowerField::Ground(base.domain().clone()),
            level: Level::Base(base),
            memo: Memo::new(),
        }
    }

    fn radical(above: RadicalConstants<TowerConstants<C>>) -> TowerConstants<C> {
        TowerConstants {
            field: TowerField::Extension(Box::new(above.field.clone())),
            level: Level::Radical(Box::new(above)),
            memo: Memo::new(),
        }
    }
}

impl<C: Constants> Constants for TowerConstants<C> {
    type D = TowerField<C::D>;

    fn domain(&self) -> &TowerField<C::D> {
        &self.field
    }

    fn memo(&self) -> &Memo<TowerElement<El<C>>> {
        &self.memo
    }

    fn rational(&self, q: &Rat) -> TowerElement<El<C>> {
        match &self.level {
            Level::Base(c) => TowerElement::Ground(c.rational(q)),
            Level::Radical(c) => TowerElement::Extension(c.rational(q)),
        }
    }

    fn convert_(&self, e: &Basic) -> PolyResult<TowerElement<El<C>>> {
        match &self.level {
            Level::Base(c) => Ok(TowerElement::Ground(c.convert(e)?)),
            Level::Radical(c) => Ok(TowerElement::Extension(c.convert(e)?)),
        }
    }

    fn expression_(&self, a: &TowerElement<El<C>>) -> R {
        match (&self.level, a) {
            (Level::Base(c), TowerElement::Ground(a)) => c.expression(a),
            (Level::Radical(c), TowerElement::Extension(a)) => c.expression(a),
            _ => Err(value_error("an element of another level of the tower".to_string())),
        }
    }

    fn integral_forms(&self) -> bool {
        match &self.level {
            Level::Base(c) => c.integral_forms(),
            Level::Radical(c) => c.integral_forms(),
        }
    }

    fn compact(&self) -> bool {
        match &self.level {
            Level::Base(c) => c.compact(),
            Level::Radical(c) => c.compact(),
        }
    }

    fn related(&self) -> bool {
        match &self.level {
            Level::Base(c) => c.related(),
            Level::Radical(c) => c.related(),
        }
    }

    fn number(&self, a: &TowerElement<El<C>>) -> Option<Rat> {
        match (&self.level, a) {
            (Level::Base(c), TowerElement::Ground(a)) => c.number(a),
            (Level::Radical(c), TowerElement::Extension(a)) => c.number(a),
            _ => None,
        }
    }

    fn fraction(&self, a: &TowerElement<El<C>>) -> Option<RationalFraction> {
        match (&self.level, a) {
            (Level::Base(c), TowerElement::Ground(a)) => c.fraction(a),
            (Level::Radical(c), TowerElement::Extension(a)) => c.fraction(a),
            _ => None,
        }
    }

    fn critical(&self, a: &TowerElement<El<C>>) -> PolyResult<Option<Vec<Vec<Rat>>>> {
        match (&self.level, a) {
            (Level::Base(c), TowerElement::Ground(a)) => c.critical(a),
            (Level::Radical(c), TowerElement::Extension(a)) => c.critical(a),
            _ => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// Partial fractions

/// A root of a denominator with its multiplicity.
#[derive(Debug, Clone, PartialEq)]
pub struct Root<T> {
    pub point: T,
    pub multiplicity: usize,
}

/// A pole `p` of a [`Decomposition`] with the numerators `[c_1, ..., c_k]`
/// of `c_j/(s - p)**j`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecomposedPole<T> {
    pub point: T,
    pub numerators: Vec<T>,
}

/// The partial fractions of a rational function over a field: the
/// polynomial part (dense, highest degree first) and for each pole `p` the
/// numerators of `c_j/(s - p)**j` (`Decomposition`).
#[derive(Debug, Clone, PartialEq)]
pub struct Decomposition<T> {
    pub polynomial: Vec<T>,
    pub poles: Vec<DecomposedPole<T>>,
}

/// The partial fractions of `numerator/denominator` (dense polynomials over
/// the field `k`) whose denominator is a constant times the product of
/// `(s - p)**k` over the `roots` `(p, k)`: the numerator of `1/(s - p)**(k -
/// n)` is the `n`-th Taylor coefficient at `p` of the function times `(s -
/// p)**k`, the quotient of two power series; the polynomial part is the
/// quotient of the division (`decompose`).
pub fn decompose<K: Domain>(
    k: &K,
    numerator: &[K::Elem],
    denominator: &[K::Elem],
    roots: &[Root<K::Elem>],
) -> PolyResult<Decomposition<K::Elem>> {
    let polynomial: Vec<K::Elem> = dup_div(numerator, denominator, k)?.0;
    let mut poles: Vec<DecomposedPole<K::Elem>> = Vec::new();
    for root in roots {
        let (p, multiplicity) = (&root.point, root.multiplicity);
        let cofactor: Vec<K::Elem> = dup_div(denominator, &dup_pow(&[k.one(), k.neg(p)], multiplicity, k), k)?.0;
        // ascending coefficients of the numerator and of the cofactor in u = s - p
        let a: Vec<K::Elem> = dup_shift(numerator, p, k).into_iter().rev().collect();
        let b: Vec<K::Elem> = dup_shift(&cofactor, p, k).into_iter().rev().collect();
        let inverse: K::Elem = k.invert(&b[0])?;
        let mut taylor: Vec<K::Elem> = Vec::new();
        for n in 0..multiplicity {
            let mut term: K::Elem = if n < a.len() { a[n].clone() } else { k.zero() };
            for j in 1..=n.min(b.len() - 1) {
                term = k.sub(&term, &k.mul(&b[j], &taylor[n - j]));
            }
            taylor.push(k.mul(&term, &inverse));
        }
        poles.push(DecomposedPole {
            point: p.clone(),
            numerators: (1..=multiplicity).map(|j| taylor[multiplicity - j].clone()).collect(),
        });
    }
    Ok(Decomposition { polynomial, poles })
}

/// A factor `alpha s + beta` of a denominator with the numerators of its
/// powers, `{k: c}` for `c/(alpha s + beta)**k`.
#[derive(Debug, Clone)]
pub struct PolePart {
    pub alpha: Basic,
    pub beta: Basic,
    pub powers: BTreeMap<i64, Basic>,
}

/// The partial fractions of a rational function of `s` whose denominator
/// splits into linear factors: the polynomial part by degree, and the poles
/// (`PartialFractions`).
#[derive(Debug, Clone)]
pub struct PartialFractions {
    pub polynomial: BTreeMap<i64, Basic>,
    pub poles: Vec<PolePart>,
}

/// The even and the odd part of a rational function `G(t)` in `s = 1 -
/// t**2`, `G(t) = 2 Q_e(s) + 2 t Q_o(s)`, and the ends `t = 1`, `t = -1` at
/// which `G` has a pole. `mirrors` are the pairs `(1 - tau**2, tau)` of the
/// points `tau` given to [`Fractions::cosine_parts`] at which `G` has a
/// pole and has none at `-tau`: the parts both have the pole `s = 1 -
/// tau**2`, which on the side of `-tau` is not one of `G` (`CosineParts`).
#[derive(Debug, Clone)]
pub struct CosineParts {
    pub even: Basic,
    pub odd: Basic,
    pub poles: Vec<Basic>,
    pub mirrors: Vec<Mirror>,
}

/// A pole `point = 1 - tau**2` of the parts of the cosine map which `G`
/// has at `tau` and not at `-tau` (a pair of `CosineParts.mirrors`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Mirror {
    pub point: Basic,
    pub tau: Basic,
}

/// `(N(p), (N - N(p))/D**k)` of [`Fractions::pole_reduction`].
#[derive(Debug, Clone)]
pub struct PoleReduction {
    pub leading: Basic,
    pub rest: Basic,
}

/// The rational functions of the variable `s` over a field of constants,
/// on expressions: what the reduction of an elliptic integral asks of the
/// field ([`constant_field`] makes one). [`Fractions::failed`] tells that a
/// computation was given up for what the field is and not for what the
/// function is: on a division by zero or by a zero divisor (the square of
/// a radical was a square in the field), or on a denominator whose roots
/// were not found (over radicals they are looked for among the candidates
/// and the factors of the reduced forms): the caller may try a field in
/// which the radicals are independent symbols (`Fractions`).
pub trait Fractions {
    fn failed(&self) -> bool;

    /// The constant `e` in the reduced form of the field (`e` itself when
    /// it is not an element).
    fn normal(&self, e: &Basic) -> R;

    /// Whether the constant `e` vanishes (`None` when it is not an element
    /// of the field).
    fn is_zero(&self, e: &Basic) -> PolyResult<Option<bool>>;

    /// `e`, a polynomial in functions of the constants (elliptic integrals,
    /// square roots, logarithms) with coefficients in the field, as the sum
    /// of the products of these functions with their coefficients in
    /// reduced form (`e` itself over a field whose reduced forms are not
    /// the short ones).
    fn collect(&self, e: &Basic) -> R;

    /// Constants among which the poles of the functions are looked for
    /// first.
    fn add_candidates(&self, points: &[Basic]) -> PolyResult<()>;

    /// The partial fractions of `Q(s)`, `None` when `Q` is not a rational
    /// function over the field or its denominator does not split into
    /// linear factors over it.
    fn partial_fractions(&self, q: &Basic) -> PolyResult<Option<Rc<PartialFractions>>>;

    /// Whether `Q(s)` has a pole at `s = point` (`None` when `Q` is not a
    /// rational function over the field).
    fn has_pole(&self, q: &Basic, point: &Basic) -> PolyResult<Option<bool>>;

    /// `(N(p), (N - N(p))/D**k)` for `D = alpha s + beta`, its root `p` and
    /// `N = W' D - 2 (k - 1) alpha W` with the polynomial `W(s)`.
    fn pole_reduction(&self, w: &Basic, alpha: &Basic, beta: &Basic, k: i64) -> PolyResult<Option<PoleReduction>>;

    /// `(N(p), (N - N(p))/D**k)` for `D = alpha s + beta` with the root `p`,
    /// a simple root of the polynomial `W(s)`, and `N = W' - 2 k alpha W/D`;
    /// `None` when `p` is no root of `W`.
    fn root_reduction(&self, w: &Basic, alpha: &Basic, beta: &Basic, k: i64) -> PolyResult<Option<PoleReduction>>;

    /// All the poles of the rational function `R(x)`, when they are in the
    /// field; `None` when they are not known to be.
    fn every_pole_of(&self, r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>>;

    /// The poles in the field of the rational function `R(x)` which the
    /// field finds (`None` when `R` is not a rational function over it).
    fn poles_of(&self, r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>>;

    /// The parts of `G(t)` in `s = 1 - t**2`; the `points` are values of `t`
    /// among which the poles of `G` are, whose images become candidates.
    fn cosine_parts(&self, g: &Basic, t: &Basic, points: &[Basic]) -> PolyResult<Option<CosineParts>>;
}

/// `numer/denom` with dense polynomials over a field, which need not be
/// coprime (no greatest common divisor is computed for it) (`_Ratio`).
#[derive(Debug, Clone)]
struct Ratio<T> {
    numer: Vec<T>,
    denom: Vec<T>,
}

/// The multiplicity of the root `p` of `f` and `f` without it
/// (`_multiplicity`).
fn multiplicity<K: Domain>(f: &[K::Elem], p: &K::Elem, k: &K) -> PolyResult<(usize, Vec<K::Elem>)> {
    let mut f: Vec<K::Elem> = f.to_vec();
    let mut order: usize = 0;
    while dup_degree(&f) >= 1 && k.is_zero(&dup_eval(&f, p, k)) {
        f = dup_div(&f, &[k.one(), k.neg(p)], k)?.0;
        order += 1;
    }
    Ok((order, f))
}

/// [`Fractions`] over the typed field `constants`. The rational functions
/// of the variable are quotients of polynomials over the field which are
/// made coprime by dividing by the linear factors of the known roots (the
/// candidates), and by a greatest common divisor only when a denominator
/// does not split over them: the Euclidean algorithm over a field of
/// rational functions is what costs (`_TypedFractions`).
pub struct TypedFractions<C: Constants> {
    failed: Cell<bool>,
    constants: C,
    s: Basic,
    candidates: RefCell<Vec<El<C>>>,
    decompositions: RefCell<HashMap<Basic, Option<Rc<PartialFractions>>>>,
    /// the functions of the constants met by `collect`, numbered
    atoms: RefCell<Vec<Basic>>,
    /// the quotients of polynomials of the expressions this object made
    known: RefCell<HashMap<Basic, Ratio<El<C>>>>,
    ratios: RefCell<HashMap<(Basic, Basic), Ratio<El<C>>>>,
    /// the reductions of the multiple poles and the parts of the
    /// cosine map which were computed (a field is used again for the
    /// same integrand under other relations of its parameter)
    reductions: RefCell<HashMap<ReductionKey, Option<PoleReduction>>>,
    parts: RefCell<HashMap<PartsKey, Option<CosineParts>>>,
}

/// The arguments `(W, alpha, beta, k)` of [`Fractions::pole_reduction`],
/// the key of its memory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ReductionKey {
    w: Basic,
    alpha: Basic,
    beta: Basic,
    k: i64,
}

/// The arguments `(G, t, points)` of [`Fractions::cosine_parts`], the key
/// of its memory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PartsKey {
    g: Basic,
    t: Basic,
    points: Vec<Basic>,
}

impl<C: Constants> TypedFractions<C> {
    pub fn new(constants: C, s: &Basic) -> TypedFractions<C> {
        let candidates: Vec<El<C>> = vec![constants.domain().zero(), constants.domain().one()];
        TypedFractions {
            failed: Cell::new(false),
            constants,
            s: s.clone(),
            candidates: RefCell::new(candidates),
            decompositions: RefCell::new(HashMap::new()),
            atoms: RefCell::new(Vec::new()),
            known: RefCell::new(HashMap::new()),
            ratios: RefCell::new(HashMap::new()),
            reductions: RefCell::new(HashMap::new()),
            parts: RefCell::new(HashMap::new()),
        }
    }

    fn k(&self) -> &C::D {
        self.constants.domain()
    }

    /// `e` as a polynomial in the functions of the constants: the
    /// coefficients of the products of the functions (their numbers,
    /// sorted).
    fn terms(&self, e: &Basic) -> PolyResult<BTreeMap<Vec<usize>, El<C>>> {
        let k: &C::D = self.k();
        let mut result: BTreeMap<Vec<usize>, El<C>> = BTreeMap::new();
        if let Some(element) = self.constants.element(e)? {
            result.insert(Vec::new(), element);
            return Ok(result);
        }
        if e.is_add() {
            for a in e.args() {
                for (monomial, c) in self.terms(a)? {
                    let value: El<C> = match result.get(&monomial) {
                        Some(found) => k.add(found, &c),
                        None => c,
                    };
                    result.insert(monomial, value);
                }
            }
            return Ok(result);
        }
        if e.is_mul() {
            result.insert(Vec::new(), k.one());
            for a in e.args() {
                result = self.product(&result, &self.terms(a)?);
            }
            return Ok(result);
        }
        if e.is_pow() && e.args()[1].is_integer_value() {
            let n: Rat = e.args()[1].as_rational().expect("an integer").clone();
            if n > Rat::ZERO && n <= Rat::from(Int::from(4)) {
                let base = self.terms(&e.args()[0])?;
                result.insert(Vec::new(), k.one());
                for _ in 0..small(&numer(&n))? {
                    result = self.product(&result, &base);
                }
                return Ok(result);
            }
        }
        let index: usize = {
            let mut atoms = self.atoms.borrow_mut();
            match atoms.iter().position(|a| a == e) {
                Some(i) => i,
                None => {
                    atoms.push(e.clone());
                    atoms.len() - 1
                }
            }
        };
        result.insert(vec![index], k.one());
        Ok(result)
    }

    fn product(&self, f: &BTreeMap<Vec<usize>, El<C>>, g: &BTreeMap<Vec<usize>, El<C>>) -> BTreeMap<Vec<usize>, El<C>> {
        let k: &C::D = self.k();
        let mut result: BTreeMap<Vec<usize>, El<C>> = BTreeMap::new();
        for (m1, c1) in f {
            for (m2_, c2) in g {
                let mut monomial: Vec<usize> = m1.clone();
                monomial.extend(m2_.iter().copied());
                monomial.sort_unstable();
                let c: El<C> = k.mul(c1, c2);
                let value: El<C> = match result.get(&monomial) {
                    Some(found) => k.add(found, &c),
                    None => c,
                };
                result.insert(monomial, value);
            }
        }
        result
    }

    // -- quotients of polynomials in a variable

    /// The rational function `e` of `variable` as a quotient of polynomials
    /// over the field, built without greatest common divisors (a sum over
    /// the denominator which the other divides, when one does); `Value`
    /// when `e` is not one.
    fn ratio(&self, e: &Basic, variable: &Basic) -> PolyResult<Ratio<El<C>>> {
        let key: (Basic, Basic) = (variable.clone(), e.clone());
        let known: Option<Ratio<El<C>>> = self.ratios.borrow().get(&key).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let found: Ratio<El<C>> = self.ratio_of(e, variable)?;
        self.ratios.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn ratio_of(&self, e: &Basic, variable: &Basic) -> PolyResult<Ratio<El<C>>> {
        let k: &C::D = self.k();
        if *variable == self.s {
            let known: Option<Ratio<El<C>>> = self.known.borrow().get(e).cloned();
            if let Some(found) = known {
                return Ok(found);
            }
        }
        if !e.free_symbols().contains(variable) {
            return Ok(Ratio {
                numer: dup_strip(&[self.constants.convert(e)?], k),
                denom: vec![k.one()],
            });
        }
        if e == variable {
            return Ok(Ratio {
                numer: vec![k.one(), k.zero()],
                denom: vec![k.one()],
            });
        }
        if e.is_add() {
            let mut total: Ratio<El<C>> = Ratio {
                numer: Vec::new(),
                denom: vec![k.one()],
            };
            for a in e.args() {
                total = self.sum(&total, &self.ratio(a, variable)?)?;
            }
            return Ok(total);
        }
        if e.is_mul() {
            let mut product: Ratio<El<C>> = Ratio {
                numer: vec![k.one()],
                denom: vec![k.one()],
            };
            for a in e.args() {
                let factor: Ratio<El<C>> = self.ratio(a, variable)?;
                product = Ratio {
                    numer: dup_mul(&product.numer, &factor.numer, k),
                    denom: dup_mul(&product.denom, &factor.denom, k),
                };
            }
            return Ok(product);
        }
        if e.is_pow() && e.args()[1].is_integer_value() {
            let base: Ratio<El<C>> = self.ratio(&e.args()[0], variable)?;
            let n: i64 = small(&numer(e.args()[1].as_rational().expect("an integer")))?;
            if n >= 0 {
                return Ok(Ratio {
                    numer: dup_pow(&base.numer, n as usize, k),
                    denom: dup_pow(&base.denom, n as usize, k),
                });
            }
            if base.numer.is_empty() {
                return Err(zero_division("a power of zero"));
            }
            let m: usize = n.unsigned_abs() as usize;
            return Ok(Ratio {
                numer: dup_pow(&base.denom, m, k),
                denom: dup_pow(&base.numer, m, k),
            });
        }
        Err(value_error(format!(
            "{} is not a rational function of {} over {}",
            e,
            variable,
            k.name()
        )))
    }

    fn sum(&self, a: &Ratio<El<C>>, b: &Ratio<El<C>>) -> PolyResult<Ratio<El<C>>> {
        let k: &C::D = self.k();
        if a.numer.is_empty() {
            return Ok(b.clone());
        }
        if b.numer.is_empty() {
            return Ok(a.clone());
        }
        if a.denom == b.denom {
            return Ok(Ratio {
                numer: dup_add(&a.numer, &b.numer, k),
                denom: a.denom.clone(),
            });
        }
        let (small_, large) = if a.denom.len() <= b.denom.len() { (a, b) } else { (b, a) };
        let (quotient, remainder) = dup_div(&large.denom, &small_.denom, k)?;
        if remainder.is_empty() {
            return Ok(Ratio {
                numer: dup_add(&dup_mul(&small_.numer, &quotient, k), &large.numer, k),
                denom: large.denom.clone(),
            });
        }
        Ok(Ratio {
            numer: dup_add(&dup_mul(&a.numer, &b.denom, k), &dup_mul(&b.numer, &a.denom, k), k),
            denom: dup_mul(&a.denom, &b.denom, k),
        })
    }

    /// The quotient in lowest terms with a monic denominator, and the roots
    /// of that denominator with their multiplicities when it splits over
    /// the field (`None` otherwise): the common linear factors at the roots
    /// found among the candidates and by the field are divided out, and a
    /// greatest common divisor is only computed when a factor of the
    /// denominator is left.
    fn coprime(
        &self,
        ratio: &Ratio<El<C>>,
        candidates: &[El<C>],
    ) -> PolyResult<(Ratio<El<C>>, Option<Vec<Root<El<C>>>>)> {
        let k: &C::D = self.k();
        let (mut numer_, mut denom_) = (ratio.numer.clone(), ratio.denom.clone());
        if numer_.is_empty() {
            return Ok((
                Ratio {
                    numer: Vec::new(),
                    denom: vec![k.one()],
                },
                Some(Vec::new()),
            ));
        }
        let mut roots: Vec<Root<El<C>>> = Vec::new();
        let mut rest: Vec<El<C>> = denom_.clone();
        let mut stage: usize = 0;
        loop {
            let before: isize = dup_degree(&rest);
            let points: Vec<El<C>> = if stage == 0 {
                candidates.to_vec()
            } else if before < 1 {
                break;
            } else if stage == 1 {
                // (again while it finds roots: over a field with radicals
                // the factorisation reads the reduced forms, in which a
                // product of factors may show one of them only)
                self.constants.linear_roots(&rest)?
            } else if stage == 2 {
                // a factor is left: in lowest terms it may be gone
                let common: Vec<El<C>> = dup_gcd(&numer_, &rest, k);
                if dup_degree(&common) < 1 {
                    break;
                }
                numer_ = dup_div(&numer_, &common, k)?.0;
                denom_ = dup_div(&denom_, &common, k)?.0;
                rest = dup_div(&rest, &common, k)?.0;
                if dup_degree(&rest) >= 1 {
                    self.constants.linear_roots(&rest)?
                } else {
                    Vec::new()
                }
            } else {
                break;
            };
            for p in &points {
                if roots.iter().any(|q| k.is_zero(&k.sub(p, &q.point))) {
                    continue;
                }
                let (order, without) = multiplicity(&rest, p, k)?;
                rest = without;
                if order == 0 {
                    continue;
                }
                let (shared, _) = multiplicity(&numer_, p, k)?;
                let shared: usize = shared.min(order);
                if shared > 0 {
                    let linear: Vec<El<C>> = dup_pow(&[k.one(), k.neg(p)], shared, k);
                    numer_ = dup_div(&numer_, &linear, k)?.0;
                    denom_ = dup_div(&denom_, &linear, k)?.0;
                }
                if order > shared {
                    roots.push(Root {
                        point: p.clone(),
                        multiplicity: order - shared,
                    });
                }
            }
            if stage != 1 || dup_degree(&rest) == before {
                stage += 1;
            }
        }
        let inverse: El<C> = k.invert(&denom_[0])?;
        let reduced: Ratio<El<C>> = Ratio {
            numer: dup_mul_ground(&numer_, &inverse, k),
            denom: dup_mul_ground(&denom_, &inverse, k),
        };
        Ok((reduced, if dup_degree(&rest) < 1 { Some(roots) } else { None }))
    }

    fn expression_of(&self, ratio: &Ratio<El<C>>, variable: &Basic) -> R {
        let numerator: Basic = self.constants.polynomial(&ratio.numer, variable)?;
        if ratio.denom.len() == 1 && self.k().is_one(&ratio.denom[0]) {
            return Ok(numerator);
        }
        d2(&numerator, &self.constants.polynomial(&ratio.denom, variable)?)
    }

    /// The expression in `s` of a quotient, which is read back as that
    /// quotient.
    fn remember(&self, ratio: Ratio<El<C>>) -> R {
        let e: Basic = self.expression_of(&ratio, &self.s)?;
        self.known.borrow_mut().insert(e.clone(), ratio);
        Ok(e)
    }

    fn partial_fractions_(&self, q: &Basic) -> PolyResult<Option<PartialFractions>> {
        let constants: &C = &self.constants;
        let k: &C::D = self.k();
        let ratio: Ratio<El<C>> = self.ratio(q, &self.s)?;
        let candidates: Vec<El<C>> = self.candidates.borrow().clone();
        let (q_, roots) = self.coprime(&ratio, &candidates)?;
        let Some(roots) = roots else {
            // (the roots may be in the field all the same: over radicals
            // they are found among the candidates and by the factors of
            // the reduced forms only)
            self.failed.set(true);
            return Ok(None);
        };
        let found: Decomposition<El<C>> = decompose(k, &q_.numer, &q_.denom, &roots)?;
        let n: usize = found.polynomial.len().saturating_sub(1);
        let mut polynomial: BTreeMap<i64, Basic> = BTreeMap::new();
        for (i, c) in found.polynomial.iter().enumerate() {
            if !k.is_zero(c) {
                polynomial.insert((n - i) as i64, constants.expression(c)?);
            }
        }
        let mut poles: Vec<PolePart> = Vec::new();
        for pole in &found.poles {
            let root: Basic = constants.expression(&pole.point)?;
            let mut alpha: Basic = int(1);
            let mut beta: Basic = neg(&root)?;
            let mut scale: El<C> = k.one();
            if constants.integral_forms() {
                // s - n/d as d s - n, the numerators scaled by d**j
                let (numerator, denominator) = crate::core::expr::as_numer_denom(&root)?;
                if let Some(d) = constants.element(&denominator)? {
                    if !k.is_one(&d) {
                        alpha = denominator;
                        beta = neg(&numerator)?;
                        scale = d;
                    }
                }
            }
            let mut powers: BTreeMap<i64, Basic> = BTreeMap::new();
            let mut factor: El<C> = k.one();
            for (j, c) in pole.numerators.iter().enumerate() {
                factor = k.mul(&factor, &scale);
                if !k.is_zero(c) {
                    powers.insert(j as i64 + 1, constants.expression(&k.mul(c, &factor))?);
                }
            }
            poles.push(PolePart { alpha, beta, powers });
        }
        Ok(Some(PartialFractions { polynomial, poles }))
    }

    fn pole_reduction_(&self, w: &Basic, alpha: &Basic, beta: &Basic, order: i64) -> PolyResult<Option<PoleReduction>> {
        let constants: &C = &self.constants;
        let k: &C::D = self.k();
        let w_: Ratio<El<C>> = self.ratio(w, &self.s)?;
        if !(w_.denom.len() == 1 && k.is_one(&w_.denom[0])) {
            return Ok(None);
        }
        let (a, b) = (constants.convert(alpha)?, constants.convert(beta)?);
        let big_d: Vec<El<C>> = dup_strip(&[a.clone(), b.clone()], k);
        let big_n: Vec<El<C>> = dup_sub(
            &dup_mul(&dup_diff(&w_.numer, 1, k), &big_d, k),
            &dup_mul_ground(&w_.numer, &k.mul(&k.from_int(2 * (order - 1)), &a), k),
            k,
        );
        let pole: El<C> = k.neg(&k.exquo(&b, &a)?);
        let known: bool = self.candidates.borrow().iter().any(|q| k.is_zero(&k.sub(&pole, q)));
        if !known {
            // (what is left has this pole, which the factorisation over
            // a field with radicals may not find again)
            self.candidates.borrow_mut().push(pole.clone());
        }
        let leading: El<C> = dup_eval(&big_n, &pole, k);
        // N - N(p) vanishes at the root p of D: one power of D goes
        let quotient: Vec<El<C>> = dup_div(
            &dup_sub(&big_n, &dup_strip(std::slice::from_ref(&leading), k), k),
            &big_d,
            k,
        )?
        .0;
        let inverse: El<C> = k.invert(&k.pow(&a, (order - 1) as u64))?;
        let rest: Ratio<El<C>> = Ratio {
            numer: dup_mul_ground(&quotient, &inverse, k),
            denom: dup_pow(&[k.one(), k.neg(&pole)], (order - 1) as usize, k),
        };
        Ok(Some(PoleReduction {
            leading: constants.expression(&leading)?,
            rest: self.remember(rest)?,
        }))
    }

    fn root_reduction_(&self, w: &Basic, alpha: &Basic, beta: &Basic, order: i64) -> PolyResult<Option<PoleReduction>> {
        let constants: &C = &self.constants;
        let k: &C::D = self.k();
        let w_: Ratio<El<C>> = self.ratio(w, &self.s)?;
        if !(w_.denom.len() == 1 && k.is_one(&w_.denom[0])) {
            return Ok(None);
        }
        let (a, b) = (constants.convert(alpha)?, constants.convert(beta)?);
        let big_d: Vec<El<C>> = dup_strip(&[a.clone(), b.clone()], k);
        let pole: El<C> = k.neg(&k.exquo(&b, &a)?);
        if !k.is_zero(&dup_eval(&w_.numer, &pole, k)) {
            return Ok(None);
        }
        let big_n: Vec<El<C>> = dup_sub(
            &dup_diff(&w_.numer, 1, k),
            &dup_mul_ground(&dup_div(&w_.numer, &big_d, k)?.0, &k.mul(&k.from_int(2 * order), &a), k),
            k,
        );
        let leading: El<C> = dup_eval(&big_n, &pole, k);
        let quotient: Vec<El<C>> = dup_div(
            &dup_sub(&big_n, &dup_strip(std::slice::from_ref(&leading), k), k),
            &big_d,
            k,
        )?
        .0;
        let inverse: El<C> = k.invert(&k.pow(&a, (order - 1) as u64))?;
        let rest: Ratio<El<C>> = Ratio {
            numer: dup_mul_ground(&quotient, &inverse, k),
            denom: dup_pow(&[k.one(), k.neg(&pole)], (order - 1) as usize, k),
        };
        Ok(Some(PoleReduction {
            leading: constants.expression(&leading)?,
            rest: self.remember(rest)?,
        }))
    }

    fn every_pole_of_(&self, r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        let k: &C::D = self.k();
        let mut rest: Vec<El<C>> = self.ratio(r, x)?.denom;
        let mut found: Vec<Basic> = Vec::new();
        if dup_degree(&rest) >= 1 {
            for p in self.constants.linear_roots(&rest)? {
                let (order, left) = multiplicity(&rest, &p, k)?;
                rest = left;
                if order > 0 {
                    found.push(self.constants.expression(&p)?);
                }
            }
        }
        Ok(if dup_degree(&rest) >= 1 { None } else { Some(found) })
    }

    fn cosine_parts_(&self, g: &Basic, t: &Basic, points: &[Basic]) -> PolyResult<Option<CosineParts>> {
        let constants: &C = &self.constants;
        let k: &C::D = self.k();
        let mut images: Vec<El<C>> = vec![k.one(), k.neg(&k.one())];
        for point in points {
            if let Some(tau) = constants.element(point)? {
                self.candidates.borrow_mut().push(k.sub(&k.one(), &k.mul(&tau, &tau)));
                images.push(tau);
            }
        }
        let (g_, _) = self.coprime(&self.ratio(g, t)?, &images)?;
        let mirrored: Vec<El<C>> = dup_mirror(&g_.denom, k);
        let numerator: Vec<El<C>> = dup_mul(&g_.numer, &mirrored, k);
        let denominator: Vec<El<C>> = dup_mul(&g_.denom, &mirrored, k);
        let half: El<C> = constants.rational(&crate::numbers::rat(1, 2));
        // the coefficients by increasing degree in t; in w = t**2 the even
        // ones are the even part, the odd ones the odd part over t
        let ascending: Vec<El<C>> = numerator.into_iter().rev().collect();
        let below: Vec<El<C>> = denominator.into_iter().rev().collect();
        if below.iter().skip(1).step_by(2).any(|c| !k.is_zero(c)) {
            return Ok(None);
        }
        let mut parts_: Vec<Vec<El<C>>> = Vec::new();
        let slices: [Vec<El<C>>; 3] = [
            ascending.iter().step_by(2).cloned().collect(),
            ascending.iter().skip(1).step_by(2).cloned().collect(),
            below.iter().step_by(2).cloned().collect(),
        ];
        for coefficients_ in slices {
            let in_w: Vec<El<C>> = dup_strip(&coefficients_.into_iter().rev().collect::<Vec<El<C>>>(), k);
            // w = 1 - s
            parts_.push(dup_mirror(&dup_shift(&in_w, &k.one(), k), k));
        }
        let candidates: Vec<El<C>> = self.candidates.borrow().clone();
        let (even, _) = self.coprime(
            &Ratio {
                numer: dup_mul_ground(&parts_[0], &half, k),
                denom: parts_[2].clone(),
            },
            &candidates,
        )?;
        let (odd, _) = self.coprime(
            &Ratio {
                numer: dup_mul_ground(&parts_[1], &half, k),
                denom: parts_[2].clone(),
            },
            &candidates,
        )?;
        let mut ends: Vec<Basic> = Vec::new();
        for (end, value) in [(int(1), k.one()), (int(-1), k.neg(&k.one()))] {
            if k.is_zero(&dup_eval(&g_.denom, &value, k)) {
                ends.push(end);
            }
        }
        let mut mirrors: Vec<Mirror> = Vec::new();
        for tau in &images[2..] {
            if k.is_zero(&dup_eval(&g_.denom, tau, k)) && !k.is_zero(&dup_eval(&g_.denom, &k.neg(tau), k)) {
                mirrors.push(Mirror {
                    point: constants.expression(&k.sub(&k.one(), &k.mul(tau, tau)))?,
                    tau: constants.expression(tau)?,
                });
            }
        }
        Ok(Some(CosineParts {
            even: self.remember(even)?,
            odd: self.remember(odd)?,
            poles: ends,
            mirrors,
        }))
    }
}

impl<C: Constants> Fractions for TypedFractions<C> {
    fn failed(&self) -> bool {
        self.failed.get()
    }

    fn normal(&self, e: &Basic) -> R {
        match self.constants.element(e)? {
            Some(element) => self.constants.expression(&element),
            None => Ok(e.clone()),
        }
    }

    fn is_zero(&self, e: &Basic) -> PolyResult<Option<bool>> {
        Ok(self.constants.element(e)?.map(|element| self.k().is_zero(&element)))
    }

    fn collect(&self, e: &Basic) -> R {
        if !(self.constants.compact() && self.constants.related()) {
            return Ok(e.clone());
        }
        let terms = match self.terms(e) {
            Ok(found) => found,
            Err(err) if failure(&err) => return Ok(e.clone()),
            Err(err) => return Err(err),
        };
        let k: &C::D = self.k();
        let atoms: Vec<Basic> = self.atoms.borrow().clone();
        let mut parts_: Vec<Basic> = Vec::new();
        for (monomial, c) in &terms {
            if !k.is_zero(c) {
                let mut factors: Vec<Basic> = vec![self.constants.expression(c)?];
                factors.extend(monomial.iter().map(|i| atoms[*i].clone()));
                parts_.push(mul_all(&factors)?);
            }
        }
        if parts_.is_empty() {
            return Ok(int(0));
        }
        add_all(&parts_)
    }

    fn add_candidates(&self, points: &[Basic]) -> PolyResult<()> {
        for point in points {
            if let Some(element) = self.constants.element(point)? {
                self.candidates.borrow_mut().push(element);
            }
        }
        Ok(())
    }

    fn partial_fractions(&self, q: &Basic) -> PolyResult<Option<Rc<PartialFractions>>> {
        let known: Option<Option<Rc<PartialFractions>>> = self.decompositions.borrow().get(q).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let found: Option<Rc<PartialFractions>> = match self.partial_fractions_(q) {
            Ok(found) => found.map(Rc::new),
            Err(err) if failure(&err) => {
                self.failed.set(true);
                None
            }
            Err(err) => return Err(err),
        };
        self.decompositions.borrow_mut().insert(q.clone(), found.clone());
        Ok(found)
    }

    fn has_pole(&self, q: &Basic, point: &Basic) -> PolyResult<Option<bool>> {
        let Some(p) = self.constants.element(point)? else {
            return Ok(None);
        };
        let k: &C::D = self.k();
        let found = (|| -> PolyResult<bool> {
            let q_: Ratio<El<C>> = self.ratio(q, &self.s)?;
            Ok(multiplicity(&q_.denom, &p, k)?.0 > multiplicity(&q_.numer, &p, k)?.0)
        })();
        match found {
            Ok(answer) => Ok(Some(answer)),
            Err(err) if failure(&err) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn pole_reduction(&self, w: &Basic, alpha: &Basic, beta: &Basic, k: i64) -> PolyResult<Option<PoleReduction>> {
        let key: ReductionKey = ReductionKey {
            w: w.clone(),
            alpha: alpha.clone(),
            beta: beta.clone(),
            k,
        };
        let known: Option<Option<PoleReduction>> = self.reductions.borrow().get(&key).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let found: Option<PoleReduction> = match self.pole_reduction_(w, alpha, beta, k) {
            Ok(found) => found,
            Err(err) if failure(&err) => {
                self.failed.set(true);
                None
            }
            Err(err) => return Err(err),
        };
        self.reductions.borrow_mut().insert(key, found.clone());
        Ok(found)
    }

    fn root_reduction(&self, w: &Basic, alpha: &Basic, beta: &Basic, k: i64) -> PolyResult<Option<PoleReduction>> {
        match self.root_reduction_(w, alpha, beta, k) {
            Err(err) if failure(&err) => {
                self.failed.set(true);
                Ok(None)
            }
            found => found,
        }
    }

    fn every_pole_of(&self, r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        match self.every_pole_of_(r, x) {
            Err(err) if failure(&err) => Ok(None),
            found => found,
        }
    }

    fn poles_of(&self, r: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
        let r_: Ratio<El<C>> = match self.ratio(r, x) {
            Ok(found) => found,
            Err(err) if failure(&err) => return Ok(None),
            Err(err) => return Err(err),
        };
        if dup_degree(&r_.denom) < 1 {
            return Ok(Some(Vec::new()));
        }
        let found = (|| -> PolyResult<Vec<Basic>> {
            let mut result: Vec<Basic> = Vec::new();
            for p in self.constants.linear_roots(&r_.denom)? {
                result.push(self.constants.expression(&p)?);
            }
            Ok(result)
        })();
        match found {
            Ok(poles) => Ok(Some(poles)),
            Err(err) if failure(&err) => Ok(Some(Vec::new())),
            Err(err) => Err(err),
        }
    }

    fn cosine_parts(&self, g: &Basic, t: &Basic, points: &[Basic]) -> PolyResult<Option<CosineParts>> {
        let key: PartsKey = PartsKey {
            g: g.clone(),
            t: t.clone(),
            points: points.to_vec(),
        };
        let known: Option<Option<CosineParts>> = self.parts.borrow().get(&key).cloned();
        if let Some(found) = known {
            return Ok(found);
        }
        let found: Option<CosineParts> = match self.cosine_parts_(g, t, points) {
            Ok(found) => found,
            Err(err) if failure(&err) => {
                self.failed.set(true);
                None
            }
            Err(err) => return Err(err),
        };
        self.parts.borrow_mut().insert(key, found.clone());
        Ok(found)
    }
}

// ---------------------------------------------------------------------------
// Signs on an interval of one parameter

/// The answers of [`sign_on_interval`] besides the signs 1, -1 and 0
/// (`VARIES`).
pub const VARIES: i64 = 2;

/// The width below which the roots are refined (`_ROOT_WIDTH`).
fn root_width() -> Rat {
    Rat::from(Int::from(1)) / Rat::from(Int::from(10).pow(45))
}

/// The least modulus of a value which is not a zero (`_LEAST`).
const LEAST: f64 = 1e-25;

/// The working precision of the values (bits) (`_SIGN_PRECISION`).
const SIGN_PRECISION: usize = 240;

/// Whether an element is zero, and its critical polynomials.
struct Critical {
    zero: bool,
    polynomials: Vec<Vec<Rat>>,
}

fn critical_in<C: Constants>(field: &C, e: &Basic) -> PolyResult<Option<Critical>> {
    let Some(element) = field.element(e)? else {
        return Ok(None);
    };
    if field.domain().is_zero(&element) {
        return Ok(Some(Critical {
            zero: true,
            polynomials: Vec::new(),
        }));
    }
    Ok(field.critical(&element)?.map(|found| Critical {
        zero: false,
        polynomials: found,
    }))
}

/// The field `base` with the square root `(symbol, square)` adjoined,
/// `None` when the square is not an element of `base`.
fn adjoin<C: Constants>(base: C, radical: &(Basic, Basic)) -> PolyResult<Option<RadicalConstants<C>>> {
    let (symbol, square) = radical;
    let Some(below) = base.element(square)? else {
        return Ok(None);
    };
    Ok(Some(RadicalConstants::new(base, symbol, below)?))
}

/// The field `base` with all the square roots `radicals` adjoined in turn,
/// `None` when a square is not an element of the field below it.
fn tower<C: Constants>(base: C, radicals: &[(Basic, Basic)]) -> PolyResult<Option<TowerConstants<C>>> {
    let mut field: TowerConstants<C> = TowerConstants::base(base);
    for radical in radicals {
        let Some(above) = adjoin(field, radical)? else {
            return Ok(None);
        };
        field = TowerConstants::radical(above);
    }
    Ok(Some(field))
}

/// Whether `e` is zero in the field `base` with the square roots `radicals`
/// adjoined in turn, and its critical polynomials
/// ([`Constants::critical`]); `None` when it is not an element or the
/// field does not give them (`_critical_of`).
fn critical_of<C: Constants>(base: C, radicals: &[(Basic, Basic)], e: &Basic) -> PolyResult<Option<Critical>> {
    if radicals.len() > 2 {
        return match tower(base, radicals)? {
            None => Ok(None),
            Some(field) => critical_in(&field, e),
        };
    }
    let Some((first, rest)) = radicals.split_first() else {
        return critical_in(&base, e);
    };
    let Some(one) = adjoin(base, first)? else {
        return Ok(None);
    };
    let Some(second) = rest.first() else {
        return critical_in(&one, e);
    };
    let Some(two) = adjoin(one, second)? else {
        return Ok(None);
    };
    critical_in(&two, e)
}

/// The value of `e` at the value `point` of the parameter, the radicals the
/// positive square roots; `None` when it is not a real number (a negative
/// square, a pole) or cannot be evaluated (`_value_at`).
fn value_at(
    e: &Basic,
    parameter: &Basic,
    point: &Rat,
    radicals: &[(Basic, Basic)],
    precision: usize,
) -> PolyResult<Option<f64>> {
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    rule.insert(parameter.clone(), rational(point));
    for (symbol, square) in radicals {
        let at_point: Basic = replaced(square, &rule)?;
        let Some(at) = numeric_value(&at_point, precision) else {
            return Ok(None);
        };
        let (re, im) = parts(&at);
        // (not `> LEAST` also for a value which is not a number)
        if im.to_f64().value().abs() > LEAST
            || re.to_f64().value().partial_cmp(&LEAST) != Some(std::cmp::Ordering::Greater)
        {
            return Ok(None);
        }
        rule.insert(
            symbol.clone(),
            pw(&at_point, &Basic::from_rational(crate::numbers::rat(1, 2)))?,
        );
    }
    let value = match replaced(e, &rule) {
        Ok(found) => numeric_value(&found, precision),
        Err(PolyError::ZeroDivision(_) | PolyError::Value(_) | PolyError::Arithmetic(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(value) = value else { return Ok(None) };
    let (re, im) = parts(&value);
    if im.to_f64().value().abs() > LEAST {
        return Ok(None);
    }
    let real: f64 = re.to_f64().value();
    Ok(if real.is_finite() { Some(real) } else { None })
}

/// The real root of the irreducible `factor` isolated by `(a, b)` (a point
/// for a rational root) as an expression: by its index among the real
/// roots of the factor (`_root_expression`).
fn root_expression(factor: &[Rat], a: &Rat, b: &Rat) -> R {
    if a == b {
        return Ok(rational(a));
    }
    let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
    let n: usize = factor.len() - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in factor.iter().enumerate() {
        if !c.is_zero() {
            terms.push(m2(&rational(c), &pwi(&x, (n - i) as i64)?)?);
        }
    }
    let polynomial: Basic = add_all(&terms)?;
    let index: i64 = dup_count_real_roots(factor, None, Some(a));
    crate::polys::cad::indexedroot::indexed_root(&polynomial, &x, index.max(0) as usize)
}

/// A real root inside an interval: an isolating interval and its
/// irreducible factor.
struct InsideRoot {
    a: Rat,
    b: Rat,
    factor: Vec<Rat>,
}

/// The real roots of the `polynomials` in the open interval `(lower,
/// upper)`, in increasing order: each with an isolating interval of a width
/// below the root width (a point for a rational root) and its irreducible
/// factor, with which it is refined (the product of the polynomials has a
/// large degree, its irreducible factors small ones) (`_roots_inside`).
fn roots_inside(
    polynomials: &[Vec<Rat>],
    lower: Option<&Rat>,
    upper: Option<&Rat>,
) -> PolyResult<Option<Vec<InsideRoot>>> {
    let mut factors: Vec<Vec<Rat>> = Vec::new();
    for polynomial in polynomials {
        if dup_degree(polynomial) >= 1 {
            for (factor, _multiplicity) in dup_qq_factor(polynomial, &QQ)?.1 {
                if !factors.contains(&factor) {
                    factors.push(factor);
                }
            }
        }
    }
    let mut found: Vec<InsideRoot> = Vec::new();
    for factor in factors {
        if dup_degree(&factor) == 1 {
            let root: Rat = -factor[1].clone() / factor[0].clone();
            if lower.map_or(true, |l| *l < root) && upper.map_or(true, |u| root < *u) {
                found.push(InsideRoot {
                    a: root.clone(),
                    b: root,
                    factor,
                });
            }
            continue;
        }
        // (no rational root: the ends are none)
        for (a0, b0) in dup_isolate_real_roots_sqf(&factor, None) {
            let (mut a, mut b) = (a0, b0);
            while a != b && (lower.is_some_and(|l| a < *l && *l < b) || upper.is_some_and(|u| a < *u && *u < b)) {
                let width: Rat = (b.clone() - a.clone()) / Rat::from(Int::from(2));
                (a, b) = dup_refine_real_root(&factor, a, b, &width);
            }
            if upper.is_some_and(|u| a >= *u) || lower.is_some_and(|l| b <= *l) {
                continue;
            }
            (a, b) = dup_refine_real_root(&factor, a, b, &root_width());
            found.push(InsideRoot {
                a,
                b,
                factor: factor.clone(),
            });
        }
    }
    found.sort_by(|x, y| x.a.cmp(&y.a));
    for pair in found.windows(2) {
        if pair[0].b >= pair[1].a {
            return Ok(None);
        }
    }
    Ok(Some(found))
}

/// The key of the signs found: the function, the parameter, the interval
/// and the radicals.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SignKey {
    e: Basic,
    parameter: Basic,
    lower: Option<Rat>,
    upper: Option<Rat>,
    squares: Vec<(Basic, Basic)>,
}

/// A sign found and the points left out.
#[derive(Debug, Clone)]
struct FoundSign {
    sign: Option<i64>,
    left_out: Vec<Basic>,
}

thread_local! {
    /// the signs found (`_SIGNS`)
    static SIGNS: RefCell<HashMap<SignKey, FoundSign>> = RefCell::new(HashMap::new());
}

/// The sign of `e` on the open interval `(lower, upper)` of the real
/// `parameter` (`None` for an end at infinity): `1` or `-1` when `e` is
/// positive or negative on all of it, `0` when it is zero, [`VARIES`] when
/// it takes both signs, and `None` when this function does not tell. `e` is
/// a rational function with rational coefficients of the parameter and of
/// the symbols of `squares`, `(A, N)` for `A = sqrt(N)` with `N` a function
/// of the parameter and of the symbols before it, positive on the interval
/// (`None` otherwise).
///
/// The function is an element of the field `QQ(r)[A_1, ...]`, where it
/// vanishes only at a real root of its norm `u**2 - v**2 N` (for `u + v
/// A`), is defined off the poles of `u` and `v`, and the radical is real
/// off the roots of `N`: between two consecutive real roots of these
/// polynomials the sign is constant, the one at a rational point in between
/// [1]. At a root inside the interval (isolated by Descartes' rule,
/// refined) the function is evaluated: it must be defined and away from
/// zero there for a sign to be claimed. With a list `exceptional` the sign
/// is claimed off the roots where it is not, which are appended to the list
/// (as rational numbers, radicals or indexed roots) (`sign_on_interval`).
///
/// 1. S. Basu, R. Pollack, M.-F. Roy, *Algorithms in Real Algebraic
///    Geometry*, 2nd ed., Springer, 2006, Section 2.2 (real root counting)
///    and Chapter 10 (isolation of the real roots).
pub fn sign_on_interval(
    e: &Basic,
    parameter: &Basic,
    lower: Option<&Rat>,
    upper: Option<&Rat>,
    squares: &[(Basic, Basic)],
    exceptional: Option<&mut Vec<Basic>>,
) -> PolyResult<Option<i64>> {
    if let (Some(l), Some(u)) = (lower, upper) {
        if l >= u {
            return Ok(None);
        }
    }
    let key: SignKey = SignKey {
        e: e.clone(),
        parameter: parameter.clone(),
        lower: lower.cloned(),
        upper: upper.cloned(),
        squares: squares.to_vec(),
    };
    let known: Option<FoundSign> = SIGNS.with(|signs| signs.borrow().get(&key).cloned());
    let found: FoundSign = match known {
        Some(found) => found,
        None => {
            let mut points: Vec<Basic> = Vec::new();
            let sign: Option<i64> = sign_on_interval_(e, parameter, lower, upper, squares, &mut points)?;
            let found: FoundSign = FoundSign { sign, left_out: points };
            SIGNS.with(|signs| {
                let mut signs = signs.borrow_mut();
                if signs.len() > 512 {
                    signs.clear();
                }
                signs.insert(key, found.clone());
            });
            found
        }
    };
    if !found.left_out.is_empty() {
        let Some(exceptional) = exceptional else {
            return Ok(None);
        };
        exceptional.extend(found.left_out.iter().cloned());
    }
    Ok(found.sign)
}

/// [`sign_on_interval`], computed: the sign off the points appended to
/// `exceptional` (`_sign_on_interval`).
fn sign_on_interval_(
    e: &Basic,
    parameter: &Basic,
    lower: Option<&Rat>,
    upper: Option<&Rat>,
    squares: &[(Basic, Basic)],
    exceptional: &mut Vec<Basic>,
) -> PolyResult<Option<i64>> {
    let found = match critical_of(FunctionConstants::new(RationalConstants::new(), parameter), squares, e) {
        Ok(found) => found,
        Err(err) if failure(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(found) = found else {
        return Ok(None);
    };
    if found.zero {
        return Ok(Some(0));
    }
    let Some(inside) = roots_inside(&found.polynomials, lower, upper)? else {
        return Ok(None);
    };
    // a point of every cell
    let mut marks: Vec<Option<Rat>> = vec![lower.cloned()];
    for root in &inside {
        marks.push(Some(root.a.clone()));
        marks.push(Some(root.b.clone()));
    }
    marks.push(upper.cloned());
    let mut signs: BTreeSet<i64> = BTreeSet::new();
    for i in (0..marks.len()).step_by(2) {
        let point: Rat = match (&marks[i], &marks[i + 1]) {
            (None, None) => Rat::ZERO,
            (None, Some(high)) => high.clone() - Rat::from(Int::from(1)),
            (Some(low), None) => low.clone() + Rat::from(Int::from(1)),
            (Some(low), Some(high)) => {
                if low >= high {
                    return Ok(None);
                }
                (low.clone() + high.clone()) / Rat::from(Int::from(2))
            }
        };
        let value: Option<f64> = value_at(e, parameter, &point, squares, SIGN_PRECISION)?;
        let Some(value) = value else { return Ok(None) };
        if value.abs() < LEAST {
            return Ok(None);
        }
        signs.insert(if value > 0.0 { 1 } else { -1 });
    }
    if signs.len() > 1 {
        return Ok(Some(VARIES));
    }
    // at the roots inside: defined and not zero
    exceptional.extend(undefined_at(e, parameter, squares, &inside)?);
    Ok(signs.into_iter().next())
}

/// The points among the isolated roots `inside` at which `e` vanishes or
/// is not defined (`_undefined_at`).
fn undefined_at(
    e: &Basic,
    parameter: &Basic,
    squares: &[(Basic, Basic)],
    inside: &[InsideRoot],
) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    // (the reduced form u + v A may have poles of u and v there which
    // cancel: the value next to the root is that of a difference of
    // large numbers, trusted when two working precisions agree on it)
    for root in inside {
        let middle: Rat = (root.a.clone() + root.b.clone()) / Rat::from(Int::from(2));
        let value: Option<f64> = value_at(e, parameter, &middle, squares, 4 * SIGN_PRECISION)?;
        let again: Option<f64> = value_at(e, parameter, &middle, squares, 8 * SIGN_PRECISION)?;
        let trusted: bool = match (value, again) {
            (Some(value), Some(again)) => {
                !(value.abs() < LEAST || value.abs() > 1.0 / LEAST || (value - again).abs() > 1e-9 * value.abs())
            }
            _ => false,
        };
        if !trusted {
            found.push(root_expression(&root.factor, &root.a, &root.b)?);
        }
    }
    Ok(found)
}

/// The points of the open interval `(lower, upper)` at which `e` (as in
/// [`sign_on_interval`], with the same parameters) vanishes or is not
/// defined; `None` when they are not found, or `e` is zero everywhere
/// (`zeros_on_interval`).
pub fn zeros_on_interval(
    e: &Basic,
    parameter: &Basic,
    lower: Option<&Rat>,
    upper: Option<&Rat>,
    squares: &[(Basic, Basic)],
) -> PolyResult<Option<Vec<Basic>>> {
    if let (Some(l), Some(u)) = (lower, upper) {
        if l >= u {
            return Ok(None);
        }
    }
    let found = match critical_of(FunctionConstants::new(RationalConstants::new(), parameter), squares, e) {
        Ok(found) => found,
        Err(err) if failure(&err) => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(found) = found.filter(|found| !found.zero) else {
        return Ok(None);
    };
    let Some(inside) = roots_inside(&found.polynomials, lower, upper)? else {
        return Ok(None);
    };
    Ok(Some(undefined_at(e, parameter, squares, &inside)?))
}

// ---------------------------------------------------------------------------
// Signs on an interval with algebraic ends, and where they change
// (integration round 32, task EL: the regions of a parameter)

/// An end of an open interval of the parameter: a real algebraic number,
/// `None` at infinity (`Bound`).
pub type Bound = Option<Algebraic>;

/// `f` with integer coefficients, primitive, the leading one positive (a
/// minimal polynomial of [`Algebraic`] when `f` is irreducible)
/// (`_integer_polynomial`).
fn integer_polynomial(f: &[Rat]) -> Vec<Int> {
    let mut denominator: Int = Int::from(1);
    for c in f {
        denominator = crate::numbers::lcm(&denominator, &denom(c));
    }
    let integers: Vec<Int> = f.iter().map(|c| numer(c) * (&denominator / denom(c))).collect();
    let mut content: Int = Int::ZERO;
    for n in &integers {
        content = crate::numbers::gcd(&content, n);
    }
    if content == Int::ZERO {
        return integers;
    }
    if integers[0] < Int::ZERO {
        content = -content;
    }
    integers.iter().map(|n| n / &content).collect()
}

/// The distinct real numbers in increasing order (`_increasing`).
pub fn increasing(values: &[Algebraic]) -> PolyResult<Vec<Algebraic>> {
    let mut result: Vec<Algebraic> = Vec::new();
    'values: for value in values {
        let mut position: usize = 0;
        for other in &result {
            match value.compare(other)? {
                0 => continue 'values,
                order if order > 0 => position += 1,
                _ => {}
            }
        }
        result.insert(position, value.clone());
    }
    Ok(result)
}

/// Whether `lower < point < upper`.
pub fn is_between(point: &Algebraic, lower: &Bound, upper: &Bound) -> PolyResult<bool> {
    if let Some(l) = lower {
        if l.compare(point)? >= 0 {
            return Ok(false);
        }
    }
    if let Some(u) = upper {
        if point.compare(u)? >= 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The distinct real roots of the `polynomials` (rational coefficients,
/// highest degree first) in the open interval `(lower, upper)`, in
/// increasing order, as exact real algebraic numbers (an irreducible factor
/// and an isolating interval each) (`real_roots_between`).
pub fn real_roots_between(polynomials: &[Vec<Rat>], lower: &Bound, upper: &Bound) -> PolyResult<Vec<Algebraic>> {
    let mut found: Vec<Algebraic> = Vec::new();
    let mut seen: HashSet<Vec<Int>> = HashSet::new();
    for polynomial in polynomials {
        if dup_degree(polynomial) < 1 {
            continue;
        }
        for (factor, _multiplicity) in dup_qq_factor(polynomial, &QQ)?.1 {
            let integers: Vec<Int> = integer_polynomial(&factor);
            if !seen.insert(integers.clone()) {
                continue;
            }
            let mut roots: Vec<Algebraic> = Vec::new();
            if integers.len() == 2 {
                roots.push(Algebraic::from_rational(&crate::numbers::rat_from_parts(
                    -&integers[1],
                    integers[0].clone(),
                )));
            } else {
                let coefficients: Vec<Rat> = integers.iter().map(|c| Rat::from(c.clone())).collect();
                for interval in dup_isolate_real_roots_sqf(&coefficients, None) {
                    roots.push(Algebraic::real(integers.clone(), interval));
                }
            }
            for root in roots {
                if is_between(&root, lower, upper)? {
                    found.push(root);
                }
            }
        }
    }
    increasing(&found)
}

fn floor(q: &Rat) -> Int {
    crate::numbers::div_floor(&numer(q), &denom(q))
}

/// The rational number with the least denominator in the open interval `(p,
/// q)`, `p < q`, the one of least modulus among them (by continued fractions)
/// (`_simplest_between`).
fn simplest_between(p: &Rat, q: &Rat) -> Rat {
    if *p < Rat::ZERO && Rat::ZERO < *q {
        return Rat::ZERO;
    }
    if *q <= Rat::ZERO {
        return -simplest_between(&-q, &-p);
    }
    let one: Rat = Rat::from(Int::from(1));
    let n: Rat = Rat::from(floor(p));
    if &n + &one < *q {
        return &n + &one;
    }
    if *p == n {
        return &n + &one / Rat::from(floor(&(&one / (q - &n))) + Int::from(1));
    }
    &n + &one / simplest_between(&(&one / (q - &n)), &(&one / (p - &n)))
}

/// A simple rational number inside the open interval `(lower, upper)` (not
/// empty), away from its ends: in the middle third of a bounded interval, at a
/// distance of one at least from the end of an unbounded one, `0` when it can
/// be (`rational_between`).
pub fn rational_between(lower: &Bound, upper: &Bound) -> PolyResult<Rat> {
    let one: Int = Int::from(1);
    match (lower, upper) {
        (None, None) => Ok(Rat::ZERO),
        (None, Some(upper)) => {
            let (low, _) = upper.real_interval()?;
            Ok(Rat::from(std::cmp::min(Int::ZERO, floor(&low) - one)))
        }
        (Some(lower), None) => {
            let (_, high) = lower.real_interval()?;
            Ok(Rat::from(std::cmp::max(Int::ZERO, floor(&high) + one)))
        }
        (Some(lower), Some(upper)) => loop {
            crate::timeout::check()?;
            let (_, below) = lower.real_interval()?;
            let (above, _) = upper.real_interval()?;
            if below < above {
                let third: Rat = (&above - &below) / Rat::from(Int::from(3));
                return Ok(simplest_between(&(&below + &third), &(&above - &third)));
            }
            lower.refine_real()?;
            upper.refine_real()?;
        },
    }
}

/// Whether `e` is defined and not zero at the real algebraic `root` of the
/// parameter: evaluated there (a rational root) or next to it, at two working
/// precisions which must agree (as [`undefined_at`]) (`_defined_at`).
fn defined_at(e: &Basic, parameter: &Basic, root: &Algebraic, squares: &[(Basic, Basic)]) -> PolyResult<bool> {
    let (low, high, _, _) = root.enclosure(&root_width())?;
    let point: Rat = (low + high) / Rat::from(Int::from(2));
    let value: Option<f64> = value_at(e, parameter, &point, squares, 4 * SIGN_PRECISION)?;
    let again: Option<f64> = value_at(e, parameter, &point, squares, 8 * SIGN_PRECISION)?;
    Ok(match (value, again) {
        (Some(value), Some(again)) => {
            !(value.abs() < LEAST || value.abs() > 1.0 / LEAST || (value - again).abs() > 1e-9 * value.abs())
        }
        _ => false,
    })
}

/// A sign on an interval of the parameter and the points where it changes
/// (the answer of [`region_sign`]).
#[derive(Debug, Clone)]
pub struct RegionSign {
    pub sign: Option<i64>,
    pub points: Vec<Algebraic>,
}

impl RegionSign {
    fn undecided() -> RegionSign {
        RegionSign {
            sign: None,
            points: Vec::new(),
        }
    }
}

/// The key of the signs of [`region_sign`]: the function, the parameter, the
/// radicals and the minimal polynomials of the ends (the ends themselves are
/// compared by [`same_bound`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RegionKey {
    e: Basic,
    parameter: Basic,
    lower: Option<Vec<Int>>,
    upper: Option<Vec<Int>>,
    squares: Vec<(Basic, Basic)>,
}

/// A known answer of [`region_sign`] with the ends of its interval.
struct KnownRegion {
    lower: Bound,
    upper: Bound,
    found: RegionSign,
}

thread_local! {
    /// The answers of [`region_sign`] (`_REGION_SIGNS`).
    static REGION_SIGNS: RefCell<HashMap<RegionKey, Vec<KnownRegion>>> = RefCell::new(HashMap::new());
}

/// Whether two ends are equal.
fn same_bound(a: &Bound, b: &Bound) -> PolyResult<bool> {
    match (a, b) {
        (None, None) => Ok(true),
        (Some(a), Some(b)) => a.equals(b),
        _ => Ok(false),
    }
}

/// The sign of `e` on the open interval `(lower, upper)` of the real
/// `parameter`, whose ends are real algebraic numbers, and the points of the
/// interval where it changes: the sign `1`, `-1` or `0` (zero everywhere) off
/// the points, or [`VARIES`], and the points (exact real algebraic numbers, in
/// increasing order) at which `e` vanishes, is not defined, or takes different
/// signs on the two sides; `None` without points when this function does not
/// tell. `e` and `squares` are as for [`sign_on_interval`], whose method this
/// is: the sign is constant between consecutive real roots of the critical
/// polynomials of `e` and is read at a rational point there; at a root it is
/// evaluated (next to it, at two precisions, for an irrational one)
/// (`region_sign`).
pub fn region_sign(
    e: &Basic,
    parameter: &Basic,
    lower: &Bound,
    upper: &Bound,
    squares: &[(Basic, Basic)],
) -> PolyResult<RegionSign> {
    let key: RegionKey = RegionKey {
        e: e.clone(),
        parameter: parameter.clone(),
        lower: lower.as_ref().map(Algebraic::minpoly),
        upper: upper.as_ref().map(Algebraic::minpoly),
        squares: squares.to_vec(),
    };
    let known: Option<RegionSign> = REGION_SIGNS.with(|signs| -> PolyResult<Option<RegionSign>> {
        for known in signs.borrow().get(&key).into_iter().flatten() {
            if same_bound(&known.lower, lower)? && same_bound(&known.upper, upper)? {
                return Ok(Some(known.found.clone()));
            }
        }
        Ok(None)
    })?;
    if let Some(found) = known {
        return Ok(found);
    }
    let found: RegionSign = region_sign_(e, parameter, lower, upper, squares)?;
    REGION_SIGNS.with(|signs| {
        let mut signs = signs.borrow_mut();
        if signs.len() > 512 {
            signs.clear();
        }
        signs.entry(key).or_default().push(KnownRegion {
            lower: lower.clone(),
            upper: upper.clone(),
            found: found.clone(),
        });
    });
    Ok(found)
}

/// [`region_sign`], computed (`_region_sign`).
fn region_sign_(
    e: &Basic,
    parameter: &Basic,
    lower: &Bound,
    upper: &Bound,
    squares: &[(Basic, Basic)],
) -> PolyResult<RegionSign> {
    if let (Some(l), Some(u)) = (lower, upper) {
        if l.compare(u)? >= 0 {
            return Ok(RegionSign::undecided());
        }
    }
    let found = match critical_of(FunctionConstants::new(RationalConstants::new(), parameter), squares, e) {
        Ok(found) => found,
        Err(err) if failure(&err) => return Ok(RegionSign::undecided()),
        Err(err) => return Err(err),
    };
    let Some(found) = found else {
        return Ok(RegionSign::undecided());
    };
    if found.zero {
        return Ok(RegionSign {
            sign: Some(0),
            points: Vec::new(),
        });
    }
    let roots: Vec<Algebraic> = match real_roots_between(&found.polynomials, lower, upper) {
        Ok(roots) => roots,
        Err(err) if failure(&err) => return Ok(RegionSign::undecided()),
        Err(err) => return Err(err),
    };
    let mut marks: Vec<Bound> = vec![lower.clone()];
    marks.extend(roots.iter().cloned().map(Some));
    marks.push(upper.clone());
    let mut signs: Vec<i64> = Vec::new();
    for ends in marks.windows(2) {
        let point: Rat = rational_between(&ends[0], &ends[1])?;
        let value: Option<f64> = value_at(e, parameter, &point, squares, SIGN_PRECISION)?;
        let Some(value) = value.filter(|v| v.abs() >= LEAST) else {
            return Ok(RegionSign::undecided());
        };
        signs.push(if value > 0.0 { 1 } else { -1 });
    }
    let mut points: Vec<Algebraic> = Vec::new();
    for (i, root) in roots.iter().enumerate() {
        if signs[i] != signs[i + 1] || !defined_at(e, parameter, root, squares)? {
            points.push(root.clone());
        }
    }
    let constant: bool = signs.iter().all(|sign| *sign == signs[0]);
    Ok(RegionSign {
        sign: Some(if constant { signs[0] } else { VARIES }),
        points,
    })
}

// ---------------------------------------------------------------------------
// The choice of the field

/// The constants of `e` which are not rational numbers, symbols, sums,
/// products or integer powers (in the order met) (`_constants_of`).
fn constants_of(e: &Basic, variables: &[Basic], found: &mut Vec<Basic>) -> PolyResult<()> {
    if e.is_rational_class() || e.is_symbol() {
        return Ok(());
    }
    if e.is_add() || e.is_mul() {
        for a in e.args() {
            constants_of(a, variables, found)?;
        }
        return Ok(());
    }
    if e.is_pow() && e.args()[1].is_integer_value() {
        return constants_of(&e.args()[0], variables, found);
    }
    let symbols: BTreeSet<Basic> = e.free_symbols();
    if variables.iter().any(|v| symbols.contains(v)) {
        return Ok(());
    }
    if e.is_pow() {
        if let Some(r) = e.args()[1].as_rational() {
            if numer(r) != Int::from(1) && free(&e.args()[0]).is_empty() {
                let root: Basic = pw(
                    &e.args()[0],
                    &Basic::from_rational(Rat::from(Int::from(1)) / Rat::from(denom(r))),
                )?;
                return constants_of(&root, variables, found);
            }
        }
    }
    if !found.contains(e) {
        found.push(e.clone());
    }
    Ok(())
}

/// What [`constant_field`] reads in its arguments to choose the field: the
/// symbols of the expressions and of the squares, and the other constants
/// in the order met (`constant_signature`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConstantSignature {
    pub symbols: BTreeSet<Basic>,
    pub constants: Vec<Basic>,
}

/// What [`constant_field`] reads in its arguments to choose the field: the
/// symbols of the expressions and of the squares, and the other constants
/// in the order met. Expressions with the same signature (and the same
/// squares) have the same field (`constant_signature`).
pub fn constant_signature(
    exprs: &[Basic],
    variables: &[Basic],
    squares: &[(Basic, Basic)],
) -> PolyResult<ConstantSignature> {
    let mut scanned: Vec<Basic> = exprs.to_vec();
    scanned.extend(squares.iter().map(|(_, square)| square.clone()));
    let mut found: Vec<Basic> = Vec::new();
    let mut symbols: BTreeSet<Basic> = BTreeSet::new();
    for e in &scanned {
        constants_of(e, variables, &mut found)?;
        symbols.extend(free(e));
    }
    Ok(ConstantSignature {
        symbols,
        constants: found,
    })
}

/// The field `base` with the square roots `radicals` adjoined in turn
/// (`None` when a square is not an element of the field below it)
/// (`_with_radicals`).
fn with_radicals<C: Constants + 'static>(
    base: C,
    radicals: &[(Basic, Basic)],
    s: &Basic,
) -> PolyResult<Option<Box<dyn Fractions>>> {
    if radicals.len() > 2 {
        return Ok(match tower(base, radicals)? {
            None => None,
            Some(field) => Some(Box::new(TypedFractions::new(field, s))),
        });
    }
    let Some((first, rest)) = radicals.split_first() else {
        return Ok(Some(Box::new(TypedFractions::new(base, s))));
    };
    let Some(one) = adjoin(base, first)? else {
        return Ok(None);
    };
    let Some(second) = rest.first() else {
        return Ok(Some(Box::new(TypedFractions::new(one, s))));
    };
    let Some(two) = adjoin(one, second)? else {
        return Ok(None);
    };
    Ok(Some(Box::new(TypedFractions::new(two, s))))
}

/// A symbol standing for a root of a monic irreducible polynomial with
/// rational coefficients (dense, highest degree first): the real root of
/// an irreducible numeric cubic.
#[derive(Debug, Clone)]
pub struct AlgebraicRoot {
    pub symbol: Basic,
    pub minimal: Vec<Rat>,
}

/// The field of the constants of the expressions `exprs` (rational
/// functions of the `variables`, the last of which is the variable `s` of
/// the partial fractions): the rational numbers, a number field for the
/// radicals of rational numbers and `I`, the rational functions of one
/// parameter over these, the rational functions of several symbols (the
/// constants independent symbols) otherwise; on top of it the square roots
/// of `squares`, `(A, N)` for symbols `A` of the expressions standing for
/// `sqrt(N)` with `N` in the field. `algebraic` is a symbol standing for a
/// root of a monic irreducible polynomial with rational coefficients: when
/// it is the only symbol and there is no other constant, the field is the
/// number field of that root. Over several parameters the radicals are
/// independent symbols unless `reduced` (then the field is `K(A_1)...(A_k)`
/// with `A_i**2 = N_i` over the rational functions of the parameters, in which
/// an element which is zero is seen to be: the maps of
/// [`crate::integrals::elliptic_indefinite`] compare constants read at two
/// points) (`constant_field`).
pub fn constant_field(
    exprs: &[Basic],
    variables: &[Basic],
    squares: &[(Basic, Basic)],
    algebraic: Option<&AlgebraicRoot>,
    reduced: bool,
) -> PolyResult<Box<dyn Fractions>> {
    let s: &Basic = variables.last().expect("a variable");
    let mut scanned: Vec<Basic> = exprs.to_vec();
    scanned.extend(squares.iter().map(|(_, square)| square.clone()));
    let mut found: Vec<Basic> = Vec::new();
    let mut symbols: BTreeSet<Basic> = BTreeSet::new();
    for e in &scanned {
        constants_of(e, variables, &mut found)?;
        symbols.extend(free(e));
    }
    let mut adjoined: Vec<(Basic, Basic)> = squares
        .iter()
        .filter(|(symbol, _)| symbols.contains(symbol))
        .cloned()
        .collect();
    let hidden: Vec<Basic> = adjoined
        .iter()
        .map(|(symbol, _)| symbol.clone())
        .chain(variables.iter().cloned())
        .collect();
    let mut parameters: Vec<Basic> = symbols
        .iter()
        .filter(|symbol| !hidden.contains(symbol))
        .cloned()
        .collect();
    parameters.sort_by_key(symbol_name);
    if parameters.len() > 1 && !reduced {
        // over several symbols the reduced forms modulo A**2 = N are the
        // larger ones (every inverse is rationalised): the radicals stay
        // symbols, as the parameters are
        parameters.extend(adjoined.iter().map(|(symbol, _)| symbol.clone()));
        parameters.sort_by_key(symbol_name);
        adjoined = Vec::new();
    }
    let atoms: Vec<Basic> = found;
    let number_field_: Option<Rc<NumberField>> =
        if !atoms.is_empty() && !atoms.iter().any(|atom| !free(atom).is_empty()) {
            number_field(&atoms)?
        } else {
            None
        };
    let result: Option<Box<dyn Fractions>> = match (algebraic, &number_field_) {
        (Some(root), _) if atoms.is_empty() && parameters.len() == 1 && parameters[0] == root.symbol => {
            with_radicals(RootConstants::new(&root.symbol, &root.minimal)?, &adjoined, s)?
        }
        _ if atoms.is_empty() && parameters.is_empty() => with_radicals(RationalConstants::new(), &adjoined, s)?,
        (_, Some(field)) if parameters.is_empty() => {
            with_radicals(AlgebraicConstants::new(Rc::clone(field)), &adjoined, s)?
        }
        (_, Some(field)) if parameters.len() == 1 => with_radicals(
            FunctionConstants::new(AlgebraicConstants::new(Rc::clone(field)), &parameters[0]),
            &adjoined,
            s,
        )?,
        _ => {
            let mut generators: Vec<Basic> = parameters.clone();
            generators.extend(atoms.iter().cloned());
            with_radicals(SymbolConstants::new(&generators), &adjoined, s)?
        }
    };
    if let Some(result) = result {
        return Ok(result);
    }
    // a square which is not an element of the field: the radicals are symbols too
    let mut every: Vec<Basic> = parameters;
    every.extend(adjoined.iter().map(|(symbol, _)| symbol.clone()));
    every.extend(atoms);
    Ok(Box::new(TypedFractions::new(SymbolConstants::new(&every), s)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(p: i64, d: i64) -> Rat {
        crate::numbers::rat(p, d)
    }

    #[test]
    fn simple_rational_numbers_inside_an_interval() {
        assert_eq!(simplest_between(&q(-1, 2), &q(1, 3)), q(0, 1));
        assert_eq!(simplest_between(&q(1, 3), &q(1, 2)), q(2, 5));
        assert_eq!(simplest_between(&q(-1, 2), &q(-1, 3)), q(-2, 5));
        assert_eq!(simplest_between(&q(2, 1), &q(9, 4)), q(11, 5));
        assert_eq!(simplest_between(&q(1, 1), &q(3, 1)), q(2, 1));
        let two: Algebraic = Algebraic::from_rational(&q(2, 1));
        assert_eq!(rational_between(&None, &None).unwrap(), q(0, 1));
        assert_eq!(rational_between(&Some(two.clone()), &None).unwrap(), q(3, 1));
        assert_eq!(rational_between(&None, &Some(two.neg())).unwrap(), q(-3, 1));
        let root: Algebraic = two.nth_root(2).unwrap();
        assert_eq!(rational_between(&Some(root), &Some(two)).unwrap(), q(7, 4));
    }

    #[test]
    fn the_real_roots_inside_an_interval() {
        // x**2 - 8 and x - 2 below 2*sqrt(2)
        let end: Algebraic = Algebraic::from_rational(&q(8, 1)).nth_root(2).unwrap();
        let polynomials: [Vec<Rat>; 2] = [vec![q(1, 1), q(0, 1), q(-8, 1)], vec![q(1, 1), q(-2, 1)]];
        let found = real_roots_between(&polynomials, &None, &Some(end)).unwrap();
        let shown: Vec<String> = found.iter().map(|v| v.repr().unwrap()).collect();
        assert_eq!(shown, ["Algebraic([1, 0, -8], -2.828427125)", "Algebraic([1, -2], 2)"]);
        assert_eq!(
            integer_polynomial(&[q(-1, 2), q(3, 4)]),
            vec![Int::from(2), Int::from(-3)]
        );
    }
}
