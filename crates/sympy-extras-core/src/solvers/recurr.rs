//! Port of `sympy_extras/solvers/recurr.py`: linear recurrences with
//! polynomial coefficients, their polynomial, hypergeometric (Petkovšek,
//! with van Hoeij's reduction to classes of singularities), d'Alembertian
//! (Abramov–Petkovšek) and Liouvillian (Hendriks–Singer) solutions, the
//! Gosper–Petkovšek form and the general solution of an equation written
//! with `y(n + i)`, whose right-hand side is a sum of hypergeometric or
//! d'Alembertian terms. The algorithms and the references are described in
//! the docstring of the Python module.
//!
//! The coefficients are dense polynomials in `n` over a field: `QQ`, the
//! rational functions `QQ(a, b, ...)` of the parameters, a number field
//! `QQ(alpha)`, or a simple algebraic extension of one of these. Python's
//! generic `_Field[T]`, whose element type nests one more list with every
//! adjoined root, is the one type [`Field`] here, whose elements
//! [`Elem`] carry their variant: the depth of the extensions is only known
//! at run time.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::evalf::{complex, numeric_value, parts, real_rat, Complex, Real};
use crate::core::expr::{polynomial_like, PolynomialKind};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::{Int, Rat};
use crate::polys::densearith::{
    dup_add, dup_div, dup_mul, dup_mul_ground, dup_neg, dup_pow, dup_quo, dup_quo_ground, dup_rem, dup_sub,
};
use crate::polys::densebasic::{dup_LC, dup_degree, dup_from_dict, dup_one, dup_strip};
use crate::polys::densetools::{dup_monic, dup_shift};
use crate::polys::domains::algebraicfield::{AlgebraicElement, AlgebraicField};
use crate::polys::domains::domain::{Domain, SparseRow};
use crate::polys::domains::rationalfield::{RationalField, QQ};
use crate::polys::domains::sparsefractionfield::{SparseFracElement, SparseFractionField};
use crate::polys::domains::sparsepolynomialring::SparsePolynomialRing;
use crate::polys::euclidtools::{dup_gcd, dup_invert, dup_lcm};
use crate::polys::polytools::Poly;
use crate::simplify::radsimp::{denom_of, numer_of};

type R = PolyResult<Basic>;

/// A solution with the first index from which it is defined (`_Solution`).
pub type Solution = (Basic, i64);

/// The names of the summation indices, by depth of the nested sums.
const INDEX_NAMES: [&str; 5] = ["k", "j", "i", "l", "m"];

/// The most isolated values of the parameters given cases of their own in the
/// solution of one recurrence (each characteristic root may meet each other
/// and the ratios of the right-hand side).
const MAX_POINTS: usize = 12;

/// The indices past the initial values at which the recurrence is run at a
/// point of its parameters, to find initial values which contradict it there.
const QUICK_RUN: i64 = 8;

/// The largest shift of the variable of a product looked for when the
/// quotients of products in the terms of a sum are cancelled.
const MAX_SHIFT: i64 = 4;

/// The most values before the index from which the closed form of a general
/// solution holds which are computed from the recurrence.
pub(crate) const MAX_HEAD: i64 = 40;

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
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn div(a: &Basic, b: &Basic) -> R {
    mul(&[a.clone(), pow(b, &int(-1))?])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn doit(e: &Basic) -> R {
    crate::core::function::doit(e)
}
fn symbol(name: &str) -> Basic {
    crate::core::symbol::Symbol::new(name, &[]).0
}
/// The variable of the polynomials handed to the native factorisation and
/// roots (`_X`).
fn rx() -> Basic {
    symbol("_rx")
}
pub(crate) fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
pub(crate) fn factors_of(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn integer_of(e: &Basic) -> Option<i64> {
    if !e.is_number_class() {
        return None;
    }
    let r: &Rat = e.as_rational()?;
    if !r.is_int() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
fn is_integer_node(e: &Basic) -> bool {
    matches!(e.head(), Head::Rational { value, .. } if value.is_int())
}
fn is_rational_node(e: &Basic) -> bool {
    matches!(e.head(), Head::Rational { .. })
}
/// A `NotImplementedError` of the Python algorithm, not a part of the core
/// which is not ported.
pub(crate) fn genuine_not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(NOT_PORTED_PREFIX))
}
fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}
fn has_function(e: &Basic, functions: &[Function]) -> bool {
    e.preorder()
        .iter()
        .any(|node| functions.iter().any(|f| node.is_function(*f)))
}
fn has_sum_or_product(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|node| matches!(node.head(), Head::Sum | Head::Product))
}
fn has_sum(e: &Basic) -> bool {
    e.preorder().iter().any(|node| matches!(node.head(), Head::Sum))
}
pub(crate) fn is_expr(b: &Basic) -> bool {
    !crate::core::logic::is_boolean(b)
        && !crate::sets::sets::is_set(b)
        && !matches!(b.head(), Head::Tuple | Head::ExprCondPair)
}

// ---------------------------------------------------------------------------
// the fields of coefficients

/// An element of a [`Field`].
#[derive(Clone, Debug, PartialEq)]
pub enum Elem {
    /// An element of `QQ`.
    Q(Rat),
    /// An element of a number field `QQ(alpha)`.
    A(AlgebraicElement),
    /// An element of `QQ(a, b, ...)`.
    P(SparseFracElement<RationalField>),
    /// An element of an extension: a polynomial in the root over the base.
    E(Vec<Elem>),
}

/// The simple algebraic extension `K[t]/(m(t))` of a field which is not
/// `QQ` (`_ExtensionDomain`): elements are dense polynomials in `t` over
/// `K` of degree below that of `m`.
#[derive(Debug)]
pub struct Extension {
    pub base: Field,
    pub minpoly: Vec<Elem>,
    pub degree: usize,
    pub alpha_expr: Basic,
    pub name: String,
}

/// A field of coefficients (`_Field` with its domain).
#[derive(Clone, Debug)]
pub enum Field {
    Rational,
    Number(AlgebraicField),
    Parametric(SparseFractionField<RationalField>),
    Extension(Arc<Extension>),
}

impl PartialEq for Field {
    fn eq(&self, other: &Field) -> bool {
        match (self, other) {
            (Field::Rational, Field::Rational) => true,
            (Field::Number(a), Field::Number(b)) => a == b,
            (Field::Parametric(a), Field::Parametric(b)) => a == b,
            // the extension domains compare by identity, as in Python
            (Field::Extension(a), Field::Extension(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

fn q(a: &Elem) -> &Rat {
    match a {
        Elem::Q(r) => r,
        _ => unreachable!("an element of QQ"),
    }
}
fn av(a: &Elem) -> &AlgebraicElement {
    match a {
        Elem::A(r) => r,
        _ => unreachable!("an element of a number field"),
    }
}
fn pv(a: &Elem) -> &SparseFracElement<RationalField> {
    match a {
        Elem::P(r) => r,
        _ => unreachable!("an element of a field of rational functions"),
    }
}
fn ev(a: &Elem) -> &Vec<Elem> {
    match a {
        Elem::E(r) => r,
        _ => unreachable!("an element of an algebraic extension"),
    }
}
fn qs(f: &[Elem]) -> Vec<Rat> {
    f.iter().map(|c| q(c).clone()).collect()
}

impl Extension {
    fn reduce(&self, a: &[Elem]) -> Vec<Elem> {
        let a: Vec<Elem> = dup_strip(a, &self.base);
        if dup_degree(&a) < self.degree as isize {
            return a;
        }
        dup_rem(&a, &self.minpoly, &self.base).expect("a monic modulus")
    }
    fn one(&self) -> Vec<Elem> {
        vec![self.base.one()]
    }
    fn lift(&self, c: Elem) -> Vec<Elem> {
        if self.base.is_zero(&c) {
            Vec::new()
        } else {
            vec![c]
        }
    }
    fn alpha(&self) -> Vec<Elem> {
        self.reduce(&[self.base.one(), self.base.zero()])
    }
    fn mul(&self, a: &[Elem], b: &[Elem]) -> Vec<Elem> {
        self.reduce(&dup_mul(a, b, &self.base))
    }
    fn invert(&self, a: &[Elem]) -> PolyResult<Vec<Elem>> {
        if a.is_empty() {
            return Err(PolyError::ZeroDivision("0 has no inverse".to_string()));
        }
        dup_invert(a, &self.minpoly, &self.base)
    }
    fn pow_signed(&self, a: &[Elem], k: i64) -> PolyResult<Vec<Elem>> {
        let base: Vec<Elem> = if k < 0 { self.invert(a)? } else { a.to_vec() };
        let mut result: Vec<Elem> = self.one();
        for _ in 0..k.unsigned_abs() {
            result = self.mul(&result, &base);
        }
        Ok(result)
    }
    fn to_expr(&self, a: &[Elem]) -> R {
        let top: usize = a.len().saturating_sub(1);
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in a.iter().enumerate() {
            if !self.base.is_zero(c) {
                terms.push(mul(&[
                    self.base.to_expr(c)?,
                    pow(&self.alpha_expr, &int((top - i) as i64))?,
                ])?);
            }
        }
        add(&terms)
    }
    /// An expression made of `alpha_expr` and elements of the base field
    /// by sums, products and integer powers.
    fn from_expr(&self, e: &Basic) -> PolyResult<Vec<Elem>> {
        if *e == self.alpha_expr {
            return Ok(self.alpha());
        }
        if e.is_add() {
            let mut total: Vec<Elem> = Vec::new();
            for a in e.args() {
                total = dup_add(&total, &self.from_expr(a)?, &self.base);
            }
            return Ok(total);
        }
        if e.has(&self.alpha_expr) {
            if e.is_pow() && is_integer_node(&e.args()[1]) {
                let base: Vec<Elem> = self.from_expr(&e.args()[0])?;
                let k: i64 =
                    integer_of(&e.args()[1]).ok_or_else(|| PolyError::Value("an exponent too large".to_string()))?;
                return self.pow_signed(&base, k);
            }
            let mut product: Vec<Elem> = self.one();
            for factor in factors_of(e) {
                if factor == *e {
                    return Err(PolyError::Value(format!("{} is not an element of {}", e, self.name)));
                }
                product = self.mul(&product, &self.from_expr(&factor)?);
            }
            return Ok(product);
        }
        Ok(self.lift(self.base.from_expr(e)?))
    }
}

impl Domain for Field {
    type Elem = Elem;

    fn name(&self) -> String {
        match self {
            Field::Rational => QQ.name(),
            Field::Number(k) => k.name(),
            Field::Parametric(k) => k.name(),
            Field::Extension(x) => x.name.clone(),
        }
    }
    fn is_field(&self) -> bool {
        true
    }
    fn is_ordered(&self) -> bool {
        match self {
            Field::Rational => true,
            Field::Number(k) => k.is_ordered(),
            Field::Parametric(k) => k.is_ordered(),
            Field::Extension(_) => false,
        }
    }
    fn characteristic(&self) -> Int {
        Int::ZERO
    }
    fn zero(&self) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.zero()),
            Field::Number(k) => Elem::A(k.zero()),
            Field::Parametric(k) => Elem::P(k.zero()),
            Field::Extension(_) => Elem::E(Vec::new()),
        }
    }
    fn one(&self) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.one()),
            Field::Number(k) => Elem::A(k.one()),
            Field::Parametric(k) => Elem::P(k.one()),
            Field::Extension(x) => Elem::E(x.one()),
        }
    }
    fn to_expr(&self, a: &Elem) -> R {
        match self {
            Field::Rational => QQ.to_expr(q(a)),
            Field::Number(k) => k.to_expr(av(a)),
            Field::Parametric(k) => k.to_expr(pv(a)),
            Field::Extension(x) => x.to_expr(ev(a)),
        }
    }
    fn from_expr(&self, e: &Basic) -> PolyResult<Elem> {
        Ok(match self {
            Field::Rational => Elem::Q(QQ.from_expr(e)?),
            Field::Number(k) => Elem::A(k.from_expr(e)?),
            Field::Parametric(k) => Elem::P(k.from_expr(e)?),
            Field::Extension(x) => Elem::E(x.from_expr(e)?),
        })
    }
    fn is_zero(&self, a: &Elem) -> bool {
        match self {
            Field::Rational => QQ.is_zero(q(a)),
            Field::Number(k) => k.is_zero(av(a)),
            Field::Parametric(k) => k.is_zero(pv(a)),
            Field::Extension(_) => ev(a).is_empty(),
        }
    }
    fn is_one(&self, a: &Elem) -> bool {
        match self {
            Field::Rational => QQ.is_one(q(a)),
            Field::Number(k) => k.is_one(av(a)),
            Field::Parametric(k) => k.is_one(pv(a)),
            Field::Extension(x) => {
                let a: &Vec<Elem> = ev(a);
                a.len() == 1 && x.base.is_one(&a[0])
            }
        }
    }
    fn is_negative(&self, a: &Elem) -> bool {
        match self {
            Field::Rational => QQ.is_negative(q(a)),
            Field::Number(k) => k.is_negative(av(a)),
            Field::Parametric(k) => k.is_negative(pv(a)),
            Field::Extension(_) => false,
        }
    }
    fn add(&self, a: &Elem, b: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.add(q(a), q(b))),
            Field::Number(k) => Elem::A(k.add(av(a), av(b))),
            Field::Parametric(k) => Elem::P(k.add(pv(a), pv(b))),
            Field::Extension(x) => Elem::E(dup_add(ev(a), ev(b), &x.base)),
        }
    }
    fn sub(&self, a: &Elem, b: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.sub(q(a), q(b))),
            Field::Number(k) => Elem::A(k.sub(av(a), av(b))),
            Field::Parametric(k) => Elem::P(k.sub(pv(a), pv(b))),
            Field::Extension(x) => Elem::E(dup_sub(ev(a), ev(b), &x.base)),
        }
    }
    fn neg(&self, a: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.neg(q(a))),
            Field::Number(k) => Elem::A(k.neg(av(a))),
            Field::Parametric(k) => Elem::P(k.neg(pv(a))),
            Field::Extension(x) => Elem::E(dup_neg(ev(a), &x.base)),
        }
    }
    fn mul(&self, a: &Elem, b: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.mul(q(a), q(b))),
            Field::Number(k) => Elem::A(k.mul(av(a), av(b))),
            Field::Parametric(k) => Elem::P(k.mul(pv(a), pv(b))),
            Field::Extension(x) => Elem::E(x.mul(ev(a), ev(b))),
        }
    }
    fn pow(&self, a: &Elem, n: u64) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.pow(q(a), n)),
            Field::Number(k) => Elem::A(k.pow(av(a), n)),
            Field::Parametric(k) => Elem::P(k.pow(pv(a), n)),
            Field::Extension(x) => {
                let mut result: Vec<Elem> = x.one();
                for _ in 0..n {
                    result = x.mul(&result, ev(a));
                }
                Elem::E(result)
            }
        }
    }
    fn exquo(&self, a: &Elem, b: &Elem) -> PolyResult<Elem> {
        Ok(match self {
            Field::Rational => Elem::Q(QQ.exquo(q(a), q(b))?),
            Field::Number(k) => Elem::A(k.exquo(av(a), av(b))?),
            Field::Parametric(k) => Elem::P(k.exquo(pv(a), pv(b))?),
            Field::Extension(x) => Elem::E(x.mul(ev(a), &x.invert(ev(b))?)),
        })
    }
    fn quo(&self, a: &Elem, b: &Elem) -> PolyResult<Elem> {
        Ok(match self {
            Field::Rational => Elem::Q(QQ.quo(q(a), q(b))?),
            Field::Number(k) => Elem::A(k.quo(av(a), av(b))?),
            Field::Parametric(k) => Elem::P(k.quo(pv(a), pv(b))?),
            Field::Extension(x) => Elem::E(x.mul(ev(a), &x.invert(ev(b))?)),
        })
    }
    fn rem(&self, a: &Elem, b: &Elem) -> PolyResult<Elem> {
        Ok(match self {
            Field::Rational => Elem::Q(QQ.rem(q(a), q(b))?),
            Field::Number(k) => Elem::A(k.rem(av(a), av(b))?),
            Field::Parametric(k) => Elem::P(k.rem(pv(a), pv(b))?),
            Field::Extension(x) => {
                if ev(b).is_empty() {
                    return Err(PolyError::ZeroDivision(format!("division by zero in {}", x.name)));
                }
                Elem::E(Vec::new())
            }
        })
    }
    fn invert(&self, a: &Elem) -> PolyResult<Elem> {
        Ok(match self {
            Field::Rational => Elem::Q(QQ.invert(q(a))?),
            Field::Number(k) => Elem::A(k.invert(av(a))?),
            Field::Parametric(k) => Elem::P(k.invert(pv(a))?),
            Field::Extension(x) => Elem::E(x.invert(ev(a))?),
        })
    }
    fn gcd(&self, a: &Elem, b: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.gcd(q(a), q(b))),
            Field::Number(k) => Elem::A(k.gcd(av(a), av(b))),
            Field::Parametric(k) => Elem::P(k.gcd(pv(a), pv(b))),
            Field::Extension(x) => {
                if ev(a).is_empty() && ev(b).is_empty() {
                    Elem::E(Vec::new())
                } else {
                    Elem::E(x.one())
                }
            }
        }
    }
    fn lcm(&self, a: &Elem, b: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.lcm(q(a), q(b))),
            Field::Number(k) => Elem::A(k.lcm(av(a), av(b))),
            Field::Parametric(k) => Elem::P(k.lcm(pv(a), pv(b))),
            Field::Extension(x) => {
                if ev(a).is_empty() || ev(b).is_empty() {
                    Elem::E(Vec::new())
                } else {
                    Elem::E(x.one())
                }
            }
        }
    }
    fn gcdex(&self, a: &Elem, b: &Elem) -> PolyResult<(Elem, Elem, Elem)> {
        Ok(match self {
            Field::Rational => {
                let (s, t, h) = QQ.gcdex(q(a), q(b))?;
                (Elem::Q(s), Elem::Q(t), Elem::Q(h))
            }
            Field::Number(k) => {
                let (s, t, h) = k.gcdex(av(a), av(b))?;
                (Elem::A(s), Elem::A(t), Elem::A(h))
            }
            Field::Parametric(k) => {
                let (s, t, h) = k.gcdex(pv(a), pv(b))?;
                (Elem::P(s), Elem::P(t), Elem::P(h))
            }
            Field::Extension(x) => {
                let empty = || Elem::E(Vec::new());
                if !ev(a).is_empty() {
                    (Elem::E(x.invert(ev(a))?), empty(), Elem::E(x.one()))
                } else if !ev(b).is_empty() {
                    (empty(), Elem::E(x.invert(ev(b))?), Elem::E(x.one()))
                } else {
                    (empty(), empty(), empty())
                }
            }
        })
    }
    fn canonical_unit(&self, a: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.canonical_unit(q(a))),
            Field::Number(k) => Elem::A(k.canonical_unit(av(a))),
            Field::Parametric(k) => Elem::P(k.canonical_unit(pv(a))),
            Field::Extension(x) => {
                if ev(a).is_empty() {
                    Elem::E(x.one())
                } else {
                    Elem::E(x.invert(ev(a)).expect("a nonzero element"))
                }
            }
        }
    }
    fn sparse_echelon(&self, rows: &[SparseRow<Elem>]) -> Vec<SparseRow<Elem>> {
        match self {
            // QQ's fraction-free echelon form
            Field::Rational => {
                let converted: Vec<SparseRow<Rat>> = rows
                    .iter()
                    .map(|row| row.iter().map(|(j, c)| (*j, q(c).clone())).collect())
                    .collect();
                QQ.sparse_echelon(&converted)
                    .into_iter()
                    .map(|row| row.into_iter().map(|(j, c)| (j, Elem::Q(c))).collect())
                    .collect()
            }
            _ => self.try_sparse_echelon(rows).expect("a nonzero element of a field"),
        }
    }
    fn from_int(&self, n: i64) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.from_int(n)),
            Field::Number(k) => Elem::A(k.from_int(n)),
            Field::Parametric(k) => Elem::P(k.from_int(n)),
            Field::Extension(x) => Elem::E(x.lift(x.base.from_int(n))),
        }
    }
    fn from_integer(&self, n: &Int) -> Elem {
        match self {
            Field::Rational => Elem::Q(QQ.from_integer(n)),
            Field::Number(k) => Elem::A(k.from_integer(n)),
            Field::Parametric(k) => Elem::P(k.from_integer(n)),
            Field::Extension(x) => Elem::E(x.lift(x.base.from_integer(n))),
        }
    }
}

type Dense = Vec<Elem>;

// ---------------------------------------------------------------------------
// dense polynomials in n over a field

/// The coefficient of `n**j`.
fn coeff(f: &[Elem], j: i64, k: &Field) -> Elem {
    let i: i64 = f.len() as i64 - 1 - j;
    if 0 <= i && i < f.len() as i64 {
        f[i as usize].clone()
    } else {
        k.zero()
    }
}

/// `f(n + h)`.
fn shift(f: &[Elem], h: i64, k: &Field) -> Dense {
    if h == 0 || f.is_empty() {
        return f.to_vec();
    }
    dup_shift(f, &k.from_int(h), k)
}

/// `prod_{j = lo}^{hi - 1} p(n + j)`.
fn products(p: &[Elem], lo: i64, hi: i64, k: &Field) -> Dense {
    let mut result: Dense = dup_one(k);
    for j in lo..hi {
        result = dup_mul(&result, &shift(p, j, k), k);
    }
    result
}

fn monic(f: &[Elem], k: &Field) -> Dense {
    dup_monic(f, k).expect("monic over a field")
}

fn quo(f: &[Elem], g: &[Elem], k: &Field) -> Dense {
    dup_quo(f, g, k).expect("a division over a field")
}

/// The rational function `num/den` in lowest terms, `den` monic.
fn cancelled(num: &[Elem], den: &[Elem], k: &Field) -> (Dense, Dense) {
    if num.is_empty() {
        return (Vec::new(), dup_one(k));
    }
    let g: Dense = dup_gcd(num, den, k);
    let (num, den) = (quo(num, &g, k), quo(den, &g, k));
    let lead: Elem = dup_LC(&den, k);
    (
        dup_quo_ground(&num, &lead, k).expect("a nonzero leading coefficient"),
        monic(&den, k),
    )
}

/// `binomial(e, j)` as a polynomial in `e`.
fn binomial_polynomial(j: i64, k: &Field) -> Dense {
    let mut result: Dense = dup_one(k);
    for i in 0..j {
        let factor: Dense = if i != 0 {
            vec![k.one(), k.neg(&k.from_int(i))]
        } else {
            vec![k.one(), k.zero()]
        };
        result = dup_quo_ground(&dup_mul(&result, &factor, k), &k.from_int(i + 1), k).expect("a nonzero integer");
    }
    result
}

// ---------------------------------------------------------------------------
// the operations of the solvers on a field (`_Field`)

impl Field {
    /// An element as an element of the extensions of the field (`embed`).
    fn embed(&self, c: &Elem) -> Elem {
        match self {
            Field::Rational => Elem::A(if self.is_zero(c) {
                Vec::new()
            } else {
                vec![q(c).clone()]
            }),
            _ => Elem::E(if self.is_zero(c) { Vec::new() } else { vec![c.clone()] }),
        }
    }

    /// Rational polynomials whose common integer roots are the integer
    /// roots of `f` (`components`).
    fn components(&self, f: &[Elem]) -> PolyResult<Vec<Vec<Rat>>> {
        match self {
            Field::Rational => Ok(vec![qs(f)]),
            Field::Number(k) => {
                let m: usize = k.degree;
                let mut columns: Vec<Vec<Rat>> = vec![Vec::new(); m];
                for c in f {
                    let c: &Vec<Rat> = av(c);
                    let mut padded: Vec<Rat> = vec![Rat::ZERO; m - c.len()];
                    padded.extend(c.iter().cloned());
                    for j in 0..m {
                        columns[j].push(padded[j].clone());
                    }
                }
                Ok(columns.iter().map(|column| dup_strip(column, &QQ)).collect())
            }
            Field::Parametric(field) => {
                let ring: &SparsePolynomialRing<RationalField> = &field.ring;
                let mut common = ring.one();
                for c in f {
                    common = ring.lcm(&common, &pv(c).denom);
                }
                let top: usize = f.len().saturating_sub(1);
                let mut groups: Vec<(Vec<u32>, BTreeMap<usize, Rat>)> = Vec::new();
                for (i, c) in f.iter().enumerate() {
                    if field.is_zero(pv(c)) {
                        continue;
                    }
                    let c: &SparseFracElement<RationalField> = pv(c);
                    let numerator = ring.mul(&c.numer, &ring.exquo(&common, &c.denom)?);
                    for (monomial, value) in numerator.terms.iter() {
                        match groups.iter_mut().find(|(m, _)| m == monomial) {
                            Some((_, g)) => {
                                g.insert(top - i, value.clone());
                            }
                            None => {
                                let mut g: BTreeMap<usize, Rat> = BTreeMap::new();
                                g.insert(top - i, value.clone());
                                groups.push((monomial.clone(), g));
                            }
                        }
                    }
                }
                Ok(groups.iter().map(|(_, g)| dup_from_dict(g, &QQ)).collect())
            }
            Field::Extension(x) => {
                let m: usize = x.degree;
                let mut columns: Vec<Dense> = vec![Vec::new(); m];
                let zero: Elem = x.base.zero();
                for c in f {
                    let c: &Vec<Elem> = ev(c);
                    let mut padded: Vec<Elem> = vec![zero.clone(); m - c.len()];
                    padded.extend(c.iter().cloned());
                    for j in 0..m {
                        columns[j].push(padded[j].clone());
                    }
                }
                let mut result: Vec<Vec<Rat>> = Vec::new();
                for column in columns {
                    let stripped: Dense = dup_strip(&column, &x.base);
                    if !stripped.is_empty() {
                        result.extend(x.base.components(&stripped)?);
                    }
                }
                Ok(result)
            }
        }
    }

    /// The irreducible factors of `f` (of positive degree) with their
    /// multiplicities; `NotImplementedError` where there is no
    /// factorisation (`factor_dense`).
    fn factor_dense(&self, f: &[Elem]) -> PolyResult<Vec<(Dense, usize)>> {
        match self {
            // through Poly: SymPy's order of the factors
            Field::Rational | Field::Parametric(_) => native_factors(self, f),
            Field::Number(k) => {
                let converted: Vec<AlgebraicElement> = f.iter().map(|c| av(c).clone()).collect();
                let (_, factors) = k.factor_dense(&converted)?;
                Ok(factors
                    .into_iter()
                    .map(|(g, m)| (g.into_iter().map(Elem::A).collect(), m))
                    .collect())
            }
            Field::Extension(x) => Err(not_implemented(format!("no factorisation over {}", x.name))),
        }
    }

    /// The monic irreducible factors of `f` with their multiplicities.
    fn factor(&self, f: &[Elem]) -> PolyResult<Vec<(Dense, usize)>> {
        if dup_degree(f) <= 0 {
            return Ok(Vec::new());
        }
        Ok(self
            .factor_dense(f)?
            .into_iter()
            .filter(|(g, _)| dup_degree(g) > 0)
            .map(|(g, m)| (monic(&g, self), m))
            .collect())
    }

    /// The field with `root`, a root of the monic irreducible `f`,
    /// adjoined (`extend`).
    fn extend(&self, f: &[Elem], root: &Basic) -> PolyResult<Field> {
        match self {
            Field::Rational => Ok(Field::Number(AlgebraicField::new(qs(&monic(f, self)), root.clone())?)),
            _ => {
                let minpoly: Dense = monic(f, self);
                let degree: usize = dup_degree(&minpoly) as usize;
                Ok(Field::Extension(Arc::new(Extension {
                    base: self.clone(),
                    minpoly,
                    degree,
                    alpha_expr: root.clone(),
                    name: format!("{}<{}>", self.name(), root),
                })))
            }
        }
    }

    /// The polynomial as an expression in `x`.
    fn expression(&self, f: &[Elem], x: &Basic) -> R {
        let top: usize = f.len().saturating_sub(1);
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in f.iter().enumerate() {
            if !self.is_zero(c) {
                terms.push(mul(&[self.to_expr(c)?, pow(x, &int((top - i) as i64))?])?);
            }
        }
        add(&terms)
    }

    /// A polynomial expression in `x` as a dense polynomial; `ValueError`
    /// when it is not one over the field.
    fn dense(&self, e: &Basic, x: &Basic) -> PolyResult<Dense> {
        let mut terms: BTreeMap<usize, Elem> = BTreeMap::new();
        for term in terms_of(&expand(e)?) {
            if term == Basic::zero() {
                continue;
            }
            let (coefficient, dependent) = crate::core::expr::as_independent(&term, x, false)?;
            let j: usize = if dependent == Basic::one() {
                0
            } else if dependent == *x {
                1
            } else if dependent.is_pow()
                && dependent.args()[0] == *x
                && is_integer_node(&dependent.args()[1])
                && integer_of(&dependent.args()[1]).is_some_and(|p| p > 0)
            {
                integer_of(&dependent.args()[1]).unwrap_or(0) as usize
            } else {
                return Err(PolyError::Value(format!("{} is not a polynomial in {}", e, x)));
            };
            let value: Elem = self.from_expr(&coefficient)?;
            let total: Elem = match terms.get(&j) {
                Some(previous) => self.add(previous, &value),
                None => value,
            };
            terms.insert(j, total);
        }
        let nonzero: BTreeMap<usize, Elem> = terms.into_iter().filter(|(_, c)| !self.is_zero(c)).collect();
        Ok(dup_from_dict(&nonzero, self))
    }

    /// A rational function of `x` as a numerator and a monic denominator
    /// in lowest terms.
    fn rational(&self, e: &Basic, x: &Basic) -> PolyResult<(Dense, Dense)> {
        let together: Basic = crate::polys::rationaltools::together(e, false, true)?;
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&together)?;
        let (num, den) = (self.dense(&numerator, x)?, self.dense(&denominator, x)?);
        if den.is_empty() {
            return Err(PolyError::Value(format!("{} has a zero denominator", e)));
        }
        Ok(cancelled(&num, &den, self))
    }
}

/// The factorisation by [`Poly`] (over `QQ` and `QQ[a, ...]`, the
/// denominators cleared first).
fn native_factors(field: &Field, f: &[Elem]) -> PolyResult<Vec<(Dense, usize)>> {
    let x: Basic = rx();
    let together: Basic = crate::polys::rationaltools::together(&field.expression(f, &x)?, false, true)?;
    let (numerator, _) = crate::core::expr::as_numer_denom(&together)?;
    let polynomial: Poly = match Poly::new(&numerator, std::slice::from_ref(&x)) {
        Ok(polynomial) => polynomial,
        Err(PolyError::Polys(_, message)) => return Err(not_implemented(message)),
        Err(e) => return Err(e),
    };
    if polynomial.is_ex() {
        // (no irreducible factors over EX)
        return Err(not_implemented("no factorisation over EX".to_string()));
    }
    let (_, factors) = polynomial.factor_list()?;
    let mut result: Vec<(Dense, usize)> = Vec::new();
    for (g, m) in factors {
        if g.degree(0)? > 0 {
            result.push((field.dense(&g.as_expr()?, &x)?, m));
        }
    }
    Ok(result)
}

/// The nonnegative integer roots of the nonzero polynomial `f`.
fn integer_roots(field: &Field, f: &[Elem]) -> PolyResult<Vec<i64>> {
    let mut g: Vec<Rat> = Vec::new();
    for component in field.components(f)? {
        if !component.is_empty() {
            g = if g.is_empty() {
                component
            } else {
                dup_gcd(&g, &component, &QQ)
            };
        }
    }
    if dup_degree(&g) <= 0 {
        return Ok(Vec::new());
    }
    let mut found: BTreeSet<i64> = BTreeSet::new();
    for (h, _) in QQ.factor_dense(&g)?.1 {
        if dup_degree(&h) == 1 {
            let r: Rat = -h[1].clone() / h[0].clone();
            if r.is_int() && r >= Rat::ZERO {
                if let Ok(v) = i64::try_from(&crate::numbers::numer(&r)) {
                    found.insert(v);
                }
            }
        }
    }
    Ok(found.into_iter().collect())
}

// ---------------------------------------------------------------------------
// the context: a field of coefficients with the renaming of its parameters

/// A field of coefficients with the names of its parameters
/// (`_FieldContext`).
struct Context {
    field: Field,
    /// the names inside the field to the symbols of the problem
    restore: Vec<(Basic, Basic)>,
    renaming: Vec<(Basic, Basic)>,
}

/// The field of the coefficients of `exprs` (rational functions of `n`):
/// `QQ`, `QQ(parameters)` or `QQ(alpha)` for one radical `alpha` (or `I`)
/// (`_context`).
fn context(exprs: &[Basic], n: &Basic) -> PolyResult<Context> {
    let mut symbols: Vec<Basic> = Vec::new();
    for e in exprs {
        for s in e.free_symbols() {
            if s != *n && !symbols.contains(&s) {
                symbols.push(s);
            }
        }
    }
    symbols.sort_by_cached_key(crate::core::sorting::sort_key);
    let mut radicals: Vec<(Basic, Int)> = Vec::new();
    let mut imaginary: bool = false;
    let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
    for e in exprs {
        for atom in e.preorder() {
            if atom.is_pow()
                && is_rational_node(&atom.args()[0])
                && is_rational_node(&atom.args()[1])
                && !is_integer_node(&atom.args()[1])
            {
                let exponent: &Rat = atom.args()[1].as_rational().expect("a rational exponent");
                let entry: (Basic, Int) = (atom.args()[0].clone(), crate::numbers::denom(exponent));
                if !radicals.contains(&entry) {
                    radicals.push(entry);
                }
            }
        }
        if e.has(&i_unit) {
            imaginary = true;
        }
    }
    if !radicals.is_empty() || imaginary {
        if !symbols.is_empty() {
            return Err(not_implemented(
                "coefficients with parameters and algebraic numbers are not supported".to_string(),
            ));
        }
        let mut bases: Vec<Basic> = Vec::new();
        for (b, _) in &radicals {
            if !bases.contains(b) {
                bases.push(b.clone());
            }
        }
        if (imaginary && !radicals.is_empty()) || bases.len() > 1 {
            return Err(not_implemented(
                "coefficients with several algebraic numbers are not supported".to_string(),
            ));
        }
        let alpha: Basic = if imaginary {
            i_unit
        } else {
            let mut qd: Int = Int::ONE;
            for (_, d) in &radicals {
                qd = &qd * d / crate::numbers::gcd(&qd, d);
            }
            pow(&bases[0], &Basic::rational(Int::ONE, qd)?)?
        };
        let minpoly: Vec<Rat> = crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(&alpha)?
            .into_iter()
            .map(Rat::from)
            .collect();
        let field: AlgebraicField = AlgebraicField::new(dup_monic(&minpoly, &QQ)?, alpha)?;
        return Ok(Context {
            field: Field::Number(field),
            restore: Vec::new(),
            renaming: Vec::new(),
        });
    }
    if symbols.is_empty() {
        return Ok(Context {
            field: Field::Rational,
            restore: Vec::new(),
            renaming: Vec::new(),
        });
    }
    let names: Vec<String> = (0..symbols.len()).map(|i| format!("_rr{}", i)).collect();
    let restore: Vec<(Basic, Basic)> = names
        .iter()
        .zip(&symbols)
        .map(|(name, s)| (symbol(name), s.clone()))
        .collect();
    let renaming: Vec<(Basic, Basic)> = restore.iter().map(|(k, v)| (v.clone(), k.clone())).collect();
    let field = SparseFractionField::new(SparsePolynomialRing::sympy(QQ, names));
    Ok(Context {
        field: Field::Parametric(field),
        restore,
        renaming,
    })
}

impl Context {
    /// Whether the field is `QQ`.
    fn rational(&self) -> bool {
        matches!(self.field, Field::Rational)
    }

    /// `e` with the parameters named as inside the field.
    fn rename(&self, e: &Basic) -> R {
        if self.renaming.is_empty() {
            return Ok(e.clone());
        }
        crate::core::subs::subs_mapping(e, &self.renaming)
    }

    /// `e` with the parameters named as in the problem.
    fn restored(&self, e: &Basic) -> R {
        if self.restore.is_empty() {
            return Ok(e.clone());
        }
        crate::core::subs::subs_mapping(e, &self.restore)
    }

    /// The recurrence with these coefficients (renamed).
    fn operator(&self, coefficients: &[Basic], n: &Basic, normalize: bool) -> PolyResult<Operator> {
        let renamed: Vec<Basic> = coefficients.iter().map(|c| self.rename(c)).collect::<PolyResult<_>>()?;
        let polys: Vec<Dense> = coefficient_polys(&self.field, &renamed, n)?;
        Ok(Operator {
            field: self.field.clone(),
            polys: if normalize {
                normalized(&self.field, &polys)
            } else {
                polys
            },
            n: n.clone(),
        })
    }

    /// [`gosper_form`] of `r` (renamed).
    fn gosper(&self, r: &Basic, n: &Basic) -> PolyResult<(Basic, Poly, Poly, Poly)> {
        let field: &Field = &self.field;
        let (p, qd) = field.rational(&self.rename(r)?, n)?;
        if p.is_empty() {
            return Err(PolyError::Value("the ratio is zero".to_string()));
        }
        let (z, a, b, c) = gosper(field, &p, &qd)?;
        Ok((
            self.restored(&field.to_expr(&z)?)?,
            monic_poly(&self.restored(&field.expression(&a, n)?)?, n)?,
            monic_poly(&self.restored(&field.expression(&b, n)?)?, n)?,
            monic_poly(&self.restored(&field.expression(&c, n)?)?, n)?,
        ))
    }
}

/// Whether `e` is a polynomial in `n` (`e.is_polynomial(n)`).
fn is_polynomial(e: &Basic, n: &Basic) -> bool {
    polynomial_like(e, std::slice::from_ref(n), PolynomialKind::Polynomial) == Some(true)
}

/// The degree of `p` when `e` is `p(n)*z**n` (a product of factors free of `n`,
/// of powers of numbers free of `n` to exponents linear in `n`, and of a
/// polynomial `p` in `n`), `None` for the other expressions
/// (`_geometric_degree`).
fn geometric_degree(e: &Basic, n: &Basic) -> PolyResult<Option<i64>> {
    let degree_in_n = |f: &Basic| -> PolyResult<Option<i64>> {
        match Poly::new(f, std::slice::from_ref(n)).and_then(|p| p.degree(0)) {
            Ok(degree) => Ok(Some(degree)),
            Err(e) if polynomial_failure(&e) => Ok(None),
            Err(e) => Err(e),
        }
    };
    let mut degree: i64 = 0;
    for factor in factors_of(e) {
        if !factor.has(n) {
            continue;
        }
        if factor.is_pow() && !factor.args()[0].has(n) && is_polynomial(&factor.args()[1], n) {
            match degree_in_n(&factor.args()[1])? {
                None => return Ok(None),
                Some(1) => continue,
                Some(_) => {}
            }
        }
        if !is_polynomial(&factor, n) {
            return Ok(None);
        }
        match degree_in_n(&factor)? {
            None => return Ok(None),
            Some(d) => degree += d,
        }
    }
    Ok(Some(degree))
}

/// `except (BasePolynomialError, NotImplementedError, ValueError)`.
fn polynomial_failure(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::Value(_)) || genuine_not_implemented(e)
}

/// A recurrence over a field (`_OperatorOver`).
struct Operator {
    field: Field,
    polys: Vec<Dense>,
    n: Basic,
}

impl Operator {
    /// The order (`-1` for the zero operator).
    fn order(&self) -> i64 {
        self.polys.len() as i64 - 1
    }

    fn polynomial_solutions(&self) -> PolyResult<Vec<Basic>> {
        polynomial_solutions(&self.field, &self.polys)?
            .iter()
            .map(|c| self.field.expression(c, &self.n))
            .collect()
    }

    fn hypergeometric_solutions(&self, avoid: &BTreeSet<Basic>) -> PolyResult<Vec<Solution>> {
        // (an independent subset: two similar terms whose quotient is no
        // polynomial in either direction fall into two classes)
        let records: Vec<Solution> = hypergeometric_records(&self.field, &self.polys, &self.n, 0, avoid)?
            .into_iter()
            .map(|h| (h.expr, h.start))
            .collect();
        independent(&self.field, &records, &self.polys, &self.n)
    }

    fn dalembertian_solutions(&self, avoid: &BTreeSet<Basic>, liouvillian: bool) -> PolyResult<Vec<Solution>> {
        dalembertian_records(&self.field, &self.polys, &self.n, 0, avoid, liouvillian)
    }

    fn coefficients(&self) -> PolyResult<Vec<Basic>> {
        self.polys.iter().map(|p| self.field.expression(p, &self.n)).collect()
    }

    fn checked(&self, solution: &Basic, rhs: &Basic, start: i64, count: i64) -> PolyResult<bool> {
        let mut count: i64 = count;
        if *rhs == Basic::zero() && self.polys.iter().all(|p| dup_degree(p) <= 0) {
            // constant coefficients: the residual of p(n)*z**n is q(n)*z**n, q a polynomial of the degree of p at
            // most, zero when it is zero at that many points plus one (sympy/sympy#32025 RH6: the zero tests of the
            // residuals of the powers of Cardano's roots at six indices took a minute)
            if let Some(degree) = geometric_degree(solution, &self.n)? {
                count = count.min(degree + 1);
            }
        }
        checked(&self.coefficients()?, &self.n, solution, rhs, start, count)
    }

    /// A polynomial solution of `L y = f` for a polynomial `f` (renamed), `None`
    /// when there is none (`polynomial_particular`).
    fn polynomial_particular(&self, f: &Basic) -> PolyResult<Option<Basic>> {
        let target: Dense = match self.field.dense(f, &self.n) {
            Ok(target) => target,
            Err(PolyError::Value(_)) | Err(PolyError::Polys(..)) => return Ok(None),
            Err(e) => return Err(e),
        };
        polynomial_particular(&self.field, &self.polys, &target)?
            .map(|found| self.field.expression(&found, &self.n))
            .transpose()
    }

    fn particular(&self, f: &Basic, rho: &Basic, avoid: &BTreeSet<Basic>) -> PolyResult<Option<Solution>> {
        let (field, n) = (&self.field, &self.n);
        let (num, den) = match field.rational(rho, n) {
            Ok(fraction) => fraction,
            Err(PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let d: usize = self.polys.len() - 1;
        let mut extended: Vec<Dense> = Vec::new();
        for i in 0..d + 2 {
            let previous: Dense = if (1..=d + 1).contains(&i) {
                dup_mul(&den, &shift(&self.polys[i - 1], 1, field), field)
            } else {
                Vec::new()
            };
            let current: Dense = if i <= d {
                dup_mul(&num, &self.polys[i], field)
            } else {
                Vec::new()
            };
            extended.push(dup_sub(&previous, &current, field));
        }
        while extended.last().is_some_and(|p| p.is_empty()) {
            extended.pop();
        }
        let operator: Vec<Dense> = normalized(field, &extended);
        let coefficients: Vec<Basic> = self.coefficients()?;
        for (u, start) in dalembertian_records(field, &operator, n, 0, avoid, true)? {
            for at in start..start + 4 {
                let mut terms: Vec<Basic> = Vec::new();
                for (i, c) in coefficients.iter().enumerate() {
                    terms.push(mul(&[value(c, n, at)?, value(&u, n, at + i as i64)?])?);
                }
                let total: Basic = add(&terms)?;
                let f_value: Basic = value(f, n, at)?;
                if f_value == Basic::zero() || not_finite(&total) || not_finite(&f_value) {
                    continue;
                }
                let kappa: Basic = normal(&div(&total, &f_value)?)?;
                if is_zero(&kappa)? {
                    break;
                }
                let candidate: Basic = div(&u, &kappa)?;
                // the check under the time limit (the bug: the residuals of
                // the particular solution of a recurrence of order two with a
                // parameter, expanded, ran for more than 300 s)
                let limit: Option<f64> = crate::settings::settings().timeout;
                let verified: Option<bool> =
                    crate::timeout::attempt_within(limit, || checked(&coefficients, n, &candidate, f, start, 6))?;
                if verified == Some(true) {
                    return Ok(Some((candidate, start)));
                }
                break;
            }
        }
        Ok(None)
    }

    /// A solution `u` of `L u = f` among the d'Alembertian (and Liouvillian)
    /// solutions of `A L`, `A` the `annihilator` of `f` (`A f = 0` from the
    /// index `first` on): `L` maps them to solutions of `A`, and when they are
    /// all the solutions of `A L` it maps them onto those of `A` (of the
    /// dimension `s`, the order of `A`), among which `f`. The combination is
    /// fitted on `s` values (and a few more) past the zeros of the leading
    /// coefficient of `A`: `L u - f` solves `A`, so that it is zero from there
    /// on, and it is checked at the indices before.
    fn particular_annihilated(
        &self,
        f: &Basic,
        annihilator: &[Basic],
        first: i64,
        avoid: &BTreeSet<Basic>,
    ) -> PolyResult<Option<Solution>> {
        let (field, n) = (&self.field, &self.n);
        let annihilating: Vec<Dense> = match coefficient_polys(field, annihilator, n) {
            Ok(polys) => polys,
            Err(PolyError::Value(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        if annihilating.len() < 2 {
            return Ok(None);
        }
        let mut composed: Vec<Dense> = vec![Vec::new(); annihilating.len() + self.polys.len() - 1];
        for (i, a) in annihilating.iter().enumerate() {
            for (j, p) in self.polys.iter().enumerate() {
                composed[i + j] = dup_add(&composed[i + j], &dup_mul(a, &shift(p, i as i64, field), field), field);
            }
        }
        let operator: Vec<Dense> = normalized(field, &composed);
        if operator.len() != composed.len() {
            return Ok(None);
        }
        let solutions: Vec<Solution> = dalembertian_records(field, &operator, n, 0, avoid, true)?;
        if solutions.len() < operator.len() - 1 {
            return Ok(None);
        }
        let coefficients: Vec<Basic> = self.coefficients()?;
        let s: i64 = annihilating.len() as i64 - 1;
        let start: i64 = solutions.iter().map(|u| u.1).fold(first, i64::max);
        let leading: Basic = field.expression(annihilating.last().expect("a coefficient"), n)?;
        let fitted_from: i64 = start.max(last_integer_root(&leading, n)?.map_or(0, |last| last + 1));
        let mut rows: Vec<Vec<Basic>> = Vec::new();
        let mut values: Vec<Basic> = Vec::new();
        for at in fitted_from..fitted_from + s + 2 {
            let mut row: Vec<Basic> = Vec::new();
            for (u, _) in &solutions {
                let mut terms: Vec<Basic> = Vec::new();
                for (i, c) in coefficients.iter().enumerate() {
                    terms.push(mul(&[value(c, n, at)?, value(u, n, at + i as i64)?])?);
                }
                row.push(normal(&add(&terms)?)?);
            }
            rows.push(row);
            values.push(normal(&value(f, n, at)?)?);
        }
        let Some(weights) = solve_linear(&rows, &values, solutions.len())? else {
            return Ok(None);
        };
        let mut parts: Vec<Basic> = Vec::new();
        for (w, (u, _)) in weights.iter().zip(&solutions) {
            if *w != Basic::zero() {
                parts.push(mul(&[w.clone(), u.clone()])?);
            }
        }
        let candidate: Basic = add(&parts)?;
        let limit: Option<f64> = crate::settings::settings().timeout;
        let count: i64 = fitted_from - start + s + 4;
        let verified: Option<bool> =
            crate::timeout::attempt_within(limit, || checked(&coefficients, n, &candidate, f, start, count))?;
        Ok((verified == Some(true)).then_some((candidate, start)))
    }
}

pub(crate) fn not_finite(e: &Basic) -> bool {
    crate::core::expr::is(e, Predicate::finite) == Some(false)
}

/// The monic polynomial `e` as a `Poly` over the field, as SymPy's
/// `monic` gives it (scaled first: the native `monic` keeps `ZZ` when the
/// leading coefficient is already one).
fn monic_poly(e: &Basic, n: &Basic) -> PolyResult<Poly> {
    Poly::new(&mul(&[int(2), e.clone()])?, std::slice::from_ref(n))?.monic()
}

/// The coefficients as polynomials in `n` over the field, the zero
/// leading ones dropped; rational functions of `n` are brought to a common
/// denominator first.
fn coefficient_polys(field: &Field, exprs: &[Basic], n: &Basic) -> PolyResult<Vec<Dense>> {
    let mut fractions: Vec<(Dense, Dense)> = Vec::new();
    for e in exprs {
        match field.rational(e, n) {
            Ok(fraction) => fractions.push(fraction),
            Err(PolyError::Value(_)) => {
                let shown: Vec<String> = exprs.iter().map(|e| e.to_string()).collect();
                return Err(PolyError::Value(format!(
                    "the coefficients must be rational functions of {}: [{}]",
                    n,
                    shown.join(", ")
                )));
            }
            Err(e) => return Err(e),
        }
    }
    let mut common: Dense = dup_one(field);
    for (_, den) in &fractions {
        common = dup_lcm(&common, den, field);
    }
    let mut polys: Vec<Dense> = fractions
        .iter()
        .map(|(num, den)| dup_mul(num, &quo(&common, den, field), field))
        .collect();
    while polys.last().is_some_and(|p| p.is_empty()) {
        polys.pop();
    }
    Ok(polys)
}

/// The recurrence with its trailing coefficient nonzero: when
/// `p_0 = ... = p_{s-1} = 0` the equation is one in `y(n + s), ...`, the
/// same recurrence at the index `n + s`.
fn normalized(field: &Field, polys: &[Dense]) -> Vec<Dense> {
    let s: usize = polys.iter().take_while(|p| p.is_empty()).count();
    let rest: &[Dense] = &polys[s..];
    if s == 0 {
        return rest.to_vec();
    }
    rest.iter().map(|p| shift(p, -(s as i64), field)).collect()
}

// ---------------------------------------------------------------------------
// floats

/// The floats of the expressions, each mapped to the rational number it stores,
/// and their largest precision in decimal digits (`0` without floats). A
/// recurrence with floats is solved as the recurrence of these rational
/// numbers, and the numbers of its solution are written back as floats of that
/// precision (`docs/conventions.md`, "Floats in recurrences"), as `apart` and
/// the matrices do (sympy/sympy#32025 PR4, PR5: the floats were no rational
/// functions of `n` to the field of the coefficients, `ValueError` or `None`)
/// (`_float_rule`).
fn float_rule(exprs: &[Basic]) -> (Vec<(Basic, Basic)>, usize) {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut digits: i64 = 0;
    for e in exprs {
        for atom in e.preorder() {
            if let Head::Float { value, prec } = atom.head() {
                if !rule.iter().any(|(known, _)| *known == atom) {
                    rule.push((atom.clone(), Basic::from_rational(value.clone())));
                }
                digits = digits.max(crate::core::float::prec_to_dps(*prec));
            }
        }
    }
    (rule, digits as usize)
}

/// `e` with its floats made exact by the rule of [`float_rule`].
fn made_exact(e: &Basic, rule: &[(Basic, Basic)]) -> R {
    crate::core::subs::subs_mapping(e, rule)
}

/// The coefficients with their floats made exact ([`float_rule`]) and the
/// precision to write the solutions back with (`0` without floats)
/// (`_exact_coefficients`).
fn exact_coefficients(coefficients: &[Basic]) -> PolyResult<(Vec<Basic>, usize)> {
    let (rule, digits) = float_rule(coefficients);
    if rule.is_empty() {
        return Ok((coefficients.to_vec(), 0));
    }
    let exact: Vec<Basic> = coefficients
        .iter()
        .map(|e| made_exact(e, &rule))
        .collect::<PolyResult<_>>()?;
    Ok((exact, digits))
}

/// `e` with its numbers written as floats of `digits` digits, for a problem
/// given with floats (`digits > 0`) (`_with_floats`).
fn with_floats(e: Basic, digits: usize) -> R {
    if digits == 0 {
        return Ok(e);
    }
    crate::core::evalf::evalf(&e, digits, &[])
}

// ---------------------------------------------------------------------------
// polynomial solutions

/// The largest possible degree of a polynomial solution of the recurrence, or
/// `None` when there is none. `L[n**e]` has, generically, the degree `D + e -
/// k` where `k` is the index of the first of the polynomials `b_k(e) = sum_j
/// (sum_i a_{i, D-k+j} i**j) binomial(e, j)` which is not identically zero
/// (`a_{ij}` the coefficient of `n**j` in `p_i`); the degree is lower exactly at
/// the roots of `b_k`. With a polynomial right-hand side of the degree
/// `rhs_degree` (`-1`: none), a solution of a degree `e` which is no root has
/// `D + e - k = rhs_degree` (`_degree_bound`).
fn degree_bound(field: &Field, polys: &[Dense], rhs_degree: i64) -> PolyResult<Option<i64>> {
    let big_d: i64 = polys.iter().map(|p| dup_degree(p) as i64).max().unwrap_or(-1);
    let order: i64 = polys.len() as i64 - 1;
    for k in 0..big_d + order + 2 {
        let mut total: Dense = Vec::new();
        for j in 0..k + 1 {
            let m: i64 = big_d - k + j;
            if m < 0 {
                continue;
            }
            let mut s: Elem = field.zero();
            for (i, p) in polys.iter().enumerate() {
                let power: Int = Int::from(i as i64).pow(j as usize);
                s = field.add(&s, &field.mul(&coeff(p, m, field), &field.from_integer(&power)));
            }
            if !field.is_zero(&s) {
                total = dup_add(
                    &total,
                    &dup_mul_ground(&binomial_polynomial(j, field), &s, field),
                    field,
                );
            }
        }
        if !total.is_empty() {
            let mut candidates: Vec<i64> = integer_roots(field, &total)?;
            if rhs_degree >= 0 && rhs_degree - big_d + k >= 0 {
                candidates.push(rhs_degree - big_d + k);
            }
            return Ok(candidates.iter().max().copied());
        }
    }
    Ok(None) // the zero operator
}

/// `L[n**j] = sum p_i(n) (n + i)**j`.
fn image_of_power(field: &Field, polys: &[Dense], j: usize) -> Dense {
    let mut result: Dense = Vec::new();
    for (i, p) in polys.iter().enumerate() {
        let linear: Dense = if i != 0 {
            vec![field.one(), field.from_int(i as i64)]
        } else {
            vec![field.one(), field.zero()]
        };
        let power: Dense = dup_pow(&linear, j, field);
        result = dup_add(&result, &dup_mul(p, &power, field), field);
    }
    result
}

/// A basis of the polynomial solutions of `L y = 0`.
fn polynomial_solutions(field: &Field, polys: &[Dense]) -> PolyResult<Vec<Dense>> {
    let Some(bound) = degree_bound(field, polys, -1)? else {
        return Ok(Vec::new());
    };
    // the images L[n**j] as polynomials: the columns of the linear system
    let images: Vec<Dense> = (0..=bound as usize).map(|j| image_of_power(field, polys, j)).collect();
    let height: i64 = images
        .iter()
        .filter(|p| !p.is_empty())
        .map(|p| dup_degree(p) as i64)
        .chain(std::iter::once(0))
        .max()
        .unwrap_or(0)
        + 1;
    let rows: Vec<Vec<Elem>> = (0..height)
        .map(|e| images.iter().map(|image| coeff(image, e, field)).collect())
        .collect();
    Ok(field
        .nullspace(&rows, bound as usize + 1)?
        .into_iter()
        .map(|v| {
            let reversed: Vec<Elem> = v.into_iter().rev().collect();
            dup_strip(&reversed, field)
        })
        .collect())
}

/// A polynomial solution of `L y = target` (a polynomial), `None` when there is
/// none: the coefficients of `y` up to the degree bound by linear algebra, the
/// column of the right-hand side appended (`_polynomial_particular`).
fn polynomial_particular(field: &Field, polys: &[Dense], target: &[Elem]) -> PolyResult<Option<Dense>> {
    let Some(bound) = degree_bound(field, polys, dup_degree(target) as i64)? else {
        return Ok(None);
    };
    let mut images: Vec<Dense> = (0..=bound as usize).map(|j| image_of_power(field, polys, j)).collect();
    images.push(target.to_vec());
    let height: i64 = images.iter().map(|p| p.len() as i64).fold(1, i64::max);
    let rows: Vec<Vec<Elem>> = (0..height)
        .map(|e| images.iter().map(|image| coeff(image, e, field)).collect())
        .collect();
    for mut v in field.nullspace(&rows, bound as usize + 2)? {
        let last: Elem = v.pop().expect("a coordinate for the right-hand side");
        if !field.is_zero(&last) {
            // sum v_j L[n**j] + last*target = 0
            let reversed: Vec<Elem> = v
                .iter()
                .rev()
                .map(|c| Ok(field.neg(&field.quo(c, &last)?)))
                .collect::<PolyResult<_>>()?;
            return Ok(Some(dup_strip(&reversed, field)));
        }
    }
    Ok(None)
}

/// A basis of the polynomial solutions of
/// `sum coefficients[i] * y(n + i) = 0` (`rsolve_polynomial`).
pub fn rsolve_polynomial(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let (exprs, digits) = exact_coefficients(coefficients)?;
    let context: Context = context(&exprs, n)?;
    let operator: Operator = context.operator(&exprs, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    operator
        .polynomial_solutions()?
        .iter()
        .map(|e| with_floats(context.restored(e)?, digits))
        .collect()
}

// ---------------------------------------------------------------------------
// the Gosper–Petkovšek form

/// The Gosper–Petkovšek form `(z, a, b, c)` of a rational function:
/// `r = z * a(n)/b(n) * c(n + 1)/c(n)` with `a`, `b`, `c` monic and
/// `gcd(a(n), b(n + h)) = 1` for every nonnegative integer `h`
/// (`gosper_form`).
pub fn gosper_form(r: &Basic, n: &Basic) -> PolyResult<(Basic, Poly, Poly, Poly)> {
    context(std::slice::from_ref(r), n)?.gosper(r, n)
}

fn gosper(field: &Field, p: &[Elem], qd: &[Elem]) -> PolyResult<(Elem, Dense, Dense, Dense)> {
    let z: Elem = field.quo(&dup_LC(p, field), &dup_LC(qd, field))?;
    let mut a: Dense = monic(p, field);
    let mut b: Dense = monic(qd, field);
    let mut c: Dense = dup_one(field);
    for root in shift_coincidences(field, &a, &b)? {
        let g: Dense = dup_gcd(&a, &shift(&b, root, field), field);
        if dup_degree(&g) <= 0 {
            continue;
        }
        a = monic(&quo(&a, &g, field), field);
        b = monic(&quo(&b, &shift(&g, -root, field), field), field);
        for i in 1..=root {
            c = dup_mul(&c, &shift(&g, -i, field), field);
        }
    }
    let c: Dense = monic(&c, field);
    Ok((z, a, b, c))
}

// ---------------------------------------------------------------------------
// hypergeometric solutions

/// The nonnegative integers `h` with `gcd(a(n), b(n + h)) != 1`, read off
/// the second coefficients of the irreducible factors of the same degree
/// (`_shift_coincidences`).
fn shift_coincidences(field: &Field, a: &[Elem], b: &[Elem]) -> PolyResult<Vec<i64>> {
    if dup_degree(a) <= 0 || dup_degree(b) <= 0 {
        return Ok(Vec::new());
    }
    let mut found: BTreeSet<i64> = BTreeSet::new();
    let factors_b: Vec<Dense> = field.factor(b)?.into_iter().map(|(g, _)| g).collect();
    for (f, _) in field.factor(a)? {
        let m: i64 = dup_degree(&f) as i64;
        for g in &factors_b {
            if dup_degree(g) as i64 != m {
                continue;
            }
            let difference: Elem = field.sub(&coeff(&f, m - 1, field), &coeff(g, m - 1, field));
            let h: Basic = field.to_expr(&field.quo(&difference, &field.from_int(m))?)?;
            if is_integer_node(&h) {
                if let Some(hp) = integer_of(&h).filter(|v| *v >= 0) {
                    if shift(g, hp, field) == f {
                        found.insert(hp);
                    }
                }
            }
        }
    }
    Ok(found.into_iter().collect())
}

/// A summation index for the given depth which is none of the symbols of
/// the problem (`_index`).
fn index(depth: usize, avoid: &BTreeSet<Basic>) -> Basic {
    let mut names: Vec<String> = INDEX_NAMES.iter().map(|s| s.to_string()).collect();
    for i in 1..100 {
        for c in INDEX_NAMES {
            names.push(format!("{}{}", c, i));
        }
    }
    let taken: BTreeSet<String> = avoid.iter().filter(|s| s.is_symbol()).map(|s| s.to_string()).collect();
    let free: Vec<&String> = names.iter().filter(|name| !taken.contains(*name)).collect();
    crate::core::symbol::Symbol::new(free[depth], &[(Predicate::integer, true)]).0
}

/// The first index from which `prod a(k)/b(k)` has no vanishing factor
/// (`_start_of`).
fn start_of(field: &Field, a: &[Elem], b: &[Elem]) -> PolyResult<i64> {
    let product: Dense = dup_mul(a, b, field);
    let roots: Vec<i64> = if dup_degree(&product) > 0 {
        integer_roots(field, &product)?
    } else {
        Vec::new()
    };
    Ok(roots.last().map(|r| r + 1).unwrap_or(0))
}

/// `prod_{k = start}^{n - 1} p(k)` with the linear factors written as
/// rising factorials (`_product_expression`).
fn product_expression(field: &Field, p: &[Elem], n: &Basic, start: i64, k: &Basic) -> R {
    let mut content: Basic = if p.is_empty() {
        Basic::zero()
    } else {
        field.to_expr(&dup_LC(p, field))?
    };
    let mut pieces: Vec<Basic> = Vec::new();
    let span: Basic = sub(n, &int(start))?;
    for (f, multiplicity) in field.factor(p)? {
        let coefficients: Vec<Basic> = f.iter().map(|c| field.to_expr(c)).collect::<PolyResult<_>>()?;
        let mut lead: Basic = Basic::one();
        if coefficients.iter().all(is_rational_node) {
            let mut scale: Int = Int::ONE;
            for c in &coefficients {
                if let Some(r) = c.as_rational() {
                    let d: Int = crate::numbers::denom(r);
                    scale = &scale * &d / crate::numbers::gcd(&scale, &d);
                }
            }
            lead = Basic::integer(scale);
        }
        content = div(&content, &pow(&lead, &int(multiplicity as i64))?)?;
        let piece: Basic = if dup_degree(&f) == 1 {
            let root: Basic = neg(&coefficients[1])?;
            mul(&[
                pow(&lead, &span)?,
                crate::functions::combinatorial::factorials::rf(&sub(&int(start), &root)?, &span)?,
            ])?
        } else {
            let body: Basic = subs(&mul(&[lead.clone(), field.expression(&f, n)?])?, n, k)?;
            limits_node(Head::Product, &body, k, &int(start), &sub(n, &int(1))?)?
        };
        pieces.push(pow(&piece, &int(multiplicity as i64))?);
    }
    let mut factors: Vec<Basic> = vec![pow(&content, &span)?];
    factors.extend(pieces);
    mul(&factors)
}

/// The quotients of rising factorials cancelled (`gammasimp`), when that
/// keeps the expression free of gamma functions (`_simplified`).
fn simplified(expr: &Basic) -> R {
    let mut candidate: Basic = crate::simplify::gammasimp::gammasimp_generic(expr)?;
    if has_function(&candidate, &[Function::Gamma])
        || candidate.preorder().iter().any(|e| matches!(e.head(), Head::Piecewise))
    {
        candidate = expr.clone();
    }
    crate::core::function::replace_where(
        &candidate,
        &|e: &Basic| e.is_function(Function::RisingFactorial),
        &factorial_form,
    )
}

/// `RisingFactorial(a, m)` as `(a + m - 1)!/(a - 1)!` for a positive
/// integer `a` (`_factorial_form`).
fn factorial_form(e: &Basic) -> R {
    if e.is_function(Function::RisingFactorial) {
        let (a, m) = (&e.args()[0], &e.args()[1]);
        if is_integer_node(a) && integer_of(a).is_some_and(|v| v >= 1) && is_expr(m) {
            use crate::functions::combinatorial::factorials::factorial;
            return div(
                &factorial(&add(&[a.clone(), m.clone(), int(-1)])?)?,
                &factorial(&add(&[a.clone(), int(-1)])?)?,
            );
        }
    }
    Ok(e.clone())
}

/// Whether the error is one of those `_closed_form` catches.
fn closed_form_failure(e: &PolyError) -> bool {
    matches!(
        e,
        PolyError::Value(_)
            | PolyError::Type(_)
            | PolyError::Polys(..)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_)
            | PolyError::Pole(_)
    ) || genuine_not_implemented(e)
}

/// The sums evaluated by the summation when that gives an expression
/// without sums, products or special functions, the other factors inside the
/// sums otherwise ([`merged_sums`]) (`_closed_form`).
fn closed_form(expr: &Basic) -> R {
    if !has_sum(expr) {
        return Ok(expr.clone());
    }
    let mut expr: Basic = expr.clone();
    if nested_sums(&expr) {
        if !bound_symbols_only(&expr) {
            return merged_sums(&expr); // the symbolic summation of nested sums took minutes
        }
        // without parameters: the innermost sums one at a time (the harmonic
        // numbers of the particular solutions for a right-hand side in
        // harmonic(n)), then the whole if they are all gone
        let innermost = |e: &Basic| is_sum(e) && !has_sum(&e.args()[0]);
        let inner: Basic = crate::core::function::replace_where(&expr, &innermost, &inner_closed_form)?;
        if !is_expr(&inner) {
            return merged_sums(&expr);
        }
        if nested_sums(&inner) {
            return merged_sums(&inner);
        }
        expr = inner;
        if !has_sum(&expr) {
            return Ok(expr);
        }
    }
    let from_one: Basic = crate::core::function::replace_where(&expr, &is_sum, &from_one)?;
    let mut forms: Vec<Basic> = vec![expr.clone()];
    if is_expr(&from_one) {
        forms.push(from_one);
    }
    // the summation has no time limit of its own (the bug: the closed form of
    // the particular solution of y(n + 1) = (n + a + 1)*y(n) + (-1)**n ran for
    // 699 s)
    let limit: Option<f64> = crate::settings::settings().timeout;
    match crate::timeout::attempt_within(limit, || first_closed_form(&forms))?.flatten() {
        Some(found) => Ok(found),
        None => merged_sums(&expr),
    }
}

/// Whether a sum of `expr` has a sum in its summand.
fn nested_sums(expr: &Basic) -> bool {
    expr.atoms(Some(&is_sum)).iter().any(|s| has_sum(&s.args()[0]))
}

/// Whether the only free symbol of `expr` is the index of the recurrence (at
/// most one free symbol, the summation indices bound)
/// (`_bound_symbols_only`).
fn bound_symbols_only(expr: &Basic) -> bool {
    expr.free_symbols().len() <= 1
}

/// The closed form of the sum `s` (without sums inside) within the time
/// limit, `s` itself when there is none (`_inner_closed_form`).
fn inner_closed_form(s: &Basic) -> R {
    if !is_sum(s) {
        return Ok(s.clone());
    }
    let mut forms: Vec<Basic> = vec![s.clone()];
    let shifted: Basic = from_one(s)?;
    if is_expr(&shifted) && shifted != *s {
        forms.push(shifted);
    }
    let limit: Option<f64> = crate::settings::settings().timeout;
    let found: Option<Basic> = crate::timeout::attempt_within(limit, || first_closed_form(&forms))?.flatten();
    Ok(found.unwrap_or_else(|| s.clone()))
}

/// The first of the `forms` whose sums the summation evaluates to an
/// expression without sums, products or special functions
/// (`_first_closed_form`).
fn first_closed_form(forms: &[Basic]) -> PolyResult<Option<Basic>> {
    let special: [Function; 6] = [
        Function::Gamma,
        Function::UpperGamma,
        Function::LowerGamma,
        Function::PolyLog,
        Function::LerchPhi,
        Function::Zeta,
    ];
    for form in forms {
        let candidate: Basic = match doit(form) {
            Ok(c) => c,
            Err(e) if closed_form_failure(&e) => continue,
            Err(e) => return Err(e),
        };
        let unwanted: bool = candidate
            .preorder()
            .iter()
            .any(|e| matches!(e.head(), Head::Sum | Head::Product | Head::Hyper | Head::Piecewise))
            || has_function(&candidate, &special);
        if !unwanted {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

/// `expr` with each term `c*Sum(f(k), (k, lo, hi))` whose summand has a
/// denominator depending on a parameter written `Sum(c*f(k), (k, lo, hi))`,
/// the quotients of rising factorials and of products in the summand
/// cancelled ([`cancelled_quotients`]) (`_merged_sums`).
///
/// Outside, the factor `c` multiplied the sum as a whole: where it vanished
/// (`RisingFactorial(a, n)` at `a = -1, -2, ...` and `n` large) the product
/// was `0`, whatever the sum, which is infinite there, so that the solution
/// of `(n + 1)*y(n + 1) = (n + a)*y(n) + 2**n` was `0` at every negative
/// integer `a` from some `n` on, a wrong value. Inside, `RisingFactorial(a,
/// n)/RisingFactorial(a + 1, k)` is `a*RisingFactorial(a + k + 1, n - k -
/// 1)`, a polynomial in `a`: the sum is right at every `a`; a quotient which
/// does not cancel makes its term undefined, not zero.
fn merged_sums(expr: &Basic) -> R {
    if !has_sum(expr) {
        return Ok(expr.clone());
    }
    let terms: Vec<Basic> = terms_of(expr).iter().map(merged_term).collect::<PolyResult<_>>()?;
    add(&terms)
}

/// The variable and the bounds of a sum or a product over one index, `None`
/// for another expression.
pub(crate) fn single_limit(e: &Basic) -> Option<(Basic, Basic, Basic)> {
    if !crate::concrete::expr_with_limits::is_expr_with_limits(e) {
        return None;
    }
    let mut lims = crate::concrete::expr_with_limits::limits(e);
    if lims.len() == 1 {
        lims.pop()
    } else {
        None
    }
}

pub(crate) fn is_sum(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum)
}

fn with_symbol(symbols: &BTreeSet<Basic>, k: &Basic) -> BTreeSet<Basic> {
    let mut result: BTreeSet<Basic> = symbols.clone();
    result.insert(k.clone());
    result
}

/// The sum or the product over one index as Python's class builds it: a sum
/// in the summand stays nested (`sum_` merges the limits, which hid the poles
/// of the inner terms from [`hidden_zeros`]).
fn limits_node(head: Head, function: &Basic, k: &Basic, lo: &Basic, hi: &Basic) -> R {
    crate::concrete::expr_with_limits::node(head, function, &[(k.clone(), lo.clone(), hi.clone())])
}

fn merged_term(term: &Basic) -> R {
    let factors: Vec<Basic> = factors_of(term);
    if factors.iter().filter(|f| is_sum(f)).count() != 1 {
        return Ok(term.clone());
    }
    let s: &Basic = factors.iter().find(|f| is_sum(f)).expect("one sum");
    let Some((k, lo, hi)) = single_limit(s) else {
        return Ok(term.clone());
    };
    let function: &Basic = &s.args()[0];
    if !vanishing_denominator(function, &BTreeSet::from([k.clone()])) {
        return Ok(term.clone());
    }
    let (mut inside, outside): (Vec<Basic>, Vec<Basic>) = factors
        .iter()
        .filter(|f| *f != s)
        .cloned()
        .partition(|f| !f.free_symbols().is_empty());
    if inside.iter().any(|f| f.has(&k)) {
        // a product outside with the index of the sum as its variable:
        // renamed, so that it stays bound inside the sum
        let taken: BTreeSet<String> = factors
            .iter()
            .flat_map(|f| f.atoms(Some(&|e: &Basic| e.is_symbol())))
            .map(|v| symbol_name(&v))
            .collect();
        let fresh: String = (1..)
            .map(|i| format!("{}{}", symbol_name(&k), i))
            .find(|name| !taken.contains(name))
            .expect("a free name");
        let fresh: Basic = crate::core::symbol::Symbol::new(&fresh, &[(Predicate::integer, true)]).0;
        inside = inside
            .iter()
            .map(|f| renamed_bound(f, &k, &fresh))
            .collect::<PolyResult<_>>()?;
    }
    inside.push(function.clone());
    let summand: Basic = cancelled_quotients(&mul(&inside)?, &k, &lo, &hi)?;
    let mut result: Vec<Basic> = outside;
    result.push(limits_node(Head::Sum, &merged_sums(&summand)?, &k, &lo, &hi)?);
    mul(&result)
}

/// Whether a term of `expr` (or of the summand of a sum in it) has a
/// denominator vanishing for a family of values of the parameters (one
/// depending on a summation index, `a + k`, `RisingFactorial(a + 1, k)`:
/// undefined at `a = -k`) next to a factor which may vanish for such a
/// family (`RisingFactorial(a, n)`, `a + n`): substituting `n` first makes
/// the term `0` before `k` makes it undefined, a value which is not that of
/// the solution there (the limit). Such a solution is not returned
/// (`_hidden_zeros`).
fn hidden_zeros(expr: &Basic) -> bool {
    struct Symbols {
        variables: BTreeSet<Basic>,
        parameters: BTreeSet<Basic>,
    }
    fn meet(a: &BTreeSet<Basic>, b: &BTreeSet<Basic>) -> bool {
        a.intersection(b).next().is_some()
    }
    fn power(factor: &Basic, positive: bool) -> Option<&Basic> {
        let exponent: i64 = integer_value(factor.args().get(1).filter(|_| factor.is_pow())?)?;
        let wanted: bool = if positive { exponent > 0 } else { exponent < 0 };
        wanted.then(|| &factor.args()[0])
    }
    fn denominator(factor: &Basic, indices: &BTreeSet<Basic>, known: &Symbols) -> bool {
        if let Some(base) = power(factor, false) {
            let symbols: BTreeSet<Basic> = base.free_symbols();
            return meet(&symbols, indices) && meet(&symbols, &known.parameters);
        }
        if is_sum(factor) {
            if let Some((k, _, _)) = single_limit(factor) {
                let indices: BTreeSet<Basic> = with_symbol(indices, &k);
                return terms_of(&factor.args()[0])
                    .iter()
                    .any(|term| factors_of(term).iter().any(|f| denominator(f, &indices, known)));
            }
        }
        false
    }
    fn vanishing(factor: &Basic, known: &Symbols) -> bool {
        let base: &Basic = power(factor, true).unwrap_or(factor);
        if !(base.is_function(Function::RisingFactorial) || matches!(base.head(), Head::Product) || base.is_add()) {
            return false;
        }
        let symbols: BTreeSet<Basic> = base.free_symbols();
        meet(&symbols, &known.variables) && meet(&symbols, &known.parameters)
    }
    fn check(e: &Basic, indices: &BTreeSet<Basic>, known: &Symbols) -> bool {
        terms_of(e).iter().any(|term| {
            let factors: Vec<Basic> = factors_of(term);
            let inner: bool = factors.iter().filter(|f| is_sum(f)).any(|f| {
                single_limit(f).is_some_and(|(k, _, _)| check(&f.args()[0], &with_symbol(indices, &k), known))
            });
            inner
                || (factors.iter().any(|f| denominator(f, indices, known))
                    && factors.iter().any(|f| vanishing(f, known)))
        })
    }
    let mut variables: BTreeSet<Basic> = BTreeSet::new();
    for s in expr.atoms(Some(&is_sum)) {
        for (index, lo, hi) in crate::concrete::expr_with_limits::limits(&s) {
            variables.insert(index);
            variables.extend(lo.free_symbols());
            variables.extend(hi.free_symbols());
        }
    }
    let parameters: BTreeSet<Basic> = expr.free_symbols().difference(&variables).cloned().collect();
    check(expr, &BTreeSet::new(), &Symbols { variables, parameters })
}

/// `e` with the sums and products whose variable is `old` written with the
/// variable `new` (`_renamed_bound`).
fn renamed_bound(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::function::replace_where(
        e,
        &|node: &Basic| matches!(node.head(), Head::Sum | Head::Product),
        &|node: &Basic| match single_limit(node) {
            Some((index, lo, hi)) if index == *old => {
                let function: Basic = subs(&node.args()[0], old, new)?;
                limits_node(node.head().clone(), &function, new, &lo, &hi)
            }
            _ => Ok(node.clone()),
        },
    )
}

/// Whether `f` (or the summand of a sum in it) has a denominator depending on
/// a summation index and on another symbol, which vanishes for some values of
/// that symbol (`RisingFactorial(a + 1, k)` at the negative integers `a`)
/// (`_vanishing_denominator`).
fn vanishing_denominator(f: &Basic, indices: &BTreeSet<Basic>) -> bool {
    f.preorder().iter().any(|node| {
        if is_sum(node) {
            return single_limit(node)
                .is_some_and(|(k, _, _)| vanishing_denominator(&node.args()[0], &with_symbol(indices, &k)));
        }
        if node.is_pow() && crate::core::expr::is(&node.args()[1], Predicate::negative) == Some(true) {
            let symbols: BTreeSet<Basic> = node.args()[0].free_symbols();
            return symbols.iter().any(|s| indices.contains(s)) && symbols.iter().any(|s| !indices.contains(s));
        }
        false
    })
}

fn diff(e: &Basic, s: &Basic) -> R {
    crate::core::function::diff(e, &[(s.clone(), 1)])
}

/// Whether `e` grows by one with `k`.
fn unit_slope(e: &Basic, k: &Basic) -> PolyResult<bool> {
    Ok(normal(&diff(e, k)?)? == Basic::one())
}

/// The summand of `Sum(summand, (k, lo, hi))` with the quotients of rising
/// factorials and of products cancelled (`_cancelled_quotients`).
///
/// The quotient `RisingFactorial(x, A)/RisingFactorial(x + s, B)` has `A`
/// free of `k` and the factors of the denominator among those of the
/// numerator for `lo <= k <= hi`: `s` an integer, `B = k + c`,
/// `0 <= s + B <= A`, or `s = k + c`, `B` a constant, `0 <= s`,
/// `s + B <= A`. It is written
/// `RisingFactorial(x, s)*RisingFactorial(x + s + B, A - s - B)`, where
/// `RisingFactorial(x, s) = 1/RisingFactorial(x + s, -s)` for a negative
/// `s`; a linear denominator `x + k + c` is `RisingFactorial(x + k + c, 1)`.
/// The quotient of products of the same factor
/// `Product(g(i), (i, L, U))/Product(g(i + c), (i, M, V))` is written
/// `Product(g(i), (i, V + c + 1, U))`, times the factors between `L` and
/// `M + c`.
///
/// The pairs are a maximum matching of the factors of the numerator and of
/// the denominator (one at a time, each power counted):
/// `RisingFactorial(a, n)*RisingFactorial(a - 1, n)` over
/// `RisingFactorial(a + 1, k)*RisingFactorial(a, k)` cancels in full only
/// with `RisingFactorial(a, n)` over `RisingFactorial(a + 1, k)`.
fn cancelled_quotients(summand: &Basic, k: &Basic, lo: &Basic, hi: &Basic) -> R {
    /// Kuhn's augmenting paths: the numerator matched to each denominator.
    fn augment(j: usize, pieces: &[Vec<Option<Basic>>], seen: &mut [bool], matched: &mut [Option<usize>]) -> bool {
        for i in 0..matched.len() {
            if pieces[j][i].is_none() || seen[i] {
                continue;
            }
            seen[i] = true;
            let free: bool = match matched[i] {
                None => true,
                Some(other) => augment(other, pieces, seen, matched),
            };
            if free {
                matched[i] = Some(j);
                return true;
            }
        }
        false
    }
    let mut numerators: Vec<Basic> = Vec::new();
    let mut denominators: Vec<(Basic, Basic)> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in factors_of(summand) {
        let (base, exponent) = if factor.is_pow() {
            (factor.args()[0].clone(), integer_value(&factor.args()[1]))
        } else {
            (factor.clone(), Some(1))
        };
        let quotient: bool = base.is_function(Function::RisingFactorial) || matches!(base.head(), Head::Product);
        let count: usize = exponent.map_or(0, |e| e.unsigned_abs() as usize);
        match exponent {
            Some(e) if e > 0 && quotient => numerators.extend(vec![base; count]),
            Some(e) if e < 0 && quotient => denominators.extend(vec![(base.clone(), base); count]),
            Some(e) if e < 0 && base.free_symbols().iter().any(|s| s != k) && unit_slope(&base, k)? => {
                let written: Basic = Basic::new(
                    Head::Function(Function::RisingFactorial),
                    vec![base.clone(), Basic::one()],
                );
                denominators.extend(vec![(written, base); count]);
            }
            _ => rest.push(factor),
        }
    }
    let mut pieces: Vec<Vec<Option<Basic>>> = Vec::new();
    for num in &numerators {
        pieces.push(
            denominators
                .iter()
                .map(|(den, _)| cancelled_pair(num, den, k, lo, hi))
                .collect::<PolyResult<_>>()?,
        );
    }
    let mut matched: Vec<Option<usize>> = vec![None; denominators.len()];
    for j in 0..numerators.len() {
        augment(j, &pieces, &mut vec![false; denominators.len()], &mut matched);
    }
    for (i, (_, original)) in denominators.iter().enumerate() {
        match matched[i] {
            Some(j) => rest.push(pieces[j][i].clone().expect("a matched pair")),
            None => rest.push(pow(original, &int(-1))?),
        }
    }
    for (j, num) in numerators.into_iter().enumerate() {
        if !matched.contains(&Some(j)) {
            rest.push(num);
        }
    }
    mul(&rest)
}

/// `num/den` written without a denominator vanishing for a family of values
/// of the parameters (see [`cancelled_quotients`]), `None` when the pair is
/// not of that form (`_cancelled_pair`).
fn cancelled_pair(num: &Basic, den: &Basic, k: &Basic, lo: &Basic, hi: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::combinatorial::factorials::rf;
    let nonnegative_at = |e: &Basic, at: &Basic| -> PolyResult<bool> {
        Ok(integer_value(&normal(&subs(e, k, at)?)?).is_some_and(|v| v >= 0))
    };
    let rising = |e: &Basic| e.is_function(Function::RisingFactorial);
    if rising(num) && rising(den) {
        let (x, a) = (&num.args()[0], &num.args()[1]);
        let (y, b) = (&den.args()[0], &den.args()[1]);
        let s: Basic = normal(&sub(y, x)?)?;
        if a.has(k) {
            return Ok(None);
        }
        let end: Basic = add(&[s.clone(), b.clone()])?;
        let length: Basic = normal(&sub(a, &end)?)?;
        if is_integer_node(&s) {
            // the denominator from x + s on, of length k + c
            if !(unit_slope(b, k)?
                && nonnegative_at(&length, hi)?
                && nonnegative_at(&end, lo)?
                && nonnegative_at(b, lo)?)
            {
                return Ok(None);
            }
        } else if unit_slope(&s, k)? && is_integer_node(&normal(&sub(&s, k)?)?) {
            // the denominator from x + k + c on, of a constant length
            if !(integer_value(b).is_some_and(|v| v >= 0) && nonnegative_at(&s, lo)? && nonnegative_at(&length, hi)?) {
                return Ok(None);
            }
        } else {
            return Ok(None);
        }
        return Ok(Some(mul(&[rf(x, &s)?, rf(&add(&[x.clone(), end])?, &length)?])?));
    }
    if !(matches!(num.head(), Head::Product) && matches!(den.head(), Head::Product)) {
        return Ok(None);
    }
    let (Some((i, low, up)), Some((j, m, v))) = (single_limit(num), single_limit(den)) else {
        return Ok(None);
    };
    let (g, h) = (&num.args()[0], &den.args()[0]);
    if g.has(k) || up.has(k) || low.has(k) || h.has(k) || !unit_slope(&v, k)? {
        return Ok(None);
    }
    // the factor of the denominator a shift of that of the numerator:
    // Product(g(j + c), (j, M, V)) = Product(g(i), (i, M + c, V + c))
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let at_t: Basic = subs(h, &j, &t)?;
    let mut shift: Option<i64> = None;
    for c in -MAX_SHIFT..=MAX_SHIFT {
        let moved: Basic = subs(g, &i, &add(&[t.clone(), int(c)])?)?;
        if normal(&sub(&moved, &at_t)?)? == Basic::zero() {
            shift = Some(c);
            break;
        }
    }
    let Some(shift) = shift else {
        return Ok(None);
    };
    let first: Basic = normal(&add(&[m, int(shift)])?)?;
    let last: Basic = normal(&add(&[v, int(shift)])?)?;
    let after: Basic = add(&[last.clone(), int(1)])?;
    let Some(below) = integer_value(&normal(&sub(&first, &low)?)?) else {
        return Ok(None);
    };
    if !(nonnegative_at(&sub(&up, &last)?, hi)?
        && nonnegative_at(&sub(&after, &first)?, lo)?
        && nonnegative_at(&sub(&after, &low)?, lo)?)
    {
        return Ok(None);
    }
    let remaining: Basic = limits_node(Head::Product, g, &i, &after, &up)?;
    // the factors of one of the products below those of the other
    let from: &Basic = if below >= 0 { &low } else { &first };
    let mut factors: Vec<Basic> = Vec::new();
    for l in 0..below.abs() {
        factors.push(subs(g, &i, &add(&[from.clone(), int(l)])?)?);
    }
    let factors: Basic = mul(&factors)?;
    Ok(Some(if below >= 0 {
        mul(&[remaining, factors])?
    } else {
        div(&remaining, &factors)?
    }))
}

/// `Sum(f(k), (k, 0, m))` as `Sum(f(k - 1), (k, 1, m + 1))`, the form in
/// which the summation recognises the harmonic numbers (`_from_one`).
fn from_one(s: &Basic) -> R {
    if matches!(s.head(), Head::Sum) {
        let lims = crate::concrete::expr_with_limits::limits(s);
        if lims.len() == 1 && lims[0].1 == Basic::zero() {
            let (k, _, hi) = &lims[0];
            let body: Basic = subs(&s.args()[0], k, &sub(k, &int(1))?)?;
            return limits_node(Head::Sum, &body, k, &int(1), &add(&[hi.clone(), int(1)])?);
        }
    }
    Ok(s.clone())
}

/// A hypergeometric term `c(n) z**n prod a(k)/prod b(k)` as the expressions
/// `(c, z, a, b)` (polynomials in `n` and `z`) (`_Core`).
type Core = (Basic, Basic, Basic, Basic);

/// A hypergeometric solution with the first index from which it is defined,
/// its `core` (the polynomials of its Gosper-Petkovšek form, from which its
/// form with gamma functions is built, defined at every complex `n`), the
/// operator over its field and its ratio `num/den` (`_HyperOver`).
struct Hyper {
    expr: Basic,
    start: i64,
    core: Core,
    field: Field,
    polys: Vec<Dense>,
    num: Dense,
    den: Dense,
}

impl Hyper {
    /// The d'Alembertian solutions of the reduced operator;
    /// `NotImplementedError` when it lives over a field without a
    /// factorisation.
    fn reduced_solutions(
        &self,
        n: &Basic,
        depth: usize,
        avoid: &BTreeSet<Basic>,
        liouvillian: bool,
    ) -> PolyResult<Vec<Solution>> {
        let reduced: Vec<Dense> = reduced_operator(&self.field, &self.polys, &self.num, &self.den);
        dalembertian_records(&self.field, &reduced, n, depth, avoid, liouvillian)
    }
}

/// The monic irreducible factors of the trailing coefficient `p_0` and of the
/// shifted leading coefficient `p_d(n - d + 1)` which are integer shifts of
/// one `factor`: their roots lie in the same classes modulo the integers.
/// `trailing` and `leading` map a shift `s` to the multiplicity of
/// `factor(n + s)` in each (`_SingularClass`).
struct SingularClass {
    factor: Dense,
    degree: i64,
    trailing: BTreeMap<i64, i64>,
    leading: BTreeMap<i64, i64>,
}

impl SingularClass {
    fn new(factor: Dense) -> SingularClass {
        let degree: i64 = dup_degree(&factor) as i64;
        SingularClass {
            factor,
            degree,
            trailing: BTreeMap::new(),
            leading: BTreeMap::new(),
        }
    }

    /// The most factors of the class a hypergeometric solution's `a` may
    /// have (Petkovšek: `a` divides `p_0`).
    fn above(&self) -> i64 {
        self.trailing.values().sum()
    }

    /// The most factors of the class its `b` may have (`b` divides
    /// `p_d(n - d + 1)`).
    fn below(&self) -> i64 {
        self.leading.values().sum()
    }
}

/// A product of shifted factors of the singular classes: `(class, shift)` to
/// the multiplicity of `factor(n + shift)` (`_Factored`).
type Factored = BTreeMap<(usize, i64), i64>;

/// The integer `h` with `f(n) = g(n + h)`, for monic `f` and `g`; `None` when
/// there is none (`h` is read off the second coefficients)
/// (`_shift_between`).
fn shift_between(field: &Field, f: &[Elem], g: &[Elem]) -> PolyResult<Option<i64>> {
    let m: i64 = dup_degree(f) as i64;
    if m != dup_degree(g) as i64 || m <= 0 {
        return Ok(None);
    }
    let difference: Elem = field.sub(&coeff(f, m - 1, field), &coeff(g, m - 1, field));
    let h: Basic = field.to_expr(&field.quo(&difference, &field.from_int(m))?)?;
    Ok(integer_value(&h).filter(|h| shift(g, *h, field) == f))
}

/// The factors of `p0` and `pd1` grouped into classes of integer shifts, in
/// the order in which they are met (`p0` first) (`_singular_classes`).
fn singular_classes(field: &Field, p0: &[Elem], pd1: &[Elem]) -> PolyResult<Vec<SingularClass>> {
    let mut classes: Vec<SingularClass> = Vec::new();
    for (which, f) in [(0, p0), (1, pd1)] {
        for (g, multiplicity) in field.factor(f)? {
            let mut place: Option<(usize, i64)> = None;
            for (q, cls) in classes.iter().enumerate() {
                if let Some(h) = shift_between(field, &g, &cls.factor)? {
                    place = Some((q, h));
                    break;
                }
            }
            let (q, h): (usize, i64) = match place {
                Some(place) => place,
                None => {
                    classes.push(SingularClass::new(g));
                    (classes.len() - 1, 0)
                }
            };
            let table: &mut BTreeMap<i64, i64> = if which == 0 {
                &mut classes[q].trailing
            } else {
                &mut classes[q].leading
            };
            *table.entry(h).or_insert(0) += multiplicity as i64;
        }
    }
    Ok(classes)
}

/// The product at `n + h` (`_shifted`).
fn shifted(factored: &Factored, h: i64) -> Factored {
    factored.iter().map(|((q, s), m)| ((*q, s + h), *m)).collect()
}

/// The product of the `parts` (`_times`).
fn times(parts: &[Factored]) -> Factored {
    let mut result: Factored = Factored::new();
    for part in parts {
        for (key, m) in part {
            *result.entry(*key).or_insert(0) += m;
        }
    }
    result
}

/// The product as a dense polynomial (`_dense_product`).
fn dense_product(field: &Field, classes: &[SingularClass], factored: &Factored) -> Dense {
    let mut result: Dense = dup_one(field);
    for ((q, s), m) in factored {
        if *m != 0 {
            let power: Dense = dup_pow(&shift(&classes[*q].factor, *s, field), *m as usize, field);
            result = dup_mul(&result, &power, field);
        }
    }
    result
}

/// Abramov's universal denominator of the rational solutions of a recurrence
/// whose trailing coefficient is `trailing` and whose leading coefficient, at
/// `n - d`, is `leading`, both products of shifted factors of the singular
/// classes. The poles of a rational solution in a class modulo the integers
/// run from a root `beta` of the leading coefficient at `n - d` (the
/// recurrence at `n = beta - d` has the pole in its last term only) to a root
/// `beta + h` of the trailing one (at `n = beta + h`, in the first term only);
/// for `h` from the dispersion of the two down to `0` the common factors `P`
/// of `leading(n)` and `trailing(n + h)` contribute `P(n) P(n - 1) ... P(n -
/// h)`, and are removed from both. (S. A. Abramov, Rational solutions of
/// linear difference and q-difference equations with polynomial coefficients,
/// Programming and Computer Software 21 (1995) 273–278.)
/// (`_universal_denominator`)
fn universal_denominator(trailing: &Factored, leading: &Factored) -> Factored {
    let (mut a, mut b): (Factored, Factored) = (leading.clone(), trailing.clone());
    let mut dispersion: i64 = -1;
    for (q, s) in a.keys() {
        for (r, t) in b.keys() {
            if q == r {
                dispersion = dispersion.max(s - t);
            }
        }
    }
    let mut u: Factored = Factored::new();
    for h in (0..=dispersion).rev() {
        for ((q, s), at_a) in a.iter_mut() {
            let Some(at_b) = b.get_mut(&(*q, s - h)) else {
                continue;
            };
            if *at_a == 0 || *at_b == 0 {
                continue;
            }
            let m: i64 = (*at_a).min(*at_b);
            *at_a -= m;
            *at_b -= m;
            for j in 0..=h {
                *u.entry((*q, s - j)).or_insert(0) += m;
            }
        }
    }
    u
}

/// The vectors `(g_q)` with `-below <= g_q <= above` for every class and
/// `sum g_q deg(q) = total` (`_vectors`).
fn vectors(classes: &[SingularClass], total: i64) -> Vec<Vec<i64>> {
    fn extend(classes: &[SingularClass], prefix: &[i64], rest: i64, found: &mut Vec<Vec<i64>>) {
        let i: usize = prefix.len();
        if i == classes.len() {
            if rest == 0 {
                found.push(prefix.to_vec());
            }
            return;
        }
        let later: &[SingularClass] = &classes[i + 1..];
        let high: i64 = later.iter().map(|c| c.above() * c.degree).sum();
        let low: i64 = -later.iter().map(|c| c.below() * c.degree).sum::<i64>();
        let cls: &SingularClass = &classes[i];
        // (the zero first, then the factors of the trailing coefficient, then
        // those of the leading one)
        for g in (0..=cls.above()).chain((1..=cls.below()).map(|g| -g)) {
            let remaining: i64 = rest - g * cls.degree;
            if low <= remaining && remaining <= high {
                let mut longer: Vec<i64> = prefix.to_vec();
                longer.push(g);
                extend(classes, &longer, remaining, found);
            }
        }
    }
    let mut found: Vec<Vec<i64>> = Vec::new();
    extend(classes, &[], total, &mut found);
    found
}

/// `g` factors of the class, from the trailing coefficient when `g` is
/// positive (the least shifts first), from the shifted leading one when it is
/// negative (`_chosen`).
fn chosen_factors(cls: &SingularClass, q: usize, g: i64) -> Factored {
    let table: &BTreeMap<i64, i64> = if g > 0 { &cls.trailing } else { &cls.leading };
    let mut count: i64 = g.abs();
    let mut chosen: Factored = Factored::new();
    for (s, available) in table {
        if count == 0 {
            break;
        }
        let m: i64 = (*available).min(count);
        chosen.insert((q, *s), m);
        count -= m;
    }
    chosen
}

/// The hypergeometric solutions, a basis of each similarity class
/// (`_hypergeometric_records`).
///
/// Petkovšek's theorem bounds the ratio `z a(n) c(n + 1)/(b(n) c(n))` of a
/// hypergeometric solution in Gosper–Petkovšek form: `a` divides `p_0`, `b`
/// divides `p_d(n - d + 1)`. Two hypergeometric terms are similar (their
/// quotient a rational function) exactly when they have the same `z` and, for
/// each class of roots modulo the integers, the same number `g_q` of roots of
/// `a` less the number of roots of `b` in it (a rational function whose zeros
/// and poles cancel in each class is `s(n + 1)/s(n)`, `s` rational). So
/// instead of the pairs of divisors of Petkovšek's algorithm, exponentially
/// many, the search runs over the vectors `(g_q)` of the classes of the
/// singularities with `-deg_q b <= g_q <= deg_q a` (in factors of the class),
/// as in the algorithm of van Hoeij without its local types, and keeps the
/// total degree `sum g_q deg q` at which the leading coefficients of the
/// equation for `c` have a nonzero root `z`; for each vector one
/// representative `z**n prod a_g/prod b_g` is multiplied by the rational
/// solutions `c` of that equation, Abramov's universal denominator times its
/// polynomial solutions, which are all the solutions of the class. The
/// irreducible factors of degree two and more over the field are classes of
/// their own, their roots taken together: the solutions which separate the
/// conjugate roots are not found over `QQ(a, ...)` and the number fields
/// (over `QQ` the field is split first, see [`split_context`]).
fn hypergeometric_records(
    field: &Field,
    polys: &[Dense],
    n: &Basic,
    depth: usize,
    avoid: &BTreeSet<Basic>,
) -> PolyResult<Vec<Hyper>> {
    let d: usize = polys.len() - 1;
    if d == 0 {
        return Ok(Vec::new());
    }
    let order: i64 = d as i64;
    let k: Basic = index(depth, avoid);
    let classes: Vec<SingularClass> = singular_classes(field, &polys[0], &shift(&polys[d], 1 - order, field))?;
    let lowest: i64 = -classes.iter().map(|c| c.below() * c.degree).sum::<i64>();
    let highest: i64 = classes.iter().map(|c| c.above() * c.degree).sum();
    let degrees: Vec<i64> = polys
        .iter()
        .map(|p| if p.is_empty() { -1 } else { dup_degree(p) as i64 })
        .collect();
    let mut p0_factored: Factored = Factored::new();
    let mut shifted_leading: Factored = Factored::new();
    for (q, c) in classes.iter().enumerate() {
        p0_factored.extend(c.trailing.iter().map(|(s, m)| ((q, *s), *m)));
        shifted_leading.extend(c.leading.iter().map(|(s, m)| ((q, *s), *m)));
    }
    // p_d(n) = (p_d(n - d + 1)) at n + d - 1
    let pd_factored: Factored = shifted(&shifted_leading, order - 1);
    let mut found: Vec<(Vec<i64>, (usize, usize), Hyper)> = Vec::new();
    for total in lowest..=highest {
        // the leading coefficients of the equation for c: those of the p_i
        // whose degree plus i*total is the largest
        let weight = |i: usize| -> i64 { degrees[i] + i as i64 * total };
        let top: i64 = (0..=d)
            .filter(|i| degrees[*i] >= 0)
            .map(weight)
            .max()
            .expect("a nonzero coefficient");
        let indices: Vec<usize> = (0..=d).filter(|i| degrees[*i] >= 0 && weight(*i) == top).collect();
        if indices.len() < 2 {
            continue;
        }
        let leading_terms: BTreeMap<usize, Elem> = indices.iter().map(|i| (*i, dup_LC(&polys[*i], field))).collect();
        let leading: Dense = dup_from_dict(&leading_terms, field);
        let found_roots: Vec<RootEntry> = nonzero_roots(field, &leading)?;
        if found_roots.is_empty() {
            continue;
        }
        let mut fields: Vec<RootIn> = Vec::new();
        for (expr, value, factor) in found_roots {
            fields.push(match value {
                Some(z) => RootIn {
                    expr,
                    base: field,
                    field: field.clone(),
                    adjoined: false,
                    z,
                },
                None => {
                    let extended: Field = field.extend(&factor, &expr)?;
                    let z: Elem = extended.from_expr(&expr)?;
                    RootIn {
                        expr,
                        base: field,
                        field: extended,
                        adjoined: true,
                        z,
                    }
                }
            });
        }
        for vector in vectors(&classes, total) {
            crate::timeout::check()?;
            let parts = |positive: bool| -> Factored {
                let chosen: Vec<Factored> = classes
                    .iter()
                    .zip(&vector)
                    .enumerate()
                    .filter(|(_, (_, g))| if positive { **g > 0 } else { **g < 0 })
                    .map(|(q, (c, g))| chosen_factors(c, q, *g))
                    .collect();
                times(&chosen)
            };
            let a_factored: Factored = parts(true);
            let b_factored: Factored = shifted(&parts(false), 1 - order);
            let a: Dense = dense_product(field, &classes, &a_factored);
            let b: Dense = dense_product(field, &classes, &b_factored);
            // the equation for c: sum z**i P_i(n) c(n + i) = 0 with
            // P_i = p_i(n) prod_{j < i} a(n + j) prod_{i <= j < d} b(n + j)
            let p: Vec<Dense> = (0..=d)
                .map(|i| {
                    dup_mul(
                        &dup_mul(&polys[i], &products(&a, 0, i as i64, field), field),
                        &products(&b, i as i64, order, field),
                        field,
                    )
                })
                .collect();
            let mut trailing: Vec<Factored> = vec![p0_factored.clone()];
            trailing.extend((0..order).map(|j| shifted(&b_factored, j)));
            let mut leading_at: Vec<Factored> = vec![shifted(&pd_factored, -order)];
            leading_at.extend((0..order).map(|j| shifted(&a_factored, j - order)));
            let u_factored: Factored = universal_denominator(&times(&trailing), &times(&leading_at));
            // the common multiple of the U(n + i): the most of each factor
            let u_shifted: Vec<Factored> = (0..=order).map(|i| shifted(&u_factored, i)).collect();
            let mut v_factored: Factored = Factored::new();
            for u in &u_shifted {
                for (key, m) in u {
                    let most: &mut i64 = v_factored.entry(*key).or_insert(0);
                    *most = (*most).max(*m);
                }
            }
            let scaled: Vec<Dense> = (0..=d)
                .map(|i| {
                    let cofactor: Factored = v_factored
                        .iter()
                        .map(|(key, m)| (*key, m - u_shifted[i].get(key).copied().unwrap_or(0)))
                        .collect();
                    dup_mul(&p[i], &dense_product(field, &classes, &cofactor), field)
                })
                .collect();
            let denominator: Dense = dense_product(field, &classes, &u_factored);
            for (root_index, root) in fields.iter().enumerate() {
                let records: Vec<Hyper> = root.records(&scaled, &a, &b, &denominator, polys, n, &k)?;
                for (member_index, record) in records.into_iter().enumerate() {
                    found.push((vector.clone(), (root_index, member_index), record));
                }
            }
        }
    }
    // the classes in the order of the vectors (no factor first), the roots in
    // SymPy's order
    found.sort_by_cached_key(|(vector, at, _)| {
        let above: i64 = vector.iter().map(|g| (*g).max(0)).sum();
        let below: i64 = vector.iter().map(|g| (-g).max(0)).sum();
        let reversed: Vec<i64> = vector.iter().map(|g| -g).collect();
        (above, below, reversed, *at)
    });
    Ok(found.into_iter().map(|(_, _, record)| record).collect())
}

/// A root `z` of the leading coefficients, in the field of the recurrence or
/// adjoined to it (`_RootIn`).
struct RootIn<'a> {
    expr: Basic,
    base: &'a Field,
    /// the field of the solutions: `base`, or `base` with `z` adjoined
    field: Field,
    adjoined: bool,
    z: Elem,
}

impl RootIn<'_> {
    fn mapped(&self, p: &[Elem]) -> Dense {
        if !self.adjoined {
            return dup_strip(p, &self.field);
        }
        let image: Vec<Elem> = p.iter().map(|c| self.base.embed(c)).collect();
        dup_strip(&image, &self.field)
    }

    /// The hypergeometric solutions `z**n prod a/prod b c(n)` for the rational
    /// solutions `c = f/denominator` of `sum z**i Q_i(n) f(n + i) = 0`, a
    /// basis of their span (`records`).
    #[allow(clippy::too_many_arguments)]
    fn records(
        &self,
        scaled: &[Dense],
        a: &[Elem],
        b: &[Elem],
        denominator: &[Elem],
        polys: &[Dense],
        n: &Basic,
        k: &Basic,
    ) -> PolyResult<Vec<Hyper>> {
        let (f, g): (&Field, &Field) = (self.base, &self.field);
        let aux: Vec<Dense> = scaled
            .iter()
            .enumerate()
            .map(|(i, p)| dup_mul_ground(&self.mapped(p), &g.pow(&self.z, i as u64), g))
            .collect();
        let numerators: Vec<Dense> = polynomial_solutions(g, &aux)?;
        if numerators.is_empty() {
            return Ok(Vec::new());
        }
        // the common core: the Gosper-Petkovšek form over F of the ratio
        // a(n) U(n)/(b(n) U(n + 1)) of prod a/prod b/U, U the denominator
        let (_, core_a, core_b, core_c) = gosper(
            f,
            &dup_mul(a, denominator, f),
            &dup_mul(b, &shift(denominator, 1, f), f),
        )?;
        let c: Dense = self.mapped(&core_c);
        let multiples: Vec<Dense> = numerators.iter().map(|p| dup_mul(p, &c, g)).collect();
        let members: Vec<Dense> = polynomial_basis(g, &multiples);
        let start: i64 = start_of(f, &core_a, &core_b)?;
        let products: Basic = div(
            &product_expression(f, &core_a, n, start, k)?,
            &product_expression(f, &core_b, n, start, k)?,
        )?;
        let operator: Vec<Dense> = polys.iter().map(|p| self.mapped(p)).collect();
        let (core_num, core_den) = cancelled(
            &dup_mul_ground(&self.mapped(&core_a), &self.z, g),
            &self.mapped(&core_b),
            g,
        );
        let mut records: Vec<Hyper> = Vec::new();
        for member in members {
            let member: Dense = monic(&member, g);
            let (num, den) = cancelled(
                &dup_mul(&core_num, &shift(&member, 1, g), g),
                &dup_mul(&core_den, &member, g),
                g,
            );
            // each solution written in its own Gosper-Petkovšek form,
            // c(n) z**n prod a/prod b with a polynomial c (the core has the
            // factors of the universal denominator: its member is of a high
            // degree), where the field has a factorisation
            let own = || -> PolyResult<(Basic, i64, Core)> {
                let (_, own_a, own_b, own_c) = gosper(g, &num, &den)?;
                let own_start: i64 = start_of(g, &own_a, &own_b)?;
                let own: Basic = div(
                    &product_expression(g, &own_a, n, own_start, k)?,
                    &product_expression(g, &own_b, n, own_start, k)?,
                )?;
                let polynomial: Basic = g.expression(&own_c, n)?;
                Ok((
                    simplified(&mul(&[polynomial.clone(), pow(&self.expr, n)?, own])?)?,
                    own_start,
                    (
                        polynomial,
                        self.expr.clone(),
                        g.expression(&own_a, n)?,
                        g.expression(&own_b, n)?,
                    ),
                ))
            };
            let (expr, first, core): (Basic, i64, Core) = match own() {
                Ok(found) => found,
                Err(e) if genuine_not_implemented(&e) => {
                    let polynomial: Basic = g.expression(&member, n)?;
                    let value: Basic = simplified(&mul(&[polynomial.clone(), pow(&self.expr, n)?, products.clone()])?)?;
                    let core: Core = (
                        polynomial,
                        self.expr.clone(),
                        f.expression(&core_a, n)?,
                        f.expression(&core_b, n)?,
                    );
                    (value, start, core)
                }
                Err(e) => return Err(e),
            };
            records.push(Hyper {
                expr,
                start: first,
                core,
                field: g.clone(),
                polys: operator.clone(),
                num,
                den,
            });
        }
        Ok(records)
    }
}

/// A basis of the span of the polynomials (the rows of the reduced
/// echelon form of their coefficients) (`_polynomial_basis`).
fn polynomial_basis(g: &Field, polynomials: &[Dense]) -> Vec<Dense> {
    if polynomials.is_empty() {
        return Vec::new();
    }
    let degree: i64 = polynomials.iter().map(|p| dup_degree(p) as i64).max().unwrap_or(0);
    let rows: Vec<SparseRow<Elem>> = polynomials
        .iter()
        .map(|p| {
            (0..=degree)
                .filter_map(|j| {
                    let c: Elem = coeff(p, j, g);
                    if g.is_zero(&c) {
                        None
                    } else {
                        Some((j as usize, c))
                    }
                })
                .collect::<SparseRow<Elem>>()
        })
        .filter(|row| !row.is_empty())
        .collect();
    g.sparse_echelon(&rows)
        .iter()
        .map(|row| dup_from_dict(row, g))
        .collect()
}

/// The roots of a polynomial found by SymPy's `roots` (ported), in its
/// order; none when it fails.
fn listed_roots(field: &Field, f: &[Elem]) -> PolyResult<Vec<Basic>> {
    let x: Basic = rx();
    let expression: Basic = field.expression(f, &x)?;
    match crate::polys::polyroots::roots(&expression, std::slice::from_ref(&x), true, true, None) {
        Ok(found) => Ok(found.keys().cloned().collect()),
        Err(PolyError::Polys(..)) | Err(PolyError::Value(_)) => Ok(Vec::new()),
        Err(e) if genuine_not_implemented(&e) => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

type RootEntry = (Basic, Option<Elem>, Dense);

/// The nonzero roots of a polynomial in `z`: the expression of each, with
/// its value when it is in the field, or the irreducible factor of which
/// it is a root otherwise; in the order of SymPy's `roots` when it finds
/// them all (`_nonzero_roots`).
fn nonzero_roots(field: &Field, leading: &[Elem]) -> PolyResult<Vec<RootEntry>> {
    let mut entries: Vec<RootEntry> = Vec::new();
    for (f, _) in field.factor(leading)? {
        if dup_degree(&f) == 1 {
            let value: Elem = field.neg(&f[1]);
            if !field.is_zero(&value) {
                entries.push((field.to_expr(&value)?, Some(value), f));
            }
        } else {
            for root in irreducible_roots(field, &f)? {
                entries.push((root, None, f.clone()));
            }
        }
    }
    let order: Vec<Basic> = listed_roots(field, leading)?;
    let position = |e: &Basic| order.iter().position(|o| o == e).unwrap_or(order.len());
    entries.sort_by_key(|entry| position(&entry.0));
    Ok(entries)
}

/// The roots of the monic irreducible `f` of degree two or more, as
/// expressions: SymPy's `roots` (ported), the formula of the quadratic
/// otherwise (`_irreducible_roots`).
fn irreducible_roots(field: &Field, f: &[Elem]) -> PolyResult<Vec<Basic>> {
    let values: Vec<Basic> = listed_roots(field, f)?;
    if !values.is_empty() || dup_degree(f) != 2 {
        return Ok(values);
    }
    let (p, qc) = (&f[1], &f[2]);
    let discriminant: Basic = field.to_expr(&field.sub(&field.mul(p, p), &field.mul(&field.from_int(4), qc)))?;
    let half: Basic = div(&neg(&field.to_expr(p)?)?, &int(2))?;
    let r: Basic = div(&pow(&discriminant, &Basic::half())?, &int(2))?;
    Ok(vec![sub(&half, &r)?, add(&[half, r])?])
}

/// The symbols the summation indices must not be (`_avoided`).
fn avoided(exprs: &[Basic], n: &Basic) -> BTreeSet<Basic> {
    let mut result: BTreeSet<Basic> = BTreeSet::new();
    result.insert(n.clone());
    for e in exprs {
        result.extend(e.free_symbols());
    }
    result
}

/// A basis of the hypergeometric solutions of
/// `sum coefficients[i] * y(n + i) = 0` (`rsolve_hypergeometric`).
pub fn rsolve_hypergeometric(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let (exprs, digits) = exact_coefficients(coefficients)?;
    let context: Context = context(&exprs, n)?;
    let operator: Operator = context.operator(&exprs, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    let avoid: BTreeSet<Basic> = avoided(&exprs, n);
    let records: Vec<Solution> = solution_records(&context, &exprs, n, &avoid, Kind::Hypergeometric)?;
    records.into_iter().map(|(expr, _)| with_floats(expr, digits)).collect()
}

/// For rational coefficients, the quadratic field `QQ(sqrt(D))` in which the
/// irreducible factors of the trailing and leading coefficients split, when
/// they are all of degree two with discriminants `D` times squares: the
/// hypergeometric solutions whose ratio has a factor `n - alpha` for one root
/// `alpha` of such a factor and not for its conjugate (`RisingFactorial(-I,
/// n)` and `RisingFactorial(I, n)`, solutions of `y(n + 2) - (2 n + 1) y(n +
/// 1) + (n**2 + 1) y(n) = 0`) are found over it only. `None` when there are no
/// such factors, or factors of a higher degree, or several quadratic fields
/// (not searched) (`_split_context`).
fn split_context(exprs: &[Basic], n: &Basic) -> PolyResult<Option<Context>> {
    let nonzero: Vec<&Basic> = exprs.iter().filter(|e| **e != Basic::zero()).collect();
    if nonzero.len() < 2 {
        return Ok(None);
    }
    let mut squarefree: Option<Int> = None;
    for e in [nonzero[0], nonzero[nonzero.len() - 1]] {
        let (numerator, _) = crate::core::expr::as_numer_denom(&together(e)?)?;
        let factored = Poly::new(&numerator, std::slice::from_ref(n)).and_then(|p| p.factor_list());
        let factors: Vec<(Poly, usize)> = match factored {
            Ok((_, factors)) => factors,
            Err(e) if soft_failure(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        for (g, _) in &factors {
            let degree: i64 = g.degree(0)?;
            if degree <= 1 {
                continue;
            }
            if degree > 2 {
                return Ok(None);
            }
            let v: Vec<Rat> = g
                .all_coeffs()?
                .iter()
                .map(|c| QQ.from_expr(c))
                .collect::<PolyResult<_>>()?;
            let discriminant: Rat = &v[1] * &v[1] - Rat::from(4) * &v[0] * &v[2];
            let scaled: Int = crate::numbers::numer(&discriminant) * crate::numbers::denom(&discriminant);
            let mut part: Int = if crate::numbers::is_negative(&scaled) {
                Int::from(-1)
            } else {
                Int::ONE
            };
            for (p, multiplicity) in crate::ntheory::factor_::factorint(&crate::numbers::abs(&scaled), None) {
                if multiplicity % 2 == 1 {
                    part *= p;
                }
            }
            if squarefree.as_ref().is_some_and(|known| *known != part) {
                return Ok(None);
            }
            squarefree = Some(part);
        }
    }
    let Some(squarefree) = squarefree.filter(|s| *s != Int::ONE) else {
        return Ok(None);
    };
    let alpha: Basic = if squarefree == Int::from(-1) {
        Basic::atom(Head::ImaginaryUnit)
    } else {
        pow(&Basic::integer(squarefree.clone()), &Basic::half())?
    };
    let minpoly: Vec<Rat> = vec![Rat::ONE, Rat::ZERO, Rat::from(-squarefree)];
    Ok(Some(Context {
        field: Field::Number(AlgebraicField::new(minpoly, alpha)?),
        restore: Vec::new(),
        renaming: Vec::new(),
    }))
}

/// The `records` whose values at `d` consecutive indices from `start` on are
/// linearly independent, the earlier ones preferred, those undefined there
/// left out.
fn independent_from(records: &[Solution], n: &Basic, d: usize, start: i64) -> PolyResult<Vec<Solution>> {
    let mut chosen: Vec<Solution> = Vec::new();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for record in records {
        if chosen.len() >= d {
            break;
        }
        let values: Vec<Basic> = (start..start + d as i64)
            .map(|at| value(&record.0, n, at))
            .collect::<PolyResult<_>>()?;
        if values.iter().any(not_finite) {
            continue;
        }
        let mut extended: Vec<Vec<Basic>> = rows.clone();
        extended.push(values.clone());
        if numerically_independent(&extended) || rank(&extended)? > rows.len() {
            rows.push(values);
            chosen.push(record.clone());
        }
    }
    Ok(chosen)
}

/// The bits of [`numerically_independent`].
const INDEPENDENCE_BITS: usize = 120;

/// Whether rows of numbers are linearly independent, by an elimination at 120
/// bits whose pivots are not small against the largest entry: a number which is
/// not small at that precision is not zero, as [`is_zero`] decides. `false` when
/// it is not decided so (a symbol, a value which does not evaluate, a small
/// pivot), and the exact rank decides. (sympy/sympy#32025 RH6: the exact rank of
/// the values of the powers of the three Cardano roots of `z**3 - z - 1` took
/// six minutes.) (`_numerically_independent`)
fn numerically_independent(rows: &[Vec<Basic>]) -> bool {
    let size = |z: &Complex| -> Real {
        let (re, im) = parts(z);
        (&re * &re + &im * &im).sqrt()
    };
    let mut matrix: Vec<Vec<Complex>> = Vec::new();
    for row in rows {
        let mut numbers: Vec<Complex> = Vec::new();
        for e in row {
            if !e.free_symbols().is_empty() {
                return false;
            }
            let Some(value) = numeric_value(e, INDEPENDENCE_BITS) else {
                return false;
            };
            let (re, im) = parts(&value);
            // (an infinite entry leaves every pivot small)
            if !re.repr().is_finite() || !im.repr().is_finite() {
                return false;
            }
            // (each part at the same precision: an exact number may have an unlimited one)
            let rounded = |x: Real| x.with_precision(INDEPENDENCE_BITS).value();
            numbers.push(complex(rounded(re), rounded(im)));
        }
        matrix.push(numbers);
    }
    let zero: Real = Real::ZERO.with_precision(INDEPENDENCE_BITS).value();
    let scale: Real = matrix
        .iter()
        .flatten()
        .map(&size)
        .fold(zero, |a, b| if b > a { b } else { a });
    if scale == Real::ZERO {
        return false;
    }
    let small: Rat = crate::numbers::rat_from_parts(Int::ONE, Int::from(10).pow(20));
    let threshold: Real = &scale * &real_rat(&small, INDEPENDENCE_BITS);
    for r in 0..matrix.len() {
        // the first entry of the largest size
        let mut best: Option<(usize, Real)> = None;
        for (j, v) in matrix[r].iter().enumerate() {
            let s: Real = size(v);
            if best.as_ref().map_or(true, |(_, b)| s > *b) {
                best = Some((j, s));
            }
        }
        let Some((c, largest)) = best else {
            return false;
        };
        if largest <= threshold {
            return false;
        }
        let pivot_row: Vec<Complex> = matrix[r].clone();
        for row in matrix.iter_mut().skip(r + 1) {
            let factor: Complex = &row[c] / &pivot_row[c];
            *row = row.iter().zip(&pivot_row).map(|(a, b)| a - &factor * b).collect();
        }
    }
    true
}

/// `found` and the solutions of `extra` independent of them and of one another
/// (their values at `d` consecutive indices from the last start, past the
/// integer zeros of the leading coefficient) (`_merged_records`).
fn merged_records(
    found: Vec<Solution>,
    extra: Vec<Solution>,
    coefficients: &[Basic],
    n: &Basic,
) -> PolyResult<Vec<Solution>> {
    if extra.is_empty() {
        return Ok(found);
    }
    let d: usize = coefficients.len() - 1;
    let mut records: Vec<Solution> = found;
    records.extend(extra);
    let last: i64 = last_integer_root(&coefficients[d], n)?.unwrap_or(-1);
    let start: i64 = records.iter().map(|r| r.1).fold(last, i64::max) + 1;
    independent_from(&records, n, d, start)
}

/// The kinds of solutions of [`solution_records`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Hypergeometric,
    Dalembertian,
    Liouvillian,
}

/// The solutions of the recurrence of the coefficients `exprs` of the `kind`,
/// checked by substitution, as expressions in the symbols of the problem; over
/// `QQ`, those over the quadratic field of [`split_context`] too when the ones
/// over `QQ` are fewer than the order (`_solution_records`).
fn solution_records(
    context: &Context,
    exprs: &[Basic],
    n: &Basic,
    avoid: &BTreeSet<Basic>,
    kind: Kind,
) -> PolyResult<Vec<Solution>> {
    let search = |c: &Context| -> PolyResult<Vec<Solution>> {
        let operator: Operator = c.operator(exprs, n, true)?;
        let records: Vec<Solution> = match kind {
            Kind::Hypergeometric => operator.hypergeometric_solutions(avoid)?,
            _ => operator.dalembertian_solutions(avoid, kind == Kind::Liouvillian)?,
        };
        let mut kept: Vec<Solution> = Vec::new();
        for (expr, start) in records {
            if operator.checked(&expr, &Basic::zero(), start, 6)? {
                kept.push((c.restored(&expr)?, start));
            }
        }
        Ok(kept)
    };
    let found: Vec<Solution> = search(context)?;
    let order: i64 = context.operator(exprs, n, true)?.order();
    if (found.len() as i64) < order && context.rational() {
        if let Some(split) = split_context(exprs, n)? {
            let extra: Vec<Solution> = search(&split)?;
            return merged_records(found, extra, exprs, n);
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------------
// d'Alembertian solutions

fn add_fractions(a: &(Dense, Dense), b: &(Dense, Dense), field: &Field) -> (Dense, Dense) {
    cancelled(
        &dup_add(&dup_mul(&a.0, &b.1, field), &dup_mul(&b.0, &a.1, field), field),
        &dup_mul(&a.1, &b.1, field),
        field,
    )
}

/// The operator `L'` of order `d - 1` with `L[h sum z] = h L'[z]` for the
/// hypergeometric solution `h` of ratio `num/den` (`_reduced_operator`).
fn reduced_operator(field: &Field, polys: &[Dense], num: &[Elem], den: &[Elem]) -> Vec<Dense> {
    let d: usize = polys.len() - 1;
    let one: Dense = dup_one(field);
    let mut rho: Vec<(Dense, Dense)> = vec![(one.clone(), one.clone())];
    for i in 1..=d {
        let previous: &(Dense, Dense) = rho.last().expect("nonempty");
        let next = cancelled(
            &dup_mul(&previous.0, &shift(num, i as i64 - 1, field), field),
            &dup_mul(&previous.1, &shift(den, i as i64 - 1, field), field),
            field,
        );
        rho.push(next);
    }
    let mut fractions: Vec<(Dense, Dense)> = Vec::new();
    for j in 0..d {
        let mut total: (Dense, Dense) = (Vec::new(), one.clone());
        for i in j + 1..=d {
            total = add_fractions(&total, &(dup_mul(&polys[i], &rho[i].0, field), rho[i].1.clone()), field);
        }
        fractions.push(total);
    }
    let mut common: Dense = one;
    for (_, qd) in &fractions {
        common = dup_lcm(&common, qd, field);
    }
    let mut reduced: Vec<Dense> = fractions
        .iter()
        .map(|(p, qd)| dup_mul(p, &quo(&common, qd, field), field))
        .collect();
    while reduced.last().is_some_and(|p| p.is_empty()) {
        reduced.pop();
    }
    normalized(field, &reduced)
}

/// The d'Alembertian solutions (a basis of them, see [`rsolve_dalembertian`]);
/// with `liouvillian`, the interlacings of hypergeometric terms as well
/// ([`liouvillian_records`]), and the sums over them which the reductions by
/// hypergeometric solutions give (`_dalembertian_records`).
fn dalembertian_records(
    field: &Field,
    polys: &[Dense],
    n: &Basic,
    depth: usize,
    avoid: &BTreeSet<Basic>,
    liouvillian: bool,
) -> PolyResult<Vec<Solution>> {
    let hyper: Vec<Hyper> = hypergeometric_records(field, polys, n, depth, avoid)?;
    let mut records: Vec<Solution> = hyper.iter().map(|h| (h.expr.clone(), h.start)).collect();
    let order: usize = polys.len() - 1;
    if !hyper.is_empty() && 1 < order && hyper.len() < order {
        // the hypergeometric solutions come first; the sums h sum z add the
        // directions the hypergeometric ones do not span (by the first
        // solution whose reduced operator is over a field with a
        // factorisation)
        let k: Basic = index(depth, avoid);
        for h in &hyper {
            let reduced: Vec<Solution> = match h.reduced_solutions(n, depth + 1, avoid, liouvillian) {
                Ok(reduced) => reduced,
                Err(e) if genuine_not_implemented(&e) => continue,
                Err(e) => return Err(e),
            };
            for (z, z_start) in reduced {
                let lower: i64 = h.start.max(z_start);
                let sum: Basic = limits_node(Head::Sum, &subs(&z, n, &k)?, &k, &int(lower), &sub(n, &int(1))?)?;
                records.push((mul(&[h.expr.clone(), sum])?, lower));
            }
            break;
        }
    }
    // (the bug: three hypergeometric solutions of an equation of order two,
    // (1 - n/3)*(n + 1)! and 5/4 of it from n = 3 on: similar terms whose
    // quotient q(n + 1)/q(n) of ratios has a q which is no polynomial, in two
    // similarity classes)
    let mut chosen: Vec<Solution> = independent(field, &records, polys, n)?;
    if liouvillian && 1 < order && chosen.len() < order {
        chosen.extend(liouvillian_records(field, polys, n, depth, avoid)?);
        chosen = independent(field, &chosen, polys, n)?;
    }
    Ok(chosen)
}

// ---------------------------------------------------------------------------
// Liouvillian solutions: interlacings of hypergeometric terms

/// `N**j` as its remainder of order below `d`, for `j = 0`.
fn unit_remainder(d: usize) -> Vec<Basic> {
    (0..d).map(|j| int(i64::from(j == 0))).collect()
}

/// The remainder of the right division by `L` (the `coefficients`) of `N` times
/// the operator of order below `d` whose coefficients are `remainder`: `N**d`
/// is replaced by `N**d - L/p_d` (`_times_shift`).
fn times_shift(remainder: &[Basic], coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let d: usize = coefficients.len() - 1;
    let next: Basic = add(&[n.clone(), int(1)])?;
    let mut moved: Vec<Basic> = remainder
        .iter()
        .map(|c| normal(&subs(c, n, &next)?))
        .collect::<PolyResult<_>>()?;
    let top: Basic = moved.pop().expect("an operator of positive order");
    let mut result: Vec<Basic> = vec![Basic::zero()];
    result.extend(moved);
    if top == Basic::zero() {
        return Ok(result);
    }
    result
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let product: Basic = mul(&[top.clone(), coefficients[i].clone()])?;
            normal(&sub(r, &div(&product, &coefficients[d])?)?)
        })
        .collect()
}

/// The `entries` times the least common multiple of their denominators.
fn cleared(entries: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut common: Basic = Basic::one();
    for v in entries {
        common = crate::polys::polytools::lcm_expr(&common, &denom_of(&together(v)?)?, &[])?;
    }
    entries
        .iter()
        .map(|v| normal(&mul(&[v.clone(), common.clone()])?))
        .collect()
}

/// The polynomial coefficients `c_0, ..., c_e` (`e` the last column) of a
/// dependency of the columns when the first `e` are independent and the last
/// one depends on them; `None` when the columns are independent
/// (`_first_dependency`).
fn first_dependency(columns: &[Vec<Basic>]) -> PolyResult<Option<Vec<Basic>>> {
    let e: usize = columns.len() - 1;
    let rows: Vec<Vec<Basic>> = (0..columns[0].len())
        .map(|j| columns.iter().map(|c| c[j].clone()).collect())
        .collect();
    let (reduced, pivots) = row_reduce(&rows)?;
    if pivots.len() == e + 1 {
        return Ok(None);
    }
    let mut vector: Vec<Basic> = vec![Basic::zero(); e + 1];
    vector[e] = Basic::one();
    for (row, column) in pivots.iter().enumerate() {
        vector[*column] = normal(&neg(&reduced[row][e])?)?;
    }
    cleared(&vector).map(Some)
}

/// The coefficients `[c_0, ..., c_e]`, polynomials in `n`, of the left multiple
/// `sum c_i(n) N**(m i)` of `L = sum p_i(n) N**i` of the least order `e` in
/// `N**m`: the remainders of the right divisions of `1, N**m, N**(2 m), ...`
/// by `L` (of order below `d`, so that `d + 1` of them are dependent: `e <=
/// d`) until they are dependent over the rational functions. Every solution of
/// `L` is one of it (`_left_multiple`).
fn left_multiple(coefficients: &[Basic], n: &Basic, m: usize) -> PolyResult<Option<Vec<Basic>>> {
    let d: usize = coefficients.len() - 1;
    let mut remainder: Vec<Basic> = unit_remainder(d);
    let mut powers: Vec<Vec<Basic>> = vec![remainder.clone()];
    for step in 1..=m * d {
        remainder = times_shift(&remainder, coefficients, n)?;
        if step % m != 0 {
            continue;
        }
        powers.push(remainder.clone());
        let found: Option<Vec<Basic>> = first_dependency(&powers)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

/// The least common left multiple of the operators `A` and `B` (their
/// coefficients), with polynomial coefficients: the first dependency of the
/// pairs of remainders of `N**k` by `A` and by `B`, which vanishes on the
/// solutions of both (`_lclm`).
fn lclm(a: &[Basic], b: &[Basic], n: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let (da, db): (usize, usize) = (a.len() - 1, b.len() - 1);
    let mut left: Vec<Basic> = unit_remainder(da);
    let mut right: Vec<Basic> = unit_remainder(db);
    let mut columns: Vec<Vec<Basic>> = vec![[left.clone(), right.clone()].concat()];
    for _ in 0..da + db {
        left = times_shift(&left, a, n)?;
        right = times_shift(&right, b, n)?;
        columns.push([left.clone(), right.clone()].concat());
        let found: Option<Vec<Basic>> = first_dependency(&columns)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

/// The coefficients of `A B` (`sum a_i(n) b_j(n + i) N**(i + j)`), cleared of
/// denominators (`_composed`).
fn composed(a: &[Basic], b: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let mut out: Vec<Basic> = vec![Basic::zero(); a.len() + b.len() - 1];
    for (i, ai) in a.iter().enumerate() {
        let at: Basic = add(&[n.clone(), int(i as i64)])?;
        for (j, bj) in b.iter().enumerate() {
            out[i + j] = add(&[out[i + j].clone(), mul(&[ai.clone(), subs(bj, n, &at)?])?])?;
        }
    }
    let out: Vec<Basic> = out.iter().map(normal).collect::<PolyResult<_>>()?;
    cleared(&out)
}

/// The most levels of nested sums in a right-hand side whose annihilator is
/// built (`_MAX_NESTING`).
const MAX_NESTING: usize = 6;

/// An operator (its coefficients, polynomials in `n`) with the index from
/// which it annihilates an expression.
type Annihilator = (Vec<Basic>, i64);

/// An operator `A` (its coefficients, polynomials in `n`) with `A f = 0` for
/// `n` from the index returned on, for a d'Alembertian `f`: a hypergeometric
/// term `h` gives `N - h(n + 1)/h(n)`; `h(n) S(n)` with `S` an indefinite sum
/// `Sum(g(k), (k, lo, n + c))` (`lo` and the integer `c` free of `n`, `g` free
/// of `n`) or a harmonic number `harmonic(n + c, r)` gives `A' (d(n) N -
/// u(n))`, `u/d` the ratio `h(n + 1)/h(n)` and `A'` the annihilator of `(d(n)
/// N - u(n)) h S = d(n) h(n + 1) g(n + c + 1)`; a sum of such terms the least
/// common left multiple of theirs. `None` for the other expressions (products
/// of sums, sums whose summand depends on `n`). The telescoping `S(n + 1) -
/// S(n) = g(n + c + 1)` holds once `n + c + 1 >= lo`: the index returned is
/// the first (`_annihilator`).
fn annihilator(f: &Basic, n: &Basic, depth: usize) -> PolyResult<Option<Annihilator>> {
    if depth > MAX_NESTING {
        return Ok(None);
    }
    let terms: Vec<Basic> = terms_of(&expand(f)?);
    if terms.len() > 1 {
        let mut result: Option<Vec<Basic>> = None;
        let mut first: i64 = 0;
        for term in &terms {
            let Some((operator, from)) = annihilator(term, n, depth + 1)? else {
                return Ok(None);
            };
            first = first.max(from);
            result = match result {
                None => Some(operator),
                Some(known) => match lclm(&known, &operator, n)? {
                    Some(multiple) => Some(multiple),
                    None => return Ok(None),
                },
            };
        }
        return Ok(result.map(|operator| (operator, first)));
    }
    let term: &Basic = &terms[0];
    if !term.has(n) {
        return Ok((*term != Basic::zero()).then(|| (vec![int(-1), int(1)], 0)));
    }
    let has_sums = |e: &Basic| has_sum(e) || has_function(e, &[Function::Harmonic]);
    let factors: Vec<Basic> = factors_of(term);
    let sums: Vec<usize> = (0..factors.len())
        .filter(|i| has_sums(&factors[*i]) && factors[*i].has(n))
        .collect();
    if sums.is_empty() {
        let Some(ratio) = hypergeometric_ratio(term, n)? else {
            return Ok(None);
        };
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&together(&ratio)?)?;
        return Ok(Some((vec![neg(&numerator)?, denominator], 0)));
    }
    let [at] = sums[..] else {
        return Ok(None);
    };
    let s: &Basic = &factors[at];
    let others: Vec<Basic> = factors
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != at)
        .map(|(_, g)| g.clone())
        .collect();
    let h: Basic = mul(&others)?;
    let ratio_h: Option<Basic> = if h.has(n) {
        hypergeometric_ratio(&h, n)?
    } else {
        Some(Basic::one())
    };
    let Some(ratio_h) = ratio_h.filter(|_| !has_sums(&h)) else {
        return Ok(None);
    };
    let (step, first): (Basic, i64) = if let Some((k, lo, hi)) = single_limit(s).filter(|_| is_sum(s)) {
        let Some(c) = integer_value(&normal(&sub(&hi, n)?)?).filter(|_| !lo.has(n) && !s.args()[0].has(n)) else {
            return Ok(None);
        };
        let step: Basic = subs(&s.args()[0], &k, &add(&[n.clone(), int(c + 1)])?)?;
        (step, integer_value(&lo).map_or(0, |lo| lo - c - 1))
    } else if s.is_function(Function::Harmonic) {
        let r: Basic = s.args().get(1).cloned().unwrap_or_else(Basic::one);
        let Some(c) = integer_value(&normal(&sub(&s.args()[0], n)?)?).filter(|_| !r.has(n)) else {
            return Ok(None);
        };
        (pow(&add(&[n.clone(), int(c + 1)])?, &neg(&r)?)?, -c)
    } else {
        return Ok(None);
    };
    // (d(n) N - u(n)) (h S) = d(n) h(n + 1) g(n + c + 1), the ratio of h u/d
    // in lowest terms (the bug: the factor d(n) was left out, so that the
    // annihilator of n*harmonic(n) was (n + 1)*(N - 1)**2)
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&together(&ratio_h)?)?;
    let image: Basic = mul(&[denominator.clone(), subs(&h, n, &add(&[n.clone(), int(1)])?)?, step])?;
    let Some((inner, inner_first)) = annihilator(&image, n, depth + 1)? else {
        return Ok(None);
    };
    let operator: Vec<Basic> = composed(&inner, &[neg(&numerator)?, denominator], n)?;
    Ok(Some((operator, first.max(inner_first).max(0))))
}

/// `1` when `n = j mod m`, `0` otherwise, for integer `n`: the mean of the
/// `m`-th roots of unity to the power `n - j`, written with `(-1)**(n - j)`
/// and cosines (`(1 + 2*cos(2*pi*(n - 1)/3))/3` for `m = 3`, `j = 1`)
/// (`_indicator`).
fn indicator(n: &Basic, j: i64, m: i64) -> R {
    let r: Basic = sub(n, &int(j))?;
    let mut terms: Vec<Basic> = vec![Basic::one()];
    for l in 1..=(m - 1) / 2 {
        let angle: Basic = div(&mul(&[int(2 * l), Basic::atom(Head::Pi), r.clone()])?, &int(m))?;
        terms.push(mul(&[
            int(2),
            crate::functions::elementary::trigonometric::cos(&angle)?,
        ])?);
    }
    if m % 2 == 0 {
        terms.push(pow(&int(-1), &r)?);
    }
    div(&add(&terms)?, &int(m))
}

/// A hypergeometric solution `w(t) = c(t) z**t prod Gamma(t - alpha)**e_alpha`
/// of the operator of the sections in `t = n/m` (`alpha` the roots of `a`,
/// `e_alpha` their multiplicities, of `b` negated), its ratio `w(t + 1)/w(t)`,
/// and the least index from which `w(n/m)` and the ratios at `t = n/m` are
/// defined and nonzero (the rational roots `alpha` and those of `c(t)`,
/// `c(t + 1)` give the poles and zeros) (`_Interlaced`).
struct Interlaced {
    c: Basic,
    z: Basic,
    roots: Vec<(Basic, i64)>,
    ratio: Basic,
    start: i64,
}

impl Interlaced {
    /// `w(n/m)/w(first/m)`, written with rising factorials of length `(n -
    /// first)/m`: exact at the indices of the class of `first`
    /// (`RisingFactorial(1/2, k)`, no `gamma(1/2)`) (`section`).
    fn section(&self, n: &Basic, t: &Basic, m: i64, first: i64) -> R {
        let length: Basic = div(&sub(n, &int(first))?, &int(m))?;
        let base: Basic = Basic::rational(Int::from(first), Int::from(m))?;
        let quotient: Basic = div(&subs(&self.c, t, &div(n, &int(m))?)?, &subs(&self.c, t, &base)?)?;
        let mut value: Basic = mul(&[crate::polys::polytools::cancel(&quotient, &[])?, pow(&self.z, &length)?])?;
        for (alpha, e) in &self.roots {
            let rising: Basic = crate::functions::combinatorial::factorials::rf(&sub(&base, alpha)?, &length)?;
            value = mul(&[value, pow(&rising, &int(*e))?])?;
        }
        Ok(value)
    }
}

/// The roots of the polynomial `p` in `t` with their multiplicities, `None`
/// when they are not found.
fn roots_or_none(p: &Basic, t: &Basic) -> PolyResult<Option<Vec<(Basic, i64)>>> {
    match crate::polys::polyroots::roots(p, std::slice::from_ref(t), true, true, None) {
        Ok(found) => Ok(Some(found.iter().map(|(r, m)| (r.clone(), *m as i64)).collect())),
        Err(e) if soft_failure(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// [`Interlaced`] of the hypergeometric term of `core` in the variable `t`;
/// `None` when the roots of `a` or `b` are not all found
/// (`_interlaced_term`).
fn interlaced_term(core: &Core, t: &Basic, m: i64) -> PolyResult<Option<Interlaced>> {
    let (c, z, a, b) = core;
    let following: Basic = subs(c, t, &add(&[t.clone(), int(1)])?)?;
    let mut ratio: Basic = div(&mul(&[z.clone(), following.clone()])?, c)?;
    let mut rational: Vec<Rat> = Vec::new();
    let mut found_roots: Vec<(Basic, i64)> = Vec::new();
    for (polynomial, sign) in [(a, 1), (b, -1)] {
        if !polynomial.has(t) {
            continue;
        }
        let Some(found) = roots_or_none(polynomial, t)? else {
            return Ok(None);
        };
        let count: i64 = found.iter().map(|(_, multiplicity)| multiplicity).sum();
        if count != Poly::new(polynomial, std::slice::from_ref(t))?.degree(0)? {
            return Ok(None);
        }
        for (root, multiplicity) in found {
            ratio = mul(&[ratio, pow(&sub(t, &root)?, &int(sign * multiplicity))?])?;
            if is_rational_node(&root) {
                rational.extend(root.as_rational().cloned());
            }
            found_roots.push((root, sign * multiplicity));
        }
    }
    for polynomial in [c, &following] {
        if polynomial.has(t) {
            let Some(found) = roots_or_none(polynomial, t)? else {
                return Ok(None);
            };
            rational.extend(
                found
                    .iter()
                    .filter(|(r, _)| is_rational_node(r))
                    .filter_map(|(r, _)| r.as_rational().cloned()),
            );
        }
    }
    let mut start: i64 = 0;
    for r in &rational {
        // a pole or a zero of the ratio at t = r: n = m*r, and every n below
        // it in the class
        let below: Int = crate::numbers::rat_floor(&(r * Rat::from(m)));
        let below: i64 =
            i64::try_from(&below).map_err(|_| PolyError::Value("a singularity at a huge index".to_string()))?;
        start = start.max(below + 1);
    }
    Ok(Some(Interlaced {
        c: c.clone(),
        z: z.clone(),
        roots: found_roots,
        ratio: crate::polys::polytools::cancel(&ratio, &[])?,
        start,
    }))
}

/// The solutions of the recurrence which are interlacings of hypergeometric
/// terms (Hendriks and Singer): for `m = 2, ..., d`, every solution is one of
/// the left multiple `M` of the recurrence in `N**m` ([`left_multiple`]),
/// whose solutions are the sequences whose `m` sections `y(m k + j)` solve
/// recurrences in `k`; the hypergeometric solutions of the sections are the
/// `w(k + j/m)` for the hypergeometric solutions `w(t)` of `M` in `t = n/m` (a
/// solution `v(k)` of the section `j` gives the solution `v(t - j/m)`, of a
/// rational ratio). The solutions of the recurrence in their span are found by
/// linear algebra on the values of the sections ([`interlacings`]). An
/// irreducible operator of order `m` with a Liouvillian solution is gauge
/// equivalent to `N**m + r` (Hendriks and Singer; Cha and van Hoeij), so that
/// its solutions are combinations of shifts of interlacings, whose sections
/// are sums of hypergeometric terms which solve the sections of `M` one by
/// one: the Liouvillian solutions of the irreducible right factors of the
/// recurrence are all found (over the field of its coefficients, with the
/// roots `z` adjoined) (`_liouvillian_records`).
fn liouvillian_records(
    field: &Field,
    polys: &[Dense],
    n: &Basic,
    depth: usize,
    avoid: &BTreeSet<Basic>,
) -> PolyResult<Vec<Solution>> {
    let d: usize = polys.len() - 1;
    let coefficients: Vec<Basic> = polys
        .iter()
        .map(|p| field.expression(p, n))
        .collect::<PolyResult<_>>()?;
    let mut found: Vec<Solution> = Vec::new();
    for m in 2..=d {
        let Some(multiple) = left_multiple(&coefficients, n, m)? else {
            continue;
        };
        let scaled: Basic = mul(&[int(m as i64), n.clone()])?;
        let at_sections: Vec<Basic> = multiple
            .iter()
            .map(|c| subs(c, n, &scaled))
            .collect::<PolyResult<_>>()?;
        let sections: Vec<Dense> = normalized(field, &coefficient_polys(field, &at_sections, n)?);
        if sections.len() < 2 {
            continue;
        }
        let mut terms: Vec<Interlaced> = Vec::new();
        for h in hypergeometric_records(field, &sections, n, depth, avoid)? {
            terms.extend(interlaced_term(&h.core, n, m as i64)?);
        }
        if !terms.is_empty() {
            found.extend(interlacings(&coefficients, n, m as i64, &terms, &multiple)?);
        }
    }
    Ok(found)
}

/// The solutions `y(n) = sum A_{s, j} [n = j mod m] w_s(n/m)/w_s(n_j/m)` of the
/// recurrence, `n_j` the first index of the class `j` modulo `m` from the
/// start on, the indicator `[n = j mod m]` written `sum omega**(l (n - j))/m`,
/// `omega = exp(2 pi I/m)`, and the quotient of the values of `w_s` with rising
/// factorials of length `(n - n_j)/m` (exact at the indices of the class: the
/// unknowns `A` are values of the solution, no `gamma(1/3)` comes in). A basis
/// of the solutions in reduced echelon form in the `A`. The unknowns solve the
/// recurrence at the indices from the start on: its values there are those of
/// the sections, products of the ratios at rational points (exact). Such a `y`
/// solves `M = B L`, so that `L y` solves `B` (of order `m e - d`): zero at `m
/// e - d` consecutive indices past the poles of the coefficients of `B` and
/// the zeros of its leading one, it is zero from there on; the equations run
/// past those indices, and the solutions satisfy the recurrence at every index
/// from the start on (`_interlacings`).
fn interlacings(
    coefficients: &[Basic],
    n: &Basic,
    m: i64,
    terms: &[Interlaced],
    multiple: &[Basic],
) -> PolyResult<Vec<Solution>> {
    let d: usize = coefficients.len() - 1;
    let e: usize = multiple.len() - 1;
    let Some(quotient) = right_quotient(multiple, m as usize, coefficients, n)? else {
        return Ok(Vec::new());
    };
    let mut start: i64 = terms.iter().map(|t| t.start).max().expect("a term");
    for c in [&coefficients[d], &multiple[e]] {
        if let Some(last) = last_integer_root(c, n)? {
            start = start.max(last + 1);
        }
    }
    // the index past which the recurrence B propagates the zeros
    let mut propagated: i64 = start;
    for (i, q) in quotient.iter().enumerate() {
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&together(q)?)?;
        let mut singular: Vec<Basic> = vec![denominator];
        if i + 1 == quotient.len() {
            singular.push(numerator);
        }
        for p in &singular {
            if let Some(last) = last_integer_root(p, n)? {
                propagated = propagated.max(last + 1);
            }
        }
    }
    let classes: usize = m as usize;
    let count: usize = terms.len() * classes;
    let last_row: i64 = (propagated + m * e as i64 - d as i64).max(start + count as i64 + 2) + m;
    // the values of each section, normalised at its first point from the start
    let mut values: Vec<BTreeMap<i64, Basic>> = Vec::new();
    let mut first: Vec<BTreeMap<i64, i64>> = Vec::new();
    for term in terms {
        let mut table: BTreeMap<i64, Basic> = BTreeMap::new();
        let mut firsts: BTreeMap<i64, i64> = BTreeMap::new();
        for at in start..=last_row + d as i64 {
            let j: i64 = at % m;
            // (the section is met first at `at` itself)
            let here: Basic = if *firsts.entry(j).or_insert(at) < at {
                let point: Basic = Basic::rational(Int::from(at - m), Int::from(m))?;
                normal(&mul(&[table[&(at - m)].clone(), subs(&term.ratio, n, &point)?])?)?
            } else {
                Basic::one()
            };
            table.insert(at, here);
        }
        values.push(table);
        first.push(firsts);
    }
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for at in start..=last_row {
        let mut row: Vec<Basic> = vec![Basic::zero(); count];
        for (i, c) in coefficients.iter().enumerate() {
            let point: i64 = at + i as i64;
            let p: Basic = value(c, n, at)?;
            for (s, table) in values.iter().enumerate() {
                let column: usize = s * classes + (point % m) as usize;
                row[column] = add(&[row[column].clone(), mul(&[p.clone(), table[&point].clone()])?])?;
            }
        }
        rows.push(row.iter().map(normal).collect::<PolyResult<_>>()?);
    }
    let (reduced, pivots) = row_reduce(&rows)?;
    let free: Vec<usize> = (0..count).filter(|f| !pivots.contains(f)).collect();
    if free.is_empty() {
        return Ok(Vec::new());
    }
    let indicators: Vec<Basic> = (0..m).map(|j| indicator(n, j, m)).collect::<PolyResult<_>>()?;
    // (the cores of the terms are written in n for t)
    let mut sections: Vec<Basic> = Vec::new();
    for (s, term) in terms.iter().enumerate() {
        for (j, at_class) in indicators.iter().enumerate() {
            let section: Basic = term.section(n, n, m, first[s][&(j as i64)])?;
            sections.push(mul(&[at_class.clone(), section])?);
        }
    }
    let mut solutions: Vec<Solution> = Vec::new();
    for f in free {
        let mut weights: Vec<Basic> = vec![Basic::zero(); count];
        weights[f] = Basic::one();
        for (row, column) in pivots.iter().enumerate() {
            weights[*column] = neg(&reduced[row][f])?;
        }
        let parts: Vec<Basic> = weights
            .iter()
            .zip(&sections)
            .filter(|(w, _)| **w != Basic::zero())
            .map(|(w, section)| mul(&[w.clone(), section.clone()]))
            .collect::<PolyResult<_>>()?;
        solutions.push((add(&parts)?, start));
    }
    Ok(solutions)
}

/// The coefficients of `B` with `sum multiple[i] N**(m i) = B L`, `L` the
/// recurrence of the `coefficients` (the right division, exact; `None` when it
/// is not, which the construction of the left multiple excludes)
/// (`_right_quotient`).
fn right_quotient(multiple: &[Basic], m: usize, coefficients: &[Basic], n: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let d: usize = coefficients.len() - 1;
    let top: usize = m * (multiple.len() - 1);
    let mut remainder: Vec<Basic> = vec![Basic::zero(); top + 1];
    for (i, c) in multiple.iter().enumerate() {
        remainder[m * i] = c.clone();
    }
    let mut quotient: Vec<Basic> = Vec::new();
    for k in (d..=top).rev() {
        let current: Basic = remainder[k].clone();
        if current == Basic::zero() {
            quotient.push(Basic::zero());
            continue;
        }
        let at: Basic = add(&[n.clone(), int((k - d) as i64)])?;
        let q: Basic = normal(&div(&current, &subs(&coefficients[d], n, &at)?)?)?;
        for (i, p) in coefficients.iter().enumerate() {
            let product: Basic = mul(&[q.clone(), subs(p, n, &at)?])?;
            remainder[k - d + i] = normal(&sub(&remainder[k - d + i], &product)?)?;
        }
        quotient.push(q);
    }
    for r in remainder.iter().take(d) {
        if !is_zero(r)? {
            return Ok(None);
        }
    }
    quotient.reverse();
    Ok(Some(quotient))
}

/// The largest nonnegative integer root of the polynomial `p` in `n`, `None`
/// when there is none (`_last_integer_root`).
fn last_integer_root(p: &Basic, n: &Basic) -> PolyResult<Option<i64>> {
    if !p.has(n) {
        return Ok(None);
    }
    let (numerator, _) = crate::core::expr::as_numer_denom(&together(p)?)?;
    Ok(roots_or_none(&numerator, n)?.and_then(|found| {
        found
            .iter()
            .filter_map(|(r, _)| integer_value(r))
            .filter(|v| *v >= 0)
            .max()
    }))
}

/// A maximal independent subset of the solutions, the earlier ones preferred:
/// solutions of a recurrence of order `d` are independent when their values at
/// `d` consecutive points, past the roots of the leading coefficient, are
/// (`_independent`).
fn independent(field: &Field, records: &[Solution], polys: &[Dense], n: &Basic) -> PolyResult<Vec<Solution>> {
    let d: usize = polys.len() - 1;
    let leading: &Dense = &polys[d];
    let roots: Vec<i64> = if dup_degree(leading) > 0 {
        integer_roots(field, leading)?
    } else {
        Vec::new()
    };
    let start: i64 = records.iter().map(|r| r.1).chain(roots).fold(-1, i64::max) + 1;
    independent_from(records, n, d, start)
}

/// A basis of the d'Alembertian solutions of
/// `sum coefficients[i] * y(n + i) = 0`: the nested indefinite sums of
/// hypergeometric terms (Abramov and Petkovšek). When their number is the
/// order of the recurrence, they are all the solutions
/// (`rsolve_dalembertian`).
pub fn rsolve_dalembertian(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    closed_solutions(coefficients, n, Kind::Dalembertian)
}

/// A basis of the Liouvillian solutions found of `sum coefficients[i] * y(n +
/// i) = 0`: the d'Alembertian solutions ([`rsolve_dalembertian`]), the
/// interlacings of hypergeometric terms of Hendriks and Singer, and the nested
/// sums which the reductions by hypergeometric solutions give over them. An
/// interlacing of `m` sections is written as a sum over the classes `j` modulo
/// `m` of the indicator of the class (`((-1)**n + 1)/2`, `(2*cos(2*pi*n/3) +
/// 1)/3`) times `w(n/m)/w(n_j/m)`, `w` a hypergeometric term in `t = n/m`
/// (`w(t + 1)/w(t)` rational) and `n_j` the first index of the class: the
/// quotient is a product of rising factorials of length `(n - n_j)/m`, so that
/// the values are exact, without `gamma(1/3)` or `sqrt(pi)`. These are all the
/// solutions of the irreducible right factors with Liouvillian solutions
/// (Hendriks and Singer: each is gauge equivalent to `N**m - r(n)`; the factor
/// is found through its left multiple in `N**m`). Not found: the solutions of
/// a left factor brought up through a right factor whose solutions are
/// Liouvillian but not hypergeometric (a sum over an interlacing as the inner
/// level of a reduction is found, as the outer one it is not), and the
/// interlacings over an extension of the field of the coefficients other than
/// the roots of unity and the roots of the polynomials of the sections
/// (`rsolve_liouvillian`).
pub fn rsolve_liouvillian(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    closed_solutions(coefficients, n, Kind::Liouvillian)
}

/// The solutions of [`rsolve_dalembertian`] and [`rsolve_liouvillian`], their
/// sums in closed form where the summation finds one (`_closed_solutions`).
fn closed_solutions(coefficients: &[Basic], n: &Basic, kind: Kind) -> PolyResult<Vec<Basic>> {
    let (exprs, digits) = exact_coefficients(coefficients)?;
    let context: Context = context(&exprs, n)?;
    let operator: Operator = context.operator(&exprs, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    let avoid: BTreeSet<Basic> = avoided(&exprs, n);
    let mut result: Vec<Basic> = Vec::new();
    for (expr, _) in solution_records(&context, &exprs, n, &avoid, kind)? {
        let closed: Basic = closed_form(&expr)?;
        if !hidden_zeros(&closed) {
            result.push(with_floats(closed, digits)?);
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// verification and linear algebra on expressions

/// `expr` at `n = at`, the sums and products with integer limits written
/// out (`_value`).
pub(crate) fn value(expr: &Basic, n: &Basic, at: i64) -> R {
    evaluated(&subs(expr, n, &int(at))?)
}

pub(crate) fn evaluated(expr: &Basic) -> R {
    if !has_sum_or_product(expr) {
        if has_function(expr, &[Function::RisingFactorial, Function::Factorial]) {
            return doit(expr);
        }
        return Ok(expr.clone());
    }
    if matches!(expr.head(), Head::Sum | Head::Product) {
        let is_sum: bool = matches!(expr.head(), Head::Sum);
        let mut function: Basic = expr.args()[0].clone();
        for (index, lo, hi) in crate::concrete::expr_with_limits::limits(expr) {
            let (Some(lo), Some(hi)) = (
                integer_of(&lo).filter(|_| is_integer_node(&lo)),
                integer_of(&hi).filter(|_| is_integer_node(&hi)),
            ) else {
                return doit(expr);
            };
            let values: Vec<Basic> = (lo..=hi)
                .map(|i| evaluated(&subs(&function, &index, &int(i))?))
                .collect::<PolyResult<_>>()?;
            function = if is_sum { add(&values)? } else { mul(&values)? };
        }
        return Ok(function);
    }
    if expr.args().is_empty() {
        return Ok(expr.clone());
    }
    let args: Vec<Basic> = expr
        .args()
        .iter()
        .map(|a| if is_expr(a) { evaluated(a) } else { Ok(a.clone()) })
        .collect::<PolyResult<_>>()?;
    let rebuilt: Basic = crate::core::function::rebuild_evaluated(expr, args)?;
    if !is_expr(&rebuilt) {
        return Err(PolyError::Type(format!("{} is not an expression", rebuilt)));
    }
    doit(&rebuilt)
}

/// `e` expanded and cancelled (`_normal`).
pub(crate) fn normal(e: &Basic) -> R {
    let expanded: Basic = expand(e)?;
    match crate::polys::polytools::cancel(&expanded, &[]) {
        Ok(c) => Ok(c),
        Err(PolyError::Polys(..)) | Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => Ok(expanded),
        Err(err) if genuine_not_implemented(&err) => Ok(expanded),
        Err(err) => Err(err),
    }
}

pub(crate) fn soft_failure(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::Value(_) | PolyError::Type(_)) || genuine_not_implemented(e)
}

/// Whether `value` is zero: exactly for the rational functions and the
/// algebraic numbers (by their minimal polynomial), numerically at 30
/// digits for the other numbers (`_is_zero`).
pub(crate) fn is_zero(value: &Basic) -> PolyResult<bool> {
    if *value == Basic::zero() {
        return Ok(true);
    }
    let normal_form: Basic = normal(value)?;
    if normal_form == Basic::zero() {
        return Ok(true);
    }
    if !normal_form.free_symbols().is_empty() {
        let options = crate::simplify::simplify::Options::default();
        return match crate::simplify::simplify::simplify(&normal_form, &options) {
            Ok(s) => Ok(s == Basic::zero()),
            Err(e) if soft_failure(&e) => Ok(false),
            Err(e) => Err(e),
        };
    }
    if is_rational_node(&normal_form) {
        return Ok(false);
    }
    // a number which is not small at 120 digits is not zero: the minimal
    // polynomial is only asked to prove the zeros
    let approximation = crate::core::evalf::numeric_value(&normal_form, 120);
    if let Some(a) = &approximation {
        let (re_part, im_part) = crate::core::evalf::parts(a);
        if re_part.to_f64().value().hypot(im_part.to_f64().value()) > 1e-20 {
            return Ok(false);
        }
    }
    match crate::polys::numberfields::minpoly::minimal_polynomial_coeffs(&normal_form) {
        Ok(coefficients) => return Ok(coefficients == vec![Int::ONE, Int::ZERO]),
        Err(e) if soft_failure(&e) => {}
        Err(e) => return Err(e),
    }
    Ok(approximation.is_some())
}

/// The reduced row echelon form of a matrix of expressions and its pivot
/// columns, the pivots decided by [`is_zero`] (`_row_reduce`).
pub(crate) fn row_reduce(rows: &[Vec<Basic>]) -> PolyResult<(Vec<Vec<Basic>>, Vec<usize>)> {
    row_reduce_with_pivots(rows, &mut Vec::new())
}

/// [`row_reduce`], the pivots divided by appended to `pivot_values`.
pub(crate) fn row_reduce_with_pivots(
    rows: &[Vec<Basic>],
    pivot_values: &mut Vec<Basic>,
) -> PolyResult<(Vec<Vec<Basic>>, Vec<usize>)> {
    let mut matrix: Vec<Vec<Basic>> = rows
        .iter()
        .map(|row| row.iter().map(normal).collect::<PolyResult<_>>())
        .collect::<PolyResult<_>>()?;
    let mut pivots: Vec<usize> = Vec::new();
    let columns: usize = matrix.first().map(|r| r.len()).unwrap_or(0);
    let mut r: usize = 0;
    for c in 0..columns {
        if r == matrix.len() {
            break;
        }
        let mut p: Option<usize> = None;
        for (i, row) in matrix.iter().enumerate().skip(r) {
            if !is_zero(&row[c])? {
                p = Some(i);
                break;
            }
        }
        let Some(p) = p else {
            continue;
        };
        matrix.swap(r, p);
        let pivot: Basic = matrix[r][c].clone();
        pivot_values.push(pivot.clone());
        matrix[r] = matrix[r]
            .iter()
            .enumerate()
            .map(|(j, e)| {
                if j == c {
                    Ok(Basic::one())
                } else {
                    normal(&div(e, &pivot)?)
                }
            })
            .collect::<PolyResult<_>>()?;
        for i in 0..matrix.len() {
            if i != r && !is_zero(&matrix[i][c])? {
                let factor: Basic = matrix[i][c].clone();
                let pivot_row: Vec<Basic> = matrix[r].clone();
                matrix[i] = matrix[i]
                    .iter()
                    .enumerate()
                    .map(|(j, e)| {
                        if j == c {
                            Ok(Basic::zero())
                        } else {
                            normal(&sub(e, &mul(&[factor.clone(), pivot_row[j].clone()])?)?)
                        }
                    })
                    .collect::<PolyResult<_>>()?;
            }
        }
        pivots.push(c);
        r += 1;
    }
    Ok((matrix, pivots))
}

fn rank(rows: &[Vec<Basic>]) -> PolyResult<usize> {
    Ok(row_reduce(rows)?.1.len())
}

/// A solution of `rows * x = rhs` (the free unknowns zero), `None` when
/// there is none (`_solve_linear`).
pub(crate) fn solve_linear(rows: &[Vec<Basic>], rhs: &[Basic], columns: usize) -> PolyResult<Option<Vec<Basic>>> {
    if rows.is_empty() {
        return Ok(Some(vec![Basic::zero(); columns]));
    }
    let augmented: Vec<Vec<Basic>> = rows
        .iter()
        .zip(rhs)
        .map(|(row, v)| {
            let mut row: Vec<Basic> = row.clone();
            row.push(v.clone());
            row
        })
        .collect();
    let (reduced, pivots) = row_reduce(&augmented)?;
    if pivots.contains(&columns) {
        return Ok(None);
    }
    let mut solution: Vec<Basic> = vec![Basic::zero(); columns];
    for (row, column) in pivots.iter().enumerate() {
        solution[*column] = reduced[row][columns].clone();
    }
    Ok(Some(solution))
}

/// Whether `solution` satisfies `sum coefficients[i] y(n + i) = rhs` at
/// `n = start, ..., start + count - 1`, exactly (`is_recurrence_solution`).
pub fn is_recurrence_solution(
    coefficients: &[Basic],
    n: &Basic,
    solution: &Basic,
    rhs: &Basic,
    start: i64,
    count: i64,
) -> PolyResult<bool> {
    let context: Context = context(coefficients, n)?;
    let operator: Operator = context.operator(coefficients, n, false)?;
    operator.checked(&context.rename(solution)?, &context.rename(rhs)?, start, count)
}

pub(crate) fn checked(
    coefficients: &[Basic],
    n: &Basic,
    solution: &Basic,
    rhs: &Basic,
    start: i64,
    count: i64,
) -> PolyResult<bool> {
    for at in start..start + count {
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in coefficients.iter().enumerate() {
            terms.push(mul(&[value(c, n, at)?, value(solution, n, at + i as i64)?])?);
        }
        let total: Basic = sub(&add(&terms)?, &value(rhs, n, at)?)?;
        if not_finite(&total) || !is_zero(&total)? {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// equations

fn same_function(t: &Basic, y: &Basic) -> bool {
    match (t.head(), y.head()) {
        (Head::Undefined(a), Head::Undefined(b)) => a == b,
        _ => false,
    }
}

pub(crate) fn applications(e: &Basic, y: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|t: &Basic| same_function(t, y)))
}

/// `(coefficients, rhs, n)` of a linear recurrence written with
/// `y(n + i)`. The equation holds for `n >= 0` as it is written when its
/// least shift is not negative: the coefficients of the shifts below the
/// least one are zero (`y(n + 1) = 1` says nothing about `y(0)`, which stays
/// free). A negative least shift `-s` moves the index up by `s` (`_parse`).
pub(crate) fn parse(equation: &Basic, y: &Basic) -> PolyResult<(Vec<Basic>, Basic, Basic)> {
    let argument: Option<&Basic> = if y.args().len() == 1 { Some(&y.args()[0]) } else { None };
    let Some(n) = argument.filter(|a| a.is_symbol()).cloned() else {
        return Err(PolyError::Value(format!("{} is not a function of one symbol", y)));
    };
    let expr: Basic = if matches!(equation.head(), Head::Relational(crate::core::basic::RelOp::Eq)) {
        sub(&equation.args()[0], &equation.args()[1])?
    } else {
        equation.clone()
    };
    let terms: Vec<Basic> = applications(&expr, y);
    if terms.is_empty() {
        return Err(PolyError::Value(format!("no {} in the equation", y)));
    }
    let mut shifts: Vec<i64> = Vec::new();
    for t in &terms {
        let offset: Option<Basic> = if t.args().len() == 1 && is_expr(&t.args()[0]) {
            Some(sub(&t.args()[0], &n)?)
        } else {
            None
        };
        match offset.as_ref().filter(|o| is_integer_node(o)).and_then(integer_of) {
            Some(v) => shifts.push(v),
            None => return Err(PolyError::Value(format!("{} is not a shift of {} by an integer", t, y))),
        }
    }
    // (y(n + 1) = 1 says nothing about y(0), which stays free: the equation is not shifted down)
    let least: i64 = (*shifts.iter().min().expect("nonempty")).min(0);
    let shifted: Basic = if least != 0 {
        subs(&expr, &n, &sub(&n, &int(least))?)?
    } else {
        expr
    };
    let order: i64 = shifts.iter().max().expect("nonempty") - least;
    let together: Basic = crate::polys::rationaltools::together(&shifted, false, true)?;
    let (numerator, _) = crate::core::expr::as_numer_denom(&together)?;
    let (mut coefficients, mut rhs) = linear_parts(&numerator, y, &n, order)?;
    let rational = |c: &Basic| {
        crate::core::expr::polynomial_like(c, std::slice::from_ref(&n), crate::core::expr::PolynomialKind::Rational)
            == Some(true)
    };
    if !coefficients.iter().all(rational) {
        // the denominator of the right-hand side is no polynomial in n
        // (factorials): the equation is multiplied by the common denominator
        // of the coefficients only, both sides of it (the bug: the operator
        // cleared the denominators of the coefficients alone, so that
        // y(n + 1) = y(n)/(n + 1) + 2**(-n) was solved as (n + 1)*y(n + 1)
        // = y(n) + 2**(-n))
        (coefficients, rhs) = linear_parts(&shifted, y, &n, order)?;
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in coefficients.iter().enumerate() {
            let unknown: Basic = crate::core::symbol::Dummy::new(&format!("y{}", i), &[]).0;
            terms.push(mul(&[c.clone(), unknown])?);
        }
        let common: Basic = denom_of(&crate::polys::rationaltools::together(&add(&terms)?, false, true)?)?;
        if common.has(&n) {
            for c in coefficients.iter_mut() {
                *c = crate::polys::polytools::cancel(&mul(&[c.clone(), common.clone()])?, &[])?;
            }
            rhs = expand(&mul(&[rhs, common])?)?;
        }
    }
    if coefficients.iter().all(|c| *c == Basic::zero()) {
        // (sympy/sympy#32025 RH12: (n + 1)*y(n) - n*y(n) - y(n) raised "the equation is not linear")
        let name: String = match y.head() {
            Head::Undefined(function) => function.name.to_string(),
            _ => y.to_string(),
        };
        return Err(PolyError::Value(format!(
            "no {} left in the equation: its terms in {} cancel",
            y, name
        )));
    }
    Ok((coefficients, rhs, n))
}

/// `(coefficients, rhs)` of `expr = sum coefficients[i] y(n + i) - rhs`
/// (`_linear_parts`).
fn linear_parts(expr: &Basic, y: &Basic, n: &Basic, order: i64) -> PolyResult<(Vec<Basic>, Basic)> {
    let Head::Undefined(function) = y.head() else {
        return Err(PolyError::Value(format!("{} is not an undefined function", y)));
    };
    let unknowns: Vec<Basic> = (0..=order)
        .map(|i| crate::core::symbol::Dummy::new(&format!("y{}", i), &[]).0)
        .collect();
    let mut mapping: Vec<(Basic, Basic)> = Vec::new();
    for (i, u) in unknowns.iter().enumerate() {
        let point: Basic = add(&[n.clone(), int(i as i64)])?;
        mapping.push((function.apply(vec![point])?, u.clone()));
    }
    let expr: Basic = expand(&crate::core::subs::subs_mapping(expr, &mapping)?)?;
    if !applications(&expr, y).is_empty() {
        return Err(PolyError::Value(format!("the equation is not linear in {}", y)));
    }
    let mut coefficients: Vec<Basic> = vec![Basic::zero(); order as usize + 1];
    let mut rhs: Basic = Basic::zero();
    for term in terms_of(&expr) {
        if term == Basic::zero() {
            // (the terms in y which cancel were taken for a nonlinear term in Python)
            continue;
        }
        let (mut independent, mut dependent): (Vec<Basic>, Vec<Basic>) = (Vec::new(), Vec::new());
        for factor in factors_of(&term) {
            if unknowns.iter().any(|u| factor.has(u)) {
                dependent.push(factor);
            } else {
                independent.push(factor);
            }
        }
        let coefficient: Basic = mul(&independent)?;
        let dependent: Basic = mul(&dependent)?;
        if dependent == Basic::one() {
            rhs = sub(&rhs, &coefficient)?;
        } else if let Some(i) = unknowns.iter().position(|u| *u == dependent) {
            coefficients[i] = add(&[coefficients[i].clone(), coefficient])?;
        } else {
            return Err(PolyError::Value(format!("the equation is not linear in {}", y)));
        }
    }
    Ok((coefficients, rhs))
}

/// `f(n + 1)/f(n)` when it is a rational function of `n`
/// (`_hypergeometric_ratio`).
pub(crate) fn hypergeometric_ratio(f: &Basic, n: &Basic) -> PolyResult<Option<Basic>> {
    if *f == Basic::zero() {
        return Ok(None);
    }
    let mut ratio: Option<Basic> = crate::concrete::gosper::hypersimp(f, n)?;
    if ratio.is_none() {
        // a denominator multiplied out by the expansion of the equation, n*factorial(n) + factorial(n), is no product
        // hypersimp knows; its common factors taken out it is (sympy/sympy#32025 RH10: the right-hand side
        // n/((n + 1)*factorial(n)) gave None)
        let factored: Basic = crate::core::exprtools::factor_terms(f, false, false, false, true)?;
        if factored != *f {
            ratio = crate::concrete::gosper::hypersimp(&factored, n)?;
        }
    }
    let Some(ratio) = ratio else {
        return Ok(None);
    };
    let ratio: Basic = crate::polys::polytools::cancel(&ratio, &[])?;
    let rational: bool = crate::core::expr::polynomial_like(
        &ratio,
        std::slice::from_ref(n),
        crate::core::expr::PolynomialKind::Rational,
    ) == Some(true);
    if rational && !has_sum_or_product(&ratio) {
        return Ok(Some(ratio));
    }
    Ok(None)
}

/// The initial values, by the index.
pub(crate) type Points = BTreeMap<i64, Basic>;

/// The general solution of a linear recurrence with polynomial (or
/// rational) coefficients, written with `y(n + i)`, as a Liouvillian
/// expression ([`rsolve_liouvillian`]: d'Alembertian solutions and
/// interlacings) with the constants `C0, C1, ...`; `None` when the solutions
/// found do not span the solutions (fewer than the order), or when the
/// right-hand side is not a sum of hypergeometric and d'Alembertian terms
/// (harmonic numbers, indefinite sums of hypergeometric terms, nested) with a
/// particular solution among the Liouvillian solutions of the recurrence
/// composed with the annihilator of the right-hand side. With `init`, the values
/// `[(y(0), ...), (y(1), ...)]` determine the constants; those which they
/// leave free stay. The equation holds for every `n >= 0`: when the least
/// shift is `y(n + m)`, `m > 0`, the values `y(0), ..., y(m - 1)` are free
/// (their initial values, or constants).
///
/// With parameters, the isolated values at which the solution is undefined,
/// or is no longer general (two characteristic roots which meet, the
/// Casoratian of its solutions zero there), get cases of their own, solved
/// again at the point, as do the values at which the leading coefficient
/// vanishes at one of the indices `0, ..., d`, `d` the order (the order drops,
/// or the first values of the sequence are free): at most `MAX_POINTS` of them within the time given to
/// the cases (see `special_values`); when that time runs out before the
/// values are all found and solved, the solution is not found (`None`): the
/// generic one may be wrong at a value not reached (known bugs, batch 31: the
/// solution of `a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) = 2**n`,
/// `y(0) = 1`, was `0*zoo` at `a = -1`, the time spent on `a = 2` and `a =
/// -2`). The values which are not isolated (the
/// poles of `1/RisingFactorial(a + 1, k)` in a sum, at every negative
/// integer) are not listed: there the factors multiplying such a sum are
/// inside it, the quotients of rising factorials and of products cancelled,
/// so that the solution is right at them or undefined, never another value.
/// Nor are the zeros of the leading coefficient at the later indices (`n + m`
/// at `n = k > d`, `m = -k`, infinitely many): there the generic solution
/// satisfies the recurrence but is no longer general, a value after the zero
/// being free (`rsolve_linear`).
///
/// The polynomial part of the right-hand side gets a polynomial particular
/// solution at once when there is one. A float is the rational number it
/// stores: the recurrence of these numbers is solved and the numbers of its
/// solution are written back as floats of the largest precision of the input
/// (`y(n + 1) - y(n) - 0.5` gives `C0 + 0.5*n`; as `apart` does,
/// `docs/conventions.md`, "Floats in recurrences").
///
/// Coefficients rational in `n` and `c**n` (a `q`-difference equation, or a
/// mixed one: [`super::qrecurr`]): the solutions rational in `n` and `c**n`,
/// the q-hypergeometric and the d'Alembertian ones, a general solution when
/// they span the solutions; other coefficients which are not rational in `n`
/// give `None`. A function of more
/// arguments, `F(n + 1, x) = a(n)*F(n, phi(x))`: [`rsolve_functional`].
pub fn rsolve_linear(equation: &Basic, y: &Basic, init: Option<&[(Basic, Basic)]>) -> PolyResult<Option<Basic>> {
    // (the bug: y(n + 1) = C0*y(n) gave C0*C0**n, and with y(0) = 5 the
    // parameter was solved for, 5*5**n)
    if y.args().len() > 1 {
        return rsolve_functional(equation, y, init);
    }
    let equality: bool = matches!(equation.head(), Head::Relational(RelOp::Eq));
    let mut sides: Vec<Basic> = if equality {
        equation.args().to_vec()
    } else {
        vec![equation.clone()]
    };
    sides.extend(init.unwrap_or_default().iter().map(|(_, v)| v.clone()));
    let (rule, digits) = float_rule(&sides);
    if !rule.is_empty() {
        // the recurrence of the rational numbers the floats store, its solution written back with floats
        // (sympy/sympy#32025 PR4, PR5)
        let exact_equation: Basic = if equality {
            let exact: Vec<Basic> = equation
                .args()
                .iter()
                .map(|side| made_exact(side, &rule))
                .collect::<PolyResult<_>>()?;
            // (the node, not evaluated)
            Basic::new(Head::Relational(RelOp::Eq), exact)
        } else {
            made_exact(equation, &rule)?
        };
        let exact_init: Option<Vec<(Basic, Basic)>> = init
            .map(|init| {
                init.iter()
                    .map(|(k, v)| Ok((k.clone(), made_exact(v, &rule)?)))
                    .collect::<PolyResult<_>>()
            })
            .transpose()?;
        return rsolve_linear(&exact_equation, y, exact_init.as_deref())?
            .map(|exact| with_floats(exact, digits))
            .transpose();
    }
    let mut expressions: Vec<Basic> = vec![equation.clone(), y.clone()];
    expressions.extend(init.unwrap_or_default().iter().map(|(_, v)| v.clone()));
    let aside = crate::solvers::names::Aside::new(&expressions, &[], 0);
    if !aside.clashing() {
        return rsolve_linear_apart(equation, y, init);
    }
    let values: Option<Vec<(Basic, Basic)>> = match init {
        None => None,
        Some(init) => Some(
            init.iter()
                .map(|(k, v)| Ok((k.clone(), aside.out(v)?)))
                .collect::<PolyResult<_>>()?,
        ),
    };
    aside.solve(rsolve_linear_apart(
        &aside.out(equation)?,
        &aside.out(y)?,
        values.as_deref(),
    )?)
}

/// The solution of `F(n + 1, x) = a(n)*F(n, phi(x))`, `x` the other symbols of
/// `y = F(n, x)` and `phi` a map of them free of `n`: `F(n, x) = a(n -
/// 1)*...*a(0)*F(0, phi^n(x))`, the iterate `phi^n(x)` the solution `s(n)` of
/// `s(n + 1) = phi(s(n))`, `s(0) = x`, found component by component, each
/// linear of the first order in its own variable with the components found
/// before in its coefficients (`t -> 2*t` gives `2**n*t`, `(y, t) -> (y + 1,
/// y*t)` gives `(y + n, t*RisingFactorial(y, n))`). `F(0, x)` is given by
/// `init`, or stays. `F(n + 1, t) = F(n, 2*t)` with `F(0, t) = t` is `2**n*t`
/// (sympy/sympy#11063; SymPy answers `t`). A `ValueError` for an equation of
/// another form, `None` when an iterate is not found (`_rsolve_functional`).
fn rsolve_functional(equation: &Basic, y: &Basic, init: Option<&[(Basic, Basic)]>) -> PolyResult<Option<Basic>> {
    use crate::core::expr::coeff;
    let refused = |message: String| -> PolyResult<Option<Basic>> { Err(PolyError::Value(message)) };
    let Head::Undefined(function) = y.head() else {
        return refused(format!("{} is not an undefined function", y));
    };
    let n: &Basic = &y.args()[0];
    let symbols: Vec<Basic> = y.args()[1..].to_vec();
    let distinct: BTreeSet<&Basic> = symbols.iter().collect();
    if !n.is_symbol()
        || !symbols.iter().all(|v| v.is_symbol())
        || distinct.len() != symbols.len()
        || distinct.contains(n)
    {
        return refused(format!("{} is not a function of distinct symbols", y));
    }
    let expr: Basic = if matches!(equation.head(), Head::Relational(crate::core::basic::RelOp::Eq)) {
        sub(&equation.args()[0], &equation.args()[1])?
    } else {
        equation.clone()
    };
    let known: Vec<Basic> = applications(&expr, y);
    let mut arguments: Vec<Basic> = vec![add(&[n.clone(), int(1)])?];
    arguments.extend(symbols.iter().cloned());
    let ahead: Basic = function.apply(arguments)?;
    let behind: Vec<&Basic> = known.iter().filter(|t| **t != ahead).collect();
    if !known.contains(&ahead) || behind.len() != 1 || behind[0].args()[0] != *n {
        return refused(format!("the equation is not F(n + 1, x) = a(n)*F(n, phi(x)) in {}", y));
    }
    let back: &Basic = behind[0];
    let phi: &[Basic] = &back.args()[1..];
    if phi.iter().any(|p| p.has(n)) {
        return refused(format!("the map of the arguments depends on {}", n));
    }
    let dummy = |name: &str| crate::core::symbol::Dummy::new(name, &[]).0;
    let (u, w): (Basic, Basic) = (dummy("u"), dummy("w"));
    let rule: HashMap<Basic, Basic> = HashMap::from([(ahead.clone(), u.clone()), (back.clone(), w.clone())]);
    let linear: Basic = expand(&expr.xreplace(&rule))?;
    let (c1, c0): (Basic, Basic) = (coeff(&linear, &u)?, coeff(&linear, &w)?);
    let explained: Basic = add(&[mul(&[c1.clone(), u.clone()])?, mul(&[c0.clone(), w.clone()])?])?;
    if expand(&sub(&linear, &explained)?)? != Basic::zero()
        || [&c1, &c0].iter().any(|c| c.has(&u) || c.has(&w))
        || c1 == Basic::zero()
    {
        return refused(format!("the equation is not linear and homogeneous in {}", y));
    }
    let a: Basic = crate::polys::polytools::cancel(&div(&neg(&c0)?, &c1)?, &[])?;
    let free: BTreeSet<Basic> = a.free_symbols();
    if symbols.iter().any(|v| free.contains(v)) {
        return Ok(None); // a coefficient depending on the arguments is not handled
    }
    // the iterates, component by component
    let sequence = Arc::new(crate::core::basic::UndefinedFunction::new("s", None, &[]));
    let mut orbit: HashMap<Basic, Basic> = HashMap::new();
    while orbit.len() < symbols.len() {
        let mut progress: bool = false;
        for (v, p) in symbols.iter().zip(phi) {
            if orbit.contains_key(v) {
                continue;
            }
            let mut others: BTreeSet<Basic> = p.free_symbols();
            others.remove(v);
            if !others.iter().all(|o| orbit.contains_key(o)) {
                continue;
            }
            let slope: Basic = coeff(p, v)?;
            let rest: Basic = expand(&sub(p, &mul(&[slope.clone(), v.clone()])?)?)?;
            if rest.has(v) || slope.has(v) {
                return Ok(None);
            }
            let known: HashMap<Basic, Basic> = others.iter().map(|o| (o.clone(), orbit[o].clone())).collect();
            let at = |e: Basic| sequence.apply(vec![e]);
            let here: Basic = at(n.clone())?;
            let step: Basic = sub(
                &sub(
                    &at(add(&[n.clone(), int(1)])?)?,
                    &mul(&[slope.xreplace(&known), here.clone()])?,
                )?,
                &rest.xreplace(&known),
            )?;
            let Some(found) = rsolve_linear(&step, &here, Some(&[(at(int(0))?, v.clone())]))? else {
                return Ok(None);
            };
            if !applications(&found, &here).is_empty() {
                return Ok(None);
            }
            orbit.insert(v.clone(), found);
            progress = true;
        }
        if !progress {
            return Ok(None);
        }
    }
    let start: Basic = match init {
        Some(init) => {
            let shown = || {
                let parts: Vec<String> = init.iter().map(|(p, v)| format!("{}: {}", p, v)).collect();
                format!("{{{}}}", parts.join(", "))
            };
            let [(point, value)] = init else {
                return refused(format!("the initial value is F(0, x): {}", shown()));
            };
            if point.args().first() != Some(&int(0)) || point.args().len() != y.args().len() {
                return refused(format!("the initial value is F(0, x): {}", shown()));
            }
            let rule: HashMap<Basic, Basic> = point.args()[1..]
                .iter()
                .zip(&symbols)
                .filter(|(p, _)| p.is_symbol())
                .map(|(p, v)| (p.clone(), orbit[v].clone()))
                .collect();
            if rule.len() != symbols.len() {
                return refused(format!("the initial value is F(0, x) at distinct symbols: {}", point));
            }
            value.xreplace(&rule)
        }
        None => {
            let mut arguments: Vec<Basic> = vec![int(0)];
            arguments.extend(symbols.iter().map(|v| orbit[v].clone()));
            function.apply(arguments)?
        }
    };
    if a == Basic::one() {
        return Ok(Some(start));
    }
    let k: Basic = dummy("k");
    let limit = (k.clone(), int(0), sub(n, &int(1))?);
    let factor: Basic = crate::concrete::products::product(&subs(&a, n, &k)?, &limit)?;
    mul(&[factor, start]).map(Some)
}

/// [`rsolve_linear`] for an equation without symbols named as the constants
/// of the solution (`_rsolve_linear`).
fn rsolve_linear_apart(equation: &Basic, y: &Basic, init: Option<&[(Basic, Basic)]>) -> PolyResult<Option<Basic>> {
    let (coefficients, rhs, n) = parse(equation, y)?;
    let mut points: Option<Points> = None;
    if let Some(init) = init {
        let mut found: Points = Points::new();
        for (point, given) in init {
            // (sympy/sympy#32025 RH11: a key 1.9 raised AttributeError, a value z(1) of another function was read as
            // y(1))
            let at: Option<i64> = if same_function(point, y) && point.args().len() == 1 {
                integer_value(&point.args()[0])
            } else {
                None
            };
            let Some(at) = at else {
                return Err(PolyError::Value(format!(
                    "the initial values must be values of {} at integers: {}",
                    y, point
                )));
            };
            if given.has(&n) {
                // a value depending on the index is not a constant of the
                // solution: substituting it gives a sequence which does not
                // satisfy the recurrence
                return Err(PolyError::Value(format!(
                    "the initial value of {} depends on {}: {}",
                    point, n, given
                )));
            }
            found.insert(at, given.clone());
        }
        points = Some(found);
    }
    let problem: Basic = if matches!(equation.head(), Head::Relational(crate::core::basic::RelOp::Eq)) {
        sub(&equation.args()[0], &equation.args()[1])?
    } else {
        equation.clone()
    };
    let mut exprs: Vec<Basic> = coefficients.clone();
    exprs.push(rhs.clone());
    exprs.extend(points.iter().flat_map(|p| p.values().cloned()));
    let algebraic: Vec<Basic> = algebraic_generators(&exprs, &n);
    if !algebraic.is_empty() {
        // the field of the coefficients has no native form
        return algebraic_as_parameters(&coefficients, &rhs, &n, points.as_ref(), &problem, &algebraic);
    }
    if coefficients[0] == Basic::zero() {
        // the least shift is above y(n): the first values are free
        return free_head(&coefficients, &rhs, &n, points.as_ref(), &problem);
    }
    solution(&coefficients, &rhs, &n, points.as_ref(), &problem)
}

/// Whether `e` is a radical `b**(p/q)` of a rational number.
fn is_radical(e: &Basic) -> bool {
    e.is_pow() && is_rational_node(&e.args()[0]) && is_rational_node(&e.args()[1]) && !is_integer_node(&e.args()[1])
}

/// The algebraic numbers (radicals `b**(p/q)` of rationals, `I`) of `exprs`
/// when [`context`] has no field for them: with parameters, or more than one
/// (two radicals of different bases, or a radical and `I`); empty otherwise
/// (`_algebraic_generators`).
fn algebraic_generators(exprs: &[Basic], n: &Basic) -> Vec<Basic> {
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    let mut bases: BTreeSet<Basic> = BTreeSet::new();
    let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
    let mut imaginary: bool = false;
    for e in exprs {
        for atom in e.atoms(Some(&is_radical)) {
            bases.insert(atom.args()[0].clone());
            found.insert(atom);
        }
        imaginary = imaginary || e.has(&i_unit);
    }
    if found.is_empty() && !imaginary {
        return Vec::new();
    }
    let with_parameters: bool = exprs.iter().any(|e| e.free_symbols().iter().any(|s| s != n));
    if !with_parameters && bases.len() + usize::from(imaginary) <= 1 {
        return Vec::new();
    }
    let mut numbers: Vec<Basic> = found.into_iter().collect();
    numbers.sort_by_cached_key(|e| e.to_string());
    if imaginary {
        numbers.push(i_unit);
    }
    numbers
}

/// The solution with each algebraic number of `algebraic` written as a new
/// parameter, solved over the rational functions of the parameters, and the
/// numbers put back. A solution for indeterminate parameters is one at every
/// value at which it is defined, the algebraic numbers among them; the values
/// at which it is not, or is no longer general (the Casoratian of its
/// solutions zero there: `r = sqrt(2)` for the roots `r` and `sqrt(2)` of a
/// characteristic polynomial written with `r` for `sqrt(2)`), are the cases of
/// [`solution`], solved at the point: put back, a case `Eq(r, sqrt(2))` holds
/// and the others which fix `r` do not. The result is checked again, by the
/// recurrence at sample values of the other parameters
/// (`_algebraic_as_parameters`).
fn algebraic_as_parameters(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
    problem: &Basic,
    algebraic: &[Basic],
) -> PolyResult<Option<Basic>> {
    use crate::numbers::{denom, numer};
    let mut names: BTreeSet<String> = BTreeSet::new();
    for e in coefficients.iter().chain([rhs]) {
        names.extend(e.free_symbols().iter().map(symbol_name));
    }
    let unused = |name: String| -> String {
        let mut name: String = name;
        while names.contains(&name) {
            name = format!("_{}", name);
        }
        name
    };
    // the radicals as products of powers of the roots p**(1/Q) of the primes p
    // of their bases (and of -1), so that sqrt(6) is sqrt(2)*sqrt(3)
    let mut exponents: BTreeMap<Int, Int> = BTreeMap::new();
    let mut parts: Vec<(Basic, Vec<(Int, Int)>)> = Vec::new();
    for number in algebraic.iter().filter(|e| is_radical(e)) {
        let base: &Rat = number.args()[0].as_rational().expect("a rational base");
        let exponent: &Rat = number.args()[1].as_rational().expect("a rational exponent");
        let (p, q): (Int, Int) = (numer(base), denom(base));
        let mut primes: Vec<(Int, Int)> = Vec::new();
        if crate::numbers::is_negative(&p) {
            primes.push((Int::from(-1), Int::ONE));
        }
        for (prime, e) in crate::ntheory::factor_::factorint(&crate::numbers::abs(&p), None) {
            primes.push((prime, Int::from(e)));
        }
        for (prime, e) in crate::ntheory::factor_::factorint(&q, None) {
            primes.push((prime, -Int::from(e)));
        }
        let d: Int = denom(exponent);
        for (prime, _) in &primes {
            let known: Int = exponents.get(prime).cloned().unwrap_or(Int::ONE);
            let common: Int = crate::numbers::gcd(&known, &d);
            exponents.insert(prime.clone(), known * &d / common);
        }
        parts.push((number.clone(), primes));
    }
    let mut generators: BTreeMap<Int, Basic> = BTreeMap::new();
    let mut back: Vec<(Basic, Basic)> = Vec::new();
    for (i, (prime, q)) in exponents.iter().enumerate() {
        let generator: Basic = symbol(&unused(format!("_algebraic{}", i)));
        generators.insert(prime.clone(), generator.clone());
        back.push((
            generator,
            pow(&Basic::integer(prime.clone()), &Basic::rational(Int::ONE, q.clone())?)?,
        ));
    }
    let mut replacements: HashMap<Basic, Basic> = HashMap::new();
    for (number, primes) in &parts {
        let exponent: &Rat = number.args()[1].as_rational().expect("a rational exponent");
        let mut powers: Vec<Basic> = Vec::new();
        for (prime, e) in primes {
            // (exact: the denominator of the exponent divides the root)
            let k: Int = e * numer(exponent) * &exponents[prime] / denom(exponent);
            powers.push(pow(&generators[prime], &Basic::integer(k))?);
        }
        replacements.insert(number.clone(), mul(&powers)?);
    }
    let i_unit: Basic = Basic::atom(Head::ImaginaryUnit);
    if algebraic.contains(&i_unit) {
        let imaginary: Basic = symbol(&unused("_imaginary".to_string()));
        replacements.insert(i_unit.clone(), imaginary.clone());
        back.push((imaginary, i_unit));
    }
    let out = |e: &Basic| -> Basic { e.xreplace(&replacements) };
    let replaced: Vec<Basic> = coefficients.iter().map(out).collect();
    let given: Option<Points> = points.map(|p| p.iter().map(|(k, v)| (*k, out(v))).collect());
    // (the least shift above y(n): the first values are free)
    let found: Option<Basic> = if replaced[0] == Basic::zero() {
        free_head(&replaced, &out(rhs), n, given.as_ref(), &out(problem))?
    } else {
        solution(&replaced, &out(rhs), n, given.as_ref(), &out(problem))?
    };
    let Some(found) = found else {
        return Ok(None);
    };
    let value: Basic = crate::core::subs::subs_mapping(&found, &back)?;
    let free: BTreeSet<Basic> = value.free_symbols();
    if back.iter().any(|(s, _)| free.contains(s)) || !spot_checked(&value, coefficients, rhs, n, points)? {
        return Ok(None);
    }
    Ok(Some(value))
}

/// Whether `value` satisfies the recurrence at `n = 0, ..., d + 5` and takes
/// the initial values, exactly, at two sample points of the parameters (other
/// than the constants `C0, C1, ...`, set to small integers)
/// (`_spot_checked`).
fn spot_checked(
    solution: &Basic,
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
) -> PolyResult<bool> {
    let mut free: BTreeSet<Basic> = BTreeSet::new();
    for e in coefficients
        .iter()
        .chain([rhs, solution])
        .chain(points.into_iter().flat_map(|p| p.values()))
    {
        free.extend(e.free_symbols().into_iter().filter(|s| s != n));
    }
    let mut symbols: Vec<Basic> = free.into_iter().collect();
    symbols.sort_by_cached_key(symbol_name);
    let d: i64 = coefficients.len() as i64 - 1;
    for sample in 0..2 {
        let mut point: HashMap<Basic, Basic> = HashMap::new();
        for (i, s) in symbols.iter().enumerate() {
            let i: i64 = i as i64;
            let at: Basic = if super::names::is_constant_name(&symbol_name(s)) {
                int(i + 2 + sample)
            } else {
                Basic::rational(Int::from(7 + 3 * i + sample), Int::from(3 + sample))?
            };
            point.insert(s.clone(), at);
        }
        let at: Basic = solution.xreplace(&point);
        let mut values: BTreeMap<i64, Basic> = BTreeMap::new();
        for m in 0..d + 6 + d {
            let v: Basic = normal(&value(&at, n, m)?)?;
            if not_finite(&v) || has_undefined(&v) {
                return Ok(false);
            }
            values.insert(m, v);
        }
        for m in 0..d + 6 {
            let mut terms: Vec<Basic> = Vec::new();
            for (i, c) in coefficients.iter().enumerate() {
                terms.push(mul(&[
                    subs(&c.xreplace(&point), n, &int(m))?,
                    values[&(m + i as i64)].clone(),
                ])?);
            }
            let residual: Basic = sub(&add(&terms)?, &subs(&rhs.xreplace(&point), n, &int(m))?)?;
            if !is_zero(&normal(&evaluated(&residual)?)?)? {
                return Ok(false);
            }
        }
        for (k, v) in points.into_iter().flatten() {
            let given: Basic = match values.get(k) {
                Some(known) => known.clone(),
                None => normal(&value(&at, n, *k)?)?,
            };
            if !is_zero(&normal(&sub(&given, &v.xreplace(&point))?)?)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The value of an integer node.
pub(crate) fn integer_value(e: &Basic) -> Option<i64> {
    if is_integer_node(e) {
        integer_of(e)
    } else {
        None
    }
}

pub(crate) fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

/// The node of the cases, not evaluated (`Piecewise`): the last branch
/// stays when it is equal to the one before.
pub(crate) fn piecewise(cases: &[(Basic, Basic)]) -> Basic {
    use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
    piecewise_node(cases.iter().map(|(e, c)| expr_cond_pair(e, c)).collect())
}

/// The pairs of a `Piecewise`, `None` for another expression.
pub(crate) fn pairs_of(e: &Basic) -> Option<Vec<(Basic, Basic)>> {
    if !matches!(e.head(), Head::Piecewise) {
        return None;
    }
    Some(
        e.args()
            .iter()
            .map(|p| (p.args()[0].clone(), p.args()[1].clone()))
            .collect(),
    )
}

pub(crate) fn at_index(n: &Basic, m: i64) -> R {
    crate::core::relational::eq(n, &int(m))
}

/// The solution of [`rsolve_linear`] with a case for each isolated value of
/// the parameters at which the generic one is undefined or no longer general
/// (the Casoratian of its fundamental system zero there: two characteristic
/// roots which coincide, `C0 + C1*a**n` at `a = 1`), solved again at the
/// point ([`solution_at`]) (`_solution`).
fn solution(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
    problem: &Basic,
) -> PolyResult<Option<Basic>> {
    use crate::special_values::{points_of_inner_sums, undefined_at, with_complete_special_values, Point};
    let Some(Generic {
        value,
        valid,
        constants,
        divisors,
    }) = generic_solution(coefficients, rhs, n, points)?
    else {
        return Ok(None);
    };
    let mut free: BTreeSet<Basic> = rhs.free_symbols();
    for e in coefficients.iter().chain(points.into_iter().flat_map(|p| p.values())) {
        free.extend(e.free_symbols());
    }
    let mut parameters: Vec<Basic> = free
        .into_iter()
        .filter(|s| matches!(s.head(), Head::Symbol(_)) && s != n)
        .collect();
    parameters.sort_by_cached_key(symbol_name);
    if parameters.is_empty() {
        return Ok(Some(value));
    }
    // the sums and products are closed forms here, not unevaluated
    // fallbacks: they are masked, so that the poles outside them are found,
    // and the points at which their terms are undefined are candidates
    let mut inner: Vec<Basic> = value.atoms(Some(&|e: &Basic| matches!(e.head(), Head::Sum | Head::Product)));
    inner.sort_by_cached_key(|s| s.to_string());
    let mut masks: HashMap<Basic, Basic> = HashMap::new();
    let mut unmasks: HashMap<Basic, Basic> = HashMap::new();
    for (i, s) in inner.iter().enumerate() {
        let d: Basic = crate::core::symbol::Dummy::new(&format!("s{}", i), &[]).0;
        masks.insert(s.clone(), d.clone());
        unmasks.insert(d, s.clone());
    }
    let masked: Basic = if masks.is_empty() {
        value
    } else {
        value.xreplace(&masks)
    };
    // the cases of the first values, Eq(n, m), are not branches in the
    // parameters: the special values are those of the last branch and of the
    // values of the cases (the point is degenerate whichever n)
    let mut heads: Vec<(Basic, Basic)> = Vec::new();
    let mut tail: Basic = masked.clone();
    if let Some(mut pairs) = pairs_of(&masked) {
        let on_n_only = |c: &Basic| c.free_symbols().iter().all(|s| s == n);
        let (last, last_condition) = pairs.pop().expect("a branch");
        if last_condition == crate::core::logic::true_() && pairs.iter().all(|(_, c)| on_n_only(c)) {
            heads = pairs;
            tail = last;
        }
    }
    let unmasked = |e: &Basic| -> Basic {
        if unmasks.is_empty() {
            e.clone()
        } else {
            e.xreplace(&unmasks)
        }
    };
    let compute = |point: &Point, _: &[Basic]| -> PolyResult<Option<Basic>> {
        solution_at(coefficients, rhs, n, points, problem, point)
    };
    let defined = |point: &Point| -> bool {
        // the equation itself, and the initial values, defined at the point
        let fails = |e: &Basic| undefined_at(e, point).unwrap_or(true);
        !fails(problem) && !points.into_iter().flat_map(|p| p.values()).any(fails)
    };
    let on_parameters = |e: &Basic| {
        let free: BTreeSet<Basic> = e.free_symbols();
        parameters.iter().any(|p| free.contains(p))
    };
    let degenerate = |branch: &Basic| -> PolyResult<Vec<Basic>> {
        let e: Basic = unmasked(branch);
        let present: Vec<Basic> = constants.iter().filter(|c| e.has(c)).cloned().collect();
        let mut parts: Vec<Basic> = casoratian(&e, n, &present, valid)?;
        parts.extend(vanishing_factors(&e, n, &present)?);
        // the pivots of the equations of the first values: where one
        // vanishes, a value is free or the constants are not determined
        parts.extend(divisors.iter().filter(|d| on_parameters(d)).cloned());
        for point in points_of_inner_sums(&e, &parameters, None)? {
            if let [(p, v)] = point.as_slice() {
                parts.push(sub(p, v)?);
            }
        }
        // the first values: a rising factorial of a parameter whose length is
        // a negative integer there has poles, RisingFactorial(a + 1, -1) =
        // 1/a at n = 0, which a factor 1/factorial(-1) = 0 next to it hides
        // from the value at generic points (the bug: the solution of
        // (n + 1)*y(n + 2) - (2*n + a + 1)*y(n + 1) + (n + a)*y(n) = 0 with
        // y(0) = 2, y(1) = 0, 2 - 2*RisingFactorial(a + 1, n - 1)/(n - 1)!,
        // had no case a = 0, where it is 0 at n = 0)
        let mut first: BTreeSet<i64> = (0..valid + coefficients.len() as i64 - 1).collect();
        first.extend(points.into_iter().flat_map(|p| p.keys().copied()));
        for m in first {
            let at_m: Basic = e.xreplace(&HashMap::from([(n.clone(), int(m))]));
            for r in at_m.atoms(Some(&|e: &Basic| e.is_function(Function::RisingFactorial))) {
                if on_parameters(&r) {
                    let pole: Basic = denom_of(&doit(&r)?)?;
                    if on_parameters(&pole) {
                        parts.push(pole);
                    }
                }
            }
            // a power of a parameter whose exponent is negative there,
            // (2*a)**(n/2 - 1/2) at n = 0 in the section of an interlacing
            // which the indicator of its class multiplies by 0 (the bug: the
            // solution of y(n + 2) = a*(n + 1)*y(n) had no case a = 0, where
            // it is 0*zoo at n = 0)
            for node in at_m.atoms(Some(&|e: &Basic| e.is_pow())) {
                if crate::core::expr::is(&node.args()[1], Predicate::negative) == Some(true)
                    && on_parameters(&node.args()[0])
                {
                    parts.push(node.args()[0].clone());
                }
            }
        }
        let mut powers: Vec<Basic> = branch.atoms(Some(&|e: &Basic| e.is_pow()));
        for (h, _) in &heads {
            powers.extend(h.atoms(Some(&|e: &Basic| e.is_pow())));
        }
        powers.sort_by_cached_key(|p| p.to_string());
        powers.dedup();
        for node in powers {
            let base: &Basic = &node.args()[0];
            if crate::core::expr::is(&node.args()[1], Predicate::negative) == Some(true) && on_parameters(base) {
                // a denominator: its zeros are candidates whether or not the
                // substitution shows the 0 (at a = b + 1, the denominator
                // a**2 - a*b - 2*a + b + 1 is not expanded to 0)
                parts.push(base.clone());
                // a rising factorial (x)_n in it vanishes at x = 0 (and at
                // the negative integers, which are not isolated: not listed)
                for r in base.atoms(Some(&|e: &Basic| e.is_function(Function::RisingFactorial))) {
                    if on_parameters(&r.args()[0]) {
                        parts.push(r.args()[0].clone());
                    }
                }
            }
        }
        Ok(parts)
    };
    // (a marker, so that no case equal to the last branch merges with it: the
    // cases of the first values go between them)
    let marked: Basic = if heads.is_empty() {
        masked.clone()
    } else {
        add(&[tail.clone(), crate::core::symbol::Dummy::new("generic", &[]).0])?
    };
    // (complete: when the time of the cases runs out before every special value is decided, no solution rather
    // than the generic one, which may be wrong at a value not reached; known bugs, batch 31: 0*zoo at a = -1 for
    // a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) = 2**n, y(0) = 1, when the time went to a = 2 and -2)
    let Some(cases) = with_complete_special_values(
        &marked,
        &parameters,
        &[],
        &compute,
        Some(&defined),
        false,
        None,
        true,
        Some(&degenerate),
        false,
        &[],
        MAX_POINTS,
        false,
        true,
    )?
    else {
        return Ok(None);
    };
    if heads.is_empty() {
        return Ok(Some(unmasked(&cases)));
    }
    if cases == marked {
        return Ok(Some(unmasked(&masked)));
    }
    let Some(mut pairs) = pairs_of(&cases) else {
        return Ok(None);
    };
    let (last, last_condition) = pairs.pop().expect("a branch");
    let marker: BTreeSet<Basic> = marked
        .free_symbols()
        .difference(&tail.free_symbols())
        .cloned()
        .collect();
    if last_condition != crate::core::logic::true_()
        || last != marked
        || pairs.iter().any(|(e, c)| marker.iter().any(|m| e.has(m) || c.has(m)))
    {
        return Ok(None);
    }
    pairs.extend(heads);
    pairs.push((tail, crate::core::logic::true_()));
    Ok(Some(unmasked(&piecewise(&pairs))))
}

/// The Casoratian of the solutions multiplying the `constants` in
/// `general`, at `n = start`, whose zeros are the values of the parameters
/// at which they are no longer independent (an empty list without constants)
/// (`_casoratian`).
pub(crate) fn casoratian(general: &Basic, n: &Basic, constants: &[Basic], start: i64) -> PolyResult<Vec<Basic>> {
    if constants.is_empty() {
        return Ok(Vec::new());
    }
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for i in 0..constants.len() {
        let at: Basic = value(general, n, start + i as i64)?;
        rows.push(
            constants
                .iter()
                .map(|c| normal(&diff(&at, c)?))
                .collect::<PolyResult<_>>()?,
        );
    }
    Ok(vec![normal(&crate::solvers::ode_cases::determinant(&rows)?)?])
}

/// The solution of the recurrence at a point of its parameters, `None` when
/// there is none in closed form or the initial values contradict it there.
/// The coefficients which vanish there are dropped: the leading ones lower
/// the order, and when the trailing ones `p_0, ..., p_{k - 1}` vanish the
/// values `y(0), ..., y(k - 1)` are free (or given) and `y(n + k)` satisfies
/// a recurrence of a lower order (`_solution_at`).
fn solution_at(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
    problem: &Basic,
    point: &[(Basic, Basic)],
) -> PolyResult<Option<Basic>> {
    let here = |e: &Basic| crate::core::subs::subs_mapping(e, point);
    let mut at: Vec<Basic> = coefficients
        .iter()
        .map(|c| normal(&here(c)?))
        .collect::<PolyResult<_>>()?;
    let rhs_at: Basic = expand(&here(rhs)?)?;
    let points_at: Option<Points> = match points {
        None => None,
        Some(points) => Some(
            points
                .iter()
                .map(|(m, v)| Ok((*m, normal(&here(v)?)?)))
                .collect::<PolyResult<_>>()?,
        ),
    };
    let problem_at: Basic = here(problem)?;
    while at.last().is_some_and(|c| *c == Basic::zero()) {
        at.pop();
    }
    if at.is_empty() {
        return Ok(None);
    }
    if let Some(given) = points_at.as_ref().filter(|p| !p.is_empty()) {
        if at[0] != Basic::zero() && at.len() > 1 {
            // the initial values which contradict the recurrence at its first
            // indices, found by running it before solving (the bug: at a = 2
            // and a = -2, where y(0) = 1 contradicts -2**n + a*(a + n)*y(n) +
            // (n - a + 2)*(n + a + 2)*y(n + 1) = 0, the solution took seconds
            // to fail, the budget of the cases ran out, and a = -1, where the
            // generic solution is 0*Sum(... k/(a + 1) ...), got no case)
            let last: i64 = given.keys().next_back().copied().unwrap_or(0) + 2 * at.len() as i64 + QUICK_RUN;
            match iterated(&at, &rhs_at, n, given, last) {
                Ok(_) => {}
                Err(PolyError::Value(_)) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    }
    let found: PolyResult<Option<Basic>> = if at[0] != Basic::zero() && at.len() > 1 {
        solution(&at, &rhs_at, n, points_at.as_ref(), &problem_at)
    } else {
        free_head(&at, &rhs_at, n, points_at.as_ref(), &problem_at)
    };
    match found {
        // the initial values contradict the recurrence at the point
        Err(PolyError::Value(_)) => Ok(None),
        other => other,
    }
}

/// The solution of `sum at[i] y(n + i) = rhs_at` for `n >= 0` when the
/// trailing coefficients `at[0], ..., at[k - 1]` are zero (or the order is
/// zero): the values `y(0), ..., y(k - 1)` appear in no equation and are free
/// (a constant, or their initial value), `y(n + k)` satisfies the recurrence
/// of the other coefficients. A `Value` error when the initial values
/// contradict it (`_free_head`).
fn free_head(
    at: &[Basic],
    rhs_at: &Basic,
    n: &Basic,
    points_at: Option<&Points>,
    problem_at: &Basic,
) -> PolyResult<Option<Basic>> {
    let Some(k) = at.iter().position(|c| *c != Basic::zero()) else {
        return Ok(None);
    };
    let shifted: Option<Points> = points_at.map(|points| {
        points
            .iter()
            .filter(|(m, _)| **m >= k as i64)
            .map(|(m, v)| (m - k as i64, v.clone()))
            .collect()
    });
    let found: Option<Basic> = if at.len() == k + 1 {
        order_zero(&at[k], rhs_at, n, shifted.as_ref())?
    } else {
        let given: Option<&Points> = shifted.as_ref().filter(|p| !p.is_empty());
        solution(&at[k..], rhs_at, n, given, problem_at)?
    };
    let Some(inner) = found else {
        return Ok(None);
    };
    if k == 0 {
        return Ok(Some(inner));
    }
    // the free values y(0), ..., y(k - 1) get the constants after those of
    // the solution from y(k) on
    let used: BTreeSet<String> = inner.free_symbols().iter().map(symbol_name).collect();
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let mut index: usize = at.len() - 1 - k;
    for m in 0..k as i64 {
        if let Some(v) = points_at.and_then(|p| p.get(&m)) {
            cases.push((v.clone(), at_index(n, m)?));
            continue;
        }
        while used.contains(&format!("C{}", index)) {
            index += 1;
        }
        cases.push((symbol(&format!("C{}", index)), at_index(n, m)?));
        index += 1;
    }
    let moved: Basic = subs(&inner, n, &sub(n, &int(k as i64))?)?;
    match pairs_of(&moved) {
        // (the cases of the free values of an equation of order zero)
        Some(pairs) => cases.extend(pairs),
        None => cases.push((moved, crate::core::logic::true_())),
    }
    Ok(Some(piecewise(&cases)))
}

fn inconsistent() -> PolyError {
    PolyError::Value("the initial values are inconsistent with the recurrence".to_string())
}

/// The solution `rhs/p` of `p(n) y(n) = rhs(n)`: at a nonnegative integer
/// zero `m` of `p` where `rhs` vanishes, `y(m)` is free (a constant, or its
/// initial value), a case of its own; `None` when `rhs` does not vanish there
/// (no solution) or the zeros are not found; `Value` when an initial value
/// differs from it. (The bug: `None` at any such zero, so that
/// `a*y(n + 1) = n*(n + 2)*y(n) + n` had no case at `a = 0`, where `y(0)` is
/// free and `y(n) = -1/(n + 2)` after.) (`_order_zero`)
fn order_zero(p: &Basic, rhs: &Basic, n: &Basic, points: Option<&Points>) -> PolyResult<Option<Basic>> {
    use crate::polys::polyroots::roots;
    let quotient: Basic = normal(&div(rhs, p)?)?;
    let mut free: Vec<i64> = Vec::new();
    if p.has(n) {
        let zeros = match roots(p, std::slice::from_ref(n), true, true, None) {
            Ok(zeros) => zeros,
            Err(e) if soft_failure(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        free = zeros
            .iter()
            .filter_map(|(r, _)| integer_value(r))
            .filter(|v| *v >= 0)
            .collect();
        free.sort_unstable();
        for m in &free {
            if !is_zero(&value(rhs, n, *m)?)? {
                return Ok(None);
            }
        }
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    let mut index: usize = 0;
    for m in &free {
        if let Some(v) = points.and_then(|p| p.get(m)) {
            cases.push((v.clone(), at_index(n, *m)?));
        } else {
            cases.push((symbol(&format!("C{}", index)), at_index(n, *m)?));
            index += 1;
        }
    }
    for (m, v) in points.into_iter().flatten() {
        if !free.contains(m) && !is_zero(&sub(&value(&quotient, n, *m)?, v)?)? {
            return Err(inconsistent());
        }
    }
    if cases.is_empty() {
        return Ok(Some(quotient));
    }
    cases.push((quotient, crate::core::logic::true_()));
    Ok(Some(piecewise(&cases)))
}

/// The solution for generic values of the parameters ([`generic_solution`]).
pub(crate) struct Generic {
    pub(crate) value: Basic,
    /// The index from which it satisfies the recurrence.
    pub(crate) valid: i64,
    /// The constants of the general solution.
    pub(crate) constants: Vec<Basic>,
    /// The pivots of the equations of its first values ([`head_solved`]),
    /// whose zeros are special values of the parameters.
    pub(crate) divisors: Vec<Basic>,
}

/// The solution of [`rsolve_linear`] for generic values of the parameters
/// (`_generic_solution`).
fn generic_solution(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
) -> PolyResult<Option<Generic>> {
    let rational = |c: &Basic| {
        crate::core::expr::polynomial_like(c, std::slice::from_ref(n), crate::core::expr::PolynomialKind::Rational)
            == Some(true)
    };
    if !coefficients.iter().all(rational) {
        // coefficients rational in c**n (V309 of the SymPy test dump), or in n
        // and c**n together: the q-difference and mixed solver of
        // solvers/qrecurr; other coefficients (factorials) have no solver here
        // (the bug: ValueError "the coefficients must be rational functions of
        // n")
        return super::qrecurr::q_generic_solution(coefficients, rhs, n, points);
    }
    let (coefficients, rhs) = &without_content(coefficients, rhs, n)?;
    let mut terms: Vec<Basic> = Vec::new();
    // the terms with a power 0**(n - m) (a parameter base taken at zero:
    // a**n at a = 0) are nonzero at n = m only: the closed form is that of
    // the other terms, from m + 1 on
    let mut impulses: Vec<i64> = Vec::new();
    if *rhs != Basic::zero() {
        for term in terms_of(&expand(rhs)?) {
            match impulse(&term, n)? {
                Impulse::Smooth => terms.extend(split_sum(&term)?),
                Impulse::Undefined => return Ok(None),
                Impulse::Vanishing => {}
                Impulse::At(m) => impulses.push(m),
            }
        }
    }
    // the polynomial part of the right-hand side at once, by a polynomial solution (sympy/sympy#32025 PR1, RH7: term
    // by term each monomial got a d'Alembertian particular solution, harmonic numbers which cancel, in minutes with a
    // parameter)
    let (polynomials, others): (Vec<Basic>, Vec<Basic>) = terms.iter().cloned().partition(|t| is_polynomial(t, n));
    let polynomial_part: Option<Basic> = polynomial_particular_solution(coefficients, &polynomials, n)?;
    if polynomial_part.is_some() {
        terms = others;
    }
    let ratios: Vec<Option<Basic>> = terms
        .iter()
        .map(|t| hypergeometric_ratio(t, n))
        .collect::<PolyResult<_>>()?;
    // the terms which are not hypergeometric: d'Alembertian ones, with an
    // annihilator built from first order factors
    let mut annihilators: Vec<Option<Annihilator>> = Vec::new();
    for (term, ratio) in terms.iter().zip(&ratios) {
        annihilators.push(match ratio {
            Some(_) => None,
            None => match annihilator(term, n, 0)? {
                None => return Ok(None),
                found => found,
            },
        });
    }
    let mut exprs: Vec<Basic> = coefficients.to_vec();
    exprs.extend(ratios.iter().flatten().cloned());
    exprs.extend(annihilators.iter().flatten().flat_map(|a| a.0.iter().cloned()));
    let context: Context = context(&exprs, n)?;
    let operator: Operator = context.operator(coefficients, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    let order: usize = operator.order() as usize;
    let mut with_rhs: Vec<Basic> = coefficients.to_vec();
    with_rhs.push(rhs.clone());
    let avoid: BTreeSet<Basic> = avoided(&with_rhs, n);
    let mut homogeneous: Vec<Basic> = Vec::new();
    // the index from which every solution satisfies the recurrence
    let mut valid: i64 = impulses.iter().map(|m| m + 1).max().unwrap_or(0);
    for (expr, start) in solution_records(&context, coefficients, n, &avoid, Kind::Liouvillian)? {
        let closed: Basic = closed_form(&context.rename(&expr)?)?;
        if hidden_zeros(&closed) {
            // wrong values at a family of values of the parameters
            continue;
        }
        homogeneous.push(closed);
        valid = valid.max(start);
    }
    if homogeneous.len() < order {
        return Ok(None);
    }
    let mut particular: Basic = match &polynomial_part {
        Some(part) => context.rename(part)?,
        None => Basic::zero(),
    };
    for ((term, ratio), annihilator) in terms.iter().zip(&ratios).zip(&annihilators) {
        let found: Option<Solution> = match (ratio, annihilator) {
            (Some(ratio), _) => operator.particular(&context.rename(term)?, &context.rename(ratio)?, &avoid)?,
            (None, Some((coefficients, first))) => {
                let renamed: Vec<Basic> = coefficients
                    .iter()
                    .map(|c| context.rename(c))
                    .collect::<PolyResult<_>>()?;
                operator.particular_annihilated(&context.rename(term)?, &renamed, *first, &avoid)?
            }
            (None, None) => None,
        };
        let Some(found) = found else {
            return Ok(None);
        };
        let closed: Basic = closed_form(&found.0)?;
        if hidden_zeros(&closed) {
            return Ok(None);
        }
        particular = add(&[particular, closed])?;
        valid = valid.max(found.1);
    }
    let constants: Vec<Basic> = (0..order).map(|i| symbol(&format!("C{}", i))).collect();
    let mut parts: Vec<Basic> = vec![particular];
    for (c, h) in constants.iter().zip(&homogeneous) {
        parts.push(mul(&[c.clone(), h.clone()])?);
    }
    let general: Basic = context.restored(&add(&parts)?)?;
    let Some(mut result) = general_from(coefficients, rhs, n, points, general, constants, valid)? else {
        return Ok(None);
    };
    // the leading coefficient at the indices 0, ..., d: where a parameter makes it vanish, a first value is free (as
    // qrecurr does; the zeros at the later indices form an infinite family, n + m at m = -2, -3, ..., which no case
    // lists). (The bug: with the polynomial particular solution of -3*(n + 3)*(n + m)*y(n) + 3*(n + 2)*(n + m)*y(n + 1)
    // = f the case m = 0, where y(0) is free, was no longer found: it had come from the poles at m = 0 of the sums of
    // the particular solution.)
    let mut parameters: BTreeSet<Basic> = coefficients.iter().flat_map(|c| c.free_symbols()).collect();
    parameters.remove(n);
    let mut extra: Vec<Basic> = Vec::new();
    for m in 0..=order as i64 {
        let e: Basic = normal(&value(&coefficients[coefficients.len() - 1], n, m)?)?;
        if e.free_symbols().iter().any(|s| parameters.contains(s)) && !result.divisors.contains(&e) {
            extra.push(e);
        }
    }
    result.divisors.extend(extra);
    Ok(Some(result))
}

/// The equation divided by the factors of the content of its coefficients
/// (polynomials in `n` over `QQ`) which vanish at no nonnegative integer: the
/// same equation at every `n >= 0`; when the right-hand side is zero or a
/// polynomial which they divide. (The bug, sympy/sympy#32025 RH6: `(n +
/// 2)*(y(n + 3) - y(n + 1) - y(n))` was solved as a recurrence with polynomial
/// coefficients, the solutions checked at six indices each, slowly; the factors
/// with a parameter stay, their zeros give cases.) (`_without_content`)
fn without_content(coefficients: &[Basic], rhs: &Basic, n: &Basic) -> PolyResult<(Vec<Basic>, Basic)> {
    let given = || (coefficients.to_vec(), rhs.clone());
    if coefficients
        .iter()
        .any(|c| c.free_symbols().iter().any(|s| s != n) || !is_polynomial(c, n))
    {
        return Ok(given());
    }
    let field: Field = Field::Rational;
    let converted = || -> PolyResult<(Vec<Dense>, Option<Dense>)> {
        let polys: Vec<Dense> = coefficients
            .iter()
            .map(|c| field.dense(c, n))
            .collect::<PolyResult<_>>()?;
        let target: Option<Dense> = if *rhs == Basic::zero() {
            None
        } else {
            Some(field.dense(rhs, n)?)
        };
        Ok((polys, target))
    };
    let (polys, target) = match converted() {
        Ok(found) => found,
        Err(e) if soft_failure(&e) => return Ok(given()),
        Err(e) => return Err(e),
    };
    let mut content: Dense = Vec::new();
    for p in polys.iter().filter(|p| !p.is_empty()) {
        content = if content.is_empty() {
            p.clone()
        } else {
            dup_gcd(&content, p, &field)
        };
    }
    if dup_degree(&content) <= 0 {
        return Ok(given());
    }
    let mut removed: Dense = dup_one(&field);
    for (factor, multiplicity) in field.factor(&content)? {
        if integer_roots(&field, &factor)?.is_empty() {
            removed = dup_mul(&removed, &dup_pow(&factor, multiplicity, &field), &field);
        }
    }
    if dup_degree(&removed) <= 0 {
        return Ok(given());
    }
    let mut divided: Basic = rhs.clone();
    if let Some(target) = target {
        let (quotient, remainder) = dup_div(&target, &removed, &field)?;
        if !remainder.is_empty() {
            return Ok(given());
        }
        divided = field.expression(&quotient, n)?;
    }
    let reduced: Vec<Basic> = polys
        .iter()
        .map(|p| field.expression(&dup_quo(p, &removed, &field)?, n))
        .collect::<PolyResult<_>>()?;
    Ok((reduced, divided))
}

/// A polynomial solution of `L y = sum(terms)`, the terms polynomials in `n`;
/// `None` when there is none (or the field of the coefficients and the terms is
/// not one of the solver's) (`_polynomial_particular_solution`).
fn polynomial_particular_solution(coefficients: &[Basic], terms: &[Basic], n: &Basic) -> PolyResult<Option<Basic>> {
    if terms.is_empty() || !coefficients.iter().all(|c| is_polynomial(c, n)) {
        return Ok(None);
    }
    let part: Basic = add(terms)?;
    let mut exprs: Vec<Basic> = coefficients.to_vec();
    exprs.push(part.clone());
    let search = || -> PolyResult<Option<Basic>> {
        let context: Context = context(&exprs, n)?;
        let operator: Operator = context.operator(coefficients, n, false)?;
        operator
            .polynomial_particular(&context.rename(&part)?)?
            .map(|found| context.restored(&found))
            .transpose()
    };
    match search() {
        Err(e) if polynomial_failure(&e) => Ok(None),
        found => found,
    }
}

/// `h*Sum(g_1 + g_2 + ..., limits)` as the terms `h*Sum(g_i, limits)`, each
/// with a particular solution of its own; the other terms as they are
/// (`_split_sum`).
fn split_sum(term: &Basic) -> PolyResult<Vec<Basic>> {
    let factors: Vec<Basic> = factors_of(term);
    let sums: Vec<usize> = (0..factors.len()).filter(|i| is_sum(&factors[*i])).collect();
    let [at] = sums[..] else {
        return Ok(vec![term.clone()]);
    };
    let Some((k, lo, hi)) = single_limit(&factors[at]) else {
        return Ok(vec![term.clone()]);
    };
    let pieces: Vec<Basic> = terms_of(&expand(&factors[at].args()[0])?);
    if pieces.len() == 1 {
        return Ok(vec![term.clone()]);
    }
    let others: Vec<Basic> = factors.iter().filter(|f| **f != factors[at]).cloned().collect();
    let rest: Basic = mul(&others)?;
    pieces
        .iter()
        .map(|piece| mul(&[rest.clone(), limits_node(Head::Sum, piece, &k, &lo, &hi)?]))
        .collect()
}

/// The end of [`generic_solution`]: the general solution, which satisfies the
/// recurrence from `valid` on, with its first values and fitted to the
/// initial values `points` (`_general_from`).
pub(crate) fn general_from(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
    general: Basic,
    constants: Vec<Basic>,
    valid: i64,
) -> PolyResult<Option<Generic>> {
    let order: usize = constants.len();
    // the closed form is general from `head_end` on, where the leading
    // coefficient no longer vanishes (before, the values after a zero of it
    // are free); the values before `head_end` come from the recurrence
    let Some(head_end) = determined_from(coefficients, n, valid)? else {
        return Ok(None);
    };
    let Some(points) = points else {
        if head_end == 0 {
            return Ok(Some(Generic {
                value: general,
                valid,
                constants,
                divisors: Vec::new(),
            }));
        }
        // (the bug: the closed form was returned as it is, its sums from
        // k = 2 on, so that it did not satisfy the recurrence at n = 0, 1)
        let head: Option<Headed> = head_solved(coefficients, rhs, n, &general, &constants, head_end)?;
        return Ok(head.map(|h| Generic {
            value: h.solution,
            valid: head_end,
            constants: h.last,
            divisors: h.divisors,
        }));
    };
    // the solution fitted to the initial values, with the values of the
    // parameters at which the constants are not determined by `at`
    let without_constants = |value: Basic, at: &Points| -> PolyResult<Generic> {
        let mut divisors: Vec<Basic> = vanishing_factors(&general, n, &constants)?;
        divisors.extend(poles_at(&general, n, &constants, at)?);
        Ok(Generic {
            value,
            valid,
            constants: Vec::new(),
            divisors,
        })
    };
    let first: i64 = match points.keys().next() {
        Some(first) if head_end != 0 => *first,
        _ => {
            return Ok(Some(without_constants(
                fitted(&general, n, &constants, points)?,
                points,
            )?))
        }
    };
    // the closed form satisfies the recurrence from `valid` on only: the
    // sequence of the initial values is run up to there, the constants
    // fitted on its values from `valid` on, and the points before it at
    // which the closed form differs get cases of their own
    let sequence: Option<Points> = if head_end == valid && first < valid {
        iterated(coefficients, rhs, n, points, valid + order as i64 - 1)?
    } else {
        None
    };
    let Some(mut sequence) = sequence else {
        // the initial values do not determine the values up to `head_end`, or
        // come after it: the general solution with its first values, fitted
        // to them (y(n + 1) = n*y(n) + 1 with y(3) = 5 was
        // (n - 1)!*(1 + Sum(1/k!, (k, 1, n - 1))), undefined at n = 0, where
        // y(0) is free)
        let Some(h) = head_solved(coefficients, rhs, n, &general, &constants, head_end)? else {
            return Ok(None);
        };
        let value: Basic = fitted(&h.solution, n, &h.constants, points)?;
        let mut divisors: Vec<Basic> = h.divisors;
        divisors.extend(vanishing_factors(&general, n, &constants)?);
        divisors.extend(poles_at(&h.solution, n, &h.constants, points)?);
        return Ok(Some(Generic {
            value,
            valid: head_end,
            constants: Vec::new(),
            divisors,
        }));
    };
    let later: Points = sequence.split_off(&valid);
    let closed: Basic = fitted(&general, n, &constants, &later)?;
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for m in first..valid {
        let at_m: Basic = value(&closed, n, m)?;
        if not_finite(&at_m) || !is_zero(&sub(&at_m, &sequence[&m])?)? {
            cases.push((sequence[&m].clone(), at_index(n, m)?));
        }
    }
    if cases.is_empty() {
        return Ok(Some(without_constants(closed, &later)?));
    }
    cases.push((closed, crate::core::logic::true_()));
    Ok(Some(without_constants(piecewise(&cases), &later)?))
}

/// The factors free of `n` of the solutions multiplying the `constants` in
/// the general solution (linear in them): where the parameters make one
/// vanish, that solution is zero wherever it is defined, and the general
/// solution is no longer general. (The bug:
/// `1/3 - C0*a*(a + 1)*(a + 2)/((n - a)*(n - a - 1)*(n - a - 2))`, the
/// general solution of `(n - a + 1)*y(n + 1) + (a - n + 2)*y(n) = 1`
/// normalised to `1/3 - C0` at `n = 0` so that its Casoratian there is `1`,
/// had no case at `a = 0, -1, -2`, where it is `1/3` and `y(0)` (`y(0), y(1),
/// y(2)` at `a = 0`) are free; `_vanishing_factors`.)
fn vanishing_factors(general: &Basic, n: &Basic, constants: &[Basic]) -> PolyResult<Vec<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for c in constants {
        let (free, _) = crate::core::expr::as_independent(&diff(general, c)?, n, false)?;
        let top: Basic = numer_of(&free)?;
        if top.free_symbols().iter().any(|s| !constants.contains(s)) && !parts.contains(&top) {
            parts.push(top);
        }
    }
    Ok(parts)
}

/// The denominators of the values of the general solution at the initial
/// `points` which depend on more than its constants: where the parameters
/// make one vanish, the constants fitted to the values are not those of the
/// problem. (The bug: the solution of `(n - a + 1)*y(n + 1) +
/// (a - n + 2)*y(n) = 1` with `y(0) = -3/2`, `1/3 + 11*a*(a + 1)*(a + 2)/
/// (6*(n - a)*(n - a - 1)*(n - a - 2))`, the constant over the value
/// `1/(a*(a + 1)*(a + 2))` of the homogeneous solution at `n = 0`, was `1/3`
/// at `a = 0, -1, -2`, where the homogeneous solutions are others;
/// `_poles_at`.)
fn poles_at(general: &Basic, n: &Basic, constants: &[Basic], points: &Points) -> PolyResult<Vec<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for m in points.keys() {
        let d: Basic = denom_of(&normal(&value(general, n, *m)?)?)?;
        if d.free_symbols().iter().any(|s| s != n && !constants.contains(s)) && !parts.contains(&d) {
            parts.push(d);
        }
    }
    Ok(parts)
}

/// What a term of the right-hand side with a factor `0**e`, whose exponent
/// depends on `n`, is.
enum Impulse {
    /// There is no such factor.
    Smooth,
    /// It is undefined at some `n >= 0` (`0**(n - 1)` at `n = 0`), or its
    /// exponent is not of the form `s*n + t` with rational `s > 0` and `t`.
    Undefined,
    /// It is zero for every `n >= 0` (`0**(n + 1)`, `n*0**n`).
    Vanishing,
    /// It is nonzero at this index only (`0**n` at `n = 0`).
    At(i64),
}

/// The kind of a term (`_impulse`).
fn impulse(term: &Basic, n: &Basic) -> PolyResult<Impulse> {
    let zeros: Vec<Basic> = factors_of(term)
        .into_iter()
        .filter(|f| f.is_pow() && f.args()[0] == Basic::zero() && f.args()[1].has(n))
        .collect();
    if zeros.is_empty() {
        return Ok(Impulse::Smooth);
    }
    let mut vanishing: bool = false;
    for f in &zeros {
        let exponent: Basic = expand(&f.args()[1])?;
        let slope: Basic = normal(&diff(&exponent, n)?)?;
        let offset: Basic = normal(&subs(&exponent, n, &Basic::zero())?)?;
        let polynomial: bool = crate::core::expr::polynomial_like(
            &exponent,
            std::slice::from_ref(n),
            crate::core::expr::PolynomialKind::Polynomial,
        ) == Some(true);
        let rational = |e: &Basic| {
            if is_rational_node(e) {
                e.as_rational().cloned()
            } else {
                None
            }
        };
        let (Some(slope), Some(offset)) = (rational(&slope), rational(&offset)) else {
            return Ok(Impulse::Undefined);
        };
        // (a negative exponent at n = 0 is a pole)
        if !polynomial || slope <= Rat::ZERO || offset < Rat::ZERO {
            return Ok(Impulse::Undefined);
        }
        vanishing |= offset > Rat::ZERO;
    }
    if vanishing || is_zero(&value(term, n, 0)?)? {
        return Ok(Impulse::Vanishing);
    }
    Ok(Impulse::At(0))
}

/// The least index `start >= valid` after every nonnegative integer zero `m`
/// of the leading coefficient (`m + 1` at least, so that from `start` on the
/// values `y(start), ..., y(start + order - 1)` determine the sequence);
/// `None` when the zeros are not found or lie beyond [`MAX_HEAD`]
/// (`_determined_from`).
fn determined_from(coefficients: &[Basic], n: &Basic, valid: i64) -> PolyResult<Option<i64>> {
    let last: &Basic = coefficients.last().expect("a coefficient");
    let leading: Basic =
        crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(last, false, true)?)?.0;
    let mut start: i64 = valid;
    if leading.has(n) {
        if let Some(in_powers) = super::qrecurr::q_integer_zeros(&leading, n, MAX_HEAD)? {
            // a polynomial in c**n: its zeros at the integers for every c
            return Ok(Some(
                in_powers
                    .iter()
                    .filter(|m| **m >= start)
                    .map(|m| m + 1)
                    .fold(start, i64::max),
            ));
        }
        let zeros = match crate::polys::polyroots::roots(&leading, std::slice::from_ref(n), true, true, None) {
            Ok(zeros) => zeros,
            Err(e) if soft_failure(&e) => return Ok(None),
            Err(e) => return Err(e),
        };
        for (r, _) in zeros.iter() {
            if let Some(m) = integer_value(r).filter(|m| *m >= start) {
                start = m + 1;
            }
        }
    }
    Ok((start <= MAX_HEAD).then_some(start))
}

/// The general solution with its first values ([`head_solved`]).
struct Headed {
    /// The solution.
    solution: Basic,
    /// Its constants.
    constants: Vec<Basic>,
    /// The constants of its last branch.
    last: Vec<Basic>,
    /// The pivots of the equations: their zeros are the values of the
    /// parameters at which the first values are no longer determined so.
    divisors: Vec<Basic>,
}

/// The general solution for every `n >= 0` from `general`, the general
/// solution from `start` on: the values `y(0), ..., y(start - 1)` and the
/// constants solve the equations of the recurrence at `n = 0, ..., start - 1`
/// (with the values of `general` from `start` on), the free unknowns are the
/// constants of the result (a value `y(m)` which no equation determines, its
/// trailing coefficient zero, gets a new constant), and the indices before
/// `start` at which `general` differs get cases of their own. `None` when the
/// equations have no solution (`_head_solved`).
fn head_solved(
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    general: &Basic,
    constants: &[Basic],
    start: i64,
) -> PolyResult<Option<Headed>> {
    let order: i64 = coefficients.len() as i64 - 1;
    let first: usize = start as usize;
    let heads: Vec<Basic> = (0..start)
        .map(|m| crate::core::symbol::Dummy::new(&format!("y{}", m), &[]).0)
        .collect();
    let mut unknowns: Vec<Basic> = heads.clone();
    unknowns.extend(constants.iter().cloned());
    let mut tail: Points = Points::new();
    for m in start..start + order {
        tail.insert(m, value(general, n, m)?);
    }
    let zeros: Vec<(Basic, Basic)> = unknowns.iter().map(|u| (u.clone(), Basic::zero())).collect();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for m in 0..start {
        let mut parts: Vec<Basic> = Vec::new();
        for (i, c) in coefficients.iter().enumerate() {
            let at: i64 = m + i as i64;
            let y_at: Basic = if at < start {
                heads[at as usize].clone()
            } else {
                tail[&at].clone()
            };
            parts.push(mul(&[value(c, n, m)?, y_at])?);
        }
        let left: Basic = expand(&add(&parts)?)?;
        let mut row: Vec<Basic> = unknowns.iter().map(|u| diff(&left, u)).collect::<PolyResult<_>>()?;
        row.push(sub(
            &value(rhs, n, m)?,
            &crate::core::subs::subs_mapping(&left, &zeros)?,
        )?);
        rows.push(row);
    }
    let mut divisors: Vec<Basic> = Vec::new();
    let (reduced, pivots) = row_reduce_with_pivots(&rows, &mut divisors)?;
    let columns: usize = unknowns.len();
    if pivots.contains(&columns) {
        return Ok(None);
    }
    let free: Vec<usize> = (0..columns).filter(|f| !pivots.contains(f)).collect();
    // the free values get the names of the constants of `general` which the
    // equations determine, then those after them
    let determined_columns: BTreeSet<Basic> = pivots.iter().map(|c| unknowns[*c].clone()).collect();
    let mut used: BTreeSet<String> = general
        .free_symbols()
        .iter()
        .filter(|s| !determined_columns.contains(s))
        .map(symbol_name)
        .collect();
    let mut names: HashMap<Basic, Basic> = HashMap::new();
    let mut named: Vec<Basic> = Vec::new();
    let mut index: usize = 0;
    for f in free.iter().filter(|f| **f < first) {
        while used.contains(&format!("C{}", index)) {
            index += 1;
        }
        let constant: Basic = symbol(&format!("C{}", index));
        used.insert(format!("C{}", index));
        named.push(constant.clone());
        names.insert(unknowns[*f].clone(), constant);
    }
    let mut found: HashMap<Basic, Basic> = HashMap::new();
    let mut determined: Vec<(Basic, Basic)> = Vec::new();
    for (row, column) in pivots.iter().enumerate() {
        let mut parts: Vec<Basic> = Vec::new();
        for f in &free {
            parts.push(mul(&[reduced[row][*f].clone(), unknowns[*f].clone()])?);
        }
        let v: Basic = normal(&sub(&reduced[row][columns], &add(&parts)?)?)?.xreplace(&names);
        if *column >= first {
            determined.push((unknowns[*column].clone(), v.clone()));
        }
        found.insert(unknowns[*column].clone(), v);
    }
    let closed: Basic = if determined.is_empty() {
        general.clone()
    } else {
        crate::core::subs::subs_mapping(general, &determined)?
    };
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for (m, head) in heads.iter().enumerate() {
        let value_m: Basic = found.get(head).unwrap_or_else(|| &names[head]).clone();
        let at_m: Basic = value(&closed, n, m as i64)?;
        if not_finite(&at_m) || has_undefined(&at_m) || !is_zero(&sub(&at_m, &value_m)?)? {
            cases.push((value_m, at_index(n, m as i64)?));
        }
    }
    let mut every: Vec<Basic> = free
        .iter()
        .filter(|f| **f >= first)
        .map(|f| unknowns[*f].clone())
        .collect();
    every.extend(named);
    every.sort_by_cached_key(symbol_name);
    let last: Vec<Basic> = every.iter().filter(|s| closed.has(s)).cloned().collect();
    let solution: Basic = if cases.is_empty() {
        closed
    } else {
        cases.push((closed, crate::core::logic::true_()));
        piecewise(&cases)
    };
    Ok(Some(Headed {
        solution,
        constants: every,
        last,
        divisors,
    }))
}

/// Whether `zoo` or `nan` is in `e`.
pub(crate) fn has_undefined(e: &Basic) -> bool {
    e.preorder()
        .iter()
        .any(|t| matches!(t.head(), Head::ComplexInfinity | Head::NaN))
}

/// The general solution with the constants which give it the values `points`
/// (`Value` when no constants do); the constants which the values leave free
/// stay (the bug: they were set to zero, so that `n*y(n + 1) = (n + 1)*y(n)`
/// with `y(0) = 0` gave `0` and lost the solutions `C0*n`) (`_fitted`).
fn fitted(general: &Basic, n: &Basic, constants: &[Basic], points: &Points) -> R {
    let zeros: Vec<(Basic, Basic)> = constants.iter().map(|c| (c.clone(), Basic::zero())).collect();
    let columns: usize = constants.len();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for (at, given) in points {
        let evaluated_general: Basic = value(general, n, *at)?;
        let mut row: Vec<Basic> = constants
            .iter()
            .map(|c| diff(&evaluated_general, c))
            .collect::<PolyResult<_>>()?;
        row.push(sub(
            given,
            &crate::core::subs::subs_mapping(&evaluated_general, &zeros)?,
        )?);
        rows.push(row);
    }
    if rows.is_empty() || constants.is_empty() {
        for row in &rows {
            if !is_zero(&row[columns])? {
                return Err(inconsistent());
            }
        }
        return Ok(general.clone());
    }
    let (reduced, pivots) = row_reduce(&rows)?;
    if pivots.contains(&columns) {
        return Err(inconsistent());
    }
    let mut assignment: Vec<(Basic, Basic)> = Vec::new();
    for (row, column) in pivots.iter().enumerate() {
        let mut free: Vec<Basic> = Vec::new();
        for f in (0..columns).filter(|f| !pivots.contains(f)) {
            free.push(mul(&[reduced[row][f].clone(), constants[f].clone()])?);
        }
        assignment.push((constants[*column].clone(), sub(&reduced[row][columns], &add(&free)?)?));
    }
    crate::core::subs::subs_mapping(general, &assignment)
}

/// The values of the sequence from the least initial point to `last` (at
/// least), computed by the recurrence `sum coefficients[i] y(n + i) = rhs`
/// from the initial values; `None` when they do not determine it (a missing
/// value which the recurrence does not give, its leading coefficient zero
/// there). `Value` when an initial value contradicts the recurrence
/// (`_iterated`).
fn iterated(coefficients: &[Basic], rhs: &Basic, n: &Basic, points: &Points, last: i64) -> PolyResult<Option<Points>> {
    let order: i64 = coefficients.len() as i64 - 1;
    let lo: i64 = *points.keys().next().expect("an initial value");
    let hi: i64 = last.max(*points.keys().next_back().expect("an initial value"));
    let mut sequence: Points = Points::new();
    for m in lo..lo + order {
        let Some(v) = points.get(&m) else {
            return Ok(None);
        };
        sequence.insert(m, v.clone());
    }
    for m in lo..hi - order + 1 {
        let leading: Basic = normal(&value(&coefficients[order as usize], n, m)?)?;
        let mut known: Vec<Basic> = Vec::new();
        for (i, c) in coefficients[..order as usize].iter().enumerate() {
            known.push(mul(&[value(c, n, m)?, sequence[&(m + i as i64)].clone()])?);
        }
        let rest: Basic = sub(&value(rhs, n, m)?, &add(&known)?)?;
        let given: Option<&Basic> = points.get(&(m + order));
        let next: Basic = if is_zero(&leading)? {
            if !is_zero(&rest)? {
                return Err(inconsistent());
            }
            match given {
                Some(v) => v.clone(),
                None => return Ok(None),
            }
        } else {
            let computed: Basic = normal(&div(&rest, &leading)?)?;
            if let Some(v) = given {
                if !is_zero(&sub(v, &computed)?)? {
                    return Err(inconsistent());
                }
            }
            computed
        };
        sequence.insert(m + order, next);
    }
    Ok(Some(sequence))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Basic {
        crate::core::parsing::parse(text, true).unwrap()
    }

    fn operator(coefficients: &[&str]) -> Vec<Basic> {
        coefficients.iter().map(|c| read(c)).collect()
    }

    #[test]
    fn hypergeometric_solutions_over_the_splitting_field() {
        let found = rsolve_hypergeometric(&operator(&["n**2 + 1", "-2*n - 1", "1"]), &read("n")).unwrap();
        let mut shown: Vec<String> = found.iter().map(|s| s.to_string()).collect();
        shown.sort();
        assert_eq!(shown, ["RisingFactorial(-I, n)", "RisingFactorial(I, n)"]);
    }

    #[test]
    fn liouvillian_solutions() {
        let coefficients: Vec<Basic> = operator(&["-n - 1", "0", "1"]);
        let n: Basic = read("n");
        assert!(rsolve_dalembertian(&coefficients, &n).unwrap().is_empty());
        let found: Vec<Basic> = rsolve_liouvillian(&coefficients, &n).unwrap();
        assert_eq!(found.len(), 2);
        // the double factorials at the even and at the odd integers
        for (parity, s) in found.iter().enumerate() {
            for (m, double) in [1, 1, 1, 2, 3, 8, 15, 48].into_iter().enumerate() {
                let expected: i64 = if m % 2 == parity { double } else { 0 };
                assert_eq!(value(s, &n, m as i64).unwrap(), Basic::int(expected));
            }
        }
        let none: Vec<Basic> = rsolve_liouvillian(&operator(&["1", "-n - 1", "1"]), &n).unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn independence_of_rows_of_numbers() {
        let row = |values: [&str; 2]| -> Vec<Basic> { values.iter().map(|v| read(v)).collect() };
        assert!(numerically_independent(&[row(["1", "sqrt(2)"]), row(["1", "I"])]));
        assert!(numerically_independent(&[row(["0", "1"]), row(["1", "0"])]));
        // dependent, a zero row, a symbol: not decided
        assert!(!numerically_independent(&[
            row(["1", "sqrt(2)"]),
            row(["sqrt(2)", "2"])
        ]));
        assert!(!numerically_independent(&[row(["0", "0"])]));
        assert!(!numerically_independent(&[row(["a", "1"])]));
    }

    #[test]
    fn the_content_without_nonnegative_roots_is_removed() {
        let n: Basic = read("n");
        let (coefficients, rhs) = without_content(
            &operator(&["(n + 2)*(n - 1)", "2*(n + 2)*(n - 1)*n"]),
            &read("n**2 + 2*n"),
            &n,
        )
        .unwrap();
        let shown: Vec<String> = coefficients.iter().map(|c| c.to_string()).collect();
        assert_eq!(shown, ["n - 1", "2*n**2 - 2*n"]);
        assert_eq!(rhs, n);
        assert_eq!(
            geometric_degree(&read("3*n**2*(1/2 + sqrt(5)/2)**n"), &n).unwrap(),
            Some(2)
        );
        assert_eq!(geometric_degree(&read("factorial(n)"), &n).unwrap(), None);
    }

    #[test]
    fn a_polynomial_right_hand_side_with_a_parameter() {
        // sympy/sympy#32025 PR1: 544 s term by term
        let equation: Basic = read("(n + m)*(n + 2)*y(n) - (n + m)*n*y(n + 1) - (n + m)*((n + 2)*n**3 - n*(n + 1)**3)");
        let found: Basic = rsolve_linear(&equation, &read("y(n)"), None).unwrap().unwrap();
        let generic: Basic = pairs_of(&found).map_or(found, |pairs| pairs[pairs.len() - 1].0.clone());
        let expected: Basic = read("n**3 + C0*n*(n + 1)");
        assert_eq!(expand(&sub(&generic, &expected).unwrap()).unwrap(), Basic::zero());
    }

    #[test]
    fn the_recurrences_of_sympy_issue_32025() {
        let y: Basic = read("y(n)");
        let solved =
            |equation: &Basic| rsolve_linear(equation, &y, None).map(|s| s.map_or("None".into(), |s| s.to_string()));
        for (equation, expected) in [
            ("y(n + 1) - y(n) + n/(factorial(n)*(n + 1))", "C0 + 1/factorial(n)"),
            (
                "y(n + 1) - a*y(n) - 1",
                "Piecewise((C0 + n, Eq(a, 1)), (C0*a**n - 1/(a - 1), True))",
            ),
            ("(n + 2)*(y(n + 1) - 2*y(n)) - n*(n + 2)", "2**n*C0 - n - 1"),
            ("y(n + 1) - y(n) - n**3 + n", "C0 + n**4/4 - n**3/2 - n**2/4 + n/2"),
        ] {
            assert_eq!(solved(&read(equation)).unwrap(), expected, "{}", equation);
        }
        // y(0) and y(1) free at m = 0 and m = -1: cases from the leading coefficient
        let cases: String = solved(&read(
            "-3*(n + 3)*(n + m)*y(n) + 3*(n + 2)*(n + m)*y(n + 1) - (12*m*n**3 + 45*m*n**2 - 3*m*n - 3*m + 12*n**4 \
             + 45*n**3 - 3*n**2 - 3*n)",
        ))
        .unwrap();
        assert!(cases.contains("Eq(m, -1)") && cases.contains("Eq(m, 0)"), "{}", cases);
        assert!(solved(&read("(n + 1)*y(n) - n*y(n) - y(n)")).is_err());
        let init: [(Basic, Basic); 1] = [(read("z(1)"), Basic::one())];
        assert!(rsolve_linear(&read("y(n + 1) - 2*y(n)"), &y, Some(&init)).is_err());
        // a float is the rational number it stores
        let half: Basic = Basic::float(&crate::numbers::rat_from_parts(Int::ONE, Int::from(2)), 53);
        let equation: Basic = sub(&read("y(n + 1) - y(n)"), &half).unwrap();
        assert_eq!(solved(&equation).unwrap(), "C0 + 0.5*n");
    }

    #[test]
    fn the_powers_of_cardano_roots() {
        // sympy/sympy#32025 RH6: minutes, by the exact rank and the zero tests at six indices
        let found: Basic = rsolve_linear(&read("(n + 2)*(y(n + 3) - y(n + 1) - y(n))"), &read("y(n)"), None)
            .unwrap()
            .unwrap();
        for constant in ["C0", "C1", "C2"] {
            assert!(found.has(&read(constant)));
        }
    }

    #[test]
    fn a_harmonic_right_hand_side() {
        let init: [(Basic, Basic); 1] = [(read("y(0)"), Basic::zero())];
        let found: Basic = rsolve_linear(&read("y(n + 1) - y(n) - harmonic(n)"), &read("y(n)"), Some(&init))
            .unwrap()
            .unwrap();
        // 0, 0, 1, 1 + 3/2
        let n: Basic = read("n");
        assert_eq!(value(&found, &n, 2).unwrap(), Basic::one());
        assert_eq!(value(&found, &n, 3).unwrap(), read("5/2"));
    }

    #[test]
    fn recurrences_of_several_kinds_are_solved() {
        // (each solution is checked by the solver on the recurrence)
        for equation in [
            "y(n + 2) - n*y(n)",
            "y(n + 3) - (n + 1)*(n + 2)*y(n)",
            "(n - 1)*(n + 1)*y(n + 2) + (n + 2)*y(n + 1) - n*(n + 1)*(n + 2)*y(n)",
            "y(n + 3) - y(n + 2) - (n + 1)*y(n + 1) + (n + 1)*y(n)",
            "y(n + 2) - a*(n + 1)*y(n)",
            "y(n + 2) - 3*y(n + 1) + 2*y(n) - n*harmonic(n)",
            "(n + 1)*y(n + 1) - (n + 2)*y(n) - harmonic(n + 1)",
            "(n + 2)*y(n + 2) - (2*n + 3)*y(n + 1) + (n + 1)*y(n) - harmonic(n, 2)",
            "y(n + 1) - a*y(n) - harmonic(n)",
            "y(n + 1) - sqrt(2)*a*y(n)",
            "y(n + 2) - (sqrt(2) + sqrt(3))*y(n + 1) + sqrt(6)*y(n)",
            "y(n + 1) - (I + sqrt(2))*(n + 1)*y(n)",
            "y(n + 2) - (sqrt(2) + a)*y(n + 1) + sqrt(2)*a*y(n)",
        ] {
            let found = rsolve_linear(&read(equation), &read("y(n)"), None).unwrap();
            assert!(found.is_some(), "{}", equation);
        }
        // the central Delannoy numbers: no Liouvillian solution
        let delannoy: Basic = read("(n + 2)*y(n + 2) - 3*(2*n + 3)*y(n + 1) + (n + 1)*y(n)");
        assert!(rsolve_linear(&delannoy, &read("y(n)"), None).unwrap().is_none());
    }
}
