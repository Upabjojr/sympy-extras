//! Port of `sympy_extras/solvers/recurr.py`: linear recurrences with
//! polynomial coefficients, their polynomial, hypergeometric (Petkovšek)
//! and d'Alembertian (Abramov–Petkovšek) solutions, the Gosper–Petkovšek
//! form and the general solution of an equation written with `y(n + i)`.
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
use crate::core::basic::{Basic, Function, Head};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::{Int, Rat};
use crate::polys::densearith::{
    dup_add, dup_mul, dup_mul_ground, dup_neg, dup_pow, dup_quo, dup_quo_ground, dup_rem, dup_sub,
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
const MAX_HEAD: i64 = 40;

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
fn terms_of(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn factors_of(e: &Basic) -> Vec<Basic> {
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
fn genuine_not_implemented(e: &PolyError) -> bool {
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
fn is_expr(b: &Basic) -> bool {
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
    if crate::concrete::products::is_ex(&polynomial) {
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

    fn dalembertian_solutions(&self, avoid: &BTreeSet<Basic>) -> PolyResult<Vec<Solution>> {
        dalembertian_records(&self.field, &self.polys, &self.n, 0, avoid)
    }

    fn coefficients(&self) -> PolyResult<Vec<Basic>> {
        self.polys.iter().map(|p| self.field.expression(p, &self.n)).collect()
    }

    fn checked(&self, solution: &Basic, rhs: &Basic, start: i64, count: i64) -> PolyResult<bool> {
        checked(&self.coefficients()?, &self.n, solution, rhs, start, count)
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
        for (u, start) in dalembertian_records(field, &operator, n, 0, avoid)? {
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
}

fn not_finite(e: &Basic) -> bool {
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
// polynomial solutions

/// The largest possible degree of a polynomial solution of the
/// recurrence, or `None` when there is none (`_degree_bound`).
fn degree_bound(field: &Field, polys: &[Dense]) -> PolyResult<Option<i64>> {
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
            let candidates: Vec<i64> = integer_roots(field, &total)?;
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
    let Some(bound) = degree_bound(field, polys)? else {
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

/// A basis of the polynomial solutions of
/// `sum coefficients[i] * y(n + i) = 0` (`rsolve_polynomial`).
pub fn rsolve_polynomial(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let context: Context = context(coefficients, n)?;
    let operator: Operator = context.operator(coefficients, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    operator
        .polynomial_solutions()?
        .iter()
        .map(|e| context.restored(e))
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

/// The monic polynomial `q` with `num/den = q(n + 1)/q(n)`, or `None` when
/// the rational function is not such a quotient (`_shift_quotient`).
fn shift_quotient(field: &Field, num: &[Elem], den: &[Elem]) -> PolyResult<Option<Dense>> {
    let solutions: Vec<Dense> = polynomial_solutions(field, &normalized(field, &[dup_neg(num, field), den.to_vec()]))?;
    if solutions.len() != 1 {
        return Ok(None);
    }
    Ok(Some(monic(&solutions[0], field)))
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

/// The pairs `(a, b)` of monic divisors of `p0` and `pd` with
/// `gcd(a(n), b(n + h)) = 1` for every nonnegative integer `h`
/// (`_divisor_pairs`).
fn divisor_pairs(field: &Field, p0: &[Elem], pd: &[Elem]) -> PolyResult<Vec<(Dense, Dense)>> {
    let factors_a: Vec<(Dense, usize)> = field.factor(p0)?;
    let factors_b: Vec<(Dense, usize)> = field.factor(pd)?;
    let mut incompatible: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (i, (f, _)) in factors_a.iter().enumerate() {
        for (j, (g, _)) in factors_b.iter().enumerate() {
            if !shift_coincidences(field, f, g)?.is_empty() {
                incompatible.insert((i, j));
            }
        }
    }
    let divisors = |factors: &[(Dense, usize)]| -> Vec<(Dense, BTreeSet<usize>)> {
        let mut found: Vec<(Dense, BTreeSet<usize>)> = vec![(dup_one(field), BTreeSet::new())];
        for (index, (f, multiplicity)) in factors.iter().enumerate() {
            let mut next: Vec<(Dense, BTreeSet<usize>)> = Vec::new();
            for (d, used) in &found {
                for e in 0..=*multiplicity {
                    let mut used: BTreeSet<usize> = used.clone();
                    if e != 0 {
                        used.insert(index);
                    }
                    next.push((dup_mul(d, &dup_pow(f, e, field), field), used));
                }
            }
            found = next;
        }
        found
    };
    let mut pairs: Vec<(Dense, Dense)> = Vec::new();
    let divisors_b: Vec<(Dense, BTreeSet<usize>)> = divisors(&factors_b);
    for (a, used_a) in divisors(&factors_a) {
        for (b, used_b) in &divisors_b {
            if used_a
                .iter()
                .any(|i| used_b.iter().any(|j| incompatible.contains(&(*i, *j))))
            {
                continue;
            }
            pairs.push((a.clone(), b.clone()));
        }
    }
    Ok(pairs)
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
    let sums: Vec<Basic> = expr.atoms(Some(&|e: &Basic| matches!(e.head(), Head::Sum)));
    if sums.iter().any(|s| has_sum(&s.args()[0])) {
        return merged_sums(expr); // the symbolic summation of nested sums took minutes
    }
    let from_one: Basic =
        crate::core::function::replace_where(expr, &|e: &Basic| matches!(e.head(), Head::Sum), &from_one)?;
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
        None => merged_sums(expr),
    }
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

/// The variable and the bounds of a sum or a product over one index.
fn single_limit(e: &Basic) -> Option<(Basic, Basic, Basic)> {
    let mut lims = crate::concrete::expr_with_limits::limits(e);
    if lims.len() == 1 {
        lims.pop()
    } else {
        None
    }
}

fn is_sum(e: &Basic) -> bool {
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

/// A hypergeometric solution with the first index from which it is
/// defined, the operator over its field and its ratio `num/den`
/// (`_HyperOver`).
struct Hyper {
    expr: Basic,
    start: i64,
    field: Field,
    polys: Vec<Dense>,
    num: Dense,
    den: Dense,
}

impl Hyper {
    /// The d'Alembertian solutions of the reduced operator;
    /// `NotImplementedError` when it lives over a field without a
    /// factorisation.
    fn reduced_solutions(&self, n: &Basic, depth: usize, avoid: &BTreeSet<Basic>) -> PolyResult<Vec<Solution>> {
        let reduced: Vec<Dense> = reduced_operator(&self.field, &self.polys, &self.num, &self.den);
        dalembertian_records(&self.field, &reduced, n, depth, avoid)
    }
}

/// A similarity class of hypergeometric terms (`_Class`).
struct Class {
    key: (usize, usize, usize),
    num: Dense,
    den: Dense,
    start: i64,
    products: Basic,
    polynomials: Vec<Dense>,
}

/// A pair `(a, b)` of the search with the operator `P_i` it gives
/// (`_Candidate`).
struct Candidate {
    key: (usize, usize),
    a: Dense,
    b: Dense,
    p: Vec<Dense>,
    start: i64,
    products: Basic,
}

/// The candidates sharing a root `z` (`_RootGroup`).
struct RootGroup {
    expr: Basic,
    value: Option<Elem>,
    factor: Dense,
    candidates: Vec<Candidate>,
}

/// The hypergeometric solutions (Petkovšek), in the order in which their
/// classes are found (`_hypergeometric_records`).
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
    let k: Basic = index(depth, avoid);
    let mut groups: Vec<RootGroup> = Vec::new();
    let pairs: Vec<(Dense, Dense)> = divisor_pairs(field, &polys[0], &shift(&polys[d], 1 - d as i64, field))?;
    for (pair_index, (a, b)) in pairs.into_iter().enumerate() {
        let p: Vec<Dense> = (0..=d)
            .map(|i| {
                dup_mul(
                    &dup_mul(&polys[i], &products(&a, 0, i as i64, field), field),
                    &products(&b, i as i64, d as i64, field),
                    field,
                )
            })
            .collect();
        let m: isize = p.iter().map(|x| dup_degree(x)).max().unwrap_or(-1);
        let leading_terms: BTreeMap<usize, Elem> = p
            .iter()
            .enumerate()
            .filter(|(_, x)| dup_degree(x) == m)
            .map(|(i, x)| (i, dup_LC(x, field)))
            .collect();
        let leading: Dense = dup_from_dict(&leading_terms, field);
        let start: i64 = start_of(field, &a, &b)?;
        let mut products_expr: Option<Basic> = None;
        for (root_index, (expr, value, factor)) in nonzero_roots(field, &leading)?.into_iter().enumerate() {
            if products_expr.is_none() {
                products_expr = Some(div(
                    &product_expression(field, &a, n, start, &k)?,
                    &product_expression(field, &b, n, start, &k)?,
                )?);
            }
            let position: usize = match groups.iter().position(|g| g.expr == expr) {
                Some(position) => position,
                None => {
                    groups.push(RootGroup {
                        expr: expr.clone(),
                        value,
                        factor,
                        candidates: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            groups[position].candidates.push(Candidate {
                key: (pair_index, root_index),
                a: a.clone(),
                b: b.clone(),
                p: p.clone(),
                start,
                products: products_expr.clone().expect("computed above"),
            });
        }
    }
    let mut found: Vec<((usize, usize, usize), Hyper)> = Vec::new();
    for group in &groups {
        if let Some(value) = &group.value {
            found.extend(classes_at(field, field, &|c: &Elem| c.clone(), polys, value, group, n)?);
        } else {
            let extended: Field = field.extend(&group.factor, &group.expr)?;
            let z: Elem = extended.from_expr(&group.expr)?;
            found.extend(classes_at(
                field,
                &extended,
                &|c: &Elem| field.embed(c),
                polys,
                &z,
                group,
                n,
            )?);
        }
    }
    found.sort_by_key(|item| item.0);
    Ok(found.into_iter().map(|(_, record)| record).collect())
}

/// The hypergeometric solutions `c(n) z**n prod a/b` for the root `z` of
/// `g` (`f` itself, or `f` with `z` adjoined), grouped into similarity
/// classes, with the keys of their classes (`_classes_at`).
fn classes_at(
    _f: &Field,
    g: &Field,
    embed: &dyn Fn(&Elem) -> Elem,
    polys: &[Dense],
    z: &Elem,
    group: &RootGroup,
    n: &Basic,
) -> PolyResult<Vec<((usize, usize, usize), Hyper)>> {
    let mapped = |p: &[Elem]| -> Dense {
        let image: Vec<Elem> = p.iter().map(embed).collect();
        dup_strip(&image, g)
    };
    let operator: Vec<Dense> = polys.iter().map(|p| mapped(p)).collect();
    let mut classes: Vec<Class> = Vec::new();
    for candidate in &group.candidates {
        let (a, b) = (mapped(&candidate.a), mapped(&candidate.b));
        let scaled: Vec<Dense> = candidate
            .p
            .iter()
            .enumerate()
            .map(|(i, p)| dup_mul_ground(&mapped(p), &g.pow(z, i as u64), g))
            .collect();
        let aux: Vec<Dense> = normalized(g, &scaled);
        if aux.is_empty() {
            continue;
        }
        let (core_num, core_den) = cancelled(&dup_mul_ground(&a, z, g), &b, g);
        for (c_index, c) in polynomial_solutions(g, &aux)?.into_iter().enumerate() {
            let (num, den) = cancelled(&dup_mul(&core_num, &shift(&c, 1, g), g), &dup_mul(&core_den, &c, g), g);
            let key = (candidate.key.0, candidate.key.1, c_index);
            classify(g, &mut classes, key, &num, &den, &core_num, &core_den, &c, candidate)?;
        }
    }
    let mut records: Vec<((usize, usize, usize), Hyper)> = Vec::new();
    for cls in &classes {
        for member in polynomial_basis(g, &cls.polynomials) {
            let (num, den) = cancelled(
                &dup_mul(&cls.num, &shift(&member, 1, g), g),
                &dup_mul(&cls.den, &member, g),
                g,
            );
            let expr: Basic = simplified(&mul(&[
                g.expression(&member, n)?,
                pow(&group.expr, n)?,
                cls.products.clone(),
            ])?)?;
            records.push((
                cls.key,
                Hyper {
                    expr,
                    start: cls.start,
                    field: g.clone(),
                    polys: operator.clone(),
                    num,
                    den,
                },
            ));
        }
    }
    Ok(records)
}

/// Put the term of ratio `num/den` (the core `core_num/core_den` times
/// `c(n + 1)/c(n)`) into its similarity class (`_classify`).
#[allow(clippy::too_many_arguments)]
fn classify(
    g: &Field,
    classes: &mut Vec<Class>,
    key: (usize, usize, usize),
    num: &[Elem],
    den: &[Elem],
    core_num: &[Elem],
    core_den: &[Elem],
    c: &[Elem],
    candidate: &Candidate,
) -> PolyResult<()> {
    for cls in classes.iter_mut() {
        let (q_num, q_den) = cancelled(&dup_mul(num, &cls.den, g), &dup_mul(den, &cls.num, g), g);
        if let Some(quotient) = shift_quotient(g, &q_num, &q_den)? {
            cls.polynomials.push(quotient);
            return Ok(());
        }
    }
    classes.push(Class {
        key,
        num: core_num.to_vec(),
        den: core_den.to_vec(),
        start: candidate.start,
        products: candidate.products.clone(),
        polynomials: vec![monic(c, g)],
    });
    Ok(())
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
    let context: Context = context(coefficients, n)?;
    let operator: Operator = context.operator(coefficients, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    let avoid: BTreeSet<Basic> = avoided(coefficients, n);
    let mut result: Vec<Basic> = Vec::new();
    for (expr, start) in operator.hypergeometric_solutions(&avoid)? {
        if operator.checked(&expr, &Basic::zero(), start, 6)? {
            result.push(context.restored(&expr)?);
        }
    }
    Ok(result)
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

fn dalembertian_records(
    field: &Field,
    polys: &[Dense],
    n: &Basic,
    depth: usize,
    avoid: &BTreeSet<Basic>,
) -> PolyResult<Vec<Solution>> {
    let hyper: Vec<Hyper> = hypergeometric_records(field, polys, n, depth, avoid)?;
    if hyper.is_empty() {
        return Ok(Vec::new());
    }
    let mut records: Vec<Solution> = hyper.iter().map(|h| (h.expr.clone(), h.start)).collect();
    let order: usize = polys.len() - 1;
    if order <= 1 || hyper.len() >= order {
        // (the bug: three hypergeometric solutions of an equation of order
        // two, (1 - n/3)*(n + 1)! and 5/4 of it from n = 3 on: similar terms
        // whose quotient q(n + 1)/q(n) of ratios has a q which is no
        // polynomial, in two similarity classes)
        return independent(field, &records, polys, n);
    }
    // the hypergeometric solutions come first; the sums h sum z add the
    // directions the hypergeometric ones do not span (by the first solution
    // whose reduced operator is over a field with a factorisation)
    let k: Basic = index(depth, avoid);
    for h in &hyper {
        let reduced: Vec<Solution> = match h.reduced_solutions(n, depth + 1, avoid) {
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
    independent(field, &records, polys, n)
}

/// A maximal independent subset of the solutions, the earlier ones
/// preferred (`_independent`).
fn independent(field: &Field, records: &[Solution], polys: &[Dense], n: &Basic) -> PolyResult<Vec<Solution>> {
    let d: usize = polys.len() - 1;
    let leading: &Dense = &polys[d];
    let roots: Vec<i64> = if dup_degree(leading) > 0 {
        integer_roots(field, leading)?
    } else {
        Vec::new()
    };
    let start: i64 = records
        .iter()
        .map(|r| r.1)
        .chain(roots)
        .chain(std::iter::once(-1))
        .max()
        .unwrap_or(-1)
        + 1;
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
        if rank(&extended)? > rows.len() {
            rows.push(values);
            chosen.push(record.clone());
        }
    }
    Ok(chosen)
}

/// A basis of the d'Alembertian solutions of
/// `sum coefficients[i] * y(n + i) = 0`: the nested indefinite sums of
/// hypergeometric terms (`rsolve_dalembertian`).
pub fn rsolve_dalembertian(coefficients: &[Basic], n: &Basic) -> PolyResult<Vec<Basic>> {
    let context: Context = context(coefficients, n)?;
    let operator: Operator = context.operator(coefficients, n, true)?;
    if operator.order() < 0 {
        return Err(PolyError::Value("the recurrence is trivial".to_string()));
    }
    let avoid: BTreeSet<Basic> = avoided(coefficients, n);
    let mut result: Vec<Basic> = Vec::new();
    for (expr, start) in operator.dalembertian_solutions(&avoid)? {
        if operator.checked(&expr, &Basic::zero(), start, 6)? {
            let closed: Basic = closed_form(&expr)?;
            if !hidden_zeros(&closed) {
                result.push(context.restored(&closed)?);
            }
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// verification and linear algebra on expressions

/// `expr` at `n = at`, the sums and products with integer limits written
/// out (`_value`).
fn value(expr: &Basic, n: &Basic, at: i64) -> R {
    evaluated(&subs(expr, n, &int(at))?)
}

fn evaluated(expr: &Basic) -> R {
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
fn normal(e: &Basic) -> R {
    let expanded: Basic = expand(e)?;
    match crate::polys::polytools::cancel(&expanded, &[]) {
        Ok(c) => Ok(c),
        Err(PolyError::Polys(..)) | Err(PolyError::Value(_)) | Err(PolyError::Type(_)) => Ok(expanded),
        Err(err) if genuine_not_implemented(&err) => Ok(expanded),
        Err(err) => Err(err),
    }
}

fn soft_failure(e: &PolyError) -> bool {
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

fn checked(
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

fn applications(e: &Basic, y: &Basic) -> Vec<Basic> {
    e.atoms(Some(&|t: &Basic| same_function(t, y)))
}

/// `(coefficients, rhs, n)` of a linear recurrence written with
/// `y(n + i)`. The equation holds for `n >= 0` as it is written when its
/// least shift is not negative: the coefficients of the shifts below the
/// least one are zero (`y(n + 1) = 1` says nothing about `y(0)`, which stays
/// free). A negative least shift `-s` moves the index up by `s` (`_parse`).
fn parse(equation: &Basic, y: &Basic) -> PolyResult<(Vec<Basic>, Basic, Basic)> {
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
fn hypergeometric_ratio(f: &Basic, n: &Basic) -> PolyResult<Option<Basic>> {
    if *f == Basic::zero() {
        return Ok(None);
    }
    let Some(ratio) = crate::concrete::gosper::hypersimp(f, n)? else {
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
type Points = BTreeMap<i64, Basic>;

/// The general solution of a linear recurrence with polynomial (or
/// rational) coefficients, written with `y(n + i)`, as a d'Alembertian
/// expression with the constants `C0, C1, ...`; `None` when the
/// d'Alembertian solutions do not span the solutions, or when the
/// right-hand side is not a sum of hypergeometric terms with a
/// d'Alembertian particular solution. With `init`, the values
/// `[(y(0), ...), (y(1), ...)]` determine the constants; those which they
/// leave free stay. The equation holds for every `n >= 0`: when the least
/// shift is `y(n + m)`, `m > 0`, the values `y(0), ..., y(m - 1)` are free
/// (their initial values, or constants).
///
/// With parameters, the isolated values at which the solution is undefined,
/// or is no longer general (two characteristic roots which meet, the
/// Casoratian of its solutions zero there), get cases of their own, solved
/// again at the point: at most `MAX_POINTS` of them within the time given to
/// the cases (see `special_values`). The values which are not isolated (the
/// poles of `1/RisingFactorial(a + 1, k)` in a sum, at every negative
/// integer) are not listed: there the factors multiplying such a sum are
/// inside it, the quotients of rising factorials and of products cancelled,
/// so that the solution is right at them or undefined, never another value
/// (`rsolve_linear`).
///
/// Coefficients rational in `c**n` (a `q`-difference equation,
/// [`super::qrecurr`]): the solutions polynomial in `n` and rational in
/// `c**n`, a general solution when they span the solutions; other
/// coefficients which are not rational in `n` give `None`. A function of more
/// arguments, `F(n + 1, x) = a(n)*F(n, phi(x))`: [`rsolve_functional`].
pub fn rsolve_linear(equation: &Basic, y: &Basic, init: Option<&[(Basic, Basic)]>) -> PolyResult<Option<Basic>> {
    // (the bug: y(n + 1) = C0*y(n) gave C0*C0**n, and with y(0) = 5 the
    // parameter was solved for, 5*5**n)
    if y.args().len() > 1 {
        return rsolve_functional(equation, y, init);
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
            let at: Option<i64> = if point.args().len() == 1 {
                integer_value(&point.args()[0])
            } else {
                None
            };
            let Some(at) = at else {
                return Err(PolyError::Value(format!(
                    "the initial values must be given at integers: {}",
                    point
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
    if coefficients[0] == Basic::zero() {
        // the least shift is above y(n): the first values are free
        return free_head(&coefficients, &rhs, &n, points.as_ref(), &problem);
    }
    solution(&coefficients, &rhs, &n, points.as_ref(), &problem)
}

/// The value of an integer node.
fn integer_value(e: &Basic) -> Option<i64> {
    if is_integer_node(e) {
        integer_of(e)
    } else {
        None
    }
}

fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}

/// The node of the cases, not evaluated (`Piecewise`): the last branch
/// stays when it is equal to the one before.
fn piecewise(cases: &[(Basic, Basic)]) -> Basic {
    use crate::functions::elementary::piecewise::{expr_cond_pair, piecewise_node};
    piecewise_node(cases.iter().map(|(e, c)| expr_cond_pair(e, c)).collect())
}

/// The pairs of a `Piecewise`, `None` for another expression.
fn pairs_of(e: &Basic) -> Option<Vec<(Basic, Basic)>> {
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

fn at_index(n: &Basic, m: i64) -> R {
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
    use crate::special_values::{points_of_inner_sums, undefined_at, with_special_values_up_to, Point};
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
    let cases: Basic = with_special_values_up_to(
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
    )?;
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
fn casoratian(general: &Basic, n: &Basic, constants: &[Basic], start: i64) -> PolyResult<Vec<Basic>> {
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
struct Generic {
    value: Basic,
    /// The index from which it satisfies the recurrence.
    valid: i64,
    /// The constants of the general solution.
    constants: Vec<Basic>,
    /// The pivots of the equations of its first values ([`head_solved`]),
    /// whose zeros are special values of the parameters.
    divisors: Vec<Basic>,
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
        // coefficients rational in c**n (V309 of the SymPy test dump): the
        // q-difference solver; other coefficients (a mixture of n and c**n,
        // factorials) have no solver here (the bug: ValueError "the
        // coefficients must be rational functions of n")
        return match super::qrecurr::q_form(coefficients, rhs, n, false)? {
            None => Ok(None),
            Some(form) => q_generic_solution(&form, coefficients, rhs, n, points),
        };
    }
    let mut terms: Vec<Basic> = Vec::new();
    // the terms with a power 0**(n - m) (a parameter base taken at zero:
    // a**n at a = 0) are nonzero at n = m only: the closed form is that of
    // the other terms, from m + 1 on
    let mut impulses: Vec<i64> = Vec::new();
    if *rhs != Basic::zero() {
        for term in terms_of(&expand(rhs)?) {
            match impulse(&term, n)? {
                Impulse::Smooth => terms.push(term),
                Impulse::Undefined => return Ok(None),
                Impulse::Vanishing => {}
                Impulse::At(m) => impulses.push(m),
            }
        }
    }
    let ratios: Vec<Option<Basic>> = terms
        .iter()
        .map(|t| hypergeometric_ratio(t, n))
        .collect::<PolyResult<_>>()?;
    let mut exprs: Vec<Basic> = coefficients.to_vec();
    exprs.extend(ratios.iter().flatten().cloned());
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
    for (expr, start) in operator.dalembertian_solutions(&avoid)? {
        if operator.checked(&expr, &Basic::zero(), start, 6)? {
            let closed: Basic = closed_form(&expr)?;
            if hidden_zeros(&closed) {
                // wrong values at a family of values of the parameters
                continue;
            }
            homogeneous.push(closed);
            valid = valid.max(start);
        }
    }
    if homogeneous.len() < order {
        return Ok(None);
    }
    let mut particular: Basic = Basic::zero();
    for (term, ratio) in terms.iter().zip(&ratios) {
        let Some(ratio) = ratio else {
            return Ok(None);
        };
        let Some(found) = operator.particular(&context.rename(term)?, &context.rename(ratio)?, &avoid)? else {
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
    general_from(coefficients, rhs, n, points, general, constants, valid)
}

/// [`generic_solution`] for coefficients rational in `c**n`
/// ([`super::qrecurr`]): the solutions polynomial in `n` and rational in
/// `c**n`, a general solution when they span the solutions of the homogeneous
/// equation; `None` otherwise (`_q_generic_solution`).
fn q_generic_solution(
    form: &super::qrecurr::QForm,
    coefficients: &[Basic],
    rhs: &Basic,
    n: &Basic,
    points: Option<&Points>,
) -> PolyResult<Option<Generic>> {
    use super::qrecurr::{q_integer_zeros, q_normalized, q_polynomial_solutions};
    let order: usize = coefficients.len() - 1;
    let Some((particular, homogeneous)) = q_polynomial_solutions(form, n)? else {
        return Ok(None);
    };
    if homogeneous.len() != order {
        return Ok(None);
    }
    let mut valid: i64 = 0;
    for solution in std::iter::once(&particular).chain(&homogeneous) {
        let denominator: Basic = denom_of(&crate::polys::rationaltools::together(solution, false, true)?)?;
        let Some(zeros) = q_integer_zeros(&denominator, n, MAX_HEAD)? else {
            return Ok(None);
        };
        valid = zeros.iter().map(|m| m + 1).fold(valid, i64::max);
    }
    for h in &homogeneous {
        if !checked(coefficients, n, h, &Basic::zero(), valid, 6)? {
            return Ok(None);
        }
    }
    if !checked(coefficients, n, &particular, rhs, valid, 6)? {
        return Ok(None);
    }
    let constants: Vec<Basic> = (0..order).map(|i| symbol(&format!("C{}", i))).collect();
    let mut parts: Vec<Basic> = vec![particular];
    for (c, h) in constants.iter().zip(&homogeneous) {
        parts.push(mul(&[c.clone(), h.clone()])?);
    }
    let general: Basic = add(&parts)?;
    let Some(found) = general_from(coefficients, rhs, n, points, general, constants, valid)? else {
        return Ok(None);
    };
    let value: Basic = match pairs_of(&found.value) {
        Some(pairs) => {
            let cases: Vec<(Basic, Basic)> = pairs
                .into_iter()
                .map(|(e, c)| Ok((q_normalized(&e, n)?, c)))
                .collect::<PolyResult<_>>()?;
            piecewise(&cases)
        }
        None => q_normalized(&found.value, n)?,
    };
    Ok(Some(Generic { value, ..found }))
}

/// The end of [`generic_solution`]: the general solution, which satisfies the
/// recurrence from `valid` on, with its first values and fitted to the
/// initial values `points` (`_general_from`).
fn general_from(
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
fn has_undefined(e: &Basic) -> bool {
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
