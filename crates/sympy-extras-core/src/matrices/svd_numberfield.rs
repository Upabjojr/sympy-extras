//! Port of `sympy_extras/matrices/svd_numberfield.py`: the exact singular
//! value decomposition over a real algebraic number field.
//!
//! The entries of the matrix `M` are polynomials in a symbol `a` which
//! stands for a real root `alpha` of an irreducible polynomial `p` with
//! rational coefficients, and `I`, so that they are elements of `K(i)` with
//! `K = QQ[a]/(p)` (pairs `x + i*y` of elements of `K`, a field since `x**2 +
//! y**2` is not zero at every real root). All the algebra is done there, once
//! for all the real roots of `p`:
//!
//! * the characteristic polynomial of the Hermitian matrix `G = M^* M` has
//!   its coefficients in `K`; it is factored over `K` (Trager's algorithm,
//!   `factortools::dup_ext_factor`);
//! * for each irreducible factor `f != t` the eigenvectors of `G` are found
//!   by elimination over `K[t]/(f)` and `I` and made orthogonal for the
//!   Hermitian product by the Gram-Schmidt process without square roots (the
//!   squared norm of a vector which is not zero is not zero at any real
//!   root).
//!
//! [`number_field_matrix`] writes a matrix of algebraic numbers (several
//! radicals, nested ones, real roots of polynomials, numbers whose real and
//! imaginary parts are real radicals) in this form: `alpha` is a primitive
//! element, a combination with small integer coefficients of the real numbers
//! of the matrix, and the elements of `K` are written in a basis of products
//! of powers of these numbers ([`Basis`]), which are shorter than the
//! polynomials in `alpha`.
//!
//! The numbers come last, for each real root `alpha` (an *embedding* of
//! `K` in the real numbers, given by an isolating interval of the root).
//! The roots `lambda` of `f` at `a = alpha` are real, and they are roots of
//! the norm of `f`, a polynomial `g` with rational coefficients: the real
//! roots of `g` are isolated, and those which are not roots of `f` are
//! discarded by interval arithmetic, the intervals of `alpha` and of the
//! roots being refined until exactly `deg f` of them are left. The singular
//! values are put in decreasing order by their isolating intervals,
//! refined until they are disjoint. A root `lambda` is written as an
//! element of `K` when `f` has the degree 1, by the formula of the
//! quadratic equation for the degree 2, and as the indexed real root of `g`
//! beyond; `alpha` is written with the expression given for the embedding.
//!
//! References
//! ==========
//!
//! 1. B. M. Trager, *Algebraic factoring and rational function
//!    integration*, SYMSAC '76, 219-226.
//! 2. H. Cohen, *A Course in Computational Algebraic Number Theory*,
//!    Springer, 1993, Sections 3.6.2 and 4.2.
//! 3. G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns
//!    Hopkins University Press, 2013, Section 2.4.

use std::collections::HashMap;

use crate::core::basic::{Basic, Head};
use crate::error::{zero_division, PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::domainmatrix::DomainMatrix;
use crate::numbers::{denom, numer, rat_from_parts, Int, Rat};
use crate::polys::cad::indexedroot::{algebraic_of, indexed_root};
use crate::polys::densetools::dup_monic;
use crate::polys::domains::algebraicfield::{AlgebraicElement, AlgebraicField};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::quotientfield::QuotientField;
use crate::polys::domains::rationalfield::QQ;
use crate::polys::factortools::dup_ext_norm;
use crate::polys::numberfields::qqbar::{primitive_element, Algebraic};
use crate::polys::rootisolation::{dup_count_real_roots, dup_isolate_real_roots_sqf, dup_refine_real_root};
use crate::polys::sqfreetools::dup_sqf_part;

type R = PolyResult<Basic>;

/// An element of `K[t]/(f)`: a polynomial in `t` over the number field.
type Extended = Vec<AlgebraicElement>;

/// An element `x + i*y` of `K(i)` (`tuple[_Number, _Number]`).
type ComplexNumber = (AlgebraicElement, AlgebraicElement);

/// An element `x + i*y` of `K(i)[t]/(f)` (`tuple[_Polynomial, _Polynomial]`).
type ComplexExtended = (Extended, Extended);

/// The isolating intervals are refined down to the width `2**-BITS`
/// before a comparison is given up (`_BITS`; it was `1 << 14`: the
/// bisections of one root down to that width took more than ten minutes,
/// and each comparison refines two of them; numbers of the degrees and
/// sizes met here which differ are apart by far more than `2**-4096`).
const BITS: u64 = 1 << 12;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn sqrt(a: &Basic) -> R {
    crate::matrices::eigen::sqrt(a)
}
/// `1/2**bits`.
fn width(bits: u64) -> Rat {
    crate::numbers::rat_from_parts(Int::ONE, Int::ONE << (bits as usize))
}

/// A basis of a number field `QQ(theta)` over the rational numbers made of the
/// `expressions` (products of powers of numbers which generate the field), with
/// the matrix `inverse` which gives the coordinates of an element in it from
/// those in the powers `1, theta, theta**2, ...`: the elements are written as
/// short combinations of these products rather than as polynomials in `theta`
/// (`Basis`).
#[derive(Debug, Clone)]
pub struct Basis {
    pub expressions: Vec<Basic>,
    pub inverse: Vec<Vec<Rat>>,
}

/// A real root of the polynomial of a [`RealField`]: the isolating
/// interval `(low, high)` (a point for `low == high`) and the expression
/// `value` of the root; with a `basis`, the elements of the field are written
/// in it (`Embedding`).
#[derive(Debug, Clone)]
pub struct Embedding {
    pub low: Rat,
    pub high: Rat,
    pub value: Basic,
    pub basis: Option<Basis>,
}

/// The number field whose elements are written with the value of an embedding,
/// or in its [`Basis`] (`_field_at`, `_WrittenField`).
struct WrittenField {
    field: AlgebraicField,
    basis: Option<Basis>,
}

impl WrittenField {
    fn at(polynomial: &[Rat], embedding: &Embedding) -> PolyResult<WrittenField> {
        Ok(WrittenField {
            field: AlgebraicField::new(polynomial.to_vec(), embedding.value.clone())?,
            basis: embedding.basis.clone(),
        })
    }

    fn to_expr(&self, a: &AlgebraicElement) -> R {
        let Some(basis) = &self.basis else {
            return self.field.to_expr(a);
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (row, expression) in basis.inverse.iter().zip(&basis.expressions) {
            let mut c: Rat = Rat::ZERO;
            for (r, x) in row.iter().zip(a.iter().rev()) {
                if !r.is_zero() && !x.is_zero() {
                    c += r * x;
                }
            }
            if !c.is_zero() {
                terms.push(m2(&Basic::from_rational(c), expression)?);
            }
        }
        if terms.is_empty() {
            return Ok(int(0));
        }
        crate::core::add::add(&terms)
    }
}

/// `QQ[generator]/(polynomial)` with its real embeddings: `polynomial`
/// holds the coefficients, highest degree first, of the monic irreducible
/// polynomial (`RealField`).
#[derive(Debug, Clone)]
pub struct RealField {
    pub generator: Basic,
    pub polynomial: Vec<Rat>,
    pub embeddings: Vec<Embedding>,
}

/// The field of a polynomial in `x` which is irreducible over the rational
/// numbers, with all its real roots in increasing order, as `indexed_root`
/// writes them (`real_embeddings`).
pub fn real_embeddings(polynomial: &Basic, x: &Basic) -> PolyResult<RealField> {
    let mut coefficients: Vec<Rat> = Vec::new();
    for c in crate::polys::polytools::Poly::new(polynomial, std::slice::from_ref(x))?.all_coeffs()? {
        match c.as_rational() {
            Some(r) => coefficients.push(r.clone()),
            None => {
                return Err(PolyError::Value(format!(
                    "{} has a coefficient which is not a rational number",
                    polynomial
                )))
            }
        }
    }
    let monic: Vec<Rat> = dup_monic(&coefficients, &QQ)?;
    let intervals = dup_isolate_real_roots_sqf(&monic, None);
    let mut embeddings: Vec<Embedding> = Vec::new();
    for (index, (low, high)) in intervals.into_iter().enumerate() {
        embeddings.push(Embedding {
            low,
            high,
            value: indexed_root(polynomial, x, index)?,
            basis: None,
        });
    }
    Ok(RealField {
        generator: x.clone(),
        polynomial: monic,
        embeddings,
    })
}

/// A closed interval of rational numbers (`_Box`).
#[derive(Debug, Clone)]
struct Interval {
    low: Rat,
    high: Rat,
}

fn box_add(x: &Interval, y: &Interval) -> Interval {
    Interval {
        low: &x.low + &y.low,
        high: &x.high + &y.high,
    }
}

fn box_mul(x: &Interval, y: &Interval) -> Interval {
    let products: [Rat; 4] = [&x.low * &y.low, &x.low * &y.high, &x.high * &y.low, &x.high * &y.high];
    let low: Rat = products.iter().min().expect("four products").clone();
    let high: Rat = products.iter().max().expect("four products").clone();
    Interval { low, high }
}

/// An interval which contains the values of the polynomial on `x`
/// (Horner's rule in interval arithmetic, `_box_value`).
fn box_value(coefficients: &[Rat], x: &Interval) -> Interval {
    let mut total: Interval = Interval {
        low: Rat::ZERO,
        high: Rat::ZERO,
    };
    for c in coefficients {
        total = box_add(
            &box_mul(&total, x),
            &Interval {
                low: c.clone(),
                high: c.clone(),
            },
        );
    }
    total
}

/// A real root of a polynomial with rational coefficients: the `index`-th
/// one in increasing order, in an isolating interval which is refined on
/// demand (`_RealRoot`).
#[derive(Debug, Clone)]
struct RealRoot {
    polynomial: Vec<Rat>,
    low: Rat,
    high: Rat,
    index: usize,
}

impl RealRoot {
    /// Bisections down to a width below `2**-bits`.
    fn refine(&mut self, bits: u64) {
        let (low, high) = dup_refine_real_root(&self.polynomial, self.low.clone(), self.high.clone(), &width(bits));
        self.low = low;
        self.high = high;
    }

    fn interval(&self) -> Interval {
        Interval {
            low: self.low.clone(),
            high: self.high.clone(),
        }
    }
}

/// The sign of `x - y`, certified: the intervals are refined until they
/// are disjoint (`_compare`).
fn compare(x: &mut RealRoot, y: &mut RealRoot) -> PolyResult<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if x.polynomial == y.polynomial {
        // the isolating intervals of the roots of one polynomial are in their order
        return Ok(x.index.cmp(&y.index));
    }
    let mut bits: u64 = 16;
    while !(x.high < y.low || y.high < x.low) {
        if bits > BITS {
            return Err(PolyError::NotImplemented(format!(
                "two singular values are not separated at the precision 2**-{}",
                BITS
            )));
        }
        x.refine(bits);
        y.refine(bits);
        bits *= 2;
    }
    Ok(if x.high < y.low {
        Ordering::Less
    } else {
        Ordering::Greater
    })
}

/// The roots, in increasing order, of the polynomial `f` over the number
/// field at the real root `alpha` of the polynomial of the field, where
/// all of them are real: they are roots of the square-free `norm`, and the
/// other real roots of the norm are discarded where interval arithmetic
/// shows that `f` does not vanish (`_roots_at`).
fn roots_at(f: &[AlgebraicElement], norm: &[Rat], alpha: &mut RealRoot) -> PolyResult<Vec<RealRoot>> {
    let degree: usize = f.len() - 1;
    let mut candidates: Vec<RealRoot> = dup_isolate_real_roots_sqf(norm, None)
        .into_iter()
        .enumerate()
        .map(|(index, (low, high))| RealRoot {
            polynomial: norm.to_vec(),
            low,
            high,
            index,
        })
        .collect();
    let mut bits: u64 = 16;
    while candidates.len() > degree {
        if bits > BITS {
            return Err(PolyError::NotImplemented(format!(
                "the roots of a factor of the characteristic polynomial are not told from their conjugates at the precision 2**-{}",
                BITS
            )));
        }
        alpha.refine(bits);
        let mut kept: Vec<RealRoot> = Vec::new();
        for mut candidate in candidates {
            candidate.refine(bits);
            let t: Interval = candidate.interval();
            let mut total: Interval = Interval {
                low: Rat::ZERO,
                high: Rat::ZERO,
            };
            for c in f {
                total = box_add(&box_mul(&total, &t), &box_value(c, &alpha.interval()));
            }
            if total.low <= Rat::ZERO && Rat::ZERO <= total.high {
                kept.push(candidate);
            }
        }
        candidates = kept;
        bits *= 2;
    }
    if candidates.len() != degree {
        return Err(PolyError::Arithmetic(format!(
            "{} real roots for a factor of degree {} of the characteristic polynomial of a symmetric matrix",
            candidates.len(),
            degree
        )));
    }
    Ok(candidates)
}

/// The field `K(i)` over a field `K` of real numbers (a field with a real
/// embedding, where `x**2 + y**2` vanishes only for `x = y = 0`, so that `i`
/// is not in it): `x + i*y` is the pair `(x, y)`, and its conjugate is `(x,
/// -y)`. The products skip the imaginary parts which are zero, so that a
/// matrix of real numbers costs little more than over `K` (`_Complex`).
#[derive(Debug, Clone, PartialEq)]
struct ComplexField<K: Domain> {
    ground: K,
}

impl<K: Domain> ComplexField<K> {
    fn new(ground: K) -> PolyResult<ComplexField<K>> {
        if !ground.is_field() {
            return Err(PolyError::Value(format!("{} is not a field", ground.name())));
        }
        Ok(ComplexField { ground })
    }

    fn is_real(&self, a: &(K::Elem, K::Elem)) -> bool {
        self.ground.is_zero(&a.1)
    }

    /// `c` as an element of `K(i)` (`from_ground`).
    fn from_ground(&self, c: K::Elem) -> (K::Elem, K::Elem) {
        (c, self.ground.zero())
    }

    fn conjugate(&self, a: &(K::Elem, K::Elem)) -> (K::Elem, K::Elem) {
        (a.0.clone(), self.ground.neg(&a.1))
    }
}

impl<K: Domain> Domain for ComplexField<K> {
    type Elem = (K::Elem, K::Elem);

    fn name(&self) -> String {
        format!("{}<I>", self.ground.name())
    }

    fn is_field(&self) -> bool {
        true
    }

    fn is_ordered(&self) -> bool {
        false
    }

    fn characteristic(&self) -> Int {
        self.ground.characteristic()
    }

    fn zero(&self) -> Self::Elem {
        (self.ground.zero(), self.ground.zero())
    }

    fn one(&self) -> Self::Elem {
        (self.ground.one(), self.ground.zero())
    }

    fn is_zero(&self, a: &Self::Elem) -> bool {
        self.ground.is_zero(&a.0) && self.ground.is_zero(&a.1)
    }

    fn is_one(&self, a: &Self::Elem) -> bool {
        self.ground.is_one(&a.0) && self.ground.is_zero(&a.1)
    }

    fn from_int(&self, n: i64) -> Self::Elem {
        (self.ground.from_int(n), self.ground.zero())
    }

    fn from_integer(&self, n: &Int) -> Self::Elem {
        (self.ground.from_integer(n), self.ground.zero())
    }

    fn add(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        (self.ground.add(&a.0, &b.0), self.ground.add(&a.1, &b.1))
    }

    fn sub(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        (self.ground.sub(&a.0, &b.0), self.ground.sub(&a.1, &b.1))
    }

    fn neg(&self, a: &Self::Elem) -> Self::Elem {
        (self.ground.neg(&a.0), self.ground.neg(&a.1))
    }

    fn mul(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        let k: &K = &self.ground;
        let ((x, y), (u, v)) = (a, b);
        if k.is_zero(y) {
            return (k.mul(x, u), if k.is_zero(v) { k.zero() } else { k.mul(x, v) });
        }
        if k.is_zero(v) {
            return (k.mul(x, u), k.mul(y, u));
        }
        (k.sub(&k.mul(x, u), &k.mul(y, v)), k.add(&k.mul(x, v), &k.mul(y, u)))
    }

    fn invert(&self, a: &Self::Elem) -> PolyResult<Self::Elem> {
        let k: &K = &self.ground;
        let (x, y) = a;
        if k.is_zero(y) {
            return Ok((k.invert(x)?, k.zero()));
        }
        let inverse: K::Elem = k.invert(&k.add(&k.mul(x, x), &k.mul(y, y)))?;
        Ok((k.mul(x, &inverse), k.neg(&k.mul(y, &inverse))))
    }

    fn exquo(&self, a: &Self::Elem, b: &Self::Elem) -> PolyResult<Self::Elem> {
        if self.is_zero(b) {
            return Err(zero_division(&format!("division by zero in {}", self.name())));
        }
        Ok(self.mul(a, &self.invert(b)?))
    }

    fn quo(&self, a: &Self::Elem, b: &Self::Elem) -> PolyResult<Self::Elem> {
        self.exquo(a, b)
    }

    fn rem(&self, _a: &Self::Elem, _b: &Self::Elem) -> PolyResult<Self::Elem> {
        Ok(self.zero())
    }

    fn gcd(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        if self.is_zero(a) && self.is_zero(b) {
            self.zero()
        } else {
            self.one()
        }
    }

    #[allow(clippy::type_complexity)]
    fn gcdex(&self, _a: &Self::Elem, _b: &Self::Elem) -> PolyResult<(Self::Elem, Self::Elem, Self::Elem)> {
        // the Python class inherits Domain.gcdex, which raises
        Err(PolyError::NotImplemented(format!("gcdex in {}", self.name())))
    }

    fn to_str(&self, a: &Self::Elem) -> String {
        format!("({}) + I*({})", self.ground.to_str(&a.0), self.ground.to_str(&a.1))
    }
}

/// A basis of the null space over a field, one at each free coordinate, by
/// Gauss-Jordan elimination (one inverse per pivot) (`_nullspace`).
fn nullspace<D: Domain>(d: &D, rows: &[Vec<D::Elem>], ncols: usize) -> PolyResult<Vec<Vec<D::Elem>>> {
    let mut reduced: Vec<Vec<D::Elem>> = rows.to_vec();
    let mut pivots: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    for column in 0..ncols {
        crate::timeout::check()?;
        if r == reduced.len() {
            break;
        }
        let Some(chosen) = (r..reduced.len()).find(|i| !d.is_zero(&reduced[*i][column])) else {
            continue;
        };
        reduced.swap(r, chosen);
        let inverse: D::Elem = d.invert(&reduced[r][column])?;
        let pivot_row: Vec<D::Elem> = reduced[r]
            .iter()
            .map(|a| if d.is_zero(a) { a.clone() } else { d.mul(&inverse, a) })
            .collect();
        reduced[r] = pivot_row.clone();
        for (i, row) in reduced.iter_mut().enumerate() {
            let factor: D::Elem = row[column].clone();
            if i != r && !d.is_zero(&factor) {
                *row = row
                    .iter()
                    .zip(&pivot_row)
                    .map(|(a, b)| {
                        if d.is_zero(b) {
                            a.clone()
                        } else {
                            d.sub(a, &d.mul(&factor, b))
                        }
                    })
                    .collect();
            }
        }
        pivots.push(column);
        r += 1;
    }
    let mut basis: Vec<Vec<D::Elem>> = Vec::new();
    for free in 0..ncols {
        if pivots.contains(&free) {
            continue;
        }
        let mut vector: Vec<D::Elem> = vec![d.zero(); ncols];
        vector[free] = d.one();
        for (i, column) in pivots.iter().enumerate() {
            vector[*column] = d.neg(&reduced[i][free]);
        }
        basis.push(vector);
    }
    Ok(basis)
}

/// A vector over `K(i)` with its squared norm, which is in `K`.
type Orthogonal<T> = (Vec<(T, T)>, T);

/// Gram-Schmidt without normalisation for the Hermitian product
/// `sum(conjugate(u_k)*v_k)` over `K(i)`, `K` a field of real numbers (or of
/// polynomials in a real eigenvalue): the orthogonal vectors with their
/// squared norms, which are in `K` (`_orthogonal`).
fn orthogonal<K: Domain>(
    c: &ComplexField<K>,
    vectors: Vec<Vec<(K::Elem, K::Elem)>>,
) -> PolyResult<Vec<Orthogonal<K::Elem>>> {
    let dot = |u: &[(K::Elem, K::Elem)], v: &[(K::Elem, K::Elem)]| -> (K::Elem, K::Elem) {
        let mut total: (K::Elem, K::Elem) = c.zero();
        for (x, y) in u.iter().zip(v) {
            if !c.is_zero(x) && !c.is_zero(y) {
                total = c.add(&total, &c.mul(&c.conjugate(x), y));
            }
        }
        total
    };
    let mut done: Vec<Orthogonal<K::Elem>> = Vec::new();
    for vector in vectors {
        crate::timeout::check()?;
        let mut current: Vec<(K::Elem, K::Elem)> = vector;
        for (other, norm) in &done {
            let inverse: (K::Elem, K::Elem) = c.invert(&c.from_ground(norm.clone()))?;
            let factor: (K::Elem, K::Elem) = c.mul(&dot(other, &current), &inverse);
            if !c.is_zero(&factor) {
                current = current
                    .iter()
                    .zip(other)
                    .map(|(x, y)| c.sub(x, &c.mul(&factor, y)))
                    .collect();
            }
        }
        let norm: (K::Elem, K::Elem) = dot(&current, &current);
        if !c.is_real(&norm) {
            return Err(PolyError::Arithmetic("a squared norm which is not real".to_string()));
        }
        done.push((current, norm.0));
    }
    Ok(done)
}

/// An orthogonal pair of singular vectors for all the roots of a factor:
/// `right` over `K(i)[t]/(f)` with its squared norm (in `K[t]/(f)`), and
/// `left = M*right` (of the squared norm `t*squared`) (`_Vectors`).
#[derive(Debug, Clone)]
struct Vectors {
    right: Vec<ComplexExtended>,
    squared: Extended,
    left: Vec<ComplexExtended>,
}

/// The eigenspaces of `M^* M` for the roots of one irreducible factor `f`
/// over the number field, with the square-free part `norm` of the norm of
/// `f` (`_Eigenspaces`).
#[derive(Debug, Clone)]
struct Eigenspaces {
    factor: Vec<AlgebraicElement>,
    norm: Vec<Rat>,
    vectors: Vec<Vectors>,
}

/// A singular value (the square root of `value`, whose root is the root of
/// index `root`) with the entries of its singular vectors (`_Column`).
#[derive(Debug, Clone)]
struct Column {
    root: usize,
    value: Basic,
    right: Vec<Basic>,
    left: Vec<Basic>,
}

/// The element of `K[t]/(f)` at the root `value` of `f`, by Horner's rule
/// (`_at`).
fn at(k: &WrittenField, element: &[AlgebraicElement], value: &Basic) -> R {
    let mut result: Basic = int(0);
    for c in element {
        result = a2(&m2(&result, value)?, &k.to_expr(c)?)?;
    }
    Ok(result)
}

/// The element `x + i*y` of `K(i)[t]/(f)` at the root `value`
/// (`_complex_at`).
fn complex_at(k: &WrittenField, element: &ComplexExtended, value: &Basic) -> R {
    let real: Basic = at(k, &element.0, value)?;
    if element.1.is_empty() {
        return Ok(real);
    }
    a2(&real, &m2(&Basic::imaginary_unit(), &at(k, &element.1, value)?)?)
}

/// The element `x + i*y` of `K(i)` (`_complex_value`).
fn complex_value(k: &WrittenField, element: &ComplexNumber) -> R {
    let real: Basic = k.to_expr(&element.0)?;
    if element.1.is_empty() {
        return Ok(real);
    }
    a2(&real, &m2(&Basic::imaginary_unit(), &k.to_expr(&element.1)?)?)
}

/// The expressions of the roots `found` of the monic `factor` (in
/// increasing order): in the field for the degree 1, by the formula for
/// the degree 2, the indexed real roots of the norm otherwise
/// (`_root_values`).
fn root_values(
    e: &WrittenField,
    factor: &[AlgebraicElement],
    found: &[RealRoot],
    unknown: &Basic,
) -> PolyResult<Vec<Basic>> {
    let k: &AlgebraicField = &e.field;
    let degree: usize = factor.len() - 1;
    if degree == 1 {
        return Ok(vec![e.to_expr(&k.neg(&factor[1]))?]);
    }
    if degree == 2 {
        let (b, c) = (&factor[1], &factor[2]);
        let discriminant: Basic = e.to_expr(&k.sub(&k.mul(b, b), &k.mul(&k.from_int(4), c)))?;
        let minus_b: Basic = crate::core::mul::neg(&e.to_expr(b)?)?;
        let root: Basic = sqrt(&discriminant)?;
        return Ok(vec![
            d2(&crate::core::add::sub(&minus_b, &root)?, &int(2))?,
            d2(&a2(&minus_b, &root)?, &int(2))?,
        ]);
    }
    let norm: &[Rat] = &found[0].polynomial;
    let polynomial: Basic = polynomial_expr(norm, unknown)?;
    found
        .iter()
        .map(|root| indexed_root(&polynomial, unknown, root.index))
        .collect()
}

/// `M*vector` over `K(i)[t]/(f)`, `M` over `K(i)` (`_image`).
fn image(
    c: &ComplexField<AlgebraicField>,
    f: &QuotientField<AlgebraicField>,
    rows: &[Vec<ComplexNumber>],
    vector: &[ComplexExtended],
) -> PolyResult<Vec<ComplexExtended>> {
    let cf: ComplexField<QuotientField<AlgebraicField>> = ComplexField::new(f.clone())?;
    let mut image: Vec<ComplexExtended> = Vec::new();
    for row in rows {
        let mut total: ComplexExtended = cf.zero();
        for (e, v) in row.iter().zip(vector) {
            if !c.is_zero(e) && !cf.is_zero(v) {
                total = cf.add(&total, &cf.mul(&(f.from_ground(&e.0), f.from_ground(&e.1)), v));
            }
        }
        image.push(total);
    }
    Ok(image)
}

/// The eigenspaces of `M^* M` for its eigenvalues which are not zero, `M`
/// (`rows`) over `K(i)`: its characteristic polynomial has real
/// coefficients, in `K`, and its irreducible factors over `K` have real
/// roots at every real embedding (`_eigenspaces`).
fn eigenspaces(k: &AlgebraicField, rows: &[Vec<ComplexNumber>], cols: usize) -> PolyResult<Vec<Eigenspaces>> {
    let c: ComplexField<AlgebraicField> = ComplexField::new(k.clone())?;
    let mut gram: Vec<Vec<ComplexNumber>> = Vec::new();
    for i in 0..cols {
        let mut line: Vec<ComplexNumber> = Vec::new();
        for j in 0..cols {
            let mut total: ComplexNumber = c.zero();
            for row in rows {
                if !c.is_zero(&row[i]) && !c.is_zero(&row[j]) {
                    total = c.add(&total, &c.mul(&c.conjugate(&row[i]), &row[j]));
                }
            }
            line.push(total);
        }
        gram.push(line);
    }
    let characteristic: Vec<ComplexNumber> = DomainMatrix::new(gram.clone(), c.clone(), Some(cols))?.charpoly()?;
    if !characteristic.iter().all(|a| c.is_real(a)) {
        return Err(PolyError::Arithmetic(
            "the characteristic polynomial of a Hermitian matrix with a coefficient which is not real".to_string(),
        ));
    }
    let characteristic: Vec<AlgebraicElement> = characteristic.into_iter().map(|a| a.0).collect();
    let (_, factors) = k.factor_dense(&characteristic)?;
    let mut spaces: Vec<Eigenspaces> = Vec::new();
    for (factor, multiplicity) in factors {
        crate::timeout::check()?;
        if factor.len() == 2 && factor[1].is_empty() {
            continue;
        }
        let f: QuotientField<AlgebraicField> = QuotientField::new(k.clone(), factor.clone())?;
        let cf: ComplexField<QuotientField<AlgebraicField>> = ComplexField::new(f.clone())?;
        let mut shifted: Vec<Vec<ComplexExtended>> = Vec::new();
        for (i, line) in gram.iter().enumerate() {
            let mut shifted_line: Vec<ComplexExtended> = Vec::new();
            for (j, e) in line.iter().enumerate() {
                let real: Extended = f.from_ground(&e.0);
                shifted_line.push((
                    if i == j { f.sub(&real, &f.generator()) } else { real },
                    f.from_ground(&e.1),
                ));
            }
            shifted.push(shifted_line);
        }
        let basis: Vec<Vec<ComplexExtended>> = nullspace(&cf, &shifted, cols)?;
        if basis.len() != multiplicity {
            return Err(PolyError::Arithmetic(format!(
                "an eigenspace of the dimension {} for the multiplicity {}",
                basis.len(),
                multiplicity
            )));
        }
        let mut vectors: Vec<Vectors> = Vec::new();
        for (vector, squared) in orthogonal(&cf, basis)? {
            let left: Vec<ComplexExtended> = image(&c, &f, rows, &vector)?;
            vectors.push(Vectors {
                right: vector,
                squared,
                left,
            });
        }
        let norm: Vec<Rat> = dup_monic(&dup_sqf_part(&dup_ext_norm(&factor, k), &QQ), &QQ)?;
        spaces.push(Eigenspaces { factor, norm, vectors });
    }
    Ok(spaces)
}

/// `count` orthogonal vectors of the null space of the matrix over `K(i)`,
/// with their squared norms (`_null_vectors`).
fn null_vectors(
    c: &ComplexField<AlgebraicField>,
    rows: &[Vec<ComplexNumber>],
    cols: usize,
    count: usize,
) -> PolyResult<Vec<Orthogonal<AlgebraicElement>>> {
    let basis: Vec<Vec<ComplexNumber>> = nullspace(c, rows, cols)?;
    if basis.len() < count {
        return Err(PolyError::Arithmetic(format!(
            "a null space of the dimension {} where {} vectors are needed",
            basis.len(),
            count
        )));
    }
    let mut found: Vec<Orthogonal<AlgebraicElement>> = orthogonal(c, basis)?;
    found.truncate(count);
    Ok(found)
}

/// The real and imaginary parts `(x, y)` of `e = x + I*y`, `x` and `y`
/// polynomials in the generator of `K` with rational coefficients (`Value`
/// otherwise) (`_parts`).
#[allow(clippy::mutable_key_type)]
fn parts(k: &AlgebraicField, e: &Basic) -> PolyResult<ComplexNumber> {
    let expanded: Basic = crate::core::function::expand_default(e)?;
    let unit_node: Basic = Basic::imaginary_unit();
    if !expanded.has(&unit_node) {
        return Ok((k.from_expr(&expanded)?, k.zero()));
    }
    let unit: Basic = crate::core::symbol::Dummy::new("i", &[]).0;
    let rule: HashMap<Basic, Basic> = HashMap::from([(unit_node, unit.clone())]);
    let written: Basic = expanded.xreplace(&rule);
    let (mut real, mut imaginary) = (k.zero(), k.zero());
    let coefficients: Vec<Basic> =
        crate::polys::polytools::Poly::new(&written, std::slice::from_ref(&unit))?.all_coeffs()?;
    for (power, coefficient) in coefficients.iter().rev().enumerate() {
        let part: AlgebraicElement = k.from_expr(&crate::core::function::expand_default(coefficient)?)?;
        match power % 4 {
            0 => real = k.add(&real, &part),
            1 => imaginary = k.add(&imaginary, &part),
            2 => real = k.sub(&real, &part),
            _ => imaginary = k.sub(&imaginary, &part),
        }
    }
    Ok((real, imaginary))
}

/// The conjugate transpose of a matrix over `K(i)` with `cols` columns.
fn star(c: &ComplexField<AlgebraicField>, rows: &[Vec<ComplexNumber>], cols: usize) -> Vec<Vec<ComplexNumber>> {
    (0..cols)
        .map(|j| rows.iter().map(|row| c.conjugate(&row[j])).collect())
        .collect()
}

/// One decomposition `(U, S, V)`.
pub type Decomposition = (ExprMatrix, ExprMatrix, ExprMatrix);

/// The singular value decompositions `(U, S, V)` of the matrix `M`, whose
/// entries are polynomials with rational coefficients in the generator of
/// `field` (or `x + I*y` with two such polynomials), at each real root of the
/// polynomial of the field (in the order of `field.embeddings`): `M =
/// U*S*V^*` there (`V^*` the conjugate transpose, `V.T` for a real matrix),
/// with orthonormal columns and the singular values in decreasing order. The
/// decomposition is the compact one (the singular values which are not zero);
/// with `size`, at least the rank, it has `size` columns: zeros on the
/// diagonal of `S` with orthonormal vectors of the null spaces of `M` and
/// `M^*` (`real_field_svd`).
pub fn real_field_svd(m: &ExprMatrix, field: &RealField, size: Option<usize>) -> PolyResult<Vec<Decomposition>> {
    let a: &Basic = &field.generator;
    let k: AlgebraicField = AlgebraicField::new(field.polynomial.clone(), a.clone())?;
    let mut rows: Vec<Vec<ComplexNumber>> = Vec::new();
    for i in 0..m.rows {
        let mut row: Vec<ComplexNumber> = Vec::new();
        for j in 0..m.cols {
            match parts(&k, m.at(i, j)) {
                Ok(element) => row.push(element),
                Err(PolyError::Value(_)) | Err(PolyError::Polys(_, _)) => {
                    return Err(PolyError::NotImplemented(format!(
                        "the entries of {} are not polynomials in {} with rational coefficients (and I)",
                        m.repr(),
                        a
                    )))
                }
                Err(other) => return Err(other),
            }
        }
        rows.push(row);
    }
    let c: ComplexField<AlgebraicField> = ComplexField::new(k.clone())?;
    let flipped: bool = m.cols > m.rows;
    let (nrows, ncols) = if flipped { (m.cols, m.rows) } else { (m.rows, m.cols) };
    if flipped {
        // M^* = V S U^*
        rows = star(&c, &rows, m.cols);
    }
    let generator_name: String = match a.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => a.to_string(),
    };
    let name: &str = if generator_name != "_lambda" {
        "_lambda"
    } else {
        "_lambda0"
    };
    let unknown: Basic = crate::core::symbol::Symbol::new(name, &[]).0;
    let spaces: Vec<Eigenspaces> = eigenspaces(&k, &rows, ncols)?;
    let rank: usize = spaces
        .iter()
        .map(|space| (space.factor.len() - 1) * space.vectors.len())
        .sum();
    let size: usize = size.unwrap_or(rank);
    if !(rank <= size && size <= ncols) {
        return Err(PolyError::Value(format!(
            "{} columns for a matrix of the rank {} with {} columns",
            size, rank, ncols
        )));
    }
    let missing: usize = size - rank;
    let (right_null, left_null) = if missing > 0 {
        (
            null_vectors(&c, &rows, ncols, missing)?,
            null_vectors(&c, &star(&c, &rows, ncols), nrows, missing)?,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let zero: Basic = int(0);
    let mut results: Vec<Decomposition> = Vec::new();
    for embedding in &field.embeddings {
        // the elements of the field are written with the root
        let e: WrittenField = WrittenField::at(&field.polynomial, embedding)?;
        let mut alpha: RealRoot = RealRoot {
            polynomial: field.polynomial.clone(),
            low: embedding.low.clone(),
            high: embedding.high.clone(),
            index: 0,
        };
        let mut roots: Vec<RealRoot> = Vec::new();
        let mut columns: Vec<Column> = Vec::new();
        for space in &spaces {
            let found: Vec<RealRoot> = roots_at(&space.factor, &space.norm, &mut alpha)?;
            let values: Vec<Basic> = root_values(&e, &space.factor, &found, &unknown)?;
            for (root, value) in found.into_iter().zip(values) {
                let index: usize = roots.len();
                roots.push(root);
                let sigma: Basic = sqrt(&value)?;
                for pair in &space.vectors {
                    crate::timeout::check()?;
                    let length: Basic = sqrt(&at(&e, &pair.squared, &value)?)?;
                    let right: Vec<Basic> = pair
                        .right
                        .iter()
                        .map(|x| d2(&complex_at(&e, x, &value)?, &length))
                        .collect::<PolyResult<_>>()?;
                    let scale: Basic = m2(&length, &sigma)?;
                    let left: Vec<Basic> = pair
                        .left
                        .iter()
                        .map(|x| d2(&complex_at(&e, x, &value)?, &scale))
                        .collect::<PolyResult<_>>()?;
                    columns.push(Column {
                        root: index,
                        value: value.clone(),
                        right,
                        left,
                    });
                }
            }
        }
        // decreasing: the comparisons refine the intervals of the roots
        let mut failure: Option<PolyError> = None;
        columns.sort_by(|x, y| {
            if failure.is_some() || x.root == y.root {
                return std::cmp::Ordering::Equal;
            }
            let (mut first, mut second) = (roots[y.root].clone(), roots[x.root].clone());
            let found = compare(&mut first, &mut second);
            roots[y.root] = first;
            roots[x.root] = second;
            match found {
                Ok(order) => order,
                Err(error) => {
                    failure = Some(error);
                    std::cmp::Ordering::Equal
                }
            }
        });
        if let Some(error) = failure {
            return Err(error);
        }
        let null_column = |(vector, squared): &Orthogonal<AlgebraicElement>| -> PolyResult<Vec<Basic>> {
            let length: Basic = sqrt(&e.to_expr(squared)?)?;
            vector.iter().map(|x| d2(&complex_value(&e, x)?, &length)).collect()
        };
        let mut sigmas: Vec<Basic> = columns.iter().map(|c| sqrt(&c.value)).collect::<PolyResult<_>>()?;
        sigmas.extend(std::iter::repeat(zero.clone()).take(missing));
        let mut left: Vec<Vec<Basic>> = columns.iter().map(|c| c.left.clone()).collect();
        for pair in &left_null {
            left.push(null_column(pair)?);
        }
        let mut right: Vec<Vec<Basic>> = columns.iter().map(|c| c.right.clone()).collect();
        for pair in &right_null {
            right.push(null_column(pair)?);
        }
        let mut u: Vec<Basic> = Vec::new();
        for i in 0..nrows {
            u.extend(left.iter().take(size).map(|column| column[i].clone()));
        }
        let mut v: Vec<Basic> = Vec::new();
        for i in 0..ncols {
            v.extend(right.iter().take(size).map(|column| column[i].clone()));
        }
        let s: Vec<Basic> = (0..size * size)
            .map(|index| {
                if index / size == index % size {
                    sigmas[index / size].clone()
                } else {
                    zero.clone()
                }
            })
            .collect();
        let u: ExprMatrix = ExprMatrix::new(nrows, size, u)?;
        let v: ExprMatrix = ExprMatrix::new(ncols, size, v)?;
        let s: ExprMatrix = ExprMatrix::new(size, size, s)?;
        results.push(if flipped { (v, s, u) } else { (u, s, v) });
    }
    Ok(results)
}

// The matrices of algebraic numbers: one real field and I

/// The largest degree of the field generated by the numbers of a matrix (the
/// norms of the factors of the characteristic polynomial have the degree of
/// the field times theirs) (`_MAX_DEGREE`).
const MAX_DEGREE: usize = 16;

fn is_polynomial_root(e: &Basic) -> bool {
    matches!(e.head(), Head::ComplexRootOf(_) | Head::IndexedRoot)
}

/// The rational exponent `p/q` of a power `b**(p/q)`.
fn rational_exponent(e: &Basic) -> Option<&Rat> {
    if !e.is_pow() || !e.args()[1].is_rational_class() {
        return None;
    }
    e.args()[1].as_rational()
}

/// The atom `b**(1/q)` of the radical `b**(p/q)`, not evaluated.
fn radical_atom(base: &Basic, exponent: &Rat) -> Basic {
    let index: Basic = Basic::from_rational(rat_from_parts(Int::ONE, denom(exponent)));
    Basic::new(Head::Pow, vec![base.clone(), index])
}

/// Collects the algebraic atoms of a number built from rational numbers and
/// `I` by sums, products, integer powers and principal radicals (`b**(p/q)`:
/// the atom `b**(1/q)`, `b` a number of the same kind without roots of
/// polynomials), and from roots of polynomials (`ComplexRootOf`,
/// `IndexedRoot`); `false` for any other expression (`_collect`).
fn collect(e: &Basic, atoms: &mut Vec<Basic>) -> bool {
    if e.is_rational_class() || matches!(e.head(), Head::ImaginaryUnit) {
        return true;
    }
    if is_polynomial_root(e) {
        if !e.free_symbols().is_empty() {
            return false;
        }
        if !atoms.contains(e) {
            atoms.push(e.clone());
        }
        return true;
    }
    if let Some(exponent) = rational_exponent(e) {
        if exponent.is_int() {
            return collect(&e.args()[0], atoms);
        }
        let mut inner: Vec<Basic> = Vec::new();
        if !collect(&e.args()[0], &mut inner) || inner.iter().any(is_polynomial_root) {
            return false;
        }
        let atom: Basic = radical_atom(&e.args()[0], exponent);
        if !atoms.contains(&atom) {
            atoms.push(atom);
        }
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(|a| collect(a, atoms));
    }
    false
}

/// The algebraic number of an atom ([`collect`]) (`_atom_value`).
fn atom_value(atom: &Basic) -> PolyResult<Algebraic> {
    if matches!(atom.head(), Head::ComplexRootOf(_)) {
        return Ok((*crate::polys::complexrootof::algebraic(atom)?).clone());
    }
    if matches!(atom.head(), Head::IndexedRoot) {
        return match algebraic_of(atom)? {
            Some(value) => Ok((*value).clone()),
            None => Err(PolyError::NotImplemented(format!(
                "the real root {} of a polynomial whose coefficients are not rational numbers",
                atom
            ))),
        };
    }
    match crate::polys::numberfieldpolys::algebraic_value(atom) {
        Err(PolyError::Value(_)) => Err(PolyError::NotImplemented(format!("the algebraic number {}", atom))),
        other => other,
    }
}

/// The polynomial with rational coefficients (highest degree first) at the
/// element `point` of `K` (`_horner`).
fn horner(coefficients: &[Rat], point: &AlgebraicElement, k: &AlgebraicField) -> AlgebraicElement {
    let mut result: AlgebraicElement = k.zero();
    for c in coefficients {
        result = k.add(&k.mul(&result, point), &k.from_rational(c));
    }
    result
}

fn monic(minpoly: &[Int]) -> Vec<Rat> {
    minpoly
        .iter()
        .map(|c| rat_from_parts(c.clone(), minpoly[0].clone()))
        .collect()
}

/// The field `QQ(theta)` generated by real algebraic numbers: the monic
/// minimal polynomial of `theta`, its value, its expression (a combination of
/// the expressions of the numbers) and the coordinates of each number in the
/// powers of `theta` (`_Generated`).
struct Generated {
    polynomial: Vec<Rat>,
    theta: Algebraic,
    expression: Basic,
    coordinates: Vec<AlgebraicElement>,
}

/// The primitive element `theta = g_1 + c_2 g_2 + ...` of real irrational
/// algebraic numbers, one after the other
/// ([`primitive_element`]); `NotImplemented` beyond the degree
/// [`MAX_DEGREE`] (`_generated`).
fn generated(generators: &[(Basic, Algebraic)]) -> PolyResult<Generated> {
    let (mut expression, mut theta) = generators[0].clone();
    let mut coordinates: Vec<AlgebraicElement> = vec![vec![Rat::ONE, Rat::ZERO]];
    for (atom, value) in &generators[1..] {
        let (new, p, q) = primitive_element(&theta, value)?;
        if new.degree() > MAX_DEGREE {
            return Err(PolyError::NotImplemented(format!(
                "the numbers of the matrix generate a field of a degree above {}",
                MAX_DEGREE
            )));
        }
        let stand: Basic = crate::core::symbol::Dummy::new("theta", &[]).0;
        let l: AlgebraicField = AlgebraicField::new(monic(&new.minpoly()), stand)?;
        let old: AlgebraicElement = horner(&p, &l.alpha(), &l);
        let last: AlgebraicElement = horner(&q, &l.alpha(), &l);
        coordinates = coordinates.iter().map(|c| horner(c, &old, &l)).collect();
        coordinates.push(last.clone());
        // new = theta + c*value: L.alpha - old = c*last, coefficient by coefficient
        let difference: AlgebraicElement = l.sub(&l.alpha(), &old);
        let mut c: Rat = Rat::ZERO;
        if !difference.is_empty() {
            let mut padded: Vec<Rat> = vec![Rat::ZERO; difference.len().saturating_sub(last.len())];
            padded.extend(last.iter().cloned());
            c = difference
                .iter()
                .zip(&padded)
                .find(|(_, s)| !s.is_zero())
                .map(|(d, s)| d / s)
                .ok_or_else(|| PolyError::Arithmetic("a primitive element without the last number".to_string()))?;
        }
        if !l.sub(&difference, &l.mul(&l.from_rational(&c), &last)).is_empty() {
            return Err(PolyError::Arithmetic(
                "a primitive element which is not a combination of the numbers".to_string(),
            ));
        }
        theta = new;
        expression = a2(&expression, &m2(&Basic::from_rational(c), atom)?)?;
    }
    Ok(Generated {
        polynomial: monic(&theta.minpoly()),
        theta,
        expression,
        coordinates,
    })
}

/// The number `e` in `K(i)`, its atoms having the `forms` (`Value` for an
/// expression which is not made of them) (`_element`).
fn element(c: &ComplexField<AlgebraicField>, e: &Basic, forms: &[(Basic, ComplexNumber)]) -> PolyResult<ComplexNumber> {
    let k: &AlgebraicField = &c.ground;
    let form =
        |atom: &Basic| -> Option<ComplexNumber> { forms.iter().find(|(g, _)| g == atom).map(|(_, f)| f.clone()) };
    let missing = || PolyError::Value(format!("{} is not an element of the field", e));
    if let Some(r) = e.as_rational().filter(|_| e.is_rational_class()) {
        return Ok(c.from_ground(k.from_rational(r)));
    }
    if matches!(e.head(), Head::ImaginaryUnit) {
        return Ok((k.zero(), k.one()));
    }
    if let Some(found) = form(e) {
        return Ok(found);
    }
    if let Some(exponent) = rational_exponent(e) {
        let base: ComplexNumber = if exponent.is_int() {
            element(c, &e.args()[0], forms)?
        } else {
            form(&radical_atom(&e.args()[0], exponent)).ok_or_else(missing)?
        };
        let n: i64 = i64::try_from(&numer(exponent)).map_err(|_| missing())?;
        return c.pow_signed(&base, n);
    }
    if e.is_add() {
        let mut total: ComplexNumber = c.zero();
        for a in e.args() {
            total = c.add(&total, &element(c, a, forms)?);
        }
        return Ok(total);
    }
    if e.is_mul() {
        let mut product: ComplexNumber = c.one();
        for a in e.args() {
            product = c.mul(&product, &element(c, a, forms)?);
        }
        return Ok(product);
    }
    Err(missing())
}

/// A matrix of algebraic numbers written over one real number field and `I`:
/// `(N, field)` with the entries of `N` of the form `x + I*y`, `x` and `y`
/// polynomials with rational coefficients in the generator of `field`, whose
/// one embedding is the value which gives `M` (written as a combination of the
/// numbers of `M`, see [`real_field_svd`]). The numbers are built from
/// rational numbers and `I` by sums, products, integer powers, principal
/// radicals (nested ones too) and roots of polynomials with rational
/// coefficients (`ComplexRootOf`, `IndexedRoot`). The real field is generated
/// by the real ones and by the real and imaginary parts of the others (written
/// by `re` and `im`, in radicals when they can be, checked exactly), through a
/// primitive element. `None` when an entry is not such a number, or all are
/// rational numbers and `I`; `NotImplemented` for a field of a degree above 16
/// (`number_field_matrix`).
pub fn number_field_matrix(m: &ExprMatrix) -> PolyResult<Option<(ExprMatrix, RealField)>> {
    let mut atoms: Vec<Basic> = Vec::new();
    if !m.entries.iter().all(|e| collect(e, &mut atoms)) {
        return Ok(None);
    }
    // the real generators, and the real and imaginary parts of the atoms which are not real
    let mut generators: Vec<(Basic, Algebraic)> = Vec::new();
    let mut complex_atoms: Vec<(Basic, Algebraic)> = Vec::new();
    for atom in &atoms {
        let value: Algebraic = atom_value(atom)?;
        if !value.is_real() {
            complex_atoms.push((atom.clone(), value));
        } else if !value.is_rational() && generators.iter().all(|(g, _)| g != atom) {
            generators.push((atom.clone(), value));
        }
    }
    let mut parts: Vec<[(Basic, Algebraic); 2]> = Vec::new();
    for (atom, value) in &complex_atoms {
        use crate::functions::elementary::complexes::{im, re};
        let pair: [(Basic, Algebraic); 2] = [(re(atom)?, value.real_part()?), (im(atom)?, value.imaginary_part()?)];
        for (part, part_value) in &pair {
            if part_value.is_rational() {
                continue;
            }
            let mut inner: Vec<Basic> = Vec::new();
            let mut real: bool = collect(part, &mut inner) && !part.has(&Basic::imaginary_unit());
            let mut inner_values: Vec<Algebraic> = Vec::new();
            if real {
                for a in &inner {
                    let inner_value: Algebraic = atom_value(a)?;
                    if !inner_value.is_real() {
                        real = false;
                        break;
                    }
                    inner_values.push(inner_value);
                }
            }
            if !real {
                // re(CRootOf(x**3 - x - 1, 1)): a field of twice the degree, in which the numbers are long
                // polynomials in the parts of the root, and their values slow to compute
                return Err(PolyError::NotImplemented(format!(
                    "the real and imaginary parts of {} are not written in real radicals",
                    atom
                )));
            }
            // in real radicals: their atoms generate it (checked below)
            for (a, inner_value) in inner.into_iter().zip(inner_values) {
                if generators.iter().all(|(g, _)| *g != a) && !inner_value.is_rational() {
                    generators.push((a, inner_value));
                }
            }
        }
        parts.push(pair);
    }
    if generators.is_empty() {
        return Ok(None);
    }
    let field: Generated = generated(&generators)?;
    let a: Basic = crate::core::symbol::Dummy::new("a", &[]).0;
    let k: AlgebraicField = AlgebraicField::new(field.polynomial.clone(), a.clone())?;
    let c: ComplexField<AlgebraicField> = ComplexField::new(k.clone())?;
    let mut forms: Vec<(Basic, ComplexNumber)> = generators
        .iter()
        .zip(&field.coordinates)
        .map(|((g, _), coordinate)| (g.clone(), (coordinate.clone(), k.zero())))
        .collect();
    for ((atom, _), [(real_part, real_value), (imaginary_part, imaginary_value)]) in complex_atoms.iter().zip(&parts) {
        let x: ComplexNumber = element(&c, real_part, &forms)?;
        let y: ComplexNumber = element(&c, imaginary_part, &forms)?;
        if !y.1.is_empty() || !x.1.is_empty() {
            return Err(PolyError::Arithmetic("a real part which is not real".to_string()));
        }
        // the parts in the field are those of the atom: checked exactly
        if !field.theta.polynomial_value(&x.0)?.equals(real_value)?
            || !field.theta.polynomial_value(&y.0)?.equals(imaginary_value)?
        {
            return Err(PolyError::NotImplemented(format!(
                "the real and imaginary parts of {}",
                atom
            )));
        }
        forms.push((atom.clone(), (x.0, y.0)));
    }
    let mut values: Vec<Basic> = Vec::new();
    for e in &m.entries {
        let (real, imaginary) = match element(&c, e, &forms) {
            Err(PolyError::Value(_)) => {
                return Err(PolyError::Arithmetic(
                    "an entry which is not in the field of its atoms".to_string(),
                ))
            }
            other => other?,
        };
        let real: Basic = k.to_expr(&real)?;
        values.push(if imaginary.is_empty() {
            real
        } else {
            a2(&real, &m2(&Basic::imaginary_unit(), &k.to_expr(&imaginary)?)?)?
        });
    }
    let (low, _) = field.theta.real_interval()?;
    let index: usize = dup_count_real_roots(&field.polynomial, None, Some(&low)) as usize;
    let embedding: Embedding = real_embeddings(&polynomial_expr(&field.polynomial, &a)?, &a)?
        .embeddings
        .into_iter()
        .nth(index)
        .ok_or_else(|| PolyError::Index("list index out of range".to_string()))?;
    let written: Option<Basis> = if generators.len() > 1 {
        Some(basis(&k, &generators, &field.coordinates)?)
    } else {
        None
    };
    let one: RealField = RealField {
        generator: a,
        polynomial: field.polynomial,
        embeddings: vec![Embedding {
            low: embedding.low,
            high: embedding.high,
            value: field.expression,
            basis: written,
        }],
    };
    Ok(Some((ExprMatrix::new(m.rows, m.cols, values)?, one)))
}

/// The tuples of exponents below the `degrees`, by their sums and then in
/// lexicographic order.
fn exponent_tuples(degrees: &[usize]) -> Vec<Vec<usize>> {
    let mut tuples: Vec<Vec<usize>> = vec![Vec::new()];
    for degree in degrees {
        tuples = tuples
            .iter()
            .flat_map(|t| {
                (0..*degree).map(move |e| {
                    let mut longer: Vec<usize> = t.clone();
                    longer.push(e);
                    longer
                })
            })
            .collect();
    }
    tuples.sort_by_key(|t| (t.iter().sum::<usize>(), t.clone()));
    tuples
}

/// A basis of the field made of products of powers of the generators (below
/// their degrees), the smallest total degrees first (`_basis`).
fn basis(k: &AlgebraicField, generators: &[(Basic, Algebraic)], coordinates: &[AlgebraicElement]) -> PolyResult<Basis> {
    let n: usize = k.degree;
    let mut expressions: Vec<Basic> = Vec::new();
    let mut columns: Vec<Vec<Rat>> = Vec::new();
    // the rows of an echelon form of the vectors chosen so far, with their pivots
    let mut echelon: Vec<(usize, Vec<Rat>)> = Vec::new();
    let degrees: Vec<usize> = generators.iter().map(|(_, value)| value.degree()).collect();
    for exponents in exponent_tuples(&degrees) {
        let mut product: AlgebraicElement = k.one();
        for (c, e) in coordinates.iter().zip(&exponents) {
            if *e > 0 {
                product = k.mul(&product, &k.pow(c, *e as u64));
            }
        }
        let mut vector: Vec<Rat> = product.into_iter().rev().collect();
        vector.resize(n, Rat::ZERO);
        let mut reduced: Vec<Rat> = vector.clone();
        for (pivot, row) in &echelon {
            if !reduced[*pivot].is_zero() {
                let factor: Rat = &reduced[*pivot] / &row[*pivot];
                reduced = reduced.iter().zip(row).map(|(x, y)| x - &factor * y).collect();
            }
        }
        let Some(position) = reduced.iter().position(|x| !x.is_zero()) else {
            continue;
        };
        echelon.push((position, reduced));
        columns.push(vector);
        let mut powers: Vec<Basic> = Vec::new();
        for ((g, _), e) in generators.iter().zip(&exponents) {
            if *e > 0 {
                powers.push(crate::core::power::pow(g, &int(*e as i64))?);
            }
        }
        expressions.push(crate::core::mul::mul(&powers)?);
        if columns.len() == n {
            break;
        }
    }
    if columns.len() != n {
        return Err(PolyError::Arithmetic(
            "the products of the generators do not span the field".to_string(),
        ));
    }
    let rows: Vec<Vec<Rat>> = (0..n)
        .map(|i| columns.iter().map(|column| column[i].clone()).collect())
        .collect();
    Ok(Basis {
        expressions,
        inverse: DomainMatrix::new(rows, QQ, Some(n))?.inv()?.rows,
    })
}

/// The polynomial in `x` with these coefficients, highest degree first
/// (`_polynomial_expr`).
fn polynomial_expr(coefficients: &[Rat], x: &Basic) -> R {
    let top: usize = coefficients.len() - 1;
    let mut result: Basic = int(0);
    for (k, c) in coefficients.iter().enumerate() {
        if !c.is_zero() {
            let power: Basic = crate::core::power::pow(x, &int((top - k) as i64))?;
            result = a2(&result, &m2(&Basic::from_rational(c.clone()), &power)?)?;
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    fn parse(s: &str) -> Basic {
        crate::core::parsing::parse(s, true).expect("parsed")
    }

    #[test]
    fn comparison_of_roots_which_are_not_separated_is_given_up_in_time() {
        // two roots which are equal (of polynomials which are not the same) were bisected down to the width
        // 2**-16384 before the comparison was given up: the width is 2**-4096
        assert_eq!(BITS, 1 << 12);
        let q = |n: i64| Rat::from(crate::numbers::Int::from(n));
        let first: Vec<Rat> = vec![q(1), q(0), q(-2)];
        let second: Vec<Rat> = vec![q(1), q(0), q(-3), q(0), q(2)]; // (x**2 - 2)*(x**2 - 1)
        let root = |polynomial: &Vec<Rat>, k: usize| -> RealRoot {
            let (low, high) = dup_isolate_real_roots_sqf(polynomial, None)[k].clone();
            RealRoot {
                polynomial: polynomial.clone(),
                low,
                high,
                index: k,
            }
        };
        let started = std::time::Instant::now();
        match compare(&mut root(&first, 1), &mut root(&second, 3)) {
            Err(PolyError::NotImplemented(message)) => assert!(message.contains("not separated"), "{}", message),
            other => panic!("{:?}", other),
        }
        assert!(started.elapsed().as_secs() < 60);
        // roots which differ are told apart as before
        assert_eq!(
            compare(&mut root(&first, 1), &mut root(&second, 2)).unwrap(),
            std::cmp::Ordering::Greater
        );
    }

    #[test]
    fn embeddings_of_a_quadratic_field() {
        let a: Basic = symbol("a");
        let field: RealField = real_embeddings(&parse("a**2 - 2"), &a).unwrap();
        let values: Vec<String> = field.embeddings.iter().map(|e| e.value.to_string()).collect();
        assert_eq!(values, vec!["-sqrt(2)", "sqrt(2)"]);
    }

    #[test]
    fn decomposition_at_both_embeddings() {
        // the doctest of real_field_svd
        let a: Basic = symbol("a");
        let field: RealField = real_embeddings(&parse("a**2 - 2"), &a).unwrap();
        let m: ExprMatrix = ExprMatrix::from_rows(&[vec![a.clone(), int(2)], vec![int(1), a.clone()]]).unwrap();
        let found: Vec<Decomposition> = real_field_svd(&m, &field, Some(2)).unwrap();
        let (u, s, v) = &found[1];
        assert_eq!(
            u.repr(),
            "ExprMatrix([[sqrt(6)/3, -sqrt(3)/3], [sqrt(3)/3, sqrt(6)/3]])"
        );
        assert_eq!(s.repr(), "ExprMatrix([[3, 0], [0, 0]])");
        assert_eq!(
            v.repr(),
            "ExprMatrix([[sqrt(3)/3, -sqrt(6)/3], [sqrt(6)/3, sqrt(3)/3]])"
        );
    }

    #[test]
    fn a_matrix_over_one_real_field() {
        // the doctests of number_field_matrix and of svd
        let m: ExprMatrix = ExprMatrix::from_rows(&[vec![parse("sqrt(2)"), parse("sqrt(3)*I")]]).unwrap();
        let (n, field) = number_field_matrix(&m).unwrap().unwrap();
        assert_eq!(field.embeddings[0].value.to_string(), "sqrt(2) + sqrt(3)");
        assert_eq!(field.polynomial.len(), 5);
        let (u, s, v) = &real_field_svd(&n, &field, None).unwrap()[0];
        assert_eq!(u.repr(), "ExprMatrix([[1]])");
        assert_eq!(s.repr(), "ExprMatrix([[sqrt(5)]])");
        assert_eq!(v.repr(), "ExprMatrix([[sqrt(10)/5], [-sqrt(15)*I/5]])");
    }

    #[test]
    fn exponents_by_total_degree() {
        assert_eq!(
            exponent_tuples(&[2, 2]),
            vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]
        );
    }

    #[test]
    fn entries_which_are_not_polynomials_are_refused() {
        let a: Basic = symbol("a");
        let field: RealField = real_embeddings(&parse("a**2 - 2"), &a).unwrap();
        let m: ExprMatrix = ExprMatrix::from_rows(&[vec![sqrt(&a).unwrap(), int(0)], vec![int(0), int(1)]]).unwrap();
        match real_field_svd(&m, &field, None) {
            Err(PolyError::NotImplemented(message)) => assert!(message.contains("not polynomials")),
            other => panic!("{:?}", other.map(|_| ())),
        }
    }
}
