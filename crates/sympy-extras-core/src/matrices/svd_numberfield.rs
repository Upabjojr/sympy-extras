//! Port of `sympy_extras/matrices/svd_numberfield.py`: the exact singular
//! value decomposition over a real algebraic number field.
//!
//! The entries of the matrix `M` are polynomials in a symbol `a` which
//! stands for a real root `alpha` of an irreducible polynomial `p` with
//! rational coefficients, so that they are elements of `K = QQ[a]/(p)`.
//! All the algebra is done in `K`, once for all the real roots of `p`:
//!
//! * the characteristic polynomial of `G = M^T M` over `K` is factored over
//!   `K` (Trager's algorithm, `factortools::dup_ext_factor`);
//! * for each irreducible factor `f != t` the eigenvectors of `G` are found
//!   by elimination over the field `K[t]/(f)` and made orthogonal by the
//!   Gram-Schmidt process without square roots.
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

use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::domainmatrix::DomainMatrix;
use crate::numbers::{Int, Rat};
use crate::polys::cad::indexedroot::indexed_root;
use crate::polys::densetools::dup_monic;
use crate::polys::domains::algebraicfield::{AlgebraicElement, AlgebraicField};
use crate::polys::domains::domain::Domain;
use crate::polys::domains::quotientfield::QuotientField;
use crate::polys::domains::rationalfield::QQ;
use crate::polys::factortools::dup_ext_norm;
use crate::polys::rootisolation::{dup_isolate_real_roots_sqf, dup_refine_real_root};
use crate::polys::sqfreetools::dup_sqf_part;

type R = PolyResult<Basic>;

/// An element of `K[t]/(f)`: a polynomial in `t` over the number field.
type Extended = Vec<AlgebraicElement>;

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

/// A real root of the polynomial of a [`RealField`]: the isolating
/// interval `(low, high)` (a point for `low == high`) and the expression
/// `value` of the root (`Embedding`).
#[derive(Debug, Clone)]
pub struct Embedding {
    pub low: Rat,
    pub high: Rat,
    pub value: Basic,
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

/// A vector with its squared norm.
type Orthogonal<T> = (Vec<T>, T);

/// Gram-Schmidt without normalisation over a field of real numbers (or a
/// field of polynomials in a real eigenvalue): the orthogonal vectors with
/// their squared norms (`_orthogonal`).
fn orthogonal<D: Domain>(d: &D, vectors: Vec<Vec<D::Elem>>) -> PolyResult<Vec<Orthogonal<D::Elem>>> {
    let dot = |u: &[D::Elem], v: &[D::Elem]| -> D::Elem {
        let mut total: D::Elem = d.zero();
        for (x, y) in u.iter().zip(v.iter()) {
            if !d.is_zero(x) && !d.is_zero(y) {
                total = d.add(&total, &d.mul(x, y));
            }
        }
        total
    };
    let mut done: Vec<Orthogonal<D::Elem>> = Vec::new();
    for vector in vectors {
        let mut current: Vec<D::Elem> = vector;
        for (other, norm) in &done {
            let factor: D::Elem = d.mul(&dot(other, &current), &d.invert(norm)?);
            if !d.is_zero(&factor) {
                current = current
                    .iter()
                    .zip(other.iter())
                    .map(|(x, y)| d.sub(x, &d.mul(&factor, y)))
                    .collect();
            }
        }
        let squared: D::Elem = dot(&current, &current);
        done.push((current, squared));
    }
    Ok(done)
}

/// A basis of the null space over a field, one at the free coordinate
/// (`_field_nullspace`).
fn field_nullspace<D: Domain + Clone>(matrix: &DomainMatrix<D>) -> PolyResult<Vec<Vec<D::Elem>>>
where
    D::Elem: Clone + PartialEq,
{
    crate::matrices::eigen::field_nullspace(matrix)
}

/// An orthogonal pair of singular vectors for all the roots of a factor:
/// `right` over `K[t]/(f)` with its squared norm, and `left = M*right` (of
/// the squared norm `t*squared`) (`_Vectors`).
#[derive(Debug, Clone)]
struct Vectors {
    right: Vec<Extended>,
    squared: Extended,
    left: Vec<Extended>,
}

/// The eigenspaces of `M^T M` for the roots of one irreducible factor `f`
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
fn at(k: &AlgebraicField, element: &[AlgebraicElement], value: &Basic) -> R {
    let mut result: Basic = int(0);
    for c in element {
        result = a2(&m2(&result, value)?, &k.to_expr(c)?)?;
    }
    Ok(result)
}

/// The expressions of the roots `found` of the monic `factor` (in
/// increasing order): in the field for the degree 1, by the formula for
/// the degree 2, the indexed real roots of the norm otherwise
/// (`_root_values`).
fn root_values(
    k: &AlgebraicField,
    factor: &[AlgebraicElement],
    found: &[RealRoot],
    unknown: &Basic,
) -> PolyResult<Vec<Basic>> {
    let degree: usize = factor.len() - 1;
    if degree == 1 {
        return Ok(vec![k.to_expr(&k.neg(&factor[1]))?]);
    }
    if degree == 2 {
        let (b, c) = (&factor[1], &factor[2]);
        let discriminant: Basic = k.to_expr(&k.sub(&k.mul(b, b), &k.mul(&k.from_int(4), c)))?;
        let minus_b: Basic = crate::core::mul::neg(&k.to_expr(b)?)?;
        let root: Basic = sqrt(&discriminant)?;
        return Ok(vec![
            d2(&crate::core::add::sub(&minus_b, &root)?, &int(2))?,
            d2(&a2(&minus_b, &root)?, &int(2))?,
        ]);
    }
    let norm: &[Rat] = &found[0].polynomial;
    let top: usize = norm.len() - 1;
    let mut polynomial: Basic = int(0);
    for (j, coefficient) in norm.iter().enumerate() {
        let power: Basic = crate::core::power::pow(unknown, &Basic::integer(Int::from(top - j)))?;
        polynomial = a2(&polynomial, &m2(&Basic::from_rational(coefficient.clone()), &power)?)?;
    }
    found
        .iter()
        .map(|root| indexed_root(&polynomial, unknown, root.index))
        .collect()
}

/// The eigenspaces of `M^T M` for its eigenvalues which are not zero, `M`
/// (`rows`) over the number field (`_eigenspaces`).
fn eigenspaces(k: &AlgebraicField, rows: &[Vec<AlgebraicElement>], cols: usize) -> PolyResult<Vec<Eigenspaces>> {
    let m: DomainMatrix<AlgebraicField> = DomainMatrix::new(rows.to_vec(), k.clone(), Some(cols))?;
    let gram: DomainMatrix<AlgebraicField> = m.transpose().mul(&m)?;
    let (_, factors) = k.factor_dense(&gram.charpoly()?)?;
    let mut spaces: Vec<Eigenspaces> = Vec::new();
    for (factor, multiplicity) in factors {
        if factor.len() == 2 && factor[1].is_empty() {
            continue;
        }
        let f: QuotientField<AlgebraicField> = QuotientField::new(k.clone(), factor.clone())?;
        let mut shifted_rows: Vec<Vec<Extended>> = Vec::new();
        for (i, row) in gram.rows.iter().enumerate() {
            let mut shifted_row: Vec<Extended> = Vec::new();
            for (j, e) in row.iter().enumerate() {
                shifted_row.push(if i == j {
                    f.sub(&f.from_ground(e), &f.generator())
                } else {
                    f.from_ground(e)
                });
            }
            shifted_rows.push(shifted_row);
        }
        let shifted: DomainMatrix<QuotientField<AlgebraicField>> =
            DomainMatrix::new(shifted_rows, f.clone(), Some(cols))?;
        let basis: Vec<Vec<Extended>> = field_nullspace(&shifted)?;
        if basis.len() != multiplicity {
            return Err(PolyError::Arithmetic(format!(
                "an eigenspace of the dimension {} for the multiplicity {}",
                basis.len(),
                multiplicity
            )));
        }
        let mut vectors: Vec<Vectors> = Vec::new();
        for (vector, squared) in orthogonal(&f, basis)? {
            let mut image: Vec<Extended> = Vec::new();
            for row in rows {
                let mut total: Extended = f.zero();
                for (e, v) in row.iter().zip(vector.iter()) {
                    if !e.is_empty() && !v.is_empty() {
                        total = f.add(&total, &f.mul(&f.from_ground(e), v));
                    }
                }
                image.push(total);
            }
            vectors.push(Vectors {
                right: vector,
                squared,
                left: image,
            });
        }
        let norm: Vec<Rat> = dup_monic(&dup_sqf_part(&dup_ext_norm(&factor, k), &QQ), &QQ)?;
        spaces.push(Eigenspaces { factor, norm, vectors });
    }
    Ok(spaces)
}

/// `count` orthogonal vectors of the null space of the matrix over the
/// number field, with their squared norms (`_null_vectors`).
fn null_vectors(
    k: &AlgebraicField,
    rows: &[Vec<AlgebraicElement>],
    cols: usize,
    count: usize,
) -> PolyResult<Vec<Orthogonal<AlgebraicElement>>> {
    let basis: Vec<Vec<AlgebraicElement>> = field_nullspace(&DomainMatrix::new(rows.to_vec(), k.clone(), Some(cols))?)?;
    if basis.len() < count {
        return Err(PolyError::Arithmetic(format!(
            "a null space of the dimension {} where {} vectors are needed",
            basis.len(),
            count
        )));
    }
    let mut found: Vec<Orthogonal<AlgebraicElement>> = orthogonal(k, basis)?;
    found.truncate(count);
    Ok(found)
}

/// One decomposition `(U, S, V)`.
pub type Decomposition = (ExprMatrix, ExprMatrix, ExprMatrix);

/// The singular value decompositions `(U, S, V)` of the matrix `M`, whose
/// entries are polynomials with rational coefficients in the generator of
/// `field`, at each real root of the polynomial of the field (in the order
/// of `field.embeddings`): `M = U*S*V.T` there, with orthonormal columns
/// and the singular values in decreasing order. The decomposition is the
/// compact one; with `size`, at least the rank, it has `size` columns
/// (`real_field_svd`).
pub fn real_field_svd(m: &ExprMatrix, field: &RealField, size: Option<usize>) -> PolyResult<Vec<Decomposition>> {
    if m.cols > m.rows {
        return Ok(real_field_svd(&m.transpose(), field, size)?
            .into_iter()
            .map(|(v, s, u)| (u, s, v))
            .collect());
    }
    let a: &Basic = &field.generator;
    let k: AlgebraicField = AlgebraicField::new(field.polynomial.clone(), a.clone())?;
    let refusal = || {
        PolyError::NotImplemented(format!(
            "the entries of {} are not polynomials in {} with rational coefficients",
            m.repr(),
            a
        ))
    };
    let mut rows: Vec<Vec<AlgebraicElement>> = Vec::new();
    for i in 0..m.rows {
        let mut row: Vec<AlgebraicElement> = Vec::new();
        for j in 0..m.cols {
            let expanded: Basic = crate::core::function::expand_default(m.at(i, j))?;
            match k.from_expr(&expanded) {
                Ok(element) => row.push(element),
                Err(PolyError::Value(_)) | Err(PolyError::Polys(_, _)) => return Err(refusal()),
                Err(other) => return Err(other),
            }
        }
        rows.push(row);
    }
    let generator_name: String = match a.head() {
        crate::core::basic::Head::Symbol(d) | crate::core::basic::Head::Dummy(d, _) => d.name.clone(),
        _ => a.to_string(),
    };
    let name: &str = if generator_name != "_lambda" {
        "_lambda"
    } else {
        "_lambda0"
    };
    let unknown: Basic = crate::core::symbol::Symbol::new(name, &[]).0;
    let spaces: Vec<Eigenspaces> = eigenspaces(&k, &rows, m.cols)?;
    let rank: usize = spaces
        .iter()
        .map(|space| (space.factor.len() - 1) * space.vectors.len())
        .sum();
    let size: usize = size.unwrap_or(rank);
    if !(rank <= size && size <= m.cols) {
        return Err(PolyError::Value(format!(
            "{} columns for a matrix of the rank {} with {} columns",
            size, rank, m.cols
        )));
    }
    let missing: usize = size - rank;
    let right_null: Vec<Orthogonal<AlgebraicElement>> = if missing > 0 {
        null_vectors(&k, &rows, m.cols, missing)?
    } else {
        Vec::new()
    };
    let left_null: Vec<Orthogonal<AlgebraicElement>> = if missing > 0 {
        let transposed: Vec<Vec<AlgebraicElement>> = (0..m.cols)
            .map(|j| (0..m.rows).map(|i| rows[i][j].clone()).collect())
            .collect();
        null_vectors(&k, &transposed, m.rows, missing)?
    } else {
        Vec::new()
    };
    let zero: Basic = int(0);
    let mut results: Vec<Decomposition> = Vec::new();
    for embedding in &field.embeddings {
        // the elements of the field are written with the root
        let e: AlgebraicField = AlgebraicField::new(field.polynomial.clone(), embedding.value.clone())?;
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
                    let length: Basic = sqrt(&at(&e, &pair.squared, &value)?)?;
                    let right: Vec<Basic> = pair
                        .right
                        .iter()
                        .map(|x| d2(&at(&e, x, &value)?, &length))
                        .collect::<PolyResult<_>>()?;
                    let scale: Basic = m2(&length, &sigma)?;
                    let left: Vec<Basic> = pair
                        .left
                        .iter()
                        .map(|x| d2(&at(&e, x, &value)?, &scale))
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
        let mut sigmas: Vec<Basic> = columns.iter().map(|c| sqrt(&c.value)).collect::<PolyResult<_>>()?;
        sigmas.extend(std::iter::repeat(zero.clone()).take(missing));
        let mut left: Vec<Vec<Basic>> = columns.iter().map(|c| c.left.clone()).collect();
        for (vector, squared) in &left_null {
            let length: Basic = sqrt(&e.to_expr(squared)?)?;
            left.push(
                vector
                    .iter()
                    .map(|x| d2(&e.to_expr(x)?, &length))
                    .collect::<PolyResult<_>>()?,
            );
        }
        let mut right: Vec<Vec<Basic>> = columns.iter().map(|c| c.right.clone()).collect();
        for (vector, squared) in &right_null {
            let length: Basic = sqrt(&e.to_expr(squared)?)?;
            right.push(
                vector
                    .iter()
                    .map(|x| d2(&e.to_expr(x)?, &length))
                    .collect::<PolyResult<_>>()?,
            );
        }
        let mut u: Vec<Basic> = Vec::new();
        for i in 0..m.rows {
            for column in left.iter().take(size) {
                u.push(column[i].clone());
            }
        }
        let mut v: Vec<Basic> = Vec::new();
        for i in 0..m.cols {
            for column in right.iter().take(size) {
                v.push(column[i].clone());
            }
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
        results.push((
            ExprMatrix::new(m.rows, size, u)?,
            ExprMatrix::new(size, size, s)?,
            ExprMatrix::new(m.cols, size, v)?,
        ));
    }
    Ok(results)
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
