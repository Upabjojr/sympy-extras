//! Matrices with parameters: the cases of the parameters
//! (`sympy_extras/matrices/parametric.py`).
//!
//! The functions of [`linalg`](super::linalg),
//! [`decompositions`](super::decompositions), [`eigen`](super::eigen) and
//! [`normalforms`](super::normalforms) give the *generic* answer for a matrix
//! with symbols. [`parametric_cases`] gives all of them, as pairs
//! `(condition, answer)`: the isolated values of the parameters at which the
//! answer changes have a case of their own, `Eq(a, 1)`, and the generic case,
//! its condition the inequations of all the others, comes last.
//!
//! 1. The generic answer is computed by the function of the operation.
//! 2. The candidates are the real zeros, in the parameters, of polynomials at
//!    whose zeros the answer may change: the pivots of the fraction-free
//!    elimination ([`elimination_pivots`]), of the augmented matrix for a
//!    system, the leading principal minors (`ldl`) and those of the Gram
//!    matrix (`qr`), the discriminant of the squarefree part of the
//!    characteristic polynomial, the pivots of `(M - c)^k` for a repeated
//!    eigenvalue `c` rational in the parameters, and for any other repeated
//!    irreducible factor `f` the norms of the pivots of `(M - t)^k` over
//!    `K[t]/(f)` (`sqrt(2)` twice, with one eigenvector but two at isolated
//!    values), the determinant of the transformation of the Jordan form or of
//!    the diagonalisation, and the points at which an entry of the generic
//!    answer is undefined.
//!
//!    For the spectral operations (eigenvalues, eigenvectors, the Jordan form,
//!    the diagonalisation) a real root of one parameter which is not written in
//!    radicals (`CRootOf(a**3 - a - 1, 0)`) or is the cosine of a rational
//!    multiple of `pi` (`2*cos(2*pi/9)`, a root of `a**3 - 3*a + 1`) is a point
//!    too: the matrix there is one over the number field `QQ(alpha)`, whose
//!    factors and eigenvectors [`eigen`](super::eigen) computes.
//!
//!    For entries with `I` or square roots of rational numbers (`[[I*a, 1], [0,
//!    1]]`), the polynomials are the norms of the pivots, of the leading
//!    coefficients and of the denominators over the rational functions of the
//!    real parameters (the product of the conjugates, `|e|**2` for `I` alone):
//!    their real zeros are those of the complex polynomials; the factorisation of
//!    the characteristic polynomial is over `QQ(I)` and the degeneracies of the
//!    formulas of the roots (Cardano, Ferrari) are added.
//! 3. At each candidate the operation is applied to the matrix there, and its
//!    own cases are found in turn. A point is kept when the generic answer,
//!    substituted, is undefined there or is not an answer there.
//! 4. The generic case has the condition `Ne(p, v)` for each point kept, and
//!    `Ne(f, 0)` for each factor whose zeros are no finite set of points or are
//!    not written in radicals.
//!
//! The normal forms are canonical and their transformations are identities in
//! the parameters (`U M V = S`, `U M = H`, `A P = P F`): at a point where the
//! transformations stay defined and invertible, the generic form substituted
//! keeps its monic pivots (invariants) and their divisibility, and is the form
//! there. Their candidates are therefore the zeros of the determinants of the
//! transformations (numbers, not polynomials in `x`) and the points where an
//! entry is undefined; `x` is no parameter.
//!
//! The parameters are real; the entries must be rational functions of them
//! with coefficients in the rational numbers, `I` and square roots of rational
//! numbers (`NotImplementedError` otherwise); the points which are not real are
//! dropped.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::is;
use crate::core::logic::{and_, or_, true_};
use crate::core::relational::{eq, ne};
use crate::error::{PolyError, PolyResult, PolysErrorKind, NOT_PORTED_PREFIX};
use crate::matrices::decompositions::{ldl, lu, qr, LUDecomposition};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::eigen::{
    characteristic_factors_of_roots, coefficients, diagonalize, eigenvalues, eigenvectors, fresh_symbol,
    is_diagonalizable, jordan_form, number_field, radical_norm, repeated_eigenvalue_parts,
};
use crate::matrices::linalg::{
    charpoly, complex_lift, conjugate_transpose, det, elimination_pivots, kernels as kernels_of, linear_solve, normal,
    nullspace, rank, rref, ComplexLift, Lift, LinearSolution,
};
use crate::matrices::normalforms::{
    frobenius_form, hermite_normal_form, invariant_factors, matrix_minimal_polynomial, popov_form, smith_normal_form,
    SmithDecomposition,
};
use crate::special_values::{algebraic_value, point_key, replaced, special_points, undefined_at, Point};

/// The largest number of candidate points looked at for one matrix
/// (`_MAX_POINTS`).
const MAX_POINTS: usize = 24;

/// The answers with their conditions.
pub type Cases<T> = Vec<(Basic, T)>;

/// `(P, J)`, `(L, D)`, `(Q, R)`, `(P, D)`, `(H, U)`, `(P, F)`.
pub type Pair = (ExprMatrix, ExprMatrix);

/// The reduced row echelon form and its pivots.
pub type Echelon = (ExprMatrix, Vec<usize>);

/// `(eigenvalue, multiplicity, eigenvectors)`.
pub type Eigenvectors = Vec<(Basic, usize, Vec<ExprMatrix>)>;

/// An operation on matrices (`_Operation`).
trait Operation {
    type Answer: Clone;

    /// The answer for the matrices, the first the one of the operation.
    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Self::Answer>;

    /// Polynomials in the parameters at whose zeros the answer may change.
    fn parts(&self, matrices: &[ExprMatrix], answer: &Self::Answer) -> PolyResult<Vec<Basic>>;

    /// The expressions of the answer, whose undefined points are candidates.
    fn expressions(&self, answer: &Self::Answer) -> Vec<Basic>;

    /// The answer at a point, `None` when undefined there.
    fn substitute(&self, answer: &Self::Answer, point: &Point) -> PolyResult<Option<Self::Answer>>;

    /// Whether the generic answer, substituted, is an answer for the matrices
    /// at the point, given the answer computed there.
    fn holds(&self, generic: &Self::Answer, computed: &Self::Answer, matrices: &[ExprMatrix]) -> PolyResult<bool>;

    /// The operation is computed over `QQ(alpha)` for a matrix of numbers whose
    /// only irrational one is a real `CRootOf` `alpha` (the spectral operations,
    /// [`eigen`](super::eigen)): the real roots of a polynomial in one parameter
    /// which are not written in radicals are points of their own.
    fn algebraic(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// substitution and comparison

/// Whether the error is Python's `NotImplementedError` (a part which is not
/// ported is an error of its own).
fn is_not_implemented(error: &PolyError) -> bool {
    matches!(error, PolyError::NotImplemented(m) if !m.starts_with(NOT_PORTED_PREFIX))
}

/// `e` at the point, `None` when it is undefined there (`_at`).
fn at_point(e: &Basic, point: &Point) -> PolyResult<Option<Basic>> {
    if undefined_at(e, point)? {
        return Ok(None);
    }
    Ok(Some(replaced(e, point)?))
}

fn matrix_at(m: &ExprMatrix, point: &Point) -> PolyResult<Option<ExprMatrix>> {
    let mut entries: Vec<Basic> = Vec::new();
    for e in &m.entries {
        let Some(v) = at_point(e, point)? else {
            return Ok(None);
        };
        entries.push(v);
    }
    Ok(Some(ExprMatrix::new(m.rows, m.cols, entries)?))
}

fn matrices_at(matrices: &[ExprMatrix], point: &Point) -> PolyResult<Option<Vec<ExprMatrix>>> {
    let mut found: Vec<ExprMatrix> = Vec::new();
    for m in matrices {
        let Some(at) = matrix_at(m, point)? else {
            return Ok(None);
        };
        found.push(at);
    }
    Ok(Some(found))
}

/// Whether `a` and `b` are proved equal (`_same`).
fn same(a: &Basic, b: &Basic) -> PolyResult<bool> {
    if a == b {
        return Ok(true);
    }
    let d: Basic = crate::core::add::sub(a, b)?;
    match normal(&d) {
        Ok(value) if value == Basic::zero() => return Ok(true),
        Ok(_) | Err(PolyError::Value(_)) | Err(PolyError::ZeroDivision(_)) => {}
        Err(e) => return Err(e),
    }
    Ok(crate::simplify::structure::is_zero(&d, &[])? == Some(true))
}

fn same_matrix(a: &ExprMatrix, b: &ExprMatrix) -> PolyResult<bool> {
    if a.shape() != b.shape() {
        return Ok(false);
    }
    for (p, q) in a.entries.iter().zip(&b.entries) {
        if !same(p, q)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn same_matrices(a: &[ExprMatrix], b: &[ExprMatrix]) -> PolyResult<bool> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (p, q) in a.iter().zip(b) {
        if !same_matrix(p, q)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether every entry is proved zero.
fn vanishes(m: &ExprMatrix) -> PolyResult<bool> {
    for e in &m.entries {
        if !same(e, &Basic::zero())? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn entries(matrices: &[ExprMatrix]) -> Vec<Basic> {
    matrices.iter().flat_map(|m| m.entries.iter().cloned()).collect()
}

fn numerator(e: &Basic) -> PolyResult<Basic> {
    Ok(crate::core::expr::as_numer_denom(&normal(e)?)?.0)
}

// ---------------------------------------------------------------------------
// candidate polynomials

/// The refusal of a matrix whose entries are not rational in the parameters.
fn not_rational(m: &ExprMatrix) -> PolyError {
    PolyError::NotImplemented(format!(
        "the cases need entries rational in the parameters: {}",
        m.repr()
    ))
}

fn pivots(m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    if let Some(found) = elimination_pivots(m)? {
        return Ok(found);
    }
    complex_pivots(m)?.ok_or_else(|| not_rational(m))
}

/// Polynomials in the parameters, with rational coefficients, whose real zeros
/// are those of `e` (an element of `K(i, sqrt(p), ...)`, `K` the rational
/// functions of the real parameters) and its poles: the numerator and the
/// denominator of its norm down to `K` (the product of its conjugates over the
/// numbers, `|e|**2` for `I` alone, zero at a real point exactly when `e` is),
/// and the denominators of its coordinates (`_norm_parts`).
fn norm_parts(lift: &ComplexLift, e: &Basic) -> PolyResult<Vec<Basic>> {
    let element = lift.element(e)?;
    let mut parts: Vec<Basic> = Vec::new();
    for c in element.values() {
        parts.push(lift.lift.expr(&c.denom)?);
    }
    if !element.is_empty() {
        let norm: Basic = normal(&radical_norm(lift, &element)?)?;
        let (numerator, denominator) = crate::core::expr::as_numer_denom(&norm)?;
        parts.extend([numerator, denominator]);
    }
    parts.retain(|part| !part.free_symbols().is_empty());
    Ok(parts)
}

/// The pivots of the elimination of `m` over `K(i, sqrt(p), ...)` when the
/// entries are rational functions of the parameters with `I` and roots of
/// rationals, as the polynomials of [`norm_parts`] (the elimination at a real
/// point where none of them vanishes is the generic one substituted); `None`
/// for other entries (`_complex_pivots`).
fn complex_pivots(m: &ExprMatrix) -> PolyResult<Option<Vec<Basic>>> {
    let Some(lift) = complex_lift(&kernels_of(&[m]))? else {
        return Ok(None);
    };
    let (_, _, _, values) = lift.matrix(m)?.elimination()?;
    let mut found: Vec<Basic> = Vec::new();
    for value in &values {
        found.extend(norm_parts(&lift, &lift.expr(value)?)?);
    }
    Ok(Some(found))
}

/// For an expression with `I` or roots of rationals, the polynomials of
/// [`norm_parts`] of its denominator (its real poles: [`special_points`] does
/// not find `a = b` for `1/(a - b + I*(a - b))`); none otherwise
/// (`_expression_parts`).
fn expression_parts(e: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(lift) = complex_lift(&kernels_of(&[&ExprMatrix::column(vec![e.clone()])]))? else {
        return Ok(Vec::new());
    };
    norm_parts(&lift, &crate::core::expr::as_numer_denom(&normal(e)?)?.1)
}

/// The resultant of `f` and its derivative in `x`, the determinant of their
/// Sylvester matrix (the discriminant up to a factor): for coefficients with
/// `I`, which the polynomials of [`crate::polys::polytools`] do not take
/// (`_sylvester_discriminant`).
fn sylvester_discriminant(f: &Basic, x: &Basic) -> PolyResult<Basic> {
    let p: Vec<Basic> = coefficients(f, x)?;
    let q: Vec<Basic> = coefficients(&crate::core::function::derivative(f, x)?, x)?;
    let (n, m) = (p.len() - 1, q.len() - 1);
    let size: usize = n + m;
    let row = |before: usize, values: &[Basic]| -> Vec<Basic> {
        let mut row: Vec<Basic> = vec![Basic::zero(); before];
        row.extend(values.iter().cloned());
        row.resize(size, Basic::zero());
        row
    };
    let mut rows: Vec<Vec<Basic>> = (0..m).map(|i| row(i, &p)).collect();
    rows.extend((0..n).map(|i| row(i, &q)));
    det(&ExprMatrix::from_rows(&rows)?)
}

/// [`spectral_parts`] for entries with `I` (and roots of rationals): the
/// characteristic polynomial factored over the field of the entries
/// ([`characteristic_factors_of_roots`]), and the real zeros of the
/// discriminant of its squarefree part, of the leading coefficients of the
/// factors and of the pivots of `(M - c)**k` for a repeated eigenvalue `c`
/// rational in the parameters, as the polynomials of [`norm_parts`]
/// (`_complex_spectral_parts`).
fn complex_spectral_parts(m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    use crate::core::add::{add, sub};
    use crate::core::mul::{div, mul, neg};
    use crate::core::power::pow;
    let int = |n: i64| -> Basic { Basic::int(n) };
    // (a symbol, not a Dummy: the factorisation over QQ_I goes through a ring of named generators)
    let x: Basic = fresh_symbol(m);
    let (kernels, factors) = characteristic_factors_of_roots(m, &x, true)?;
    let Some(lift) = complex_lift(&kernels)? else {
        return Err(not_rational(m));
    };
    let mut parts: Vec<Basic> = Vec::new();
    let mut squarefree: Basic = Basic::one();
    for (f, multiplicity) in &factors {
        squarefree = mul(&[squarefree, f.clone()])?;
        let cs: Vec<Basic> = coefficients(f, &x)?;
        parts.extend(norm_parts(&lift, &cs[0])?);
        if cs.len() == 4 || cs.len() == 5 {
            // the depressed coefficients at whose zeros the formulas of Cardano and Ferrari may be 0/0
            // (polyroots::formula_degeneracies, which takes no I)
            let monic: Vec<Basic> = cs[1..4]
                .iter()
                .map(|k| normal(&div(k, &cs[0])?))
                .collect::<PolyResult<_>>()?;
            let (b, c, d) = (&monic[0], &monic[1], &monic[2]);
            let degenerate: Basic = if cs.len() == 4 {
                sub(&mul(&[b.clone(), b.clone()])?, &mul(&[int(3), c.clone()])?)?
            } else {
                add(&[
                    sub(d, &div(&mul(&[b.clone(), c.clone()])?, &int(2))?)?,
                    div(&pow(b, &int(3))?, &int(8))?,
                ])?
            };
            parts.extend(norm_parts(&lift, &normal(&degenerate)?)?);
        }
        if *multiplicity > 1 && cs.len() == 2 {
            let c: Basic = normal(&div(&neg(&cs[1])?, &cs[0])?)?;
            let shifted: ExprMatrix = m.sub(&ExprMatrix::eye(m.rows).scale(&c)?)?;
            let mut power: ExprMatrix = shifted.clone();
            for _ in 0..*multiplicity {
                parts.extend(pivots(&power)?);
                power = power.matmul(&shifted)?;
            }
        }
    }
    if coefficients(&squarefree, &x)?.len() > 2 {
        let expanded: Basic = crate::core::function::expand_default(&squarefree)?;
        parts.extend(norm_parts(&lift, &sylvester_discriminant(&expanded, &x)?)?);
    }
    parts.extend(repeated_eigenvalue_parts(m)?);
    Ok(parts)
}

fn leading_minors(m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    (1..=m.rows.min(m.cols))
        .map(|k| {
            let block: Vec<Basic> = (0..k * k).map(|l| m.at(l / k, l % k).clone()).collect();
            numerator(&det(&ExprMatrix::new(k, k, block)?)?)
        })
        .collect()
}

/// The discriminant of the squarefree part of the characteristic polynomial,
/// and the pivots of the powers `(M - c)**k` for each repeated eigenvalue `c`
/// rational in the parameters, `k` up to its multiplicity (`_spectral_parts`).
fn spectral_parts(m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    use crate::polys::polytools::{degree, discriminant_expr, factor_list};
    if m.rows != m.cols || m.rows == 0 {
        return Ok(Vec::new());
    }
    if complex_lift(&kernels_of(&[m]))?.is_some() {
        // I or roots of rationals in the entries: the Gaussian rationals are not a domain of Poly
        return complex_spectral_parts(m);
    }
    let x: Basic = crate::core::symbol::Dummy::new("x", &[]).0;
    let p: Basic = numerator(&charpoly(m, &x)?)?;
    let (_, factors) = match factor_list(&p, &[]) {
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed, _)) => return Err(not_rational(m)),
        found => found?,
    };
    let mut parts: Vec<Basic> = Vec::new();
    let mut squarefree: Basic = Basic::one();
    for (f, k) in &factors {
        if !f.has(&x) {
            continue;
        }
        squarefree = crate::core::mul::mul(&[squarefree, f.clone()])?;
        let multiplicity: usize = k.to_string().parse().unwrap_or(1);
        if multiplicity > 1 && degree(f, &x)? == 1 {
            // the eigenvalue c of the linear factor u*x + v
            let u: Basic = crate::core::function::derivative(f, &x)?;
            let v: Basic = crate::core::add::sub(f, &crate::core::mul::mul(&[u.clone(), x.clone()])?)?;
            let c: Basic = normal(&crate::core::mul::neg(&crate::core::mul::div(&v, &u)?)?)?;
            let shifted: ExprMatrix = m.sub(&ExprMatrix::eye(m.rows).scale(&c)?)?;
            let mut power: ExprMatrix = shifted.clone();
            for _ in 0..multiplicity {
                parts.extend(pivots(&power)?);
                power = power.matmul(&shifted)?;
            }
        }
    }
    if degree(&squarefree, &x)? > 1 {
        parts.push(discriminant_expr(&squarefree, std::slice::from_ref(&x))?);
    }
    // a repeated eigenvalue which is not rational in the parameters (sqrt(2) twice in [[C, b*I], [0, C]], C the
    // companion matrix of x**2 - 2: two eigenvectors each at b = 0, with no case)
    parts.extend(repeated_eigenvalue_parts(m)?);
    // the zeros of the coefficient of degree one of a depressed cubic or quartic factor, where the formulas of
    // Cardano and Ferrari may be 0/0 (the bug: the eigenvalues of the companion matrix of x**4 + 2*a*x - 3 were
    // nan at a = 0, with no case)
    match crate::polys::polyroots::formula_degeneracies(&p, std::slice::from_ref(&x), true, true) {
        Ok(found) => parts.extend(found),
        Err(PolyError::Polys(..) | PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_)) => {}
        Err(e) => return Err(e),
    }
    Ok(parts)
}

/// The points of the irreducible factors of the `parts`, and the factors
/// whose zeros are not such points; with `algebraic` the real roots written as
/// `CRootOf` are points too (otherwise their factor is kept whole, its
/// inequation in the generic condition) (`_factor_points`).
fn factor_points(parts: &[Basic], parameters: &[Basic], algebraic: bool) -> PolyResult<(Vec<Point>, Vec<Basic>)> {
    let mut points: Vec<Point> = Vec::new();
    let mut unresolved: Vec<Basic> = Vec::new();
    let mut seen: BTreeSet<Basic> = BTreeSet::new();
    for part in parts {
        if !part.free_symbols().iter().any(|s| parameters.contains(s)) {
            continue;
        }
        let factored: Basic = match crate::polys::polytools::factor(part, &[], false, true) {
            Ok(value) => value,
            Err(PolyError::Polys(..)) => part.clone(),
            Err(e) if is_not_implemented(&e) => part.clone(),
            Err(e) => return Err(e),
        };
        for f in crate::core::expr::factors_of(&factored) {
            let mut g: Basic = f;
            while g.is_pow() && is(&g.args()[1], Predicate::positive) == Some(true) {
                g = g.args()[0].clone();
            }
            let free = g.free_symbols();
            let symbols: Vec<Basic> = parameters.iter().filter(|s| free.contains(*s)).cloned().collect();
            if symbols.is_empty() || !seen.insert(g.clone()) {
                continue;
            }
            let found: Vec<Point> = special_points(&crate::core::mul::div(&Basic::one(), &g)?, &symbols, &[], None)?;
            let listed: usize = found.len();
            let mut kept: Vec<Point> = Vec::new();
            for point in found {
                let own: bool = algebraic && point.len() == 1 && root_value(&point[0].1)?;
                if own || !point.iter().any(|(_, v)| algebraic_value(v)) {
                    kept.push(point);
                }
            }
            for point in &kept {
                if !points.contains(point) {
                    points.push(point.clone());
                }
            }
            let polynomial: bool =
                crate::core::expr::polynomial_like(&g, &symbols, crate::core::expr::PolynomialKind::Polynomial)
                    == Some(true);
            let missing: bool = kept.len() < listed
                || (kept.is_empty()
                    && (symbols.len() > 1 || !polynomial || crate::polys::polytools::degree(&g, &symbols[0])? > 4));
            if missing {
                unresolved.push(g);
            }
        }
    }
    Ok((points, unresolved))
}

/// Whether `v` is in a field `QQ(alpha)` over which the spectral operations are
/// computed ([`number_field`]: a real `CRootOf`, the cosine of a rational
/// multiple of `pi`) (`_root_value`).
fn root_value(v: &Basic) -> PolyResult<bool> {
    Ok(number_field(&ExprMatrix::column(vec![v.clone()]))?.is_some())
}

// ---------------------------------------------------------------------------
// the engine

fn parameters_of(matrices: &[ExprMatrix], excluded: &[Basic]) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for e in entries(matrices) {
        for s in e.free_symbols() {
            if s.is_symbol() && !excluded.contains(&s) && !found.contains(&s) {
                found.push(s);
            }
        }
    }
    found.sort_by_key(crate::core::symbol::name_key);
    found
}

fn by_name(point: &Point) -> Vec<(Basic, Basic)> {
    let mut items: Vec<(Basic, Basic)> = point.to_vec();
    items.sort_by_key(|(p, _)| crate::core::symbol::name_key(p));
    items
}

fn point_inequation(point: &Point) -> PolyResult<Basic> {
    let parts: Vec<Basic> = by_name(point)
        .iter()
        .map(|(p, v)| ne(p, v))
        .collect::<PolyResult<_>>()?;
    Ok(or_(&parts))
}

fn point_equation(point: &Point) -> PolyResult<Basic> {
    let parts: Vec<Basic> = by_name(point)
        .iter()
        .map(|(p, v)| eq(p, v))
        .collect::<PolyResult<_>>()?;
    Ok(and_(&parts))
}

/// Whether the generic answer, substituted, is the answer at the point; not
/// when it is undefined there (a zero denominator which the substitution does
/// not show is found by the arithmetic of the check) (`_holds_at`).
fn holds_at<O: Operation>(
    operation: &O,
    generic: &O::Answer,
    point: &Point,
    computed: &O::Answer,
    matrices: &[ExprMatrix],
) -> PolyResult<bool> {
    let decided = || -> PolyResult<bool> {
        match operation.substitute(generic, point)? {
            None => Ok(false),
            Some(at) => operation.holds(&at, computed, matrices),
        }
    };
    match decided() {
        Err(PolyError::ZeroDivision(_)) | Err(PolyError::Value(_)) => Ok(false),
        Err(e) if is_not_implemented(&e) => Ok(false),
        other => other,
    }
}

fn cases<O: Operation>(operation: &O, matrices: &[ExprMatrix], excluded: &[Basic]) -> PolyResult<Cases<O::Answer>> {
    let generic: O::Answer = operation.compute(matrices)?;
    let parameters: Vec<Basic> = parameters_of(matrices, excluded);
    if parameters.is_empty() {
        return Ok(vec![(true_(), generic)]);
    }
    let mut parts: Vec<Basic> = operation.parts(matrices, &generic)?;
    let mut expressions: Vec<Basic> = operation.expressions(&generic);
    expressions.retain(|e| e.free_symbols().iter().any(|s| parameters.contains(s)));
    // (the real poles of the expressions with I, which special_points may miss)
    for e in &expressions {
        parts.extend(expression_parts(e)?);
    }
    let (mut points, unresolved) = factor_points(&parts, &parameters, operation.algebraic())?;
    for e in &expressions {
        for point in special_points(e, &parameters, &[], None)? {
            if !points.contains(&point) {
                points.push(point);
            }
        }
    }
    // the parameters are real: no case at a value which is not (a = I)
    points.retain(|point| !point.iter().any(|(_, v)| is(v, Predicate::real) == Some(false)));
    points.sort_by_key(point_key);
    let mut found: Cases<O::Answer> = Vec::new();
    let mut inequations: Vec<Basic> = Vec::new();
    for point in points.iter().take(MAX_POINTS) {
        let Some(at) = matrices_at(matrices, point)? else {
            // the matrix itself is undefined there
            continue;
        };
        let inner: Cases<O::Answer> = match cases(operation, &at, excluded) {
            Ok(inner) => inner,
            Err(e) if is_not_implemented(&e) => {
                inequations.push(point_inequation(point)?);
                continue;
            }
            Err(e) => return Err(e),
        };
        if inner.len() == 1
            && matches!(inner[0].0.head(), Head::BooleanTrue)
            && holds_at(operation, &generic, point, &inner[0].1, &at)?
        {
            continue;
        }
        inequations.push(point_inequation(point)?);
        let condition: Basic = point_equation(point)?;
        for (c, answer) in inner {
            found.push((and_(&[condition.clone(), c]), answer));
        }
    }
    for point in points.iter().skip(MAX_POINTS) {
        inequations.push(point_inequation(point)?);
    }
    for f in &unresolved {
        inequations.push(ne(f, &Basic::zero())?);
    }
    found.push((and_(&inequations), generic));
    Ok(found)
}

// ---------------------------------------------------------------------------
// the operations

struct RankOperation;

impl Operation for RankOperation {
    type Answer = usize;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<usize> {
        rank(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &usize) -> PolyResult<Vec<Basic>> {
        pivots(&matrices[0])
    }
    fn expressions(&self, _answer: &usize) -> Vec<Basic> {
        Vec::new()
    }
    fn substitute(&self, answer: &usize, _point: &Point) -> PolyResult<Option<usize>> {
        Ok(Some(*answer))
    }
    fn holds(&self, generic: &usize, computed: &usize, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        Ok(generic == computed)
    }
}

struct RrefOperation;

impl Operation for RrefOperation {
    type Answer = Echelon;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Echelon> {
        rref(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Echelon) -> PolyResult<Vec<Basic>> {
        pivots(&matrices[0])
    }
    fn expressions(&self, answer: &Echelon) -> Vec<Basic> {
        answer.0.entries.clone()
    }
    fn substitute(&self, answer: &Echelon, point: &Point) -> PolyResult<Option<Echelon>> {
        Ok(matrix_at(&answer.0, point)?.map(|m| (m, answer.1.clone())))
    }
    fn holds(&self, generic: &Echelon, computed: &Echelon, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        Ok(generic.1 == computed.1 && same_matrix(&generic.0, &computed.0)?)
    }
}

struct NullspaceOperation;

impl Operation for NullspaceOperation {
    type Answer = Vec<ExprMatrix>;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Vec<ExprMatrix>> {
        nullspace(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Vec<ExprMatrix>) -> PolyResult<Vec<Basic>> {
        pivots(&matrices[0])
    }
    fn expressions(&self, answer: &Vec<ExprMatrix>) -> Vec<Basic> {
        entries(answer)
    }
    fn substitute(&self, answer: &Vec<ExprMatrix>, point: &Point) -> PolyResult<Option<Vec<ExprMatrix>>> {
        matrices_at(answer, point)
    }
    fn holds(
        &self,
        generic: &Vec<ExprMatrix>,
        computed: &Vec<ExprMatrix>,
        _matrices: &[ExprMatrix],
    ) -> PolyResult<bool> {
        same_matrices(generic, computed)
    }
}

/// The answer `None` when the system has no solution (`_Maybe`).
struct LinearSolveOperation;

impl Operation for LinearSolveOperation {
    type Answer = Option<LinearSolution>;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Option<LinearSolution>> {
        linear_solve(&matrices[0], &matrices[1])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Option<LinearSolution>) -> PolyResult<Vec<Basic>> {
        pivots(&crate::matrices::linalg::augmented(&matrices[0], &matrices[1])?)
    }
    fn expressions(&self, answer: &Option<LinearSolution>) -> Vec<Basic> {
        match answer {
            None => Vec::new(),
            Some(s) => {
                let mut found: Vec<Basic> = s.particular.entries.clone();
                found.extend(entries(&s.nullspace));
                found
            }
        }
    }
    fn substitute(&self, answer: &Option<LinearSolution>, point: &Point) -> PolyResult<Option<Option<LinearSolution>>> {
        let Some(s) = answer else {
            return Ok(Some(None));
        };
        let (Some(particular), Some(nullspace)) = (matrix_at(&s.particular, point)?, matrices_at(&s.nullspace, point)?)
        else {
            return Ok(None);
        };
        Ok(Some(Some(LinearSolution { particular, nullspace })))
    }
    fn holds(
        &self,
        generic: &Option<LinearSolution>,
        computed: &Option<LinearSolution>,
        _matrices: &[ExprMatrix],
    ) -> PolyResult<bool> {
        match (generic, computed) {
            (Some(g), Some(c)) => {
                Ok(same_matrix(&g.particular, &c.particular)? && same_matrices(&g.nullspace, &c.nullspace)?)
            }
            (g, c) => Ok(g.is_none() && c.is_none()),
        }
    }
}

struct LuOperation;

impl Operation for LuOperation {
    type Answer = LUDecomposition;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<LUDecomposition> {
        lu(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &LUDecomposition) -> PolyResult<Vec<Basic>> {
        pivots(&matrices[0])
    }
    fn expressions(&self, answer: &LUDecomposition) -> Vec<Basic> {
        answer.l.entries.iter().chain(&answer.u.entries).cloned().collect()
    }
    fn substitute(&self, answer: &LUDecomposition, point: &Point) -> PolyResult<Option<LUDecomposition>> {
        let (Some(l), Some(u)) = (matrix_at(&answer.l, point)?, matrix_at(&answer.u, point)?) else {
            return Ok(None);
        };
        Ok(Some(LUDecomposition {
            l,
            u,
            permutation: answer.permutation.clone(),
            rank: answer.rank,
        }))
    }
    fn holds(
        &self,
        generic: &LUDecomposition,
        computed: &LUDecomposition,
        _matrices: &[ExprMatrix],
    ) -> PolyResult<bool> {
        Ok(generic.permutation == computed.permutation
            && generic.rank == computed.rank
            && same_matrix(&generic.l, &computed.l)?
            && same_matrix(&generic.u, &computed.u)?)
    }
}

fn pair_expressions(answer: &Pair) -> Vec<Basic> {
    answer.0.entries.iter().chain(&answer.1.entries).cloned().collect()
}

fn pair_at(answer: &Pair, point: &Point) -> PolyResult<Option<Pair>> {
    let (Some(a), Some(b)) = (matrix_at(&answer.0, point)?, matrix_at(&answer.1, point)?) else {
        return Ok(None);
    };
    Ok(Some((a, b)))
}

fn same_pair(generic: &Pair, computed: &Pair) -> PolyResult<bool> {
    Ok(same_matrix(&generic.0, &computed.0)? && same_matrix(&generic.1, &computed.1)?)
}

struct LdlOperation;

impl Operation for LdlOperation {
    type Answer = Option<Pair>;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Option<Pair>> {
        let m: &ExprMatrix = &matrices[0];
        match ldl(m) {
            Ok(found) => Ok(Some(found)),
            Err(PolyError::Value(message)) => {
                let mut symmetric: bool = m.rows == m.cols;
                for i in 0..m.rows {
                    for j in 0..i {
                        symmetric = symmetric && same(m.at(i, j), m.at(j, i))?;
                    }
                }
                if !symmetric {
                    return Err(PolyError::Value(message));
                }
                // a leading principal minor is zero
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Option<Pair>) -> PolyResult<Vec<Basic>> {
        leading_minors(&matrices[0])
    }
    fn expressions(&self, answer: &Option<Pair>) -> Vec<Basic> {
        answer.as_ref().map(pair_expressions).unwrap_or_default()
    }
    fn substitute(&self, answer: &Option<Pair>, point: &Point) -> PolyResult<Option<Option<Pair>>> {
        match answer {
            None => Ok(Some(None)),
            Some(pair) => Ok(pair_at(pair, point)?.map(Some)),
        }
    }
    fn holds(&self, generic: &Option<Pair>, computed: &Option<Pair>, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        match (generic, computed) {
            (Some(g), Some(c)) => same_pair(g, c),
            (g, c) => Ok(g.is_none() && c.is_none()),
        }
    }
}

struct QrOperation;

impl Operation for QrOperation {
    type Answer = Pair;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Pair> {
        qr(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Pair) -> PolyResult<Vec<Basic>> {
        let m: &ExprMatrix = &matrices[0];
        let mut found: Vec<Basic> = pivots(m)?;
        found.extend(leading_minors(&conjugate_transpose(m)?.matmul(m)?)?);
        Ok(found)
    }
    fn expressions(&self, answer: &Pair) -> Vec<Basic> {
        pair_expressions(answer)
    }
    fn substitute(&self, answer: &Pair, point: &Point) -> PolyResult<Option<Pair>> {
        pair_at(answer, point)
    }
    fn holds(&self, generic: &Pair, computed: &Pair, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        same_pair(generic, computed)
    }
}

/// For each generic eigenvalue, the index of the computed one equal to it
/// with the same multiplicity; `None` when the multisets differ (`_matched`).
fn matched(generic: &[(Basic, usize)], computed: &[(Basic, usize)]) -> PolyResult<Option<Vec<usize>>> {
    if generic.len() != computed.len() {
        return Ok(None);
    }
    let mut used: Vec<usize> = Vec::new();
    for (value, m) in generic {
        let mut index: Option<usize> = None;
        for (i, (w, k)) in computed.iter().enumerate() {
            if !used.contains(&i) && k == m && same(value, w)? {
                index = Some(i);
                break;
            }
        }
        let Some(index) = index else {
            return Ok(None);
        };
        used.push(index);
    }
    Ok(Some(used))
}

struct EigenvaluesOperation;

impl Operation for EigenvaluesOperation {
    type Answer = Vec<(Basic, usize)>;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Vec<(Basic, usize)>> {
        eigenvalues(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Vec<(Basic, usize)>) -> PolyResult<Vec<Basic>> {
        spectral_parts(&matrices[0])
    }
    fn expressions(&self, answer: &Vec<(Basic, usize)>) -> Vec<Basic> {
        answer.iter().map(|(v, _)| v.clone()).collect()
    }
    fn substitute(&self, answer: &Vec<(Basic, usize)>, point: &Point) -> PolyResult<Option<Vec<(Basic, usize)>>> {
        let mut found: Vec<(Basic, usize)> = Vec::new();
        for (value, m) in answer {
            let Some(v) = at_point(value, point)? else {
                return Ok(None);
            };
            for (w, _) in &found {
                if same(&v, w)? {
                    // two eigenvalues which meet: another answer
                    return Ok(None);
                }
            }
            found.push((v, *m));
        }
        Ok(Some(found))
    }
    fn holds(
        &self,
        generic: &Vec<(Basic, usize)>,
        computed: &Vec<(Basic, usize)>,
        _matrices: &[ExprMatrix],
    ) -> PolyResult<bool> {
        Ok(matched(generic, computed)?.is_some())
    }

    fn algebraic(&self) -> bool {
        true
    }
}

struct EigenvectorsOperation;

impl Operation for EigenvectorsOperation {
    type Answer = Eigenvectors;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Eigenvectors> {
        eigenvectors(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Eigenvectors) -> PolyResult<Vec<Basic>> {
        spectral_parts(&matrices[0])
    }
    fn expressions(&self, answer: &Eigenvectors) -> Vec<Basic> {
        let mut found: Vec<Basic> = Vec::new();
        for (value, _, vectors) in answer {
            found.push(value.clone());
            found.extend(entries(vectors));
        }
        found
    }
    fn substitute(&self, answer: &Eigenvectors, point: &Point) -> PolyResult<Option<Eigenvectors>> {
        let mut found: Eigenvectors = Vec::new();
        for (value, m, vectors) in answer {
            let (Some(v), Some(at)) = (at_point(value, point)?, matrices_at(vectors, point)?) else {
                return Ok(None);
            };
            found.push((v, *m, at));
        }
        Ok(Some(found))
    }
    fn holds(&self, generic: &Eigenvectors, computed: &Eigenvectors, matrices: &[ExprMatrix]) -> PolyResult<bool> {
        let values =
            |found: &Eigenvectors| -> Vec<(Basic, usize)> { found.iter().map(|(v, m, _)| (v.clone(), *m)).collect() };
        let Some(indices) = matched(&values(generic), &values(computed))? else {
            return Ok(false);
        };
        let m: &ExprMatrix = &matrices[0];
        for ((value, _, vectors), index) in generic.iter().zip(indices) {
            if vectors.len() != computed[index].2.len() {
                return Ok(false);
            }
            for v in vectors {
                if !vanishes(&m.matmul(v)?.sub(&v.scale(value)?)?)? {
                    return Ok(false);
                }
            }
            if !vectors.is_empty() && independent(vectors)? != Some(true) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn algebraic(&self) -> bool {
        true
    }
}

fn independent(vectors: &[ExprMatrix]) -> PolyResult<Option<bool>> {
    let mut joined: ExprMatrix = vectors[0].clone();
    for v in &vectors[1..] {
        joined = joined.col_insert(joined.cols, v)?;
    }
    match rank(&joined) {
        Ok(r) => Ok(Some(r == vectors.len())),
        Err(e) if is_not_implemented(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

struct JordanOperation;

impl Operation for JordanOperation {
    type Answer = Pair;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Pair> {
        jordan_form(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], answer: &Pair) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = spectral_parts(&matrices[0])?;
        found.push(numerator(&det(&answer.0)?)?);
        Ok(found)
    }
    fn expressions(&self, answer: &Pair) -> Vec<Basic> {
        pair_expressions(answer)
    }
    fn substitute(&self, answer: &Pair, point: &Point) -> PolyResult<Option<Pair>> {
        pair_at(answer, point)
    }
    fn holds(&self, generic: &Pair, _computed: &Pair, matrices: &[ExprMatrix]) -> PolyResult<bool> {
        // (P, J) is a Jordan form of M when P is invertible and M P = P J:
        // J has the shape of a Jordan matrix, the generic one
        let (p, j) = generic;
        if same(&det(p)?, &Basic::zero())? {
            return Ok(false);
        }
        vanishes(&matrices[0].matmul(p)?.sub(&p.matmul(j)?)?)
    }

    fn algebraic(&self) -> bool {
        true
    }
}

struct DiagonalizableOperation;

impl Operation for DiagonalizableOperation {
    type Answer = bool;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<bool> {
        is_diagonalizable(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &bool) -> PolyResult<Vec<Basic>> {
        spectral_parts(&matrices[0])
    }
    fn expressions(&self, _answer: &bool) -> Vec<Basic> {
        Vec::new()
    }
    fn substitute(&self, answer: &bool, _point: &Point) -> PolyResult<Option<bool>> {
        Ok(Some(*answer))
    }
    fn holds(&self, generic: &bool, computed: &bool, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        Ok(generic == computed)
    }

    fn algebraic(&self) -> bool {
        true
    }
}

/// The answer `None` when the matrix is not diagonalisable (`_Maybe`).
struct DiagonalizeOperation;

impl Operation for DiagonalizeOperation {
    type Answer = Option<Pair>;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Option<Pair>> {
        diagonalize(&matrices[0])
    }
    fn parts(&self, matrices: &[ExprMatrix], answer: &Option<Pair>) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = spectral_parts(&matrices[0])?;
        if let Some((p, _)) = answer {
            found.push(numerator(&det(p)?)?);
        }
        Ok(found)
    }
    fn expressions(&self, answer: &Option<Pair>) -> Vec<Basic> {
        answer.as_ref().map(pair_expressions).unwrap_or_default()
    }
    fn substitute(&self, answer: &Option<Pair>, point: &Point) -> PolyResult<Option<Option<Pair>>> {
        match answer {
            None => Ok(Some(None)),
            Some(pair) => Ok(pair_at(pair, point)?.map(Some)),
        }
    }
    fn holds(&self, generic: &Option<Pair>, computed: &Option<Pair>, matrices: &[ExprMatrix]) -> PolyResult<bool> {
        // (P, D) diagonalises M when P is invertible and M P = P D, D diagonal as the generic one is
        let (Some((p, d)), Some(_)) = (generic, computed) else {
            return Ok(generic.is_none() && computed.is_none());
        };
        if same(&det(p)?, &Basic::zero())? {
            return Ok(false);
        }
        vanishes(&matrices[0].matmul(p)?.sub(&p.matmul(d)?)?)
    }

    fn algebraic(&self) -> bool {
        true
    }
}

struct MinimalPolynomialOperation {
    x: Basic,
}

impl Operation for MinimalPolynomialOperation {
    type Answer = Basic;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Basic> {
        matrix_minimal_polynomial(&matrices[0], &self.x)
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Basic) -> PolyResult<Vec<Basic>> {
        spectral_parts(&matrices[0])
    }
    fn expressions(&self, answer: &Basic) -> Vec<Basic> {
        vec![answer.clone()]
    }
    fn substitute(&self, answer: &Basic, point: &Point) -> PolyResult<Option<Basic>> {
        at_point(answer, point)
    }
    fn holds(&self, generic: &Basic, computed: &Basic, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        same(generic, computed)
    }
}

struct InvariantFactorsOperation {
    x: Basic,
}

impl Operation for InvariantFactorsOperation {
    type Answer = Vec<Basic>;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Vec<Basic>> {
        invariant_factors(&matrices[0], &self.x)
    }
    fn parts(&self, matrices: &[ExprMatrix], _answer: &Vec<Basic>) -> PolyResult<Vec<Basic>> {
        spectral_parts(&matrices[0])
    }
    fn expressions(&self, answer: &Vec<Basic>) -> Vec<Basic> {
        answer.clone()
    }
    fn substitute(&self, answer: &Vec<Basic>, point: &Point) -> PolyResult<Option<Vec<Basic>>> {
        answer.iter().map(|f| at_point(f, point)).collect()
    }
    fn holds(&self, generic: &Vec<Basic>, computed: &Vec<Basic>, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        if generic.len() != computed.len() {
            return Ok(false);
        }
        for (f, g) in generic.iter().zip(computed) {
            if !same(f, g)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// The numerators of the determinants of the transformations of a normal form
/// (in the parameters only: they are invertible over the polynomials)
/// (`_determinant_parts`).
fn determinant_parts(transformations: &[&ExprMatrix]) -> PolyResult<Vec<Basic>> {
    transformations.iter().map(|t| numerator(&det(t)?)).collect()
}

/// Whether a transformation at a point is proved invertible (`_invertible`).
fn invertible(t: &ExprMatrix) -> PolyResult<bool> {
    match det(t).and_then(|d| same(&d, &Basic::zero())) {
        Ok(singular) => Ok(!singular),
        Err(PolyError::ZeroDivision(_) | PolyError::Value(_)) => Ok(false),
        Err(e) if is_not_implemented(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// `U M V = S` holds as an identity in the parameters: at a point where `U`,
/// `V` and `S` are defined and `U`, `V` invertible, the monic `S` with its
/// divisibility (division by a monic polynomial) is the Smith form there, so
/// that the candidates are the zeros of the determinants of `U` and `V` and the
/// undefined points of the entries (`_smith_operation`).
struct SmithOperation {
    x: Basic,
}

impl Operation for SmithOperation {
    type Answer = SmithDecomposition;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<SmithDecomposition> {
        smith_normal_form(&matrices[0], Some(&self.x))
    }
    fn parts(&self, _matrices: &[ExprMatrix], answer: &SmithDecomposition) -> PolyResult<Vec<Basic>> {
        determinant_parts(&[&answer.u, &answer.v])
    }
    fn expressions(&self, answer: &SmithDecomposition) -> Vec<Basic> {
        [&answer.s, &answer.u, &answer.v]
            .iter()
            .flat_map(|m| m.entries.iter().cloned())
            .collect()
    }
    fn substitute(&self, answer: &SmithDecomposition, point: &Point) -> PolyResult<Option<SmithDecomposition>> {
        let (Some(s), Some(u), Some(v)) = (
            matrix_at(&answer.s, point)?,
            matrix_at(&answer.u, point)?,
            matrix_at(&answer.v, point)?,
        ) else {
            return Ok(None);
        };
        Ok(Some(SmithDecomposition { s, u, v }))
    }
    fn holds(
        &self,
        generic: &SmithDecomposition,
        computed: &SmithDecomposition,
        _matrices: &[ExprMatrix],
    ) -> PolyResult<bool> {
        Ok(same_matrix(&generic.s, &computed.s)? && invertible(&generic.u)? && invertible(&generic.v)?)
    }
}

/// The Hermite and Popov forms `(H, U)`: canonical, so that the generic form is
/// the form at a point where `U` stays defined and invertible (its monic pivots
/// keep their degrees) (`_row_form_operation`).
struct RowFormOperation<G: Fn(&ExprMatrix) -> PolyResult<Pair>> {
    form: G,
}

impl<G: Fn(&ExprMatrix) -> PolyResult<Pair>> Operation for RowFormOperation<G> {
    type Answer = Pair;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Pair> {
        (self.form)(&matrices[0])
    }
    fn parts(&self, _matrices: &[ExprMatrix], answer: &Pair) -> PolyResult<Vec<Basic>> {
        determinant_parts(&[&answer.1])
    }
    fn expressions(&self, answer: &Pair) -> Vec<Basic> {
        pair_expressions(answer)
    }
    fn substitute(&self, answer: &Pair, point: &Point) -> PolyResult<Option<Pair>> {
        pair_at(answer, point)
    }
    fn holds(&self, generic: &Pair, computed: &Pair, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        Ok(same_matrix(&generic.0, &computed.0)? && invertible(&generic.1)?)
    }
}

/// `A P = P F` holds as an identity: where `P` and `F` are defined and `P`
/// invertible, `F` (the companion matrices of monic polynomials, each dividing
/// the next) is the Frobenius form (`_frobenius_operation`).
struct FrobeniusOperation;

impl Operation for FrobeniusOperation {
    type Answer = Pair;

    fn compute(&self, matrices: &[ExprMatrix]) -> PolyResult<Pair> {
        frobenius_form(&matrices[0])
    }
    fn parts(&self, _matrices: &[ExprMatrix], answer: &Pair) -> PolyResult<Vec<Basic>> {
        determinant_parts(&[&answer.0])
    }
    fn expressions(&self, answer: &Pair) -> Vec<Basic> {
        pair_expressions(answer)
    }
    fn substitute(&self, answer: &Pair, point: &Point) -> PolyResult<Option<Pair>> {
        pair_at(answer, point)
    }
    fn holds(&self, generic: &Pair, computed: &Pair, _matrices: &[ExprMatrix]) -> PolyResult<bool> {
        Ok(same_matrix(&generic.1, &computed.1)? && invertible(&generic.0)?)
    }
}

// ---------------------------------------------------------------------------
// the entry point

/// The operations of [`parametric_cases`], with their arguments.
#[derive(Debug, Clone)]
pub enum MatrixOperation {
    Rank,
    Rref,
    Nullspace,
    /// `linear_solve(M, B)`.
    LinearSolve(ExprMatrix),
    Lu,
    Ldl,
    Qr,
    Eigenvalues,
    Eigenvectors,
    JordanForm,
    IsDiagonalizable,
    Diagonalize,
    FrobeniusForm,
    /// `matrix_minimal_polynomial(M, x)`.
    MinimalPolynomial(Basic),
    /// `invariant_factors(M, x)`.
    InvariantFactors(Basic),
    /// `smith_normal_form(M, x)`.
    SmithNormalForm(Basic),
    /// `hermite_normal_form(M, x)`.
    HermiteNormalForm(Basic),
    /// `popov_form(M, x)`.
    PopovForm(Basic),
}

/// The answers of any operation, with their conditions.
#[derive(Debug, Clone)]
pub enum MatrixCases {
    Rank(Cases<usize>),
    Rref(Cases<Echelon>),
    Nullspace(Cases<Vec<ExprMatrix>>),
    LinearSolve(Cases<Option<LinearSolution>>),
    Lu(Cases<LUDecomposition>),
    /// The answers of `ldl` and `diagonalize`.
    OptionalPairs(Cases<Option<Pair>>),
    Pairs(Cases<Pair>),
    Eigenvalues(Cases<Vec<(Basic, usize)>>),
    Eigenvectors(Cases<Eigenvectors>),
    MinimalPolynomial(Cases<Basic>),
    InvariantFactors(Cases<Vec<Basic>>),
    IsDiagonalizable(Cases<bool>),
    Smith(Cases<SmithDecomposition>),
}

/// The answers of a matrix operation for all real values of the parameters of
/// the matrix (its symbols; those of `B` too; not `x`): the cases of the
/// isolated values first, the generic one last. The answer of each case holds
/// for every value of the parameters which satisfies its condition
/// (`parametric_cases`).
pub fn parametric_cases(m: &ExprMatrix, operation: &MatrixOperation) -> PolyResult<MatrixCases> {
    let one: &[ExprMatrix] = std::slice::from_ref(m);
    Ok(match operation {
        MatrixOperation::Rank => MatrixCases::Rank(cases(&RankOperation, one, &[])?),
        MatrixOperation::Rref => MatrixCases::Rref(cases(&RrefOperation, one, &[])?),
        MatrixOperation::Nullspace => MatrixCases::Nullspace(cases(&NullspaceOperation, one, &[])?),
        MatrixOperation::LinearSolve(b) => {
            if m.rows != b.rows {
                return Err(PolyError::Value(format!(
                    "{} equations and {} right-hand sides",
                    m.rows, b.rows
                )));
            }
            MatrixCases::LinearSolve(cases(&LinearSolveOperation, &[m.clone(), b.clone()], &[])?)
        }
        MatrixOperation::Lu => MatrixCases::Lu(cases(&LuOperation, one, &[])?),
        MatrixOperation::Ldl => MatrixCases::OptionalPairs(cases(&LdlOperation, one, &[])?),
        MatrixOperation::Qr => MatrixCases::Pairs(cases(&QrOperation, one, &[])?),
        MatrixOperation::Eigenvalues => MatrixCases::Eigenvalues(cases(&EigenvaluesOperation, one, &[])?),
        MatrixOperation::Eigenvectors => MatrixCases::Eigenvectors(cases(&EigenvectorsOperation, one, &[])?),
        MatrixOperation::JordanForm => MatrixCases::Pairs(cases(&JordanOperation, one, &[])?),
        MatrixOperation::IsDiagonalizable => MatrixCases::IsDiagonalizable(cases(&DiagonalizableOperation, one, &[])?),
        MatrixOperation::Diagonalize => MatrixCases::OptionalPairs(cases(&DiagonalizeOperation, one, &[])?),
        MatrixOperation::FrobeniusForm => MatrixCases::Pairs(cases(&FrobeniusOperation, one, &[])?),
        MatrixOperation::SmithNormalForm(x) => {
            let operation = SmithOperation { x: x.clone() };
            MatrixCases::Smith(cases(&operation, one, std::slice::from_ref(x))?)
        }
        MatrixOperation::HermiteNormalForm(x) => {
            let operation = RowFormOperation {
                form: |n: &ExprMatrix| hermite_normal_form(n, Some(x)),
            };
            MatrixCases::Pairs(cases(&operation, one, std::slice::from_ref(x))?)
        }
        MatrixOperation::PopovForm(x) => {
            let operation = RowFormOperation {
                form: |n: &ExprMatrix| popov_form(n, x),
            };
            MatrixCases::Pairs(cases(&operation, one, std::slice::from_ref(x))?)
        }
        MatrixOperation::MinimalPolynomial(x) => MatrixCases::MinimalPolynomial(cases(
            &MinimalPolynomialOperation { x: x.clone() },
            one,
            std::slice::from_ref(x),
        )?),
        MatrixOperation::InvariantFactors(x) => MatrixCases::InvariantFactors(cases(
            &InvariantFactorsOperation { x: x.clone() },
            one,
            std::slice::from_ref(x),
        )?),
    })
}
