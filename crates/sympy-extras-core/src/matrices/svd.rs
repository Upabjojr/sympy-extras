//! Port of `sympy_extras/matrices/svd.py`: singular values (the square
//! roots of the eigenvalues of `M^T M`) and the singular value
//! decomposition of a rational matrix, the right singular vectors
//! orthogonalised in the extension `QQ[t]/(factor)` and the real roots of
//! cubics in trigonometric form.
//!
//! A matrix with symbols is decomposed by cases: where the formulas of the
//! generic decomposition fail on the zeros of an irreducible polynomial,
//! the matrix is decomposed again there, with a symbol which the factor
//! gives as a polynomial in the others replaced by it, at the real roots
//! of a polynomial in the one symbol over their number field
//! (`svd_numberfield`), and on any other zeros (a curve which is not a
//! graph, `a**2 + b**2 = 1`; an irrational number in a matrix with another
//! symbol) over the field of the fractions of the polynomials modulo the
//! factor (`svd_locus`), with the equation as the condition of the case,
//! and at the points where that decomposition fails (the minimal primes of
//! the ideal of two polynomials; a factor which does not change its sign
//! at its singular points only). A matrix with `I` is decomposed with the
//! Hermitian matrix `M^* M` over the rational functions of the symbols and
//! `I`; expressions in the entries which are real at all the real values
//! of the symbols (`exp(x)`, `sin(x)`, `sqrt(2)`) are new real symbols. An
//! exponential `exp(u + I*v)` is written `exp(u)*(cos(v) + I*sin(v))`, and a
//! matrix with denominators which have symbols is decomposed as `N = d*M`, `d`
//! the least common multiple of the denominators: `M = (sign(d)*U) * (S/|d|) *
//! V^*` wherever `M` is defined (the sign written `d/sqrt(d**2)` unless it is
//! known). `NotImplemented` is raised when an expression in the entries is not
//! known to be real (`sqrt(x)`, `log(x)`).
//!
//! A matrix of algebraic numbers (radicals, nested ones too, roots of
//! polynomials with rational coefficients) and `I` is decomposed over one real
//! number field ([`number_field_matrix`]): the field of a primitive element of
//! the real numbers and of the real and imaginary parts of the others, which
//! must be written in real radicals (`(-2)**(1/3)`, `sqrt(1 + I)`; a root of a
//! polynomial which is not real is refused, since its parts generate a field
//! of twice the degree in which the numbers are long), of a degree at most 16,
//! within the time limit of the settings. The numbers of the decomposition are
//! written as combinations of products of the numbers of the matrix.
//!
//! A matrix of numbers some of which are not algebraic (`pi`, `E`, `log(2)`,
//! `cos(1)`) is decomposed with each of these numbers as a new real symbol, as
//! above; the cases are decided at the numbers (a difference which is not zero
//! by its certified sign, interval arithmetic; a zero by the minimal polynomial
//! of an algebraic number), the singular values are put in decreasing order by
//! certified comparisons and those which are zero dropped: `NotImplemented`
//! when one of these is not decided, or when the decomposition is not found
//! within the time limit of the settings (several such numbers in a large
//! matrix are as many symbols). A denominator `p + I*q` with `p` and `q` real
//! numbers (`1/(1 + I*pi)`) is made real first, `(p - I*q)/(p**2 + q**2)`.
//!
//! With one symbol, `svd(m, true)` puts the singular values in decreasing order
//! at every real value of the symbol, as cases of the intervals between the real
//! zeros of a discriminant (opt-in; see [`svd`]).

use std::collections::HashMap;

use crate::core::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::eigen::{
    characteristic_factors, column, eigenvalues, extension, field_nullspace, fresh_symbol, shifted, sqrt, Ext, ExtElem,
    Field, RationalEntries,
};
use crate::matrices::svd_locus::LocusField;
use crate::matrices::svd_numberfield::{number_field_matrix, real_field_svd};
use crate::numbers::{Int, Rat};
use crate::polys::domains::domain::Domain;

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn q(n: i64) -> Rat {
    Rat::from(Int::from(n))
}
fn number(r: Rat) -> Basic {
    Basic::from_rational(r)
}

/// `M^* M`, the star being the conjugate transpose (`_gram`).
fn gram(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    let product: ExprMatrix = crate::matrices::linalg::conjugate_transpose(m)?.matmul(m)?;
    if product.has(&Basic::atom(crate::core::basic::Head::ImaginaryUnit)) {
        return product.applyfunc(&crate::matrices::linalg::normal);
    }
    Ok(product)
}

/// The real part of the value, for the order: the roots of a polynomial
/// with real roots are written through complex numbers (`_size`).
fn size(e: &Basic) -> PolyResult<f64> {
    let Some(z) = crate::core::evalf::numeric_value(e, 53) else {
        return Err(PolyError::Type(format!("Cannot convert expression to complex: {}", e)));
    };
    Ok(crate::core::evalf::parts(&z).0.to_f64().value())
}

/// The singular values, decreasing when they are numbers
/// (`singular_values`).
pub fn singular_values(m: &ExprMatrix) -> PolyResult<Vec<Basic>> {
    use crate::matrices::linalg::{approximate, exact_matrix, float_precision};
    if let Some(digits) = float_precision(&[m]) {
        return singular_values_of(&exact_matrix(m), true)?
            .iter()
            .map(|v| approximate(v, digits))
            .collect();
    }
    singular_values_of(m, false)
}

/// The roots of an irreducible factor of the characteristic polynomial of a
/// symmetric matrix of rational numbers: isolated with `numerical`, else in
/// the forms of [`real_roots`].
fn factor_roots(factor: &Basic, unknown: &Basic, numerical: bool) -> PolyResult<Vec<Basic>> {
    if numerical {
        return crate::polys::complexrootof::all_roots(factor, Some(unknown), false);
    }
    real_roots(factor, unknown)
}

/// `_singular_values`.
fn singular_values_of(m: &ExprMatrix, numerical: bool) -> PolyResult<Vec<Basic>> {
    if m.entries.iter().any(|e| !e.free_symbols().is_empty()) {
        if let Some(kernel) = not_real(m)? {
            // the conjugate of a symbol is itself: sqrt(y + 1) for [[sqrt(y), 1]] was wrong at y < -1
            return Err(not_done(format!(
                "the singular values of a matrix with symbols (taken to be real) whose entries have {}, which is not known to be real",
                kernel
            )));
        }
    }
    let mut values: Vec<Basic> = Vec::new();
    // the smaller Gram matrix: min(rows, columns) singular values (A^* A
    // and A A^* have the same nonzero eigenvalues)
    let g: ExprMatrix = if m.cols > m.rows {
        gram(&crate::matrices::linalg::conjugate_transpose(m)?)?
    } else {
        gram(m)?
    };
    if g.entries.iter().all(|e| e.is_rational_class()) {
        // the real forms of the roots (a cubic with three real roots)
        let unknown: Basic = crate::matrices::eigen::fresh_symbol(&g);
        for (factor, multiplicity) in crate::matrices::eigen::characteristic_factors(&g, &unknown)?.1 {
            for root in factor_roots(&factor, &unknown, numerical)? {
                let value: Basic = sqrt(&root)?;
                for _ in 0..multiplicity {
                    values.push(value.clone());
                }
            }
        }
    } else {
        for (value, multiplicity) in eigenvalues(&g)? {
            let root: Basic = sqrt(&value)?;
            for _ in 0..multiplicity {
                values.push(root.clone());
            }
        }
    }
    if values.iter().all(|v| v.free_symbols().is_empty()) {
        let mut keyed: Vec<(f64, Basic)> = values
            .iter()
            .map(|v| Ok((size(v)?, v.clone())))
            .collect::<PolyResult<_>>()?;
        keyed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        values = keyed.into_iter().map(|(_, v)| v).collect();
    }
    Ok(values)
}

/// Gram–Schmidt without normalisation over the extension: the orthogonal
/// vectors with their squared norms, for the Hermitian product
/// `sum(conjugate(u_i)*v_i)`: the generator, an eigenvalue of a Hermitian
/// matrix, is real, so that the conjugate of an element is the polynomial of
/// the conjugate coefficients (`_orthogonal`).
fn orthogonal<F: Field>(
    field: &F,
    f: &Ext<F>,
    vectors: Vec<Vec<ExtElem<F>>>,
) -> PolyResult<Vec<(Vec<ExtElem<F>>, ExtElem<F>)>> {
    let dot = |u: &[ExtElem<F>], v: &[ExtElem<F>]| -> PolyResult<ExtElem<F>> {
        let mut total = f.zero();
        for (a, b) in u.iter().zip(v.iter()) {
            if !a.is_empty() && !b.is_empty() {
                let conjugated: ExtElem<F> = f.reduce(a.iter().map(|c| field.conjugate(c)).collect::<PolyResult<_>>()?);
                total = f.add(&total, &f.mul(&conjugated, b));
            }
        }
        Ok(total)
    };
    let mut done: Vec<(Vec<ExtElem<F>>, ExtElem<F>)> = Vec::new();
    for vector in vectors {
        let mut current = vector;
        for (other, norm) in &done {
            let factor = f.mul(&dot(other, &current)?, &f.invert(norm)?);
            if !factor.is_empty() {
                current = current
                    .iter()
                    .zip(other.iter())
                    .map(|(a, b)| f.sub(a, &f.mul(&factor, b)))
                    .collect();
            }
        }
        let norm = dot(&current, &current)?;
        done.push((current, norm));
    }
    Ok(done)
}

fn real_roots(factor: &Basic, unknown: &Basic) -> PolyResult<Vec<Basic>> {
    let polynomial = crate::polys::polytools::Poly::new(factor, std::slice::from_ref(unknown))?;
    let cs: Vec<Basic> = polynomial.all_coeffs()?;
    let degree: i64 = polynomial.degree(0)?;
    if degree == 3 && cs.iter().all(|c| c.is_rational_class()) {
        let v: Vec<Rat> = cs.iter().map(|c| c.as_rational().expect("rational").clone()).collect();
        let (a, b, c, d) = (v[0].clone(), v[1].clone(), v[2].clone(), v[3].clone());
        if a == q(0) {
            return Err(PolyError::ZeroDivision("Fraction(0, 0)".to_string()));
        }
        let p: Rat = (q(3) * a.clone() * c.clone() - b.clone() * b.clone()) / (q(3) * a.clone() * a.clone());
        let qq: Rat = (q(2) * b.clone() * b.clone() * b.clone() - q(9) * a.clone() * b.clone() * c.clone()
            + q(27) * a.clone() * a.clone() * d)
            / (q(27) * a.clone() * a.clone() * a.clone());
        if p == q(0) {
            return Err(PolyError::ZeroDivision("Fraction division by zero".to_string()));
        }
        let shift: Basic = number(-b / (q(3) * a));
        let radius: Basic = m2(&int(2), &sqrt(&number(-p.clone() / q(3)))?)?;
        let inner: Basic = m2(&number(q(3) * qq / (q(2) * p.clone())), &sqrt(&number(q(-3) / p))?)?;
        let angle: Basic = d2(&crate::functions::elementary::inverse::acos(&inner)?, &int(3))?;
        let two_pi: Basic = m2(&int(2), &Basic::pi())?;
        let mut out: Vec<Basic> = Vec::new();
        for k in 0..3 {
            let turn: Basic = d2(&m2(&two_pi, &int(k))?, &int(3))?;
            out.push(a2(
                &shift,
                &m2(
                    &radius,
                    &crate::functions::elementary::trigonometric::cos(&s2(&angle, &turn)?)?,
                )?,
            )?);
        }
        return Ok(out);
    }
    let found = crate::polys::polyroots::roots(factor, std::slice::from_ref(unknown), true, true, None)?;
    let total: usize = found.iter().map(|(_, k)| *k).sum();
    if total as i64 != degree {
        // no radical form (an unsolvable quintic): the isolated roots, as eigenvalues gives them
        return crate::polys::complexrootof::all_roots(factor, Some(unknown), false);
    }
    Ok(found.iter().map(|(r, _)| r.clone()).collect())
}

fn singular_vectors<F: Field>(field: &F, g: &ExprMatrix, numerical: bool) -> PolyResult<Vec<(Basic, ExprMatrix)>> {
    let unknown: Basic = fresh_symbol(g);
    let (_, factors) = characteristic_factors(g, &unknown)?;
    let mut pairs: Vec<(Basic, ExprMatrix)> = Vec::new();
    for (factor, _) in &factors {
        if crate::core::subs::subs(factor, &unknown, &int(0))? == int(0) {
            continue;
        }
        let f = extension(field, factor, &unknown)?;
        let basis = orthogonal(field, &f, field_nullspace(&shifted(field, &f, g)?)?)?;
        for value in factor_roots(factor, &unknown, numerical)? {
            for (vector, norm) in &basis {
                let col: ExprMatrix = column(field, vector, &unknown)?.subs(&[(unknown.clone(), value.clone())])?;
                let length: Basic = sqrt(&crate::core::subs::subs(
                    column(field, std::slice::from_ref(norm), &unknown)?.at(0, 0),
                    &unknown,
                    &value,
                )?)?;
                pairs.push((value.clone(), col.div(&length)?));
            }
        }
    }
    Ok(pairs)
}

/// `M = U*S*V^*` for a matrix of rational numbers, of algebraic numbers and
/// `I`, of numbers which are not algebraic (`pi`, `log(2)`: new real symbols,
/// the cases decided at the numbers), or a matrix with symbols taken to be
/// real, whose entries are rational functions of the symbols and of
/// expressions which are real at all their real values, or exponentials
/// `exp(I*x)` (`svd`).
///
/// With `ordered` the singular values of a matrix with one symbol are in
/// decreasing order at every real value (opt-in: the cases multiply the size of
/// the entries). The real line is cut at the real zeros of the discriminant of
/// the squarefree part of the characteristic polynomial of `M^* M`, where two
/// singular values may cross (at most eight of them); the order on each interval
/// is the one at a rational point inside it, and at each point of the cases of
/// the decomposition the one there, both by certified signs; the columns of `U`
/// and `V` are permuted with the singular values, in cases `a <= r` of
/// `Piecewise` entries after those of the points. `NotImplementedError` with
/// several symbols, with entries which are not rational functions of the symbol
/// (with `I`), beyond eight zeros, or when an order is not decided.
pub fn svd(m: &ExprMatrix, ordered: bool) -> PolyResult<(ExprMatrix, ExprMatrix, ExprMatrix)> {
    use crate::matrices::linalg::{approximate_matrix, exact_matrix, float_precision};
    if let Some(digits) = float_precision(&[m]) {
        let (u, s, v) = svd_of(&exact_matrix(m), true)?;
        return Ok((
            approximate_matrix(&u, digits)?,
            approximate_matrix(&s, digits)?,
            approximate_matrix(&v, digits)?,
        ));
    }
    let (u, s, v) = svd_of(m, false)?;
    if ordered && m.entries.iter().any(|e| !e.free_symbols().is_empty()) {
        return ordered_svd(m, (u, s, v));
    }
    Ok((u, s, v))
}

/// The largest number of real zeros of the discriminant at which the order of
/// the singular values is decided (`_MAX_CROSSINGS`).
const MAX_CROSSINGS: usize = 8;

/// `e` with each `Piecewise` replaced by the branch `choose` gives
/// (`_piecewise_branch`).
#[allow(clippy::mutable_key_type)]
fn piecewise_branch(e: &Basic, choose: &dyn Fn(&Basic) -> R) -> R {
    let mut e: Basic = e.clone();
    while let Some(node) = e.preorder().into_iter().find(|n| matches!(n.head(), Head::Piecewise)) {
        let chosen: Basic = choose(&node)?;
        let replaced: Basic = e.xreplace(&HashMap::from([(node, chosen)]));
        if !crate::core::expr::is_expr(&replaced) {
            return Err(not_done(format!("the branches of {}", e)));
        }
        e = replaced;
    }
    Ok(e)
}

/// The equations and inequations of a condition made of them with `And` and
/// `Or`; `refusal` is raised for any other condition (`_condition_atoms`).
fn condition_atoms(condition: &Basic, refusal: &PolyError) -> PolyResult<Vec<Basic>> {
    use crate::core::basic::RelOp;
    match condition.head() {
        Head::BooleanTrue | Head::BooleanFalse => Ok(Vec::new()),
        Head::Relational(RelOp::Eq | RelOp::Ne) => Ok(vec![condition.clone()]),
        Head::And | Head::Or => {
            let mut atoms: Vec<Basic> = Vec::new();
            for argument in condition.args() {
                atoms.extend(condition_atoms(argument, refusal)?);
            }
            Ok(atoms)
        }
        _ => Err(refusal.clone()),
    }
}

/// Whether a condition of [`condition_atoms`] holds off the zeros of its
/// equations (each equation false, each inequation true) (`_generic_holds`).
fn generic_holds(condition: &Basic, refusal: &PolyError) -> PolyResult<bool> {
    use crate::core::basic::RelOp;
    match condition.head() {
        Head::BooleanTrue | Head::Relational(RelOp::Ne) => Ok(true),
        Head::BooleanFalse | Head::Relational(RelOp::Eq) => Ok(false),
        Head::And | Head::Or => {
            // the value which decides: a false one of a conjunction, a true one of a disjunction
            let deciding: bool = matches!(condition.head(), Head::Or);
            for argument in condition.args() {
                if generic_holds(argument, refusal)? == deciding {
                    return Ok(deciding);
                }
            }
            Ok(!deciding)
        }
        _ => Err(refusal.clone()),
    }
}

/// The items `0, ..., count - 1` in increasing order of a comparison which may
/// be refused (a stable insertion).
fn sorted_indices(count: usize, compare: &dyn Fn(usize, usize) -> PolyResult<i32>) -> PolyResult<Vec<usize>> {
    let mut sorted: Vec<usize> = Vec::new();
    for k in 0..count {
        let mut position: usize = sorted.len();
        while position > 0 && compare(k, sorted[position - 1])? < 0 {
            position -= 1;
        }
        sorted.insert(position, k);
    }
    Ok(sorted)
}

/// `Fraction(str(e.evalf(30).as_real_imag()[0]))`: the real part rounded to 30
/// significant digits.
fn decimal_30(e: &Basic, refusal: &PolyError) -> PolyResult<Rat> {
    let value: Basic = crate::core::evalf::evalf(e, 30, &[])?;
    let (real, _) =
        crate::functions::elementary::complexes::as_real_imag(&value, true, None)?.ok_or_else(|| refusal.clone())?;
    match real.exact_value() {
        Some(exact) if real.is_float() => Ok(crate::integrals::recognize::decimal_digits(exact, 30).0),
        Some(exact) => Ok(exact.clone()),
        None => Err(crate::error::value_error(format!(
            "Invalid literal for Fraction: '{}'",
            real
        ))),
    }
}

/// The branch of a `Piecewise` at `a = value`, decided by certified signs; the
/// generic one (after the equations) for `None`.
fn branch_at(node: &Basic, a: &Basic, value: Option<&Basic>, refusal: &PolyError) -> R {
    for pair in node.args() {
        if !matches!(pair.head(), Head::ExprCondPair) {
            return Err(refusal.clone());
        }
        let (branch, condition) = (&pair.args()[0], &pair.args()[1]);
        let held: bool = match value {
            _ if matches!(condition.head(), Head::BooleanTrue) => true,
            None => generic_holds(condition, refusal)?,
            Some(value) => {
                holds_condition(&crate::core::subs::subs(condition, a, value)?)?.ok_or_else(|| refusal.clone())?
            }
        };
        if held {
            return Ok(branch.clone());
        }
    }
    Err(refusal.clone())
}

/// The value of the symbol `a` at the points of [`special_points`] of `1/e`.
///
/// [`special_points`]: crate::special_values::special_points
fn zeros_in(e: &Basic, a: &Basic) -> PolyResult<Vec<Basic>> {
    let found = crate::special_values::special_points(&d2(&int(1), e)?, std::slice::from_ref(a), &[], None)?;
    Ok(found
        .into_iter()
        .flatten()
        .filter(|(symbol, _)| symbol == a)
        .map(|(_, value)| value)
        .collect())
}

/// The points of the cases of the entries (`Eq(a, r)`, `Eq(a**2, 2)`), but those
/// where `m` is not defined.
fn points_of_the_cases(m: &ExprMatrix, found: &Triple, a: &Basic, refusal: &PolyError) -> PolyResult<Vec<Basic>> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let mut points: Vec<Basic> = Vec::new();
    for e in [&found.0, &found.1, &found.2].into_iter().flat_map(|x| &x.entries) {
        for node in e.preorder() {
            if !matches!(node.head(), Head::Piecewise) {
                continue;
            }
            for pair in node.args() {
                if !matches!(pair.head(), Head::ExprCondPair) {
                    return Err(refusal.clone());
                }
                for atom in condition_atoms(&pair.args()[1], refusal)? {
                    let (lhs, rhs) = (&atom.args()[0], &atom.args()[1]);
                    if !crate::core::expr::is_expr(lhs) || !crate::core::expr::is_expr(rhs) {
                        return Err(refusal.clone());
                    }
                    let zeros: Vec<Basic> = if lhs == a && rhs.free_symbols().is_empty() {
                        vec![rhs.clone()]
                    } else {
                        let difference: Basic = s2(lhs, rhs)?;
                        if polynomial_like(&difference, std::slice::from_ref(a), PolynomialKind::Polynomial)
                            != Some(true)
                        {
                            return Err(refusal.clone());
                        }
                        zeros_in(&difference, a)?
                    };
                    for zero in zeros {
                        if !points.contains(&zero) {
                            points.push(zero);
                        }
                    }
                }
            }
        }
    }
    let mut denominators: Vec<Basic> = Vec::new();
    for e in &m.entries {
        denominators.push(crate::core::expr::as_numer_denom(&normal(e)?)?.1);
    }
    let mut defined: Vec<Basic> = Vec::new();
    for p in points {
        let mut kept: bool = true;
        for d in &denominators {
            if number_sign(&crate::core::subs::subs(d, a, &p)?)? == Some(0) {
                kept = false;
                break;
            }
        }
        if kept {
            defined.push(p);
        }
    }
    Ok(defined)
}

/// The zeros, in increasing order, of the discriminant of the squarefree part
/// of the characteristic polynomial of `M^* M`, where two singular values may
/// cross.
fn crossings_of(m: &ExprMatrix, a: &Basic, refusal: &PolyError) -> PolyResult<Vec<Basic>> {
    use crate::polys::polytools::{degree, discriminant_expr, factor_list};
    // (a symbol whose name is not that of the symbol of M: the polynomial rings identify generators by name)
    let unknown: Basic = fresh_symbol(m);
    let characteristic: Basic = crate::matrices::linalg::charpoly(&gram(m)?, &unknown)?;
    let polynomial: Basic = crate::core::expr::as_numer_denom(&normal(&characteristic)?)?.0;
    if polynomial.has(&imaginary_unit()) {
        return Err(refusal.clone());
    }
    let mut squarefree: Basic = int(1);
    for (factor, _) in factor_list(&polynomial, &[unknown.clone(), a.clone()])?.1 {
        if factor.has(&unknown) {
            squarefree = m2(&squarefree, &factor)?;
        }
    }
    let mut crossings: Vec<Basic> = Vec::new();
    if degree(&squarefree, &unknown)? > 1 {
        let discriminant: Basic = discriminant_expr(&expand(&squarefree)?, std::slice::from_ref(&unknown))?;
        crossings = zeros_in(&discriminant, a)?;
    }
    if crossings.len() > MAX_CROSSINGS {
        return Err(refusal.clone());
    }
    let order: Vec<usize> = sorted_indices(crossings.len(), &|j, k| {
        number_sign(&s2(&crossings[j], &crossings[k])?)?.ok_or_else(|| refusal.clone())
    })?;
    Ok(order.into_iter().map(|k| crossings[k].clone()).collect())
}

/// A rational number in each interval between the `crossings`, off the points of
/// the cases.
fn interval_samples(crossings: &[Basic], points: &[Basic], refusal: &PolyError) -> PolyResult<Vec<Basic>> {
    let ratio = |p: i64, d: i64| -> Rat { q(p) / q(d) };
    let compare = |x: &Basic, y: &Basic| -> PolyResult<i32> { number_sign(&s2(x, y)?)?.ok_or_else(|| refusal.clone()) };
    let mut samples: Vec<Basic> = Vec::new();
    for k in 0..=crossings.len() {
        let low: Option<&Basic> = k.checked_sub(1).map(|i| &crossings[i]);
        let high: Option<&Basic> = crossings.get(k);
        let low_value: Option<Rat> = low.map(|e| decimal_30(e, refusal)).transpose()?;
        let high_value: Option<Rat> = high.map(|e| decimal_30(e, refusal)).transpose()?;
        let candidates: Vec<Rat> = match (low_value, high_value) {
            (None, None) => vec![ratio(1, 3), ratio(5, 7)],
            (None, Some(h)) => vec![&h - q(1), &h - ratio(3, 2)],
            (Some(l), None) => vec![&l + q(1), &l + ratio(3, 2)],
            (Some(l), Some(h)) => [3, 4, 2, 5].iter().map(|j| &l + (&h - &l) * ratio(*j, 7)).collect(),
        };
        let mut chosen: Option<Basic> = None;
        for c in candidates {
            let sample: Basic = number(c);
            if points.contains(&sample) {
                continue;
            }
            if let Some(low) = low {
                if compare(&sample, low)? <= 0 {
                    continue;
                }
            }
            if let Some(high) = high {
                if compare(&sample, high)? >= 0 {
                    continue;
                }
            }
            chosen = Some(sample);
            break;
        }
        samples.push(chosen.ok_or_else(|| refusal.clone())?);
    }
    Ok(samples)
}

/// The decomposition with the singular values in the given order.
fn permuted(found: &Triple, order: &[usize]) -> PolyResult<Triple> {
    let (x, d, y) = found;
    let size: usize = order.len();
    let columns = |matrix: &ExprMatrix| -> PolyResult<ExprMatrix> {
        let mut entries: Vec<Basic> = Vec::new();
        for i in 0..matrix.rows {
            entries.extend(order.iter().map(|j| matrix.at(i, *j).clone()));
        }
        ExprMatrix::new(matrix.rows, size, entries)
    };
    let mut diagonal: Vec<Basic> = Vec::new();
    for (i, k) in order.iter().enumerate() {
        diagonal.extend((0..size).map(|j| if i == j { d.at(*k, *k).clone() } else { int(0) }));
    }
    Ok((columns(x)?, ExprMatrix::new(size, size, diagonal)?, columns(y)?))
}

/// The decomposition with the singular values in decreasing order at every real
/// value of the symbol (see [`svd`], `ordered`) (`_ordered`).
fn ordered_svd(m: &ExprMatrix, found: Triple) -> PolyResult<Triple> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let refusal: PolyError = not_done(format!(
        "the order of the singular values of {} is not decided for all the values of its symbols",
        m.repr()
    ));
    let mut symbols: Vec<Basic> = Vec::new();
    for e in &m.entries {
        for v in e.free_symbols() {
            if v.is_symbol() && !symbols.contains(&v) {
                symbols.push(v);
            }
        }
    }
    let [a] = symbols.as_slice() else {
        return Err(refusal);
    };
    let size: usize = found.1.rows;
    if size < 2 {
        return Ok(found);
    }
    if !m
        .entries
        .iter()
        .all(|e| polynomial_like(e, std::slice::from_ref(a), PolynomialKind::Rational) == Some(true))
    {
        return Err(refusal);
    }
    let points: Vec<Basic> = points_of_the_cases(m, &found, a, &refusal)?;
    let resolved_at = |value: Option<&Basic>| -> PolyResult<Triple> {
        let resolved = |x: &ExprMatrix| -> PolyResult<ExprMatrix> {
            x.applyfunc(&|e| piecewise_branch(e, &|node| branch_at(node, a, value, &refusal)))
        };
        Ok((resolved(&found.0)?, resolved(&found.1)?, resolved(&found.2)?))
    };
    let permutation = |diagonal: &ExprMatrix, value: &Basic| -> PolyResult<Vec<usize>> {
        let values: Vec<Basic> = (0..size)
            .map(|j| crate::core::subs::subs(diagonal.at(j, j), a, value))
            .collect::<PolyResult<_>>()?;
        sorted_indices(size, &|j, k| {
            number_sign(&s2(&values[k], &values[j])?)?.ok_or_else(|| refusal.clone())
        })
    };
    let crossings: Vec<Basic> = crossings_of(m, a, &refusal)?;
    let samples: Vec<Basic> = interval_samples(&crossings, &points, &refusal)?;
    let generic: Triple = resolved_at(None)?;
    let orders: Vec<Vec<usize>> = samples
        .iter()
        .map(|sample| permutation(&generic.1, sample))
        .collect::<PolyResult<_>>()?;
    let at_points: Vec<Triple> = points
        .iter()
        .map(|value| resolved_at(Some(value)))
        .collect::<PolyResult<_>>()?;
    let point_orders: Vec<Vec<usize>> = points
        .iter()
        .zip(&at_points)
        .map(|(value, there)| permutation(&there.1, value))
        .collect::<PolyResult<_>>()?;
    let identity: Vec<usize> = (0..size).collect();
    if orders.iter().chain(&point_orders).all(|order| *order == identity) {
        return Ok(found);
    }
    let mut cases: Vec<(Basic, Triple)> = Vec::new();
    for ((value, there), order) in points.iter().zip(&at_points).zip(&point_orders) {
        cases.push((crate::core::relational::eq(a, value)?, permuted(there, order)?));
    }
    // the intervals, those of the same order joined: a <= r for each crossing where the order changes
    for (k, order) in orders.iter().enumerate() {
        if orders.get(k + 1) == Some(order) {
            continue;
        }
        let condition: Basic = match crossings.get(k) {
            None => crate::core::logic::true_(),
            Some(crossing) => crate::core::relational::le(a, crossing)?,
        };
        cases.push((condition, permuted(&generic, order)?));
    }
    let part = |pick: &dyn Fn(&Triple) -> ExprMatrix| -> PolyResult<ExprMatrix> {
        let chosen: Vec<(Basic, ExprMatrix)> = cases.iter().map(|(c, t)| (c.clone(), pick(t))).collect();
        by_cases(&chosen)
    };
    Ok((
        part(&|t| t.0.clone())?,
        part(&|t| t.1.clone())?,
        part(&|t| t.2.clone())?,
    ))
}

/// Whether `e` is `a + b*I` with rational numbers (`_is_gaussian`).
fn is_gaussian(e: &Basic) -> PolyResult<bool> {
    if !e.free_symbols().is_empty() {
        return Ok(false);
    }
    match crate::functions::elementary::complexes::as_real_imag(e, true, None)? {
        Some((re, im)) => Ok(re.is_rational_class() && im.is_rational_class()),
        None => Ok(false),
    }
}

/// The decomposition of a matrix without floats (`_svd`).
fn svd_of(m: &ExprMatrix, numerical: bool) -> PolyResult<Triple> {
    let pairs: Vec<(Basic, ExprMatrix)> = if m.entries.iter().all(|e| e.is_rational_class()) {
        singular_vectors(&RationalEntries::new(), &gram(m)?, numerical)?
    } else if m
        .entries
        .iter()
        .map(is_gaussian)
        .collect::<PolyResult<Vec<bool>>>()?
        .iter()
        .all(|g| *g)
    {
        // the eigenvectors of the Hermitian matrix M^* M over QQ(I)[t]/(f): its characteristic polynomial
        // has rational coefficients and real roots, and a factor irreducible over QQ is irreducible over QQ(I)
        let unit: Basic = Basic::atom(crate::core::basic::Head::ImaginaryUnit);
        let Some(lift) = crate::matrices::linalg::complex_lift(&[unit])? else {
            return Err(PolyError::NotImplemented(format!(
                "the singular value decomposition of {}",
                m.repr()
            )));
        };
        singular_vectors(
            &crate::matrices::eigen::GaussianEntries::new(lift),
            &gram(m)?,
            numerical,
        )?
    } else if m.entries.iter().any(|e| !e.free_symbols().is_empty()) {
        return symbolic_svd(m);
    } else {
        return real_field_svd_of(m);
    };
    let mut keyed: Vec<(f64, (Basic, ExprMatrix))> = pairs
        .into_iter()
        .map(|p| Ok((size(&p.0)?, p)))
        .collect::<PolyResult<_>>()?;
    keyed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let pairs: Vec<(Basic, ExprMatrix)> = keyed.into_iter().map(|(_, p)| p).collect();
    let r: usize = pairs.len();
    let sigma: Vec<Basic> = pairs.iter().map(|(v, _)| sqrt(v)).collect::<PolyResult<_>>()?;
    let left: Vec<ExprMatrix> = pairs
        .iter()
        .zip(sigma.iter())
        .map(|((_, v), s)| m.matmul(v)?.div(s))
        .collect::<PolyResult<_>>()?;
    let mut u: Vec<Basic> = Vec::new();
    for i in 0..m.rows {
        for l in &left {
            u.push(l.at(i, 0).clone());
        }
    }
    let mut v: Vec<Basic> = Vec::new();
    for i in 0..m.cols {
        for p in &pairs {
            v.push(p.1.at(i, 0).clone());
        }
    }
    let s: Vec<Basic> = (0..r * r)
        .map(|k| if k / r == k % r { sigma[k / r].clone() } else { int(0) })
        .collect();
    Ok((
        ExprMatrix::new(m.rows, r, u)?,
        ExprMatrix::new(r, r, s)?,
        ExprMatrix::new(m.cols, r, v)?,
    ))
}

/// Whether the error is a `NotImplementedError` of the Python code, not a
/// gap of the Rust port.
fn is_refusal(error: &PolyError) -> bool {
    matches!(error, PolyError::NotImplemented(message) if !message.starts_with("not ported"))
}

/// The compact decomposition of a matrix of algebraic numbers: built from
/// rational numbers and `I` by sums, products, integer powers, principal
/// radicals (nested ones too) and roots of polynomials (`CRootOf`,
/// `IndexedRoot`). They are written over one real number field and `I`
/// ([`number_field_matrix`]: the field of the real numbers and of the real and
/// imaginary parts of the others, with a primitive element) and the matrix is
/// decomposed there ([`real_field_svd`]), its numbers written as combinations
/// of products of the numbers which generate the field. Numbers which are not
/// algebraic: [`transcendental_svd`]. Within the time limit of the settings
/// (`_real_field_svd`).
fn real_field_svd_of(m: &ExprMatrix) -> PolyResult<Triple> {
    let refusal = || {
        not_done(
            "the singular value decomposition of a matrix whose entries are not rational numbers, rational numbers and I, algebraic numbers (radicals, CRootOf, IndexedRoot), or expressions with symbols"
                .to_string(),
        )
    };
    let found = match number_field_matrix(m) {
        Err(error) if is_refusal(&error) => return Err(refusal()),
        other => other?,
    };
    let timeout: Option<f64> = crate::settings::settings().timeout;
    // within the time limit of the settings: the factorisations over a field of a high degree take long, and so do
    // the cases of a matrix of several numbers which are not algebraic
    let decomposition: Option<Triple> = crate::timeout::within_time_limit(timeout, || match &found {
        // numbers which are not algebraic (pi, E)
        None => transcendental_svd(m),
        Some((matrix, field)) => match real_field_svd(matrix, field, None) {
            Ok(mut triples) => Ok(triples.remove(0)),
            Err(error) if is_refusal(&error) => Err(refusal()),
            Err(error) => Err(error),
        },
    })?;
    decomposition.ok_or_else(|| {
        not_done(format!(
            "the singular value decomposition of {} was not found within the time limit of the settings ({} seconds)",
            m.repr(),
            match timeout {
                Some(t) => format!("{:?}", t),
                None => "None".to_string(),
            }
        ))
    })
}

/// The sign of a real number, proved: 0 for a number which is zero once
/// expanded or proved zero (an algebraic number by its minimal polynomial),
/// the certified sign of its value otherwise
/// ([`crate::assumptions::analysis::certified_sign`], interval arithmetic);
/// `None` when neither decides (`_number_sign`).
fn number_sign(e: &Basic) -> PolyResult<Option<i32>> {
    let expanded: Basic = expand(e)?;
    if expanded == int(0) || crate::numeric::proved_zero(&expanded) {
        return Ok(Some(0));
    }
    crate::assumptions::analysis::certified_sign(&expanded)
}

/// Whether a condition between numbers holds (equations and inequations, with
/// `And` and `Or`), decided by [`number_sign`]; `None` when it is not decided
/// (`_holds`).
fn holds_condition(condition: &Basic) -> PolyResult<Option<bool>> {
    use crate::core::basic::RelOp;
    match condition.head() {
        Head::BooleanTrue => Ok(Some(true)),
        Head::BooleanFalse => Ok(Some(false)),
        Head::Relational(op @ (RelOp::Eq | RelOp::Ne)) => {
            let (lhs, rhs) = (&condition.args()[0], &condition.args()[1]);
            if !crate::core::expr::is_expr(lhs) || !crate::core::expr::is_expr(rhs) {
                return Ok(None);
            }
            Ok(number_sign(&s2(lhs, rhs)?)?.map(|sign| (sign == 0) == matches!(op, RelOp::Eq)))
        }
        Head::And | Head::Or => {
            let values: Vec<Option<bool>> = condition
                .args()
                .iter()
                .map(holds_condition)
                .collect::<PolyResult<_>>()?;
            // the value which decides: a false one of a conjunction, a true one of a disjunction
            let deciding: bool = matches!(condition.head(), Head::Or);
            Ok(if values.contains(&Some(deciding)) {
                Some(deciding)
            } else if values.contains(&None) {
                None
            } else {
                Some(!deciding)
            })
        }
        _ => Ok(None),
    }
}

/// A number without its cases: the first one whose condition holds
/// ([`holds_condition`]); `None` when one is not decided (`_resolved`).
#[allow(clippy::mutable_key_type)]
fn resolved(e: &Basic) -> PolyResult<Option<Basic>> {
    let mut e: Basic = e.clone();
    loop {
        let Some(cases) = e
            .preorder()
            .into_iter()
            .find(|node| matches!(node.head(), Head::Piecewise))
        else {
            return Ok(Some(e));
        };
        let mut chosen: Option<Basic> = None;
        for pair in cases.args() {
            if !matches!(pair.head(), Head::ExprCondPair) {
                return Ok(None);
            }
            match holds_condition(&pair.args()[1])? {
                None => return Ok(None),
                Some(true) => {
                    chosen = Some(pair.args()[0].clone());
                    break;
                }
                Some(false) => {}
            }
        }
        let Some(chosen) = chosen else {
            return Ok(None);
        };
        let rule: HashMap<Basic, Basic> = HashMap::from([(cases, chosen)]);
        e = e.xreplace(&rule);
        if crate::core::logic::is_boolean(&e) {
            return Ok(None);
        }
    }
}

/// The compact decomposition of a matrix of numbers which are not all
/// algebraic (`pi`, `E`, `cos(1)`, `log(2)`): each of them is a new real
/// symbol ([`kernel_svd`]), the decomposition of that matrix holds at all the
/// real values of its symbols, and so at those which the numbers are. Its
/// cases are then decided at the numbers ([`holds_condition`]: a difference
/// which is not zero by a certified sign, a zero by the minimal polynomial of
/// an algebraic number), the singular values are put in decreasing order (their
/// differences decided the same way) and those which are zero dropped.
/// `NotImplemented` when one of these is not decided (`_transcendental_svd`).
fn transcendental_svd(m: &ExprMatrix) -> PolyResult<Triple> {
    let refusal = || {
        not_done(format!(
            "the singular value decomposition of {}: the cases of the decomposition with the numbers as symbols are not decided at the numbers",
            m.repr()
        ))
    };
    let split: ExprMatrix = split_exponentials(m)?;
    if split != *m {
        return svd_of(&split, false);
    }
    if let Some(cleared) = without_denominators(m, true)? {
        return Ok(cleared);
    }
    let (u, s, v) = kernel_svd(m, crate::matrices::linalg::rank(m)?)?;
    let mut matrices: Vec<ExprMatrix> = Vec::new();
    for x in [&u, &s, &v] {
        let mut entries: Vec<Basic> = Vec::new();
        for e in &x.entries {
            entries.push(resolved(e)?.ok_or_else(refusal)?);
        }
        matrices.push(ExprMatrix::new(x.rows, x.cols, entries)?);
    }
    let (u, s, v) = (&matrices[0], &matrices[1], &matrices[2]);
    let values: Vec<Basic> = (0..s.rows).map(|i| s.at(i, i).clone()).collect();
    let mut signs: Vec<i32> = Vec::new();
    for value in &values {
        match number_sign(value)? {
            Some(sign) if sign >= 0 => signs.push(sign),
            _ => return Err(refusal()),
        }
    }
    // the rank with the numbers as symbols may be larger than that at the numbers: the zeros are dropped; the others
    // in decreasing order (a stable insertion, whose comparisons may be refused)
    let mut kept: Vec<usize> = Vec::new();
    for k in (0..values.len()).filter(|k| signs[*k] != 0) {
        let mut position: usize = kept.len();
        while position > 0 {
            let difference: i32 = number_sign(&s2(&values[k], &values[kept[position - 1]])?)?.ok_or_else(refusal)?;
            if difference <= 0 {
                break;
            }
            position -= 1;
        }
        kept.insert(position, k);
    }
    let size: usize = kept.len();
    let chosen_columns = |x: &ExprMatrix| -> PolyResult<ExprMatrix> {
        let mut entries: Vec<Basic> = Vec::new();
        for i in 0..x.rows {
            entries.extend(kept.iter().map(|k| x.at(i, *k).clone()));
        }
        ExprMatrix::new(x.rows, size, entries)
    };
    let mut diagonal: Vec<Basic> = Vec::new();
    for i in &kept {
        diagonal.extend(kept.iter().map(|j| if i == j { values[*j].clone() } else { int(0) }));
    }
    Ok((
        chosen_columns(u)?,
        ExprMatrix::new(size, size, diagonal)?,
        chosen_columns(v)?,
    ))
}

// -- matrices with symbols

type Triple = (ExprMatrix, ExprMatrix, ExprMatrix);

fn not_done(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}

/// The symbols of `e` whose realness is unknown, as real dummies.
#[allow(clippy::mutable_key_type)]
fn real_dummies(e: &Basic) -> std::collections::HashMap<Basic, Basic> {
    use crate::core::assumptions::Predicate;
    use crate::core::basic::Head;
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for s in e.free_symbols() {
        if let Head::Symbol(d) | Head::Dummy(d, _) = s.head() {
            if crate::core::expr::is(&s, Predicate::real).is_none() {
                rule.insert(
                    s.clone(),
                    crate::core::symbol::Dummy::new(&d.name, &[(Predicate::real, true)]).0,
                );
            }
        }
    }
    rule
}

/// Whether the relation holds for all real values of its symbols within
/// their assumptions, by `ask` within the time limit (`_decided`).
fn decided(question: &Basic) -> PolyResult<bool> {
    let asked: Basic = question.xreplace(&real_dummies(question));
    let timeout: Option<f64> = crate::settings::settings().timeout;
    let found = crate::timeout::attempt_within(timeout, || crate::assumptions::ask::ask(&asked, &[], None))?;
    Ok(found == Some(Some(true)))
}

/// Whether `e` is known not to vanish for real values of its symbols
/// within their assumptions: by the core, then by `ask` (`_nonzero`).
fn nonzero(e: &Basic) -> PolyResult<bool> {
    nonzero_within(e, None)
}

/// [`nonzero`] within `seconds` when they are given and less than the
/// time limit of the settings.
fn nonzero_within(e: &Basic, seconds: Option<f64>) -> PolyResult<bool> {
    use crate::core::assumptions::Predicate;
    if let Some(z) = crate::core::expr::is(e, Predicate::zero) {
        return Ok(!z);
    }
    let question: Basic = crate::core::relational::ne(&e.xreplace(&real_dummies(e)), &int(0))?;
    let timeout: Option<f64> = crate::settings::settings().timeout;
    let limit: Option<f64> = match (seconds, timeout) {
        (None, _) => timeout,
        (Some(s), Some(t)) if t < s => timeout,
        (Some(s), _) => Some(s),
    };
    let found = crate::timeout::attempt_within(limit, || crate::assumptions::ask::ask(&question, &[], None))?;
    Ok(found == Some(Some(true)))
}

/// The condition under which all the entries vanish: `None` when one of
/// them is known not to, the conjunction of the equations `e = 0` of the
/// others which are not zero identically otherwise (`_vanishing`).
fn vanishing(entries: &[Basic]) -> PolyResult<Option<Basic>> {
    let zero: Basic = int(0);
    for e in entries {
        if *e != zero && nonzero(e)? {
            return Ok(None);
        }
    }
    // without the numerical factors, and without the products which have another entry as a factor
    let mut cores: Vec<Basic> = Vec::new();
    for e in entries {
        if *e == zero {
            continue;
        }
        let kept: Vec<Basic> = crate::core::expr::factors_of(e)
            .into_iter()
            .filter(|f| !f.free_symbols().is_empty())
            .collect();
        let core: Basic = crate::core::mul::mul(&kept)?;
        if !cores.contains(&core) {
            cores.push(core);
        }
    }
    let mut equations: Vec<Basic> = Vec::new();
    for c in &cores {
        let factors: Vec<Basic> = crate::core::expr::factors_of(c);
        if cores.iter().any(|other| other != c && factors.contains(other)) {
            continue;
        }
        equations.push(crate::core::relational::eq(c, &zero)?);
    }
    Ok(Some(crate::core::logic::and_(&equations)))
}

/// The matrix which is the first one whose condition holds, entry by
/// entry: a `Piecewise` where the entries differ (`_by_cases`).
fn by_cases(cases: &[(Basic, ExprMatrix)]) -> PolyResult<ExprMatrix> {
    let last: &ExprMatrix = &cases[cases.len() - 1].1;
    let mut entries: Vec<Basic> = Vec::new();
    for i in 0..last.rows {
        for j in 0..last.cols {
            let values: Vec<&Basic> = cases.iter().map(|(_, m)| m.at(i, j)).collect();
            if values.iter().all(|v| *v == values[0]) {
                entries.push(values[0].clone());
            } else {
                let pairs: Vec<(Basic, Basic)> = cases.iter().map(|(c, m)| (m.at(i, j).clone(), c.clone())).collect();
                entries.push(crate::functions::elementary::piecewise::piecewise(&pairs)?);
            }
        }
    }
    ExprMatrix::new(last.rows, last.cols, entries)
}

fn unit(size: usize, index: usize) -> ExprMatrix {
    ExprMatrix::column((0..size).map(|i| int(if i == index { 1 } else { 0 })).collect())
}

/// A vector of the plane with the length of `u` and orthogonal to it for
/// the Hermitian product: `(conjugate(u_2), -conjugate(u_1))` (`_perpendicular`).
fn perpendicular(u: &ExprMatrix) -> PolyResult<ExprMatrix> {
    let star: ExprMatrix = crate::matrices::linalg::conjugate_transpose(u)?;
    Ok(ExprMatrix::column(vec![
        star.at(0, 1).clone(),
        crate::core::mul::neg(star.at(0, 0))?,
    ]))
}

fn normal(e: &Basic) -> R {
    crate::matrices::linalg::normal(e)
}

fn factored(e: &Basic) -> R {
    crate::polys::polytools::factor(e, &[], false, true)
}

/// The decomposition of a matrix with symbols, taken to be real: of
/// generic rank 1, or with two rows or two columns, in the shape of the
/// generic rank; where the rank is lower at isolated values of the symbols
/// the columns of `U` and `V` are completed as cases (`_symbolic_svd`).
fn symbolic_svd(m: &ExprMatrix) -> PolyResult<Triple> {
    if m.cols > m.rows {
        let (v, s, u) = symbolic_svd(&crate::matrices::linalg::conjugate_transpose(m)?)?;
        return Ok((u, s, v));
    }
    let split: ExprMatrix = split_exponentials(m)?;
    if split != *m {
        return symbolic_svd(&split);
    }
    if let Some(unknown) = not_real(m)? {
        // the formulas below take the conjugate of a symbol to be itself: 1/sqrt(x) at x < 0 was wrong
        return Err(not_done(format!(
            "{} with rational coefficients and I of the symbols (taken to be real) and of expressions which are real at all their real values: {} is not known to be real",
            NOT_RATIONAL, unknown
        )));
    }
    if let Some(cleared) = without_denominators(m, false)? {
        return Ok(cleared);
    }
    let generic: usize = crate::matrices::linalg::rank(m)?;
    if generic == 1 {
        return rank_one_svd(m);
    }
    if generic == 2 && m.cols == 2 {
        return match two_column_svd(m) {
            Err(error) if is_refusal(&error) => {
                // the cases which the formulas of two columns do not write: by the general method, where it applies
                match kernel_svd(m, generic) {
                    Err(other) if is_not_polynomial(&other) => Err(error),
                    found => found,
                }
            }
            found => found,
        };
    }
    kernel_svd(m, generic)
}

/// The matrix with each `exp(u + I*v)` written `exp(u)*(cos(v) + I*sin(v))`
/// (`u` and `v` without `I`): for real symbols `cos(v)` and `sin(v)` are real,
/// and the entries are polynomials in real expressions and `I`
/// ([`kernel_svd`]) (`_split_exponentials`).
#[allow(clippy::mutable_key_type)]
fn split_exponentials(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    use crate::functions::elementary::exponential::exp;
    use crate::functions::elementary::trigonometric::{cos, sin};
    let unit: Basic = imaginary_unit();
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for e in &m.entries {
        for node in e.preorder() {
            if !node.is_function(crate::core::basic::Function::Exp)
                || rule.contains_key(&node)
                || !node.args()[0].has(&unit)
            {
                continue;
            }
            let (imaginary, real): (Vec<Basic>, Vec<Basic>) = crate::core::expr::terms_of(&expand(&node.args()[0])?)
                .into_iter()
                .partition(|term| term.has(&unit));
            let v: Basic = expand(&m2(
                &crate::core::mul::neg(&unit)?,
                &crate::core::add::add(&imaginary)?,
            )?)?;
            if v.has(&unit) {
                continue;
            }
            let circle: Basic = a2(&cos(&v)?, &m2(&unit, &sin(&v)?)?)?;
            let value: Basic = m2(&exp(&crate::core::add::add(&real)?)?, &circle)?;
            rule.insert(node, value);
        }
    }
    if rule.is_empty() {
        return Ok(m.clone());
    }
    let mut entries: Vec<Basic> = Vec::new();
    for e in &m.entries {
        let replaced: Basic = e.xreplace(&rule);
        if crate::core::logic::is_boolean(&replaced) {
            return Ok(m.clone());
        }
        entries.push(expand(&replaced)?);
    }
    ExprMatrix::new(m.rows, m.cols, entries)
}

/// The numerator and the denominator of an entry in normal form, written over
/// one denominator.
fn fraction_parts(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(&together(&normal(e)?)?)
}

fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}

/// An expression in the entries (a kernel of their numerators or
/// denominators, [`kernels`]) which is not known to be real at all the real
/// values of the symbols (`sqrt(x)`, `log(x)`), or `None` (`_not_real`).
#[allow(clippy::mutable_key_type)]
fn not_real(m: &ExprMatrix) -> PolyResult<Option<Basic>> {
    let mut real: HashMap<Basic, Basic> = HashMap::new();
    for e in &m.entries {
        real.extend(real_dummies(e));
    }
    for e in &m.entries {
        let (numerator, denominator) = fraction_parts(e)?;
        for part in [numerator, denominator] {
            let mut found: Vec<Basic> = Vec::new();
            kernels(&expand(&part)?, &mut found);
            for kernel in found {
                let seen: Basic = kernel.xreplace(&real);
                if crate::core::logic::is_boolean(&seen)
                    || holds(&seen, crate::core::assumptions::Predicate::real) != Some(true)
                {
                    return Ok(Some(kernel));
                }
            }
        }
    }
    Ok(None)
}

/// Whether `e` is a polynomial in symbols with rational coefficients
/// (`_rational_polynomial`).
fn rational_polynomial(e: &Basic) -> bool {
    if e.is_rational_class() || e.is_symbol() {
        return true;
    }
    if e.is_add() || e.is_mul() {
        return e.args().iter().all(rational_polynomial);
    }
    e.is_pow()
        && e.args()[1].is_integer_value()
        && e.args()[1].as_rational().is_some_and(|r| *r > Rat::ZERO)
        && rational_polynomial(&e.args()[0])
}

/// The decomposition of a matrix with denominators which have symbols, from
/// that of `N = d*M` with `d` the least common multiple of the denominators of
/// its entries: `M = (sign(d)*U) * (S/|d|) * V^*` wherever `M` is defined (`d`
/// is real, and the sign is written `d/sqrt(d**2)` unless it is known for all
/// the values of the symbols). `None` when the denominators are numbers. With
/// `numbers`, for a matrix of numbers ([`transcendental_svd`]): the
/// denominators which are not rational numbers are cleared, `None` when there
/// are none or the sign of `d` is not certified (`_without_denominators`).
fn without_denominators(m: &ExprMatrix, numbers: bool) -> PolyResult<Option<Triple>> {
    let cleared = |denominator: &Basic| -> bool {
        if numbers {
            !denominator.is_rational_class()
        } else {
            !denominator.free_symbols().is_empty()
        }
    };
    let mut parts: Vec<(Basic, Basic)> = m.entries.iter().map(fraction_parts).collect::<PolyResult<_>>()?;
    if numbers {
        // a denominator p + I*q of real numbers (1 + I*pi): the numerator times p - I*q over p**2 + q**2
        for part in &mut parts {
            match real_denominator(&part.0, &part.1)? {
                Some(found) => *part = found,
                None => return Ok(None),
            }
        }
    }
    let mut denominators = parts.iter().map(|(_, denominator)| denominator).filter(|d| cleared(d));
    let Some(first) = denominators.next() else {
        return Ok(None);
    };
    let mut d: Basic = first.clone();
    for other in denominators {
        d = crate::polys::polytools::lcm_expr(&d, other, &[])?;
    }
    // d must be real: a polynomial with rational coefficients in the symbols (taken to be real), or a number of
    // certified sign (below); not 1/(a + I), 1/sqrt(x)
    if d.has(&imaginary_unit()) || (!numbers && !rational_polynomial(&d)) {
        return Ok(None);
    }
    let mut entries: Vec<Basic> = Vec::new();
    for (numerator, denominator) in &parts {
        let entry: Basic = together(&normal(&d2(&m2(numerator, &d)?, denominator)?)?)?;
        if cleared(&crate::core::expr::as_numer_denom(&entry)?.1) {
            return Ok(None);
        }
        entries.push(expand(&entry)?);
    }
    let n: ExprMatrix = ExprMatrix::new(m.rows, m.cols, entries)?;
    let minus_d: Basic = crate::core::mul::neg(&d)?;
    let (u, s, v): Triple;
    let size: Basic;
    let sign: Basic;
    if numbers {
        let positive: bool = match number_sign(&d)? {
            None | Some(0) => return Ok(None),
            Some(found) => found > 0,
        };
        (u, s, v) = transcendental_svd(&n)?;
        size = if positive { d } else { minus_d };
        sign = int(if positive { 1 } else { -1 });
    } else {
        (u, s, v) = symbolic_svd(&n)?;
        if decided(&crate::core::relational::gt(&d, &int(0))?)? {
            size = d;
            sign = int(1);
        } else if decided(&crate::core::relational::gt(&minus_d, &int(0))?)? {
            size = minus_d;
            sign = int(-1);
        } else {
            size = sqrt(&expand(&crate::core::power::pow(&d, &int(2))?)?)?;
            sign = d2(&d, &size)?;
        }
    }
    let scaled = |e: &Basic, factor: &Basic| -> R {
        let product: Basic = m2(e, factor)?;
        if e.preorder().iter().any(|node| matches!(node.head(), Head::Piecewise)) {
            return Ok(product);
        }
        together(&normal(&product)?)
    };
    let u: ExprMatrix = if sign == int(1) {
        u
    } else {
        u.applyfunc(&|e| scaled(e, &sign))?
    };
    let inverse: Basic = d2(&int(1), &size)?;
    Ok(Some((u, s.applyfunc(&|e| scaled(e, &inverse))?, v)))
}

/// `numerator/denominator` with a real denominator: for a denominator `p + I*q`
/// of numbers with `p` and `q` known to be real, `numerator*(p - I*q)` over
/// `p**2 + q**2`; unchanged without `I`; `None` when the parts are not known to
/// be real (`_real_denominator`).
fn real_denominator(numerator: &Basic, denominator: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    use crate::core::add::add;
    use crate::core::assumptions::Predicate;
    use crate::core::mul::{mul, neg};
    let unit: Basic = imaginary_unit();
    if !denominator.has(&unit) {
        return Ok(Some((numerator.clone(), denominator.clone())));
    }
    let (imaginary, real): (Vec<Basic>, Vec<Basic>) = crate::core::expr::terms_of(&expand(denominator)?)
        .into_iter()
        .partition(|term| term.has(&unit));
    let p: Basic = add(&real)?;
    let q: Basic = expand(&mul(&[neg(&unit)?, add(&imaginary)?])?)?;
    let is_real = |e: &Basic| -> bool { crate::core::expr::is(e, Predicate::real) == Some(true) };
    if !p.free_symbols().is_empty() || !q.free_symbols().is_empty() || q.has(&unit) || !is_real(&p) || !is_real(&q) {
        return Ok(None);
    }
    let conjugate: Basic = s2(&p, &m2(&unit, &q)?)?;
    let squares: Basic = a2(&m2(&p, &p)?, &m2(&q, &q)?)?;
    Ok(Some((expand(&m2(numerator, &conjugate)?)?, expand(&squares)?)))
}

/// Collects the largest subexpressions of an expanded entry which are not
/// made of rational numbers, `I` and symbols by sums, products and powers
/// with a positive integer as exponent (`_kernels`).
fn kernels(e: &Basic, found: &mut Vec<Basic>) {
    use crate::core::basic::Head;
    if crate::core::logic::is_boolean(e)
        || e.is_rational_class()
        || e.is_symbol()
        || matches!(e.head(), Head::ImaginaryUnit)
    {
        return;
    }
    let positive_power: bool =
        e.is_pow() && e.args()[1].is_integer_value() && e.args()[1].as_rational().is_some_and(|r| *r > Rat::ZERO);
    if e.is_add() || e.is_mul() {
        for arg in e.args() {
            kernels(arg, found);
        }
    } else if positive_power {
        kernels(&e.args()[0], found);
    } else if !found.contains(e) {
        found.push(e.clone());
    }
}

/// The general method ([`general_svd`]), also for entries which are
/// polynomials in the symbols and in other expressions (`exp(x)`,
/// `sin(x)`, `sqrt(2)`) which are real at all the real values of the
/// symbols: each of them is replaced by a new real symbol, of the sign
/// which is known of it, and the decomposition of that matrix holds at all
/// the real values of its symbols, among which are those which the
/// expressions take. The relations between them (`sin(x)**2 + cos(x)**2 =
/// 1`) are not used: nothing depends on them, but for cases which do not
/// happen and for a shape which may be larger than the generic rank. The
/// refusal of [`polynomial_matrix`] for an expression which is not known to
/// be real (`sqrt(x)`, `exp(I*x)`, `1/x`) (`_kernel_svd`).
#[allow(clippy::mutable_key_type)]
fn kernel_svd(m: &ExprMatrix, size: usize) -> PolyResult<Triple> {
    use crate::core::assumptions::Predicate;
    use crate::core::symbol::Dummy;
    let error: PolyError = match general_svd(m, size, &mut Cache::default(), None) {
        Err(error) if is_not_polynomial(&error) => error,
        found => return found,
    };
    let mut found: Vec<Basic> = Vec::new();
    let entries: Vec<Basic> = m.entries.iter().map(expand).collect::<PolyResult<_>>()?;
    for e in &entries {
        kernels(e, &mut found);
    }
    let mut real: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    for e in &entries {
        real.extend(real_dummies(e));
    }
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    let mut back: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    let mut stands: Vec<Basic> = Vec::new();
    for (index, kernel) in found.iter().enumerate() {
        let seen: Basic = kernel.xreplace(&real);
        if crate::core::logic::is_boolean(&seen) || holds(&seen, Predicate::real) != Some(true) {
            return Err(error);
        }
        let name: String = format!("kernel{}", index);
        let assumptions: Vec<(Predicate, bool)> = if holds(&seen, Predicate::positive) == Some(true) {
            vec![(Predicate::positive, true)]
        } else if holds(&seen, Predicate::negative) == Some(true) {
            vec![(Predicate::negative, true)]
        } else if holds(&seen, Predicate::nonnegative) == Some(true) {
            vec![(Predicate::nonnegative, true)]
        } else if holds(&seen, Predicate::nonpositive) == Some(true) {
            vec![(Predicate::nonpositive, true)]
        } else if holds(&seen, Predicate::zero) == Some(false) {
            vec![(Predicate::real, true), (Predicate::nonzero, true)]
        } else {
            vec![(Predicate::real, true)]
        };
        let stand: Basic = Dummy::new(&name, &assumptions).0;
        rule.insert(kernel.clone(), stand.clone());
        back.insert(stand.clone(), kernel.clone());
        stands.push(stand);
    }
    if rule.is_empty() {
        return Err(error);
    }
    let mut replaced: Vec<Basic> = Vec::new();
    for e in &entries {
        let written: Basic = e.xreplace(&rule);
        if crate::core::logic::is_boolean(&written) {
            return Err(error);
        }
        replaced.push(written);
    }
    let standing: ExprMatrix = ExprMatrix::new(m.rows, m.cols, replaced)?;
    let generic: usize = crate::matrices::linalg::rank(&standing)?;
    let (u, s, v) = general_svd(&standing, size.max(generic), &mut Cache::default(), None)?;
    let mut restored: Vec<ExprMatrix> = Vec::new();
    for x in [&u, &s, &v] {
        let mut values: Vec<Basic> = Vec::new();
        for e in &x.entries {
            let value: Basic = e.xreplace(&back);
            if crate::core::logic::is_boolean(&value) || stands.iter().any(|stand| value.free_symbols().contains(stand))
            {
                return Err(error);
            }
            values.push(value);
        }
        restored.push(ExprMatrix::new(x.rows, x.cols, values)?);
    }
    let v: ExprMatrix = restored.pop().expect("V");
    let s: ExprMatrix = restored.pop().expect("S");
    let u: ExprMatrix = restored.pop().expect("U");
    Ok((u, s, v))
}

/// `M = x*y^*` of generic rank 1: `V = r^*/|r|` for a row `r` which is not
/// zero, the Frobenius norm and `U = M*V/sigma`; where the row vanishes
/// the next one takes its place, where all do `U` and `V` are unit
/// vectors (`_rank_one_svd`).
fn rank_one_svd(m: &ExprMatrix) -> PolyResult<Triple> {
    let g: ExprMatrix = gram(m)?;
    let diagonal: Vec<Basic> = (0..g.rows).map(|j| g.at(j, j).clone()).collect();
    let sigma: Basic = sqrt(&factored(&normal(&crate::core::add::add(&diagonal)?)?)?)?;
    let mut found: Vec<(Basic, ExprMatrix, ExprMatrix)> = Vec::new();
    let mut so_far: Basic = crate::core::logic::true_();
    let mut complete: bool = false;
    let zero: Basic = int(0);
    for i in 0..m.rows {
        let entries: Vec<Basic> = (0..m.cols).map(|j| m.at(i, j).clone()).collect();
        if entries.iter().all(|e| *e == zero) {
            continue;
        }
        let row: ExprMatrix = ExprMatrix::new(1, m.cols, entries.clone())?;
        let star: ExprMatrix = crate::matrices::linalg::conjugate_transpose(&row)?;
        let length: Basic = sqrt(&factored(&normal(row.matmul(&star)?.at(0, 0))?)?)?;
        let v: ExprMatrix = star.div(&length)?.applyfunc(&normal)?;
        let u: ExprMatrix = m
            .matmul(&v)?
            .div(&sigma)?
            .applyfunc(&|e: &Basic| crate::polys::rationaltools::together(&normal(e)?, false, true))?;
        found.push((so_far.clone(), u, v));
        match vanishing(&entries)? {
            None => {
                complete = true;
                break;
            }
            Some(condition) => so_far = crate::core::logic::and_(&[so_far, condition]),
        }
    }
    if !complete {
        // the zero matrix
        let (_, mut u, mut v) = found[found.len() - 1].clone();
        if u.entries.iter().any(|e| !e.free_symbols().is_empty()) {
            u = unit(m.rows, 0);
        }
        if v.entries.iter().any(|e| !e.free_symbols().is_empty()) {
            v = unit(m.cols, 0);
        }
        found.push((so_far, u, v));
    }
    // the isolated values first: the conditions of the later formulas imply those of the earlier ones
    found.reverse();
    let us: Vec<(Basic, ExprMatrix)> = found.iter().map(|(c, u, _)| (c.clone(), u.clone())).collect();
    let vs: Vec<(Basic, ExprMatrix)> = found.iter().map(|(c, _, v)| (c.clone(), v.clone())).collect();
    Ok((by_cases(&us)?, ExprMatrix::new(1, 1, vec![sigma])?, by_cases(&vs)?))
}

/// Two columns, generic rank 2: the eigenvalues of the Gram matrix
/// `[[p, q], [conjugate(q), r]]` with the eigenvectors `(q, lambda - p)`,
/// or the unit vectors for `q = 0`; where a singular value vanishes the
/// column of `U` of a square matrix is completed as a case
/// (`_two_column_svd`).
fn two_column_svd(m: &ExprMatrix) -> PolyResult<Triple> {
    use crate::core::add::add;
    use crate::core::mul::mul;
    let g: ExprMatrix = gram(m)?.applyfunc(&normal)?;
    let (p, q, q_, r) = (
        g.at(0, 0).clone(),
        g.at(0, 1).clone(),
        g.at(1, 0).clone(),
        g.at(1, 1).clone(),
    );
    let zero: Basic = int(0);
    let mut values: Vec<Basic>;
    let mut vectors: Vec<ExprMatrix>;
    let mut vanish: Vec<Option<Basic>>;
    if q == zero {
        values = vec![p.clone(), r.clone()];
        vectors = vec![unit(2, 0), unit(2, 1)];
        vanish = Vec::new();
        for j in 0..2 {
            let column: Vec<Basic> = (0..m.rows).map(|i| m.at(i, j).clone()).collect();
            vanish.push(vanishing(&column)?);
        }
        let swap: bool = crate::core::expr::is(&s2(&r, &p)?, crate::core::assumptions::Predicate::positive)
            == Some(true)
            || (!decided(&crate::core::relational::ge(&p, &r)?)? && decided(&crate::core::relational::gt(&r, &p)?)?);
        if swap {
            values.reverse();
            vectors.reverse();
            vanish.reverse();
        }
    } else {
        if !nonzero(&q)? {
            return Err(not_done(format!(
                "the singular vectors change where {} vanishes, which is not known not to happen (declare the symbols positive or nonzero)",
                q
            )));
        }
        let determinant: Basic = normal(&s2(&m2(&p, &r)?, &m2(&q, &q_)?)?)?;
        vanish = vec![None, None];
        let square_nonzero: bool = m.rows == 2 && nonzero(&crate::matrices::linalg::det(m)?)?;
        if !square_nonzero && !nonzero(&factored(&determinant)?)? {
            vanish[1] = Some(if m.rows == 2 {
                crate::core::relational::eq(&crate::matrices::linalg::det(m)?, &zero)?
            } else {
                crate::core::relational::eq(&factored(&determinant)?, &zero)?
            });
        }
        let pr: Basic = s2(&p, &r)?;
        let discriminant: Basic = sqrt(&normal(&add(&[
            crate::core::power::pow(&pr, &int(2))?,
            mul(&[int(4), q.clone(), q_.clone()])?,
        ])?)?)?;
        let half: Basic = Basic::half();
        values = vec![
            mul(&[half.clone(), add(&[p.clone(), r.clone(), discriminant.clone()])?])?,
            mul(&[half, s2(&a2(&p, &r)?, &discriminant)?])?,
        ];
        vectors = Vec::new();
        for value in &values {
            let shifted: Basic = s2(value, &p)?;
            let length: Basic = sqrt(&a2(&m2(&q, &q_)?, &crate::core::power::pow(&shifted, &int(2))?)?)?;
            vectors.push(ExprMatrix::column(vec![
                crate::core::mul::div(&q, &length)?,
                crate::core::mul::div(&shifted, &length)?,
            ]));
        }
    }
    let sigma: Vec<Basic> = values.iter().map(sqrt).collect::<PolyResult<_>>()?;
    let mut left: Vec<ExprMatrix> = vectors
        .iter()
        .zip(&sigma)
        .map(|(v, s)| m.matmul(v)?.div(s))
        .collect::<PolyResult<_>>()?;
    if vanish.iter().any(|c| c.is_some()) {
        if m.rows != 2 {
            let shown: Vec<String> = sigma
                .iter()
                .zip(&vanish)
                .filter(|(_, c)| c.is_some())
                .map(|(s, _)| s.to_string())
                .collect();
            return Err(not_done(format!(
                "a singular value ({}) is not known not to vanish (declare the symbols positive or nonzero): where it does, the column of U is a case which is written for 2 by 2 matrices only",
                shown.join(", ")
            )));
        }
        let generic: Vec<ExprMatrix> = left.clone();
        for j in 0..2 {
            let Some(mine) = vanish[j].clone() else { continue };
            let mut cases: Vec<(Basic, ExprMatrix)> = Vec::new();
            if let Some(other) = &vanish[1 - j] {
                cases.push((crate::core::logic::and_(&[mine.clone(), other.clone()]), unit(2, j)));
            }
            let completed: ExprMatrix = if j == 0 {
                perpendicular(&generic[1])?
            } else {
                perpendicular(&generic[0])?.neg()?
            };
            cases.push((mine, completed));
            cases.push((crate::core::logic::true_(), generic[j].clone()));
            left[j] = by_cases(&cases)?;
        }
    }
    let mut u: Vec<Basic> = Vec::new();
    for i in 0..m.rows {
        for l in &left {
            u.push(l.at(i, 0).clone());
        }
    }
    let mut v: Vec<Basic> = Vec::new();
    for i in 0..2 {
        for w in &vectors {
            v.push(w.at(i, 0).clone());
        }
    }
    Ok((
        ExprMatrix::new(m.rows, 2, u)?,
        ExprMatrix::new(2, 2, vec![sigma[0].clone(), zero.clone(), zero, sigma[1].clone()])?,
        ExprMatrix::new(2, 2, v)?,
    ))
}

// -- the general method for a matrix whose entries are polynomials in real symbols

fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}

/// A set of values of the symbols where a formula may fail, in which the
/// matrix is decomposed again: `symbol = value` there, under `condition`
/// (the equation, or a weaker one) (`_Case`).
#[derive(Debug, Clone)]
struct Case {
    condition: Basic,
    symbol: Basic,
    value: Basic,
}

/// Where a polynomial in the symbols may vanish at real values: the cases
/// which cover its zeros, and the irreducible factors whose zeros are not
/// covered (`_Split`).
#[derive(Debug, Clone)]
struct Split {
    cases: Vec<Case>,
    blocking: Vec<Basic>,
}

impl Split {
    fn cost(&self) -> usize {
        100 * self.blocking.len() + self.cases.len()
    }
}

/// What is known in one decomposition: the zeros of the polynomials
/// (`splits`) and the irreducible factors which were asked about, with
/// whether they are known not to vanish (`nonzero`) (`_Cache`).
#[derive(Debug, Default)]
struct Cache {
    splits: Vec<(Basic, Split)>,
    nonzero: Vec<(Basic, bool)>,
    /// the irreducible factors which are known not to change their sign at
    /// real values ([`one_sign`])
    definite: Vec<Basic>,
}

impl Cache {
    fn split(&self, polynomial: &Basic) -> Option<&Split> {
        self.splits.iter().find(|(p, _)| p == polynomial).map(|(_, s)| s)
    }

    fn known_nonzero(&self, factor: &Basic) -> Option<bool> {
        self.nonzero.iter().find(|(f, _)| f == factor).map(|(_, b)| *b)
    }
}

/// A decomposition in the shape of the generic rank: the columns of `U`
/// and `V` with the singular values, which hold at the real values of the
/// symbols where none of the polynomials `exceptional` vanishes
/// (`_Generic`).
#[derive(Debug, Clone, Default)]
struct Generic {
    left: Vec<ExprMatrix>,
    sigma: Vec<Basic>,
    right: Vec<ExprMatrix>,
    exceptional: Vec<Basic>,
}

fn symbol_name(s: &Basic) -> String {
    use crate::core::basic::Head;
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        Head::Wild(w) => w.symbol.name.clone(),
        _ => s.to_string(),
    }
}

/// The symbols of `e`, sorted by their names (`_symbols_of`).
fn symbols_of(e: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = e.free_symbols().into_iter().filter(|s| s.is_symbol()).collect();
    found.sort_by_key(symbol_name);
    found
}

/// The symbols of the entries, sorted by their names.
fn matrix_symbols(m: &ExprMatrix) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for e in &m.entries {
        for x in symbols_of(e) {
            if !found.contains(&x) {
                found.push(x);
            }
        }
    }
    found.sort_by_key(symbol_name);
    found
}

/// The beginning of the message of the refusal of a matrix whose entries
/// are not polynomials (`_NotPolynomial`, a `NotImplementedError` which
/// the general method tells from its other refusals).
const NOT_POLYNOMIAL: &str =
    "the singular value decomposition of a matrix with symbols by cases is written for entries which are polynomials";

/// The beginning of the message of the other `_NotPolynomial`, for an
/// expression which is not known to be real.
const NOT_RATIONAL: &str =
    "the singular value decomposition of a matrix with symbols is written for entries which are rational functions";

/// Whether the error is the refusal of a matrix whose entries are not
/// polynomials (`_NotPolynomial`).
fn is_not_polynomial(error: &PolyError) -> bool {
    matches!(error, PolyError::NotImplemented(message) if message.starts_with(NOT_POLYNOMIAL) || message.starts_with(NOT_RATIONAL))
}

/// The matrix with expanded entries, which must be polynomials in symbols
/// whose coefficients are rational numbers, or rational numbers and `I`
/// (`_polynomial_matrix`).
#[allow(clippy::mutable_key_type)]
fn polynomial_matrix(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    use crate::core::basic::Head;
    let unit: Basic = crate::core::symbol::Dummy::new("i", &[]).0;
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    rule.insert(Basic::atom(Head::ImaginaryUnit), unit.clone());
    let mut entries: Vec<Basic> = Vec::new();
    for e in &m.entries {
        let expanded: Basic = expand(e)?;
        let symbols: Vec<Basic> = symbols_of(&expanded);
        let written: Basic = expanded.xreplace(&rule);
        let mut coefficients: Option<Vec<Basic>> = Some(vec![expanded.clone()]);
        if !crate::core::logic::is_boolean(&written) && (!symbols.is_empty() || written.has(&unit)) {
            let mut gens: Vec<Basic> = symbols.clone();
            gens.push(unit.clone());
            coefficients = match crate::polys::polytools::Poly::new(&written, &gens).and_then(|p| p.coeffs()) {
                Ok(found) => Some(found),
                Err(PolyError::Polys(_, _)) => None,
                Err(other) => return Err(other),
            };
        }
        let polynomial: bool = match &coefficients {
            Some(found) => found.iter().all(|c| c.is_rational_class()),
            None => false,
        };
        if !polynomial {
            return Err(not_done(format!(
                "{} in the symbols with rational coefficients (or rational numbers and I): {}",
                NOT_POLYNOMIAL, e
            )));
        }
        entries.push(expanded);
    }
    ExprMatrix::new(m.rows, m.cols, entries)
}

/// The singular vectors of a root `l` of a factor, as polynomials in `l`:
/// `right/sqrt(squared)` and `left/sqrt(scaled)` (`_SingularPair`).
#[derive(Debug, Clone)]
struct SingularPair {
    right: Vec<Basic>,
    squared: Basic,
    left: Vec<Basic>,
    scaled: Basic,
}

/// Columns of the projector on an eigenspace which give its orthonormal
/// basis, with the polynomial in the symbols where they fail (their Gram
/// determinant vanishes at a root of the factor) and its zeros
/// (`_Columns`).
#[derive(Debug, Clone)]
struct Columns {
    columns: Vec<usize>,
    failing: Basic,
    split: Split,
}

impl Columns {
    /// The product of the factors whose zeros no case covers.
    fn guard(&self) -> R {
        crate::core::mul::mul(&self.split.blocking)
    }
}

fn degree_in(e: &Basic, x: &Basic) -> PolyResult<i64> {
    crate::polys::polytools::degree(e, x)
}

/// The columns to use, in their order: the first ones alone, unless zeros
/// of their polynomial are covered by no case (an irrational value of the
/// symbol). With one symbol, other columns are then taken where that
/// happens, as long as they lower the degree of the greatest common
/// divisor of the factors which are not covered (`_chain`).
fn chain(options: &[Columns], symbols: &[Basic]) -> PolyResult<Vec<Columns>> {
    let first: &Columns = &options[0];
    if first.split.blocking.is_empty() || symbols.len() != 1 {
        return Ok(vec![first.clone()]);
    }
    let x: &Basic = &symbols[0];
    let mut members: Vec<Columns> = vec![first.clone()];
    let mut common: Basic = first.guard()?;
    let mut rest: Vec<Columns> = options[1..].to_vec();
    while common.has(x) && !rest.is_empty() {
        let mut degrees: Vec<i64> = Vec::new();
        for option in &rest {
            let g: Basic = crate::polys::polytools::gcd_expr(&common, &option.guard()?, std::slice::from_ref(x))?;
            degrees.push(degree_in(&g, x)?);
        }
        let smallest: i64 = *degrees.iter().min().expect("options");
        let index: usize = degrees.iter().position(|d| *d == smallest).expect("the minimum");
        if degrees[index] >= degree_in(&common, x)? {
            break;
        }
        let member: Columns = rest.remove(index);
        common = crate::polys::polytools::gcd_expr(&common, &member.guard()?, std::slice::from_ref(x))?;
        members.push(member);
    }
    Ok(if common.has(x) { vec![first.clone()] } else { members })
}

fn holds(e: &Basic, p: crate::core::assumptions::Predicate) -> Option<bool> {
    crate::core::expr::is(e, p)
}

/// Whether the assumptions of the symbol leave its sign open
/// (`_sign_free`).
fn sign_free(x: &Basic) -> bool {
    use crate::core::assumptions::Predicate;
    holds(x, Predicate::nonzero).is_none()
        && holds(x, Predicate::nonnegative).is_none()
        && holds(x, Predicate::nonpositive).is_none()
}

/// Whether the assumptions on the sign of the symbol admit the real
/// number `root` as its value (`_admitted`).
fn admitted(x: &Basic, root: &Basic) -> bool {
    use crate::core::assumptions::Predicate;
    if *root == int(0) {
        return holds(x, Predicate::zero) != Some(false);
    }
    if holds(root, Predicate::positive) == Some(true) {
        return holds(x, Predicate::nonpositive) != Some(true);
    }
    if holds(root, Predicate::negative) == Some(true) {
        return holds(x, Predicate::nonnegative) != Some(true);
    }
    true
}

/// `1/2**bits`.
fn width(bits: u64) -> Rat {
    crate::numbers::rat_from_parts(Int::ONE, Int::ONE << (bits as usize))
}

/// Whether the assumptions on the sign of the symbol admit a real root of
/// the polynomial with these coefficients, irreducible over the rational
/// numbers of degree above 1: by the isolating intervals of the roots,
/// refined until their signs show (`_admits_a_root`).
fn admits_a_root(x: &Basic, coefficients: &[Rat]) -> bool {
    use crate::core::assumptions::Predicate;
    let zero: Rat = Rat::ZERO;
    for (low, high) in crate::polys::rootisolation::dup_isolate_real_roots_sqf(coefficients, None) {
        let (mut low, mut high): (Rat, Rat) = (low, high);
        let mut bits: u64 = 4;
        while low < zero && zero < high {
            let refined = crate::polys::rootisolation::dup_refine_real_root(coefficients, low, high, &width(bits));
            low = refined.0;
            high = refined.1;
            bits *= 2;
        }
        let possible: bool = if low >= zero {
            holds(x, Predicate::nonpositive) != Some(true)
        } else {
            holds(x, Predicate::nonnegative) != Some(true)
        };
        if possible {
            return true;
        }
    }
    false
}

type Terms = Vec<(crate::polys::rings::Monomial, Basic)>;

/// The case `x = value` of the zeros of a factor (with its `terms` in
/// `symbols`) of degree 1 in one of the `candidates`, with a constant
/// leading coefficient (`_linear_case`).
fn linear_case(factor: &Basic, symbols: &[Basic], terms: &Terms, candidates: &[Basic]) -> PolyResult<Option<Case>> {
    for x in candidates {
        let index: usize = symbols.iter().position(|s| s == x).expect("a symbol of the factor");
        if terms.iter().map(|(monomial, _)| monomial[index]).max() != Some(1) {
            continue;
        }
        let leading: Vec<&(crate::polys::rings::Monomial, Basic)> =
            terms.iter().filter(|(monomial, _)| monomial[index] == 1).collect();
        if leading.len() == 1 && leading[0].0.iter().sum::<u32>() == 1 && leading[0].1.is_rational_class() {
            let value: Basic = expand(&d2(
                &crate::core::mul::neg(&crate::core::subs::subs(factor, x, &int(0))?)?,
                &leading[0].1,
            )?)?;
            return Ok(Some(Case {
                condition: crate::core::relational::eq(factor, &int(0))?,
                symbol: x.clone(),
                value,
            }));
        }
    }
    Ok(None)
}

/// Records the irreducible factors of an odd multiplicity of a polynomial
/// which does not change its sign at the real values of its symbols (the
/// discriminant of a polynomial whose roots are all real, the product of
/// eigenvalues which are not negative): none of them changes its sign
/// either (where one did, across a regular point of its zeros, the
/// polynomial would), so that each of its real zeros is an extremum, where
/// its derivatives vanish too. The real zeros of such a factor in several
/// symbols are among its singular points: in the plane, finitely many
/// points instead of a curve (`_one_sign`).
fn one_sign(polynomial: Basic, cache: &mut Cache) -> R {
    let expanded: Basic = expand(&polynomial)?;
    let symbols: Vec<Basic> = symbols_of(&expanded);
    if symbols.len() > 1 {
        for (factor, multiplicity) in crate::polys::polytools::factor_list(&expanded, &symbols)?.1 {
            let odd: bool = multiplicity.is_integer_value()
                && multiplicity
                    .as_rational()
                    .is_some_and(|r| crate::numbers::mod_floor(&crate::numbers::numer(r), &Int::from(2)) == Int::ONE);
            if odd && symbols_of(&factor).len() > 1 && !cache.definite.contains(&factor) {
                cache.definite.push(factor);
            }
        }
    }
    Ok(polynomial)
}

fn refused(m: &ExprMatrix, blocking: &[Basic]) -> PolyError {
    let shown: Vec<String> = blocking.iter().map(|f| f.to_string()).collect();
    not_done(format!(
        "the singular vectors of {} may change where {} vanishes: the cases are written on the zeros of a polynomial of a degree up to {} in one of its symbols and {} in all, and at the numbers of the field of one real root (declare the symbols positive or nonzero when that excludes the zeros)",
        m.repr(),
        shown.join(" or "),
        MAIN_DEGREE,
        TOTAL_DEGREE
    ))
}

/// The assumptions which leave a symbol free in an interval of the real
/// line (`_SIGN_ASSUMPTIONS`).
fn sign_assumption(p: crate::core::assumptions::Predicate) -> bool {
    use crate::core::assumptions::Predicate::*;
    matches!(
        p,
        commutative
            | complex
            | extended_real
            | finite
            | real
            | positive
            | negative
            | nonnegative
            | nonpositive
            | nonzero
            | extended_positive
            | extended_negative
            | extended_nonnegative
            | extended_nonpositive
            | extended_nonzero
    )
}

fn positive_samples() -> Vec<Rat> {
    vec![
        q(1),
        crate::numbers::rat(1, 3),
        q(3),
        crate::numbers::rat(7, 5),
        crate::numbers::rat(1, 7),
    ]
}

fn real_samples() -> Vec<Rat> {
    vec![
        q(1),
        q(-1),
        q(0),
        crate::numbers::rat(1, 3),
        q(-3),
        crate::numbers::rat(7, 5),
        crate::numbers::rat(-2, 7),
    ]
}

/// Whether the polynomial is seen to vanish at real values of its symbols
/// within their assumptions: it is zero at a point with rational
/// coordinates, or it has both signs at two such points of a convex set
/// of admitted values. `false` decides nothing (`_changes_sign`).
fn changes_sign(factor: &Basic, symbols: &[Basic]) -> PolyResult<bool> {
    use crate::core::assumptions::Predicate;
    use crate::core::basic::Head;
    let mut samples: Vec<Vec<Rat>> = Vec::new();
    for x in symbols {
        let given: Vec<(Predicate, bool)> = match x.head() {
            Head::Symbol(d) | Head::Dummy(d, _) => d.given.clone(),
            Head::Wild(w) => w.symbol.given.clone(),
            _ => Vec::new(),
        };
        if !given.iter().all(|(p, _)| sign_assumption(*p)) || holds(x, Predicate::real) == Some(false) {
            return Ok(false);
        }
        if holds(x, Predicate::positive) == Some(true) || holds(x, Predicate::nonnegative) == Some(true) {
            samples.push(positive_samples());
        } else if holds(x, Predicate::negative) == Some(true) || holds(x, Predicate::nonpositive) == Some(true) {
            samples.push(positive_samples().into_iter().map(|v| -v).collect());
        } else if holds(x, Predicate::nonzero) == Some(true) || holds(x, Predicate::zero) == Some(false) {
            // one of the two half lines: a convex set
            samples.push(positive_samples());
        } else {
            samples.push(real_samples());
        }
    }
    let mut terms: Vec<(crate::polys::rings::Monomial, Rat)> = Vec::new();
    for (monomial, coefficient) in crate::polys::polytools::Poly::new(factor, symbols)?.terms()? {
        match coefficient.as_rational() {
            Some(r) if coefficient.is_rational_class() => terms.push((monomial, r.clone())),
            _ => return Ok(false),
        }
    }
    let (mut positive, mut negative): (bool, bool) = (false, false);
    // the points of the product of the samples, the last coordinate the fastest
    let mut position: Vec<usize> = vec![0; samples.len()];
    let mut tried: usize = 0;
    while tried < 150 {
        let point: Vec<&Rat> = position.iter().zip(&samples).map(|(k, s)| &s[*k]).collect();
        let mut value: Rat = Rat::ZERO;
        for (monomial, number) in &terms {
            let mut number: Rat = number.clone();
            for (v, k) in point.iter().zip(monomial.iter()) {
                for _ in 0..*k {
                    number *= (*v).clone();
                }
            }
            value += number;
        }
        if value == Rat::ZERO {
            return Ok(true);
        }
        positive = positive || value > Rat::ZERO;
        negative = negative || value < Rat::ZERO;
        if positive && negative {
            return Ok(true);
        }
        tried += 1;
        // the next point
        let mut level: usize = samples.len();
        loop {
            if level == 0 {
                return Ok(false);
            }
            level -= 1;
            position[level] += 1;
            if position[level] < samples[level].len() {
                break;
            }
            position[level] = 0;
        }
    }
    Ok(false)
}

/// Whether the zeros of the blocking factors are numbers where the matrix
/// is a matrix of numbers: one symbol, and no factor which is zero
/// identically (`_numbers_only`).
fn numbers_only(symbols: &[Basic], blocking: &[Basic]) -> bool {
    symbols.len() == 1 && blocking.iter().all(|f| *f != int(0))
}

/// The real zeros of a polynomial in the symbols, factor by factor
/// (`_split`): none (by the assumptions, by `nonzero`, or a polynomial in
/// one symbol without real roots); a symbol which is a polynomial in the
/// others; for a sum of even powers with positive coefficients, `x = 0`
/// for a symbol with a term `c*x**(2*k)`. Any other factor is blocking.
fn split(polynomial: &Basic, cache: &mut Cache) -> PolyResult<Split> {
    use crate::core::assumptions::Predicate;
    let polynomial: Basic = expand(polynomial)?;
    if let Some(known) = cache.split(&polynomial) {
        return Ok(known.clone());
    }
    let mut cases: Vec<Case> = Vec::new();
    let mut blocking: Vec<Basic> = Vec::new();
    let symbols: Vec<Basic> = symbols_of(&polynomial);
    let zero: Basic = int(0);
    if polynomial == zero {
        blocking.push(polynomial.clone());
    }
    let factors: Vec<(Basic, Basic)> = if symbols.is_empty() {
        Vec::new()
    } else {
        crate::polys::polytools::factor_list(&polynomial, &symbols)?.1
    };
    for (factor, _) in factors {
        let own: Vec<Basic> = symbols_of(&factor);
        if own.is_empty() || holds(&factor, Predicate::zero) == Some(false) {
            continue;
        }
        if own.len() == 1 {
            // decided: the real roots which the assumptions of the symbol admit
            let polynomial_in: crate::polys::polytools::Poly =
                crate::polys::polytools::Poly::new(&factor, std::slice::from_ref(&own[0]))?;
            let coefficients: Vec<Rat> = polynomial_in
                .all_coeffs()?
                .iter()
                .filter(|c| c.is_rational_class())
                .map(|c| c.as_rational().expect("a rational").clone())
                .collect();
            if coefficients.len() as i64 != polynomial_in.degree(0)? + 1 {
                blocking.push(factor);
            } else if coefficients.len() == 2 {
                let root: Basic = Basic::from_rational(-coefficients[1].clone() / coefficients[0].clone());
                if admitted(&own[0], &root) {
                    cases.push(Case {
                        condition: crate::core::relational::eq(&own[0], &root)?,
                        symbol: own[0].clone(),
                        value: root,
                    });
                }
            } else if admits_a_root(&own[0], &coefficients) {
                blocking.push(factor);
            }
            continue;
        }
        let terms: Terms = crate::polys::polytools::Poly::new(&factor, &own)?.terms()?;
        let even: bool = terms.iter().all(|(monomial, c)| {
            c.is_rational_class() && holds(c, Predicate::positive) == Some(true) && monomial.iter().all(|k| k % 2 == 0)
        });
        if even && terms.iter().any(|(monomial, _)| monomial.iter().sum::<u32>() == 0) {
            continue;
        }
        // a symbol without assumptions on its sign takes the value where the factor vanishes: nothing to ask
        let free: Vec<Basic> = own.iter().filter(|x| sign_free(x)).cloned().collect();
        let mut case: Option<Case> = linear_case(&factor, &own, &terms, &free)?;
        if case.is_none() {
            // nothing to prove either for a factor which is seen to vanish, or which was asked about already
            if !changes_sign(&factor, &own)? {
                let answer: bool = match cache.known_nonzero(&factor) {
                    Some(known) => known,
                    None => {
                        let found: bool = nonzero_within(&factor, Some(2.0))?;
                        cache.nonzero.push((factor.clone(), found));
                        found
                    }
                };
                if answer {
                    continue;
                }
            }
            case = linear_case(&factor, &own, &terms, &own)?;
        }
        if case.is_none() && even {
            for (index, x) in own.iter().enumerate() {
                if terms
                    .iter()
                    .any(|(monomial, _)| monomial[index] > 0 && monomial.iter().sum::<u32>() == monomial[index])
                {
                    case = Some(Case {
                        condition: crate::core::relational::eq(x, &zero)?,
                        symbol: x.clone(),
                        value: zero.clone(),
                    });
                    break;
                }
            }
        }
        match case {
            None => blocking.push(factor),
            Some(found) => cases.push(found),
        }
    }
    let result: Split = Split { cases, blocking };
    cache.splits.push((polynomial, result.clone()));
    Ok(result)
}

/// The rows and the columns of a block.
type Block = (Vec<usize>, Vec<usize>);

fn find_root(parent: &mut [usize], mut k: usize) -> usize {
    while parent[k] != k {
        parent[k] = parent[parent[k]];
        k = parent[k];
    }
    k
}

/// The rows and columns of the blocks of `M` up to permutations: the
/// connected components of the graph of its entries which are not zero
/// (`_blocks`).
fn blocks(m: &ExprMatrix) -> Vec<Block> {
    let mut parent: Vec<usize> = (0..m.rows + m.cols).collect();
    let mut used: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let zero: Basic = int(0);
    for i in 0..m.rows {
        for j in 0..m.cols {
            if *m.at(i, j) != zero {
                let a: usize = find_root(&mut parent, i);
                let b: usize = find_root(&mut parent, m.rows + j);
                parent[a] = b;
                used.insert(i);
                used.insert(m.rows + j);
            }
        }
    }
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for k in used {
        let root: usize = find_root(&mut parent, k);
        match groups.iter_mut().find(|(r, _)| *r == root) {
            Some((_, group)) => group.push(k),
            None => groups.push((root, vec![k])),
        }
    }
    groups
        .into_iter()
        .map(|(_, group)| {
            (
                group.iter().filter(|k| **k < m.rows).cloned().collect(),
                group.iter().filter(|k| **k >= m.rows).map(|k| k - m.rows).collect(),
            )
        })
        .collect()
}

fn embedded(vector: &ExprMatrix, indices: &[usize], size: usize) -> ExprMatrix {
    let mut entries: Vec<Basic> = vec![int(0); size];
    for (k, index) in indices.iter().enumerate() {
        entries[*index] = vector.at(k, 0).clone();
    }
    ExprMatrix::column(entries)
}

fn columns_of(m: &ExprMatrix) -> Vec<ExprMatrix> {
    (0..m.cols)
        .map(|j| ExprMatrix::column((0..m.rows).map(|i| m.at(i, j).clone()).collect()))
        .collect()
}

fn from_columns(rows: usize, columns: &[ExprMatrix]) -> PolyResult<ExprMatrix> {
    let mut entries: Vec<Basic> = Vec::new();
    for i in 0..rows {
        for column in columns {
            entries.push(column.at(i, 0).clone());
        }
    }
    ExprMatrix::new(rows, columns.len(), entries)
}

/// A vector with its squared norm.
type Orthogonalised = (Vec<Basic>, Basic);

/// Gram-Schmidt by determinants on vectors `w_1, ..., w_c` with the Gram
/// matrix `gram`: `(A_j, B_j)` with `A_j = sum(C_ji*w_i)`, `C_ji` the
/// cofactors of the last row of the leading minor `Delta_j` of `gram`;
/// `|A_j|**2 = B_j = Delta_j*Delta_(j - 1)`. `reduce` is applied to the
/// polynomials (`_orthogonalised`).
fn orthogonalised(
    vectors: &[Vec<Basic>],
    gram: &[Vec<Basic>],
    reduce: &dyn Fn(&Basic) -> R,
) -> PolyResult<Vec<Orthogonalised>> {
    let mut done: Vec<Orthogonalised> = Vec::new();
    let one: Basic = int(1);
    let mut previous: Basic = one.clone();
    for j in 1..=vectors.len() {
        let mut cofactors: Vec<Basic> = Vec::new();
        for i in 0..j {
            let mut entries: Vec<Basic> = Vec::new();
            for row in gram.iter().take(j - 1) {
                for (c, e) in row.iter().enumerate().take(j) {
                    if c != i {
                        entries.push(e.clone());
                    }
                }
            }
            let value: Basic = if j > 1 {
                crate::matrices::linalg::det(&ExprMatrix::new(j - 1, j - 1, entries)?)?
            } else {
                one.clone()
            };
            cofactors.push(reduce(&if (i + j - 1) % 2 == 0 {
                value
            } else {
                crate::core::mul::neg(&value)?
            })?);
        }
        let mut combined: Vec<Basic> = Vec::new();
        let width: usize = vectors[0].len();
        for k in 0..width {
            let parts: Vec<Basic> = cofactors
                .iter()
                .zip(vectors)
                .map(|(c, vector)| m2(c, &vector[k]))
                .collect::<PolyResult<_>>()?;
            combined.push(reduce(&crate::core::add::add(&parts)?)?);
        }
        let parts: Vec<Basic> = (0..j)
            .map(|i| m2(&cofactors[i], &gram[j - 1][i]))
            .collect::<PolyResult<_>>()?;
        let leading: Basic = reduce(&crate::core::add::add(&parts)?)?;
        done.push((combined, reduce(&m2(&leading, &previous)?)?));
        previous = leading;
    }
    Ok(done)
}

/// The roots, in decreasing order, of a monic factor of the
/// characteristic polynomial of a symmetric matrix with symbols, at the
/// values of the symbols where they are real and distinct
/// (`_roots_of_factor`).
fn roots_of_factor(factor: &Basic, unknown: &Basic) -> PolyResult<Vec<Basic>> {
    use crate::core::power::pow;
    let coefficients: Vec<Basic> =
        crate::polys::polytools::Poly::new(factor, std::slice::from_ref(unknown))?.all_coeffs()?;
    let degree: usize = coefficients.len() - 1;
    if degree == 1 {
        return Ok(vec![expand(&crate::core::mul::neg(&coefficients[1])?)?]);
    }
    if degree == 2 {
        let (b, c) = (&coefficients[1], &coefficients[2]);
        let root: Basic = sqrt(&factored(&expand(&s2(&m2(b, b)?, &m2(&int(4), c)?)?)?)?)?;
        let minus_b: Basic = crate::core::mul::neg(b)?;
        return Ok(vec![
            d2(&a2(&minus_b, &root)?, &int(2))?,
            d2(&s2(&minus_b, &root)?, &int(2))?,
        ]);
    }
    if degree == 3 {
        let (b, c, d) = (&coefficients[1], &coefficients[2], &coefficients[3]);
        let p: Basic = expand(&s2(c, &d2(&m2(b, b)?, &int(3))?)?)?;
        let cubed: Basic = pow(b, &int(3))?;
        let qq: Basic = expand(&d2(
            &a2(
                &s2(&m2(&int(2), &cubed)?, &m2(&m2(&int(9), b)?, c)?)?,
                &m2(&int(27), d)?,
            )?,
            &int(27),
        )?)?;
        let radius: Basic = m2(&int(2), &sqrt(&d2(&crate::core::mul::neg(&p)?, &int(3))?)?)?;
        let angle: Basic = d2(
            &crate::functions::elementary::inverse::acos(&m2(
                &d2(&m2(&int(3), &qq)?, &m2(&int(2), &p)?)?,
                &sqrt(&d2(&int(-3), &p)?)?,
            )?)?,
            &int(3),
        )?;
        let shift: Basic = d2(&crate::core::mul::neg(b)?, &int(3))?;
        let mut out: Vec<Basic> = Vec::new();
        for k in 0..3 {
            let turn: Basic = d2(&m2(&m2(&int(2), &Basic::pi())?, &int(k))?, &int(3))?;
            out.push(a2(
                &shift,
                &m2(
                    &radius,
                    &crate::functions::elementary::trigonometric::cos(&s2(&angle, &turn)?)?,
                )?,
            )?);
        }
        return Ok(out);
    }
    (0..degree)
        .rev()
        .map(|k| crate::polys::cad::indexedroot::indexed_root(factor, unknown, k))
        .collect()
}

/// The value of a polynomial in `unknown` at `value`, by Horner's rule
/// (`_at`).
fn at(polynomial: &Basic, unknown: &Basic, value: &Basic) -> R {
    let mut result: Basic = int(0);
    for coefficient in crate::polys::polytools::Poly::new(polynomial, std::slice::from_ref(unknown))?.all_coeffs()? {
        result = a2(&m2(&result, value)?, &coefficient)?;
    }
    Ok(result)
}

/// The combinations of `k` of the indices `0..n`, in lexicographic order
/// (`itertools.combinations(range(n), k)`).
fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    if k > n {
        return out;
    }
    let mut current: Vec<usize> = (0..k).collect();
    loop {
        out.push(current.clone());
        // the last index which may still move
        let Some(i) = (0..k).rev().find(|i| current[*i] != i + n - k) else {
            return out;
        };
        current[i] += 1;
        for j in i + 1..k {
            current[j] = current[j - 1] + 1;
        }
    }
}

/// The decomposition of the generic rank of a matrix which is one block,
/// with at least as many rows as columns (`_generic_block`): the
/// projectors on the eigenspaces of `G = M^T M` as polynomials of `G`.
fn generic_block(m: &ExprMatrix, cache: &mut Cache) -> PolyResult<Generic> {
    let n: usize = m.cols;
    let symbols: Vec<Basic> = matrix_symbols(m);
    let gram: ExprMatrix = m.transpose().matmul(m)?.applyfunc(&expand)?;
    let unknown: Basic = fresh_symbol(&gram);
    let zero: Basic = int(0);
    let one: Basic = int(1);
    let unknowns: &[Basic] = std::slice::from_ref(&unknown);
    let mut factors: Vec<(Basic, usize)> = Vec::new();
    let mut squarefree: Basic = one.clone();
    for (factor, multiplicity) in characteristic_factors(&gram, &unknown)?.1 {
        let leading: Basic = crate::polys::polytools::Poly::new(&factor, unknowns)?.all_coeffs()?[0].clone();
        if !leading.is_rational_class() {
            return Err(not_done(format!(
                "a factor of the characteristic polynomial which is not monic: {}",
                factor
            )));
        }
        let monic: Basic = expand(&d2(&factor, &leading)?)?;
        squarefree = expand(&m2(&squarefree, &monic)?)?;
        if monic != unknown {
            factors.push((monic, multiplicity));
        }
    }
    let mut ascending: Vec<Basic> = crate::polys::polytools::Poly::new(&squarefree, unknowns)?.all_coeffs()?;
    ascending.reverse();
    let degree: usize = ascending.len() - 1;
    // N = sum(b_j*G**j) with the quotient s/(t - l) = sum(b_j*t**j) by synthetic division
    let mut quotient: Vec<Basic> = vec![zero.clone(); degree];
    quotient[degree - 1] = ascending[degree].clone();
    for j in (1..degree).rev() {
        quotient[j - 1] = expand(&a2(&ascending[j], &m2(&unknown, &quotient[j])?)?)?;
    }
    let mut power: ExprMatrix = ExprMatrix::eye(n);
    let mut total: Vec<Vec<Basic>> = vec![vec![zero.clone(); n]; n];
    for (j, coefficient) in quotient.iter().enumerate() {
        for (i, row) in total.iter_mut().enumerate() {
            for (k, entry) in row.iter_mut().enumerate() {
                *entry = a2(entry, &m2(coefficient, power.at(i, k))?)?;
            }
        }
        if j + 1 < degree {
            power = power.matmul(&gram)?.applyfunc(&expand)?;
        }
    }
    let mut parts: Vec<Basic> = Vec::new();
    for (k, c) in ascending.iter().enumerate().skip(1) {
        parts.push(m2(
            &m2(&int(k as i64), c)?,
            &crate::core::power::pow(&unknown, &int(k as i64 - 1))?,
        )?);
    }
    let derivative: Basic = crate::core::add::add(&parts)?;

    // refused at once, before the next polynomial (a discriminant in two symbols takes seconds) and before
    // the choice of the columns, which splits many polynomials
    let needed = |polynomial: Basic, cache: &mut Cache| -> R {
        let blocking: Vec<Basic> = split(&polynomial, cache)?.blocking;
        for f in &blocking {
            if *f == int(0) || too_large(f, Some(&*cache))? {
                return Err(refused(m, &blocking));
            }
        }
        Ok(polynomial)
    };
    // the cheapest first: the trailing coefficients, the resultants, the discriminants; a trailing coefficient
    // is, up to its sign, a product of eigenvalues of the Gram matrix, and a discriminant that of the squares of
    // the differences of real roots: they do not change their signs
    let mut trailing: Vec<Basic> = Vec::new();
    for (factor, _) in &factors {
        let polynomial: Basic = one_sign(expand(&crate::core::subs::subs(factor, &unknown, &zero)?)?, cache)?;
        trailing.push(needed(polynomial, cache)?);
    }
    let mut resultants: Vec<Vec<Basic>> = Vec::new();
    for (index, (factor, _)) in factors.iter().enumerate() {
        let mut row: Vec<Basic> = Vec::new();
        for (other, _) in &factors[index + 1..] {
            row.push(needed(
                crate::polys::polytools::resultant_expr(factor, other, unknowns)?,
                cache,
            )?);
        }
        resultants.push(row);
    }
    let mut discriminants: Vec<Vec<Basic>> = Vec::new();
    for (factor, _) in &factors {
        if degree_in(factor, &unknown)? > 1 {
            let polynomial: Basic = one_sign(crate::polys::polytools::discriminant_expr(factor, unknowns)?, cache)?;
            discriminants.push(vec![needed(polynomial, cache)?]);
        } else {
            discriminants.push(Vec::new());
        }
    }
    let mut exceptional: Vec<Basic> = Vec::new();
    for index in 0..factors.len() {
        exceptional.push(trailing[index].clone());
        exceptional.extend(discriminants[index].iter().cloned());
        exceptional.extend(resultants[index].iter().cloned());
    }

    let mut left: Vec<ExprMatrix> = Vec::new();
    let mut sigma: Vec<Basic> = Vec::new();
    let mut right: Vec<ExprMatrix> = Vec::new();
    for (factor, multiplicity) in &factors {
        let multiplicity: usize = *multiplicity;
        let modulus: crate::polys::polytools::Poly = crate::polys::polytools::Poly::new(factor, unknowns)?;
        let size: i64 = modulus.degree(0)?;
        let reduce = |e: &Basic| -> R {
            crate::polys::polytools::Poly::new(&expand(e)?, unknowns)?
                .div(&modulus)?
                .1
                .as_expr()
        };
        // the product of the values at the roots of the factor
        let norm = |e: &Basic| -> R {
            if e.has(&unknown) {
                crate::polys::polytools::resultant_expr(factor, e, unknowns)
            } else {
                crate::core::power::pow(e, &int(size))
            }
        };
        let big_n: Vec<Vec<Basic>> = total
            .iter()
            .map(|row| row.iter().map(&reduce).collect::<PolyResult<Vec<Basic>>>())
            .collect::<PolyResult<_>>()?;
        let scale: Basic = reduce(&derivative)?;
        // the columns: those whose Gram determinant has the zeros which are the easiest to cover
        let mut options: Vec<Columns> = Vec::new();
        for trial in combinations(n, multiplicity) {
            let minor: Basic = if multiplicity == 1 {
                big_n[trial[0]][trial[0]].clone()
            } else {
                let mut entries: Vec<Basic> = Vec::new();
                for i in &trial {
                    for j in &trial {
                        entries.push(big_n[*i][*j].clone());
                    }
                }
                reduce(&crate::matrices::linalg::det(&ExprMatrix::new(
                    multiplicity,
                    multiplicity,
                    entries,
                )?)?)?
            };
            if minor == zero {
                continue;
            }
            let failing: Basic = norm(&minor)?;
            let found: Split = split(&failing, cache)?;
            let free: bool = found.cost() == 0;
            options.push(Columns {
                columns: trial,
                failing,
                split: found,
            });
            if free {
                break;
            }
        }
        if options.is_empty() {
            return Err(not_done(format!("the eigenspace of the factor {}", factor)));
        }
        options.sort_by_key(|option| option.split.cost());
        let chosen: Vec<Columns> = chain(&options, &symbols)?;
        if chosen.len() == 1 {
            exceptional.push(chosen[0].failing.clone());
        } else {
            for member in &chosen {
                for case in &member.split.cases {
                    exceptional.push(s2(&case.symbol, &case.value)?);
                }
            }
        }
        let mut conditions: Vec<Basic> = Vec::new();
        for member in &chosen[..chosen.len() - 1] {
            conditions.push(crate::core::relational::ne(&member.guard()?, &zero)?);
        }
        conditions.push(crate::core::logic::true_());
        // the orthogonal A_j have the squared norms B_j/s'(l)**(2*j - 1) as vectors of the projector N/s'(l): up
        // to its sign the unit vector is A_j/sqrt(B_j*s'(l)), and its image by M over the singular value sqrt(l) is
        // M*A_j/sqrt(B_j*s'(l)*l), all polynomials in l reduced by the factor
        let mut prepared: Vec<Vec<SingularPair>> = Vec::new();
        for member in &chosen {
            let vectors: Vec<Vec<Basic>> = member
                .columns
                .iter()
                .map(|k| (0..n).map(|i| big_n[i][*k].clone()).collect())
                .collect();
            let selected: Vec<Vec<Basic>> = member
                .columns
                .iter()
                .map(|i| member.columns.iter().map(|k| big_n[*i][*k].clone()).collect())
                .collect();
            let mut formulas: Vec<SingularPair> = Vec::new();
            for (combined, squared) in orthogonalised(&vectors, &selected, &reduce)? {
                let mut images: Vec<Basic> = Vec::new();
                for i in 0..m.rows {
                    let parts: Vec<Basic> = (0..n)
                        .map(|k| m2(m.at(i, k), &combined[k]))
                        .collect::<PolyResult<_>>()?;
                    images.push(reduce(&crate::core::add::add(&parts)?)?);
                }
                let weighted: Basic = m2(&squared, &scale)?;
                formulas.push(SingularPair {
                    right: combined,
                    squared: reduce(&weighted)?,
                    left: images,
                    scaled: reduce(&m2(&weighted, &unknown)?)?,
                });
            }
            prepared.push(formulas);
        }
        let unit_vector = |entries: &[Basic], length: &Basic| -> PolyResult<ExprMatrix> {
            Ok(ExprMatrix::column(
                entries
                    .iter()
                    .map(|e| crate::polys::rationaltools::together(&normal(&d2(e, length)?)?, false, true))
                    .collect::<PolyResult<_>>()?,
            ))
        };
        for value in roots_of_factor(factor, &unknown)? {
            for j in 0..multiplicity {
                let mut found_right: Vec<(Basic, ExprMatrix)> = Vec::new();
                let mut found_left: Vec<(Basic, ExprMatrix)> = Vec::new();
                for (condition, formulas) in conditions.iter().zip(&prepared) {
                    let pair: &SingularPair = &formulas[j];
                    let (vector, image): (ExprMatrix, ExprMatrix) = if size == 1 {
                        let length: Basic = sqrt(&factored(&pair.squared)?)?;
                        let vector: ExprMatrix = unit_vector(&pair.right, &length)?;
                        let longer: Basic = sqrt(&factored(&pair.scaled)?)?;
                        (vector, unit_vector(&pair.left, &longer)?)
                    } else {
                        let length: Basic = sqrt(&at(&pair.squared, &unknown, &value)?)?;
                        let vector: ExprMatrix = ExprMatrix::column(
                            pair.right
                                .iter()
                                .map(|e| d2(&at(e, &unknown, &value)?, &length))
                                .collect::<PolyResult<_>>()?,
                        );
                        let longer: Basic = sqrt(&at(&pair.scaled, &unknown, &value)?)?;
                        let image: ExprMatrix = ExprMatrix::column(
                            pair.left
                                .iter()
                                .map(|e| d2(&at(e, &unknown, &value)?, &longer))
                                .collect::<PolyResult<_>>()?,
                        );
                        (vector, image)
                    };
                    found_right.push((condition.clone(), vector));
                    found_left.push((condition.clone(), image));
                }
                left.push(by_cases(&found_left)?);
                sigma.push(sqrt(&if size == 1 { factored(&value)? } else { value.clone() })?);
                right.push(by_cases(&found_right)?);
            }
        }
    }
    Ok(Generic {
        left,
        sigma,
        right,
        exceptional,
    })
}

/// The decomposition of the generic rank of a matrix of polynomials:
/// block by block, a block of numbers by the exact method
/// (`_generic_svd`).
fn generic_svd(m: &ExprMatrix, cache: &mut Cache) -> PolyResult<Generic> {
    if m.entries.iter().all(|e| e.free_symbols().is_empty()) {
        let (u, s, v) = svd_of(m, false)?;
        return Ok(Generic {
            left: columns_of(&u),
            sigma: (0..s.rows).map(|i| s.at(i, i).clone()).collect(),
            right: columns_of(&v),
            exceptional: Vec::new(),
        });
    }
    let found: Vec<Block> = blocks(m);
    if found.len() == 1 && found[0].0.len() == m.rows && found[0].1.len() == m.cols {
        if m.cols > m.rows {
            let flipped: Generic = generic_block(&m.transpose(), cache)?;
            return Ok(Generic {
                left: flipped.right,
                sigma: flipped.sigma,
                right: flipped.left,
                exceptional: flipped.exceptional,
            });
        }
        return generic_block(m, cache);
    }
    let mut result: Generic = Generic::default();
    for (rows, cols) in &found {
        let mut entries: Vec<Basic> = Vec::new();
        for i in rows {
            for j in cols {
                entries.push(m.at(*i, *j).clone());
            }
        }
        let part: Generic = generic_svd(&ExprMatrix::new(rows.len(), cols.len(), entries)?, cache)?;
        result.left.extend(part.left.iter().map(|u| embedded(u, rows, m.rows)));
        result.sigma.extend(part.sigma);
        result
            .right
            .extend(part.right.iter().map(|v| embedded(v, cols, m.cols)));
        result.exceptional.extend(part.exceptional);
    }
    Ok(result)
}

/// `count` orthonormal vectors of the null space of `M`, with the
/// polynomial where they may fail: the Gram determinant of the vectors of
/// the basis which are used, without their denominators (`_completion`).
fn completion(m: &ExprMatrix, count: usize) -> PolyResult<(Vec<ExprMatrix>, Basic)> {
    let mut basis: Vec<Vec<Basic>> = Vec::new();
    for vector in crate::matrices::linalg::nullspace(m)?.into_iter().take(count) {
        let mut fractions: Vec<(Basic, Basic)> = Vec::new();
        for e in &vector.entries {
            fractions.push(crate::core::expr::as_numer_denom(
                &crate::polys::rationaltools::together(&normal(e)?, false, true)?,
            )?);
        }
        let mut common: Basic = int(1);
        for (_, denominator) in &fractions {
            common = m2(&common, denominator)?;
        }
        let mut entries: Vec<Basic> = Vec::new();
        for (numerator, denominator) in &fractions {
            entries.push(expand(&normal(&d2(&m2(numerator, &common)?, denominator)?)?)?);
        }
        basis.push(entries);
    }
    if basis.len() != count {
        return Err(not_done(format!(
            "the null space of {} has not {} dimensions",
            m.repr(),
            count
        )));
    }
    let mut gram: Vec<Vec<Basic>> = Vec::new();
    for u in &basis {
        let mut row: Vec<Basic> = Vec::new();
        for v in &basis {
            let parts: Vec<Basic> = u.iter().zip(v).map(|(a, b)| m2(a, b)).collect::<PolyResult<_>>()?;
            row.push(expand(&crate::core::add::add(&parts)?)?);
        }
        gram.push(row);
    }
    let orthogonal: Vec<Orthogonalised> = orthogonalised(&basis, &gram, &expand)?;
    let mut vectors: Vec<ExprMatrix> = Vec::new();
    for (combined, squared) in &orthogonal {
        let length: Basic = sqrt(&factored(squared)?)?;
        vectors.push(ExprMatrix::column(
            combined.iter().map(|e| d2(e, &length)).collect::<PolyResult<_>>()?,
        ));
    }
    let flat: Vec<Basic> = gram.into_iter().flatten().collect();
    let determinant: Basic = expand(&crate::matrices::linalg::det(&ExprMatrix::new(count, count, flat)?)?)?;
    Ok((vectors, determinant))
}

/// `(U, S, V)` with `size` columns, at least the generic rank, which holds
/// at all the real values of the symbols (with `relation`, an irreducible
/// polynomial: at all those where it vanishes): the formulas of the
/// generic rank ([`generic_svd`]; on the zeros of a relation and for a
/// matrix with `I`, [`field_parts`]), completed with orthonormal vectors
/// of the null spaces of `M` and `M^*` for the singular values which are 0
/// identically, and, where a polynomial which the formulas need not to
/// vanish does, the decomposition of the matrix there, as cases
/// ([`cases`]). `NotImplementedError` when the zeros of such a polynomial
/// are not covered by these cases (`_general_svd`).
fn general_svd(m: &ExprMatrix, size: usize, cache: &mut Cache, relation: Option<&Basic>) -> PolyResult<Triple> {
    let m: ExprMatrix = polynomial_matrix(m)?;
    let zero: Basic = int(0);
    let generic: Generic;
    let exceptional: Vec<Basic>;
    if relation.is_some() || m.has(&imaginary_unit()) {
        generic = field_parts(&m, size, relation)?;
        exceptional = generic.exceptional.clone();
    } else {
        let mut found: Generic = generic_svd(&m, cache)?;
        let missing: usize = size.saturating_sub(found.sigma.len());
        let mut polynomials: Vec<Basic> = found.exceptional.clone();
        if missing > 0 {
            let (right, first) = completion(&m, missing)?;
            let (left, second) = completion(&m.transpose(), missing)?;
            found.left.extend(left);
            found.sigma.extend(std::iter::repeat(zero.clone()).take(missing));
            found.right.extend(right);
            found.exceptional = Vec::new();
            polynomials.push(first);
            polynomials.push(second);
        }
        generic = found;
        exceptional = polynomials;
    }
    let mut found: Vec<(Basic, Triple)> = cases(&m, size, &exceptional, relation, cache)?;
    let s: Vec<Basic> = (0..size * size)
        .map(|k| {
            if k / size == k % size {
                generic.sigma[k / size].clone()
            } else {
                zero.clone()
            }
        })
        .collect();
    found.push((
        crate::core::logic::true_(),
        (
            from_columns(m.rows, &generic.left)?,
            ExprMatrix::new(size, size, s)?,
            from_columns(m.cols, &generic.right)?,
        ),
    ));
    let us: Vec<(Basic, ExprMatrix)> = found.iter().map(|(c, (u, _, _))| (c.clone(), u.clone())).collect();
    let ss: Vec<(Basic, ExprMatrix)> = found.iter().map(|(c, (_, s, _))| (c.clone(), s.clone())).collect();
    let vs: Vec<(Basic, ExprMatrix)> = found.iter().map(|(c, (_, _, v))| (c.clone(), v.clone())).collect();
    Ok((by_cases(&us)?, by_cases(&ss)?, by_cases(&vs)?))
}

fn imaginary_unit() -> Basic {
    Basic::atom(crate::core::basic::Head::ImaginaryUnit)
}

/// A decomposition with the condition under which it holds.
type Conditional = (Basic, Triple);

/// The decompositions of the matrix where one of the polynomials
/// `exceptional` vanishes (on the zeros of `relation`, when it is given),
/// with their conditions: the most special ones are inside (each
/// decomposition has its own cases) (`_cases`).
fn cases(
    m: &ExprMatrix,
    size: usize,
    exceptional: &[Basic],
    relation: Option<&Basic>,
    cache: &mut Cache,
) -> PolyResult<Vec<Conditional>> {
    let mut cases: Vec<Case> = Vec::new();
    let mut blocking: Vec<Basic> = Vec::new();
    for polynomial in exceptional {
        let found: Split = split(polynomial, cache)?;
        for f in found.blocking {
            if !blocking.contains(&f) {
                blocking.push(f);
            }
        }
        for c in found.cases {
            if !cases.iter().any(|k| c.symbol == k.symbol && c.value == k.value) {
                cases.push(c);
            }
        }
    }
    let symbols: Vec<Basic> = matrix_symbols(m);
    for f in &blocking {
        if *f == int(0) || too_large(f, Some(&*cache))? {
            return Err(refused(m, &blocking));
        }
    }
    let mut found: Vec<Conditional> = Vec::new();
    if let Some(relation) = relation {
        // the zeros of each factor on those of the relation: the irreducible components of their intersection
        let mut seen: Vec<Basic> = Vec::new();
        let mut factors: Vec<Basic> = Vec::new();
        for case in &cases {
            factors.push(expand(&s2(&case.symbol, &case.value)?)?);
        }
        factors.extend(blocking.iter().cloned());
        for factor in &factors {
            for (condition, decomposition) in prime_cases(m, size, &[relation.clone(), factor.clone()], cache)? {
                if !seen.contains(&condition) {
                    seen.push(condition.clone());
                    found.push((condition, decomposition));
                }
            }
        }
        return Ok(found);
    }
    if !blocking.is_empty() && !(numbers_only(&symbols, &blocking) && !m.has(&imaginary_unit())) {
        // the decompositions on curves and at their special points, within the time limit of the settings (the
        // minimal primes of the singular points of a discriminant of a high degree may take very long)
        let timeout: Option<f64> = crate::settings::settings().timeout;
        if let Some(found) =
            crate::timeout::within_time_limit(timeout, || cases_within(m, size, &cases, &blocking, &symbols, cache))?
        {
            return Ok(found);
        }
        let shown: Vec<String> = blocking.iter().map(|f| f.to_string()).collect();
        return Err(not_done(format!(
            "the singular vectors of {} may change where {} vanishes: the decomposition of the matrix there was not found within the time limit of the settings ({} seconds)",
            m.repr(),
            shown.join(" or "),
            match timeout {
                Some(t) => format!("{:?}", t),
                None => "None".to_string(),
            }
        )));
    }
    cases_within(m, size, &cases, &blocking, &symbols, cache)
}

/// The cases of [`cases`] without a relation: the symbols which are
/// polynomials in the others, the real roots of polynomials in the one
/// symbol, the other zeros of the `blocking` factors (`_cases_within`).
fn cases_within(
    m: &ExprMatrix,
    size: usize,
    cases: &[Case],
    blocking: &[Basic],
    symbols: &[Basic],
    cache: &mut Cache,
) -> PolyResult<Vec<Conditional>> {
    use crate::matrices::svd_numberfield::{real_embeddings, real_field_svd, Embedding, RealField};
    let mut found: Vec<Conditional> = Vec::new();
    for case in cases {
        let decomposition: Triple = general_svd(
            &m.subs(&[(case.symbol.clone(), case.value.clone())])?,
            size,
            cache,
            None,
        )?;
        found.push((case.condition.clone(), decomposition));
    }
    if !blocking.is_empty() && numbers_only(symbols, blocking) && !m.has(&imaginary_unit()) {
        for factor in blocking {
            // the real roots of an irreducible polynomial in the one symbol: the matrix of numbers of their field
            let x: &Basic = &symbols[0];
            let field: RealField = real_embeddings(factor, x)?;
            let admitted_roots: Vec<Embedding> = field
                .embeddings
                .iter()
                .filter(|embedding| admitted(x, &embedding.value))
                .cloned()
                .collect();
            let restricted: RealField = RealField {
                generator: x.clone(),
                polynomial: field.polynomial.clone(),
                embeddings: admitted_roots.clone(),
            };
            let decompositions: Vec<Triple> = match real_field_svd(m, &restricted, Some(size)) {
                Ok(d) => d,
                Err(error) if is_refusal(&error) => return Err(refused(m, std::slice::from_ref(factor))),
                Err(error) => return Err(error),
            };
            for (embedding, decomposition) in admitted_roots.iter().zip(decompositions) {
                found.push((crate::core::relational::eq(x, &embedding.value)?, decomposition));
            }
        }
        return Ok(found);
    }
    for factor in blocking {
        if cache.definite.contains(factor) {
            // the real zeros of a factor which does not change its sign: its singular points
            let mut generators: Vec<Basic> = vec![factor.clone()];
            for x in symbols_of(factor) {
                generators.push(expand(&crate::core::function::derivative(factor, &x)?)?);
            }
            found.extend(prime_cases(m, size, &generators, cache)?);
        } else {
            found.extend(prime_cases(m, size, std::slice::from_ref(factor), cache)?);
        }
    }
    Ok(found)
}

// -- the cases on the zeros of polynomials which give no symbol as a polynomial in the others

/// The largest degree, in its main symbol and in all of them, of a
/// polynomial on whose zeros a matrix is decomposed (`_MAIN_DEGREE`,
/// `_TOTAL_DEGREE`).
const MAIN_DEGREE: i64 = 4;
const TOTAL_DEGREE: i64 = 8;

/// Whether the polynomial is beyond the degrees on whose zeros a matrix is
/// decomposed (the field of its zeros has the degree of the polynomial in
/// its main symbol over the rational functions of the others, and each
/// division there is a linear system of that size). A factor which does
/// not change its sign is not: the matrix is decomposed at its singular
/// points only (`_too_large`).
fn too_large(factor: &Basic, cache: Option<&Cache>) -> PolyResult<bool> {
    let symbols: Vec<Basic> = symbols_of(factor);
    if symbols.len() < 2 || cache.is_some_and(|c| c.definite.contains(factor)) {
        return Ok(false);
    }
    let polynomial: crate::polys::polytools::Poly = crate::polys::polytools::Poly::new(factor, &symbols)?;
    let mut smallest: i64 = i64::MAX;
    for i in 0..symbols.len() {
        smallest = smallest.min(polynomial.degree(i)?);
    }
    Ok(polynomial.total_degree() > TOTAL_DEGREE || smallest > MAIN_DEGREE)
}

/// A symbol with its value, a polynomial in the other symbols.
type Substitution = (Basic, Basic);

/// `(x, value)` when the polynomial is `c*x - c*value` with a number `c`
/// and `value` a polynomial in the other symbols (`_solved`).
fn solved(generator: &Basic) -> PolyResult<Option<Substitution>> {
    let symbols: Vec<Basic> = symbols_of(generator);
    if symbols.is_empty() {
        return Ok(None);
    }
    let terms: Terms = crate::polys::polytools::Poly::new(generator, &symbols)?.terms()?;
    let zero: Basic = int(0);
    for (index, x) in symbols.iter().enumerate() {
        let mine: Vec<&(crate::polys::rings::Monomial, Basic)> =
            terms.iter().filter(|(monomial, _)| monomial[index] > 0).collect();
        if mine.len() == 1 && mine[0].0.iter().sum::<u32>() == 1 && mine[0].1.is_rational_class() {
            let value: Basic = expand(&d2(
                &crate::core::mul::neg(&crate::core::subs::subs(generator, x, &zero)?)?,
                &mine[0].1,
            )?)?;
            return Ok(Some((x.clone(), value)));
        }
    }
    Ok(None)
}

/// A prime ideal after the elimination of the symbols which are
/// polynomials in the others: `substitutions` in their order, and the
/// generators `remaining` (`empty`: no zeros at all) (`_Reduced`).
#[derive(Debug, Clone)]
struct Reduced {
    substitutions: Vec<Substitution>,
    remaining: Vec<Basic>,
    empty: bool,
}

/// The generators with each symbol which one of them gives as a polynomial
/// in the others replaced by it (`_eliminated`).
fn eliminated(generators: &[Basic], substitutions: &[Substitution]) -> PolyResult<Reduced> {
    let zero: Basic = int(0);
    let mut done: Vec<Substitution> = substitutions.to_vec();
    let mut remaining: Vec<Basic> = Vec::new();
    for g in generators {
        let expanded: Basic = expand(g)?;
        if expanded != zero {
            remaining.push(expanded);
        }
    }
    let mut progress: bool = true;
    while progress {
        progress = false;
        if remaining.iter().any(|g| g.free_symbols().is_empty()) {
            return Ok(Reduced {
                substitutions: done,
                remaining,
                empty: true,
            });
        }
        for position in 0..remaining.len() {
            let Some((x, value)) = solved(&remaining[position])? else {
                continue;
            };
            let mut next: Vec<Basic> = Vec::new();
            for (k, g) in remaining.iter().enumerate() {
                if k != position {
                    let substituted: Basic = expand(&crate::core::subs::subs(g, &x, &value)?)?;
                    if substituted != zero {
                        next.push(substituted);
                    }
                }
            }
            done.push((x, value));
            remaining = next;
            progress = true;
            break;
        }
    }
    Ok(Reduced {
        substitutions: done,
        remaining,
        empty: false,
    })
}

/// The permutations of `0..n` in lexicographic order
/// (`itertools.permutations(range(n))`).
fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = (0..n).collect();
    loop {
        out.push(current.clone());
        // the next permutation in lexicographic order
        let Some(i) = (0..n.saturating_sub(1)).rev().find(|i| current[*i] < current[i + 1]) else {
            return out;
        };
        let j: usize = (i + 1..n)
            .rev()
            .find(|j| current[*j] > current[i])
            .expect("a larger element");
        current.swap(i, j);
        current[i + 1..].reverse();
    }
}

/// The prime ideal as substitutions and at most one generator: directly,
/// or from a lexicographic Groebner basis for an order of the symbols in
/// which it has this shape (a point whose coordinates are polynomials in
/// one of them, the last symbol; a curve of the space which is a graph
/// over a plane curve). `None` when no order gives it (`_reduced_prime`).
fn reduced_prime(generators: &[Basic]) -> PolyResult<Option<Reduced>> {
    use crate::polys::ideals::Ideal;
    use crate::polys::rings::MonomialOrder;
    let first: Reduced = eliminated(generators, &[])?;
    if first.empty || first.remaining.len() <= 1 {
        return Ok(Some(first));
    }
    let mut symbols: Vec<Basic> = Vec::new();
    for g in &first.remaining {
        for x in symbols_of(g) {
            if !symbols.contains(&x) {
                symbols.push(x);
            }
        }
    }
    symbols.sort_by_key(symbol_name);
    for (tried, order) in permutations(symbols.len()).into_iter().enumerate() {
        if tried >= 24 {
            break;
        }
        let ordered: Vec<Basic> = order.iter().map(|k| symbols[*k].clone()).collect();
        let ideal = Ideal::new(
            &first.remaining,
            &ordered,
            crate::polys::domains::QQ,
            MonomialOrder::Lex,
        )?;
        let basis: Vec<Basic> = ideal
            .groebner_basis(None)?
            .iter()
            .map(|g| ideal.to_expr(g))
            .collect::<PolyResult<_>>()?;
        let candidate: Reduced = eliminated(&basis, &first.substitutions)?;
        if candidate.empty || candidate.remaining.len() <= 1 {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

/// Whether the polynomial is known to have no real zeros within the
/// assumptions of its symbols ([`split`]) (`_never_vanishes`).
fn never_vanishes(polynomial: &Basic, cache: &mut Cache) -> PolyResult<bool> {
    let found: Split = split(polynomial, cache)?;
    Ok(found.cases.is_empty() && found.blocking.is_empty())
}

/// `polynomial = 0` with the constant term on the right
/// (`_curve_equation`).
fn curve_equation(polynomial: &Basic) -> R {
    let constant: Basic = crate::core::expr::as_coeff_add(polynomial).0;
    crate::core::relational::eq(&s2(polynomial, &constant)?, &crate::core::mul::neg(&constant)?)
}

/// The decompositions of the matrix on the real zeros of the polynomials
/// `generators`: one for each irreducible component (a minimal prime of
/// their ideal over the rational numbers) which has real points, see
/// [`prime_case`] (`_prime_cases`).
fn prime_cases(m: &ExprMatrix, size: usize, generators: &[Basic], cache: &mut Cache) -> PolyResult<Vec<Conditional>> {
    use crate::polys::ideals::Ideal;
    use crate::polys::rings::MonomialOrder;
    let primes: Vec<Vec<Basic>> = if generators.len() == 1 {
        vec![generators.to_vec()]
    } else {
        let mut symbols: Vec<Basic> = Vec::new();
        for g in generators {
            for x in symbols_of(g) {
                if !symbols.contains(&x) {
                    symbols.push(x);
                }
            }
        }
        symbols.sort_by_key(symbol_name);
        let ideal = Ideal::new(generators, &symbols, crate::polys::domains::QQ, MonomialOrder::Lex)?;
        if ideal.is_whole_ring()? {
            return Ok(Vec::new());
        }
        let mut primes: Vec<Vec<Basic>> = Vec::new();
        for prime in ideal.minimal_primes()? {
            if !prime.is_whole_ring()? {
                primes.push(prime.exprs()?);
            }
        }
        primes
    };
    let mut found: Vec<Conditional> = Vec::new();
    for prime in &primes {
        found.extend(prime_case(m, size, prime, cache)?);
    }
    Ok(found)
}

/// The decompositions of the matrix on the real zeros of a prime ideal.
/// The symbols which the generators give as polynomials in the others are
/// replaced by them; what is left is
///
/// * nothing: the matrix with fewer symbols is decomposed;
/// * an irreducible polynomial in one symbol: each of its real roots which
///   the assumptions admit is a case, where a real matrix in this symbol
///   alone is decomposed over the number field (`real_field_svd`), and
///   another matrix modulo the polynomial, the root being substituted in
///   the result;
/// * an irreducible polynomial in several symbols (a curve): the matrix is
///   decomposed modulo the polynomial, and the case has the equation of
///   the curve as its condition.
///
/// `NotImplementedError` for the other ideals (`_prime_case`).
fn prime_case(m: &ExprMatrix, size: usize, generators: &[Basic], cache: &mut Cache) -> PolyResult<Vec<Conditional>> {
    use crate::matrices::svd_numberfield::{real_embeddings, real_field_svd, Embedding, RealField};
    for g in generators {
        if never_vanishes(g, cache)? {
            return Ok(Vec::new());
        }
    }
    let Some(reduced) = reduced_prime(generators)? else {
        let shown: Vec<String> = generators.iter().map(|g| g.to_string()).collect();
        return Err(not_done(format!(
            "the singular vectors of {} may change where {} vanish together: the cases are written at the points whose coordinates are polynomials in one of them, and on the curves which are given by one equation after the symbols which are polynomials in the others are replaced",
            m.repr(),
            shown.join(" and ")
        )));
    };
    if reduced.empty {
        return Ok(Vec::new());
    }
    let mut inner: ExprMatrix = m.clone();
    for (x, value) in &reduced.substitutions {
        if value.free_symbols().is_empty() && !admitted(x, value) {
            return Ok(Vec::new());
        }
        inner = inner.subs(&[(x.clone(), value.clone())])?;
    }
    if reduced.remaining.is_empty() {
        let mut conditions: Vec<Basic> = Vec::new();
        for (x, value) in &reduced.substitutions {
            conditions.push(crate::core::relational::eq(x, value)?);
        }
        return Ok(vec![(
            crate::core::logic::and_(&conditions),
            general_svd(&inner, size, cache, None)?,
        )]);
    }
    let relation: Basic = reduced.remaining[0].clone();
    if never_vanishes(&relation, cache)? {
        return Ok(Vec::new());
    }
    if too_large(&relation, None)? {
        return Err(refused(m, std::slice::from_ref(&relation)));
    }
    let own: Vec<Basic> = symbols_of(&relation);
    let mut inside: Vec<Basic> = Vec::new();
    for e in &inner.entries {
        for x in symbols_of(e) {
            if !inside.contains(&x) {
                inside.push(x);
            }
        }
    }
    if own.len() > 1 {
        let mut conditions: Vec<Basic> = Vec::new();
        for (x, value) in &reduced.substitutions {
            conditions.push(crate::core::relational::eq(x, value)?);
        }
        conditions.push(curve_equation(&relation)?);
        return Ok(vec![(
            crate::core::logic::and_(&conditions),
            general_svd(&inner, size, cache, Some(&relation))?,
        )]);
    }
    let y: &Basic = &own[0];
    let field: RealField = real_embeddings(&relation, y)?;
    let admitted_roots: Vec<Embedding> = field
        .embeddings
        .iter()
        .filter(|embedding| admitted(y, &embedding.value))
        .cloned()
        .collect();
    if admitted_roots.is_empty() {
        return Ok(Vec::new());
    }
    let decompositions: Vec<Triple> = if inside.is_empty() {
        let decomposition: Triple = general_svd(&inner, size, cache, None)?;
        vec![decomposition; admitted_roots.len()]
    } else if inside.len() == 1 && inside[0] == *y && !inner.has(&imaginary_unit()) {
        let restricted: RealField = RealField {
            generator: y.clone(),
            polynomial: field.polynomial.clone(),
            embeddings: admitted_roots.clone(),
        };
        match real_field_svd(&inner, &restricted, Some(size)) {
            Ok(d) => d,
            Err(error) if is_refusal(&error) => return Err(refused(m, std::slice::from_ref(&relation))),
            Err(error) => return Err(error),
        }
    } else {
        let (u, s, v) = general_svd(&inner, size, cache, Some(&relation))?;
        let mut found: Vec<Triple> = Vec::new();
        for embedding in &admitted_roots {
            let at: [(Basic, Basic); 1] = [(y.clone(), embedding.value.clone())];
            found.push((u.subs(&at)?, s.subs(&at)?, v.subs(&at)?));
        }
        found
    };
    let mut found: Vec<Conditional> = Vec::new();
    for (embedding, decomposition) in admitted_roots.iter().zip(decompositions) {
        let mut conditions: Vec<Basic> = Vec::new();
        for (x, value) in &reduced.substitutions {
            conditions.push(crate::core::relational::eq(
                x,
                &expr(crate::core::subs::subs(value, y, &embedding.value)?)?,
            )?);
        }
        conditions.push(crate::core::relational::eq(y, &embedding.value)?);
        found.push((crate::core::logic::and_(&conditions), decomposition));
    }
    Ok(found)
}

fn expr(value: Basic) -> R {
    if crate::core::logic::is_boolean(&value) {
        return Err(PolyError::Type(format!("not an expression: {}", value)));
    }
    Ok(value)
}

// -- the decomposition on the zeros of an irreducible polynomial, and of a matrix with I

/// What [`field_block`] finds for a block `M` with at least as many rows
/// as columns, over a field: the singular vectors of the singular values
/// which are not zero there, the polynomials `exceptional` where they
/// fail, and the product `cofactor` of the monic factors of the
/// characteristic polynomial of `M^* M` without its root 0, of the
/// multiplicity `nullity` (`_Spectrum`).
struct Spectrum<'a> {
    m: ExprMatrix,
    field: &'a LocusField,
    left: Vec<ExprMatrix>,
    sigma: Vec<Basic>,
    right: Vec<ExprMatrix>,
    exceptional: Vec<Basic>,
    cofactor: Vec<Basic>,
    nullity: usize,
}

impl<'a> Spectrum<'a> {
    fn new(m: ExprMatrix, field: &'a LocusField) -> Spectrum<'a> {
        Spectrum {
            m,
            field,
            left: Vec::new(),
            sigma: Vec::new(),
            right: Vec::new(),
            exceptional: Vec::new(),
            cofactor: vec![int(1)],
            nullity: 0,
        }
    }

    /// Records the denominator of an element of the field which a formula
    /// is written with.
    fn used(&mut self, e: &Basic) -> R {
        let denominator: Basic =
            crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(e, false, true)?)?.1;
        if !denominator.free_symbols().is_empty() && !self.exceptional.contains(&denominator) {
            self.exceptional.push(denominator);
        }
        Ok(e.clone())
    }

    /// Records an element of the field, not zero, which a formula needs not
    /// to vanish.
    fn fails(&mut self, e: &Basic) -> PolyResult<()> {
        let (numerator, denominator): (Basic, Basic) =
            crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(e, false, true)?)?;
        if numerator == int(0) {
            return Err(PolyError::Arithmetic(format!(
                "an element which vanishes on the zeros of {}",
                self.field
                    .relation
                    .as_ref()
                    .map(|r| r.to_string())
                    .unwrap_or_else(|| "None".to_string())
            )));
        }
        for part in [numerator, denominator] {
            if !part.free_symbols().is_empty() && !self.exceptional.contains(&part) {
                self.exceptional.push(part);
            }
        }
        Ok(())
    }

    /// `M^* M`, or `M M^*`.
    fn gram(&self, right: bool) -> PolyResult<ExprMatrix> {
        let (field, m) = (self.field, &self.m);
        let mut entries: Vec<Basic> = Vec::new();
        if right {
            for i in 0..m.cols {
                for j in 0..m.cols {
                    let mut terms: Vec<Basic> = Vec::new();
                    for k in 0..m.rows {
                        terms.push(m2(&field.conjugate(m.at(k, i))?, m.at(k, j))?);
                    }
                    entries.push(field.normal(&crate::core::add::add(&terms)?)?);
                }
            }
            return ExprMatrix::new(m.cols, m.cols, entries);
        }
        for i in 0..m.rows {
            for j in 0..m.rows {
                let mut terms: Vec<Basic> = Vec::new();
                for k in 0..m.cols {
                    terms.push(m2(m.at(i, k), &field.conjugate(m.at(j, k))?)?);
                }
                entries.push(field.normal(&crate::core::add::add(&terms)?)?);
            }
        }
        ExprMatrix::new(m.rows, m.rows, entries)
    }

    /// `count` orthonormal vectors of the null space of `M` (`right`) or of
    /// `M^*`: from columns of the projector `q(H)/q(0)` on the null space
    /// of `H = M^* M` (or `M M^*`), `q` being the cofactor, which holds
    /// where the roots of `q` are distinct and not zero; the Gram
    /// determinant of the columns is the other polynomial which must not
    /// vanish.
    fn nulls(&mut self, count: usize, right: bool) -> PolyResult<Vec<ExprMatrix>> {
        let field: &LocusField = self.field;
        let h: ExprMatrix = self.gram(right)?;
        let size: usize = h.rows;
        let zero: Basic = int(0);
        let mut projector: Vec<Vec<Basic>> = (0..size)
            .map(|i| {
                (0..size)
                    .map(|k| if i == k { self.cofactor[0].clone() } else { zero.clone() })
                    .collect()
            })
            .collect();
        for coefficient in &self.cofactor[1..] {
            let mut next: Vec<Vec<Basic>> = Vec::new();
            for (i, current) in projector.iter().enumerate() {
                let mut row: Vec<Basic> = Vec::new();
                for k in 0..size {
                    let mut terms: Vec<Basic> = Vec::new();
                    for (l, entry) in current.iter().enumerate() {
                        terms.push(m2(entry, h.at(l, k))?);
                    }
                    let shift: Basic = if i == k { coefficient.clone() } else { zero.clone() };
                    row.push(field.normal(&a2(&crate::core::add::add(&terms)?, &shift)?)?);
                }
                next.push(row);
            }
            projector = next;
        }
        let scale: Basic = self.cofactor[self.cofactor.len() - 1].clone();
        let mut chosen: Option<Vec<usize>> = None;
        let mut failing: Basic = zero.clone();
        let mut weight: i64 = 0;
        for trial in combinations(size, count) {
            let mut entries: Vec<Basic> = Vec::new();
            for i in &trial {
                for k in &trial {
                    entries.push(projector[*i][*k].clone());
                }
            }
            let minor: Basic =
                field.normal(&crate::matrices::linalg::det(&ExprMatrix::new(count, count, entries)?)?)?;
            if minor == zero {
                continue;
            }
            let measure: i64 = weight_of(&minor)?;
            if chosen.is_none() || measure < weight {
                chosen = Some(trial.clone());
                failing = minor;
                weight = measure;
            }
            if measure == 0 {
                break;
            }
        }
        let Some(chosen) = chosen else {
            return Err(not_done(format!(
                "the null space of {} has not {} dimensions",
                self.m.repr(),
                count
            )));
        };
        self.fails(&failing)?;
        let vectors: Vec<Vec<Basic>> = chosen
            .iter()
            .map(|k| (0..size).map(|i| projector[i][*k].clone()).collect())
            .collect();
        let selected: Vec<Vec<Basic>> = chosen
            .iter()
            .map(|i| chosen.iter().map(|k| projector[*i][*k].clone()).collect())
            .collect();
        let mut found: Vec<ExprMatrix> = Vec::new();
        for (combined, squared) in orthogonalised(&vectors, &selected, &|e: &Basic| field.normal(e))? {
            let length: Basic = sqrt(&factored(&self.used(&field.normal(&m2(&squared, &scale)?)?)?)?)?;
            let mut entries: Vec<Basic> = Vec::new();
            for e in &combined {
                if *e == zero {
                    entries.push(zero.clone());
                } else {
                    let unit_entry: Basic = d2(&self.used(e)?, &length)?;
                    entries.push(crate::polys::rationaltools::together(
                        &normal(&unit_entry)?,
                        false,
                        true,
                    )?);
                }
            }
            found.push(ExprMatrix::new(size, 1, entries)?);
        }
        Ok(found)
    }
}

/// A measure of the zeros of an element of a field: 0 for a number, the
/// degrees of its numerator and denominator otherwise (`_weight`).
fn weight_of(e: &Basic) -> PolyResult<i64> {
    let (numerator, denominator): (Basic, Basic) =
        crate::core::expr::as_numer_denom(&crate::polys::rationaltools::together(e, false, true)?)?;
    let mut total: i64 = 0;
    for part in [numerator, denominator] {
        let symbols: Vec<Basic> = symbols_of(&part);
        if !symbols.is_empty() {
            total += crate::polys::polytools::Poly::new(&part, &symbols)?.total_degree();
        }
    }
    Ok(total)
}

/// The polynomial in `unknown` with these coefficients (the highest degree
/// first) multiplied by their denominators (`_cleared`).
fn cleared(polynomial: &[Basic], unknown: &Basic) -> R {
    let top: usize = polynomial.len() - 1;
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in polynomial.iter().enumerate() {
        terms.push(m2(c, &crate::core::power::pow(unknown, &int((top - k) as i64))?)?);
    }
    let together: Basic =
        crate::polys::rationaltools::together(&normal(&crate::core::add::add(&terms)?)?, false, true)?;
    expand(&crate::core::expr::as_numer_denom(&together)?.0)
}

/// The singular vectors of a block `M` with at least as many rows as
/// columns, over a field ([`LocusField`]): as in [`generic_block`], with
/// the polynomials taken in the field. With a relation, the factors of the
/// characteristic polynomial of `G = M^* M` are those of its square-free
/// factorisation in the field (the roots of a factor have one
/// multiplicity; nothing is factored over the field): where the
/// denominators of their coefficients, their discriminants, their
/// resultants and their trailing coefficients do not vanish, the
/// characteristic polynomial at that point has these roots with these
/// multiplicities, and the projectors hold. Without a relation they are
/// the irreducible factors over the rational numbers (`_field_block`).
fn field_block<'a>(m: &ExprMatrix, field: &'a LocusField, unknown: &Basic) -> PolyResult<Spectrum<'a>> {
    let n: usize = m.cols;
    let zero: Basic = int(0);
    let mut result: Spectrum<'a> = Spectrum::new(m.clone(), field);
    for e in &m.entries {
        result.used(e)?;
    }
    let g: ExprMatrix = result.gram(true)?;
    let mut shifted: Vec<Basic> = Vec::new();
    for i in 0..n {
        for k in 0..n {
            let diagonal: Basic = if i == k { unknown.clone() } else { zero.clone() };
            shifted.push(s2(&diagonal, g.at(i, k))?);
        }
    }
    let characteristic: Vec<Basic> = field.coefficients(
        &crate::matrices::linalg::det(&ExprMatrix::new(n, n, shifted)?)?,
        unknown,
    )?;
    let mut classes: Vec<(Vec<Basic>, usize)> = Vec::new();
    if field.relation.is_none() {
        let mut symbols: Vec<Basic> = Vec::new();
        for c in &characteristic {
            for x in symbols_of(c) {
                if !symbols.contains(&x) {
                    symbols.push(x);
                }
            }
        }
        symbols.sort_by_key(symbol_name);
        let mut gens: Vec<Basic> = vec![unknown.clone()];
        gens.extend(symbols);
        for (factor, exponent) in
            crate::polys::polytools::factor_list(&field.value(&characteristic, unknown)?, &gens)?.1
        {
            if !factor.has(unknown) {
                continue;
            }
            let Some(multiplicity) = exponent.as_rational().filter(|_| exponent.is_integer_value()) else {
                return Err(PolyError::Type(format!(
                    "a multiplicity which is not an integer: {}",
                    exponent
                )));
            };
            let multiplicity: usize = usize::try_from(&crate::numbers::numer(multiplicity))
                .map_err(|_| PolyError::Type(format!("a multiplicity which is not an integer: {}", exponent)))?;
            let coefficients: Vec<Basic> = field.coefficients(&factor, unknown)?;
            if !coefficients[0].is_rational_class() {
                return Err(not_done(format!(
                    "a factor of the characteristic polynomial which is not monic: {}",
                    factor
                )));
            }
            classes.push((field.monic_polynomial(&coefficients)?, multiplicity));
        }
    } else {
        classes = field.classes(&characteristic)?;
    }
    let mut factors: Vec<(Vec<Basic>, usize)> = Vec::new();
    for (coefficients, multiplicity) in classes {
        let mut coefficients: Vec<Basic> = coefficients;
        if coefficients[coefficients.len() - 1] == zero {
            result.nullity = multiplicity;
            coefficients.pop();
        }
        if coefficients.len() > 1 {
            for c in &coefficients {
                result.used(c)?;
            }
            factors.push((coefficients, multiplicity));
        }
    }
    for (coefficients, _) in &factors {
        result.cofactor = field.multiply(&result.cofactor, coefficients)?;
    }
    let mut squarefree: Vec<Basic> = result.cofactor.clone();
    if result.nullity > 0 {
        squarefree.push(zero.clone());
    }
    let ascending: Vec<Basic> = squarefree.iter().rev().cloned().collect();
    let degree: usize = ascending.len() - 1;
    // the polynomials which must not vanish: the trailing coefficients, the resultants, the discriminants
    for (index, (coefficients, _)) in factors.iter().enumerate() {
        result.fails(&coefficients[coefficients.len() - 1])?;
        if coefficients.len() > 2 {
            let discriminant: Basic = field.norm(&field.derivative(coefficients)?, coefficients)?;
            result.fails(&discriminant)?;
        }
        for (other, _) in &factors[index + 1..] {
            let resultant: Basic = field.norm(other, coefficients)?;
            result.fails(&resultant)?;
        }
    }
    if factors.is_empty() {
        return Ok(result);
    }
    // N = sum(b_j*G**j) with the quotient s/(t - l) = sum(b_j*t**j) by synthetic division
    let mut quotient: Vec<Basic> = vec![zero.clone(); degree];
    quotient[degree - 1] = ascending[degree].clone();
    for j in (1..degree).rev() {
        quotient[j - 1] = a2(&ascending[j], &m2(unknown, &quotient[j])?)?;
    }
    let mut power: ExprMatrix = ExprMatrix::eye(n);
    let mut total: Vec<Vec<Basic>> = vec![vec![zero.clone(); n]; n];
    for (j, coefficient) in quotient.iter().enumerate() {
        for (i, row) in total.iter_mut().enumerate() {
            for (k, entry) in row.iter_mut().enumerate() {
                *entry = a2(entry, &m2(coefficient, power.at(i, k))?)?;
            }
        }
        if j + 1 < degree {
            power = power.matmul(&g)?.applyfunc(&|e: &Basic| field.normal(e))?;
        }
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in ascending.iter().enumerate().skip(1) {
        terms.push(m2(
            &m2(&int(k as i64), c)?,
            &crate::core::power::pow(unknown, &int(k as i64 - 1))?,
        )?);
    }
    let derivative: Basic = crate::core::add::add(&terms)?;
    let mut pending: Vec<(Vec<Basic>, usize)> = factors;
    while !pending.is_empty() {
        let (coefficients, multiplicity) = pending.remove(0);
        let size: usize = coefficients.len() - 1;
        let reduce = |e: &Basic| -> R {
            field.value(
                &field.divide(&field.coefficients(e, unknown)?, &coefficients)?.1,
                unknown,
            )
        };
        let big_n: Vec<Vec<Basic>> = total
            .iter()
            .map(|row| row.iter().map(&reduce).collect::<PolyResult<Vec<Basic>>>())
            .collect::<PolyResult<_>>()?;
        let scale: Basic = reduce(&derivative)?;
        let mut chosen: Option<Vec<usize>> = None;
        let mut weight: i64 = 0;
        let mut failing: Basic = zero.clone();
        let mut divisor: Vec<Basic> = Vec::new();
        for trial in combinations(n, multiplicity) {
            let minor: Basic = if multiplicity == 1 {
                big_n[trial[0]][trial[0]].clone()
            } else {
                let mut entries: Vec<Basic> = Vec::new();
                for i in &trial {
                    for k in &trial {
                        entries.push(big_n[*i][*k].clone());
                    }
                }
                reduce(&crate::matrices::linalg::det(&ExprMatrix::new(
                    multiplicity,
                    multiplicity,
                    entries,
                )?)?)?
            };
            if minor == zero {
                continue;
            }
            let value: Basic = field.norm(&field.coefficients(&minor, unknown)?, &coefficients)?;
            if value == zero {
                // the minor vanishes at some of the roots only: the factor is not irreducible over the field
                divisor = field.gcd(&coefficients, &field.coefficients(&minor, unknown)?)?;
                continue;
            }
            let measure: i64 = weight_of(&value)?;
            if chosen.is_none() || measure < weight {
                chosen = Some(trial.clone());
                failing = value;
                weight = measure;
            }
            if measure == 0 {
                break;
            }
        }
        let Some(chosen) = chosen else {
            if !(1 < divisor.len() && divisor.len() < coefficients.len()) {
                return Err(not_done(format!(
                    "the eigenspace of the factor {}",
                    field.value(&coefficients, unknown)?
                )));
            }
            // no columns hold at all the roots: the two factors of the factor one after the other
            let other: Vec<Basic> = field.divide(&coefficients, &divisor)?.0;
            for part in [divisor, other] {
                for c in &part {
                    result.used(c)?;
                }
                pending.push((part, multiplicity));
            }
            continue;
        };
        result.fails(&failing)?;
        let vectors: Vec<Vec<Basic>> = chosen
            .iter()
            .map(|k| (0..n).map(|i| big_n[i][*k].clone()).collect())
            .collect();
        let selected: Vec<Vec<Basic>> = chosen
            .iter()
            .map(|i| chosen.iter().map(|k| big_n[*i][*k].clone()).collect())
            .collect();
        let mut formulas: Vec<SingularPair> = Vec::new();
        for (combined, squared) in orthogonalised(&vectors, &selected, &reduce)? {
            let mut images: Vec<Basic> = Vec::new();
            for i in 0..m.rows {
                let parts: Vec<Basic> = (0..n)
                    .map(|k| m2(m.at(i, k), &combined[k]))
                    .collect::<PolyResult<_>>()?;
                images.push(reduce(&crate::core::add::add(&parts)?)?);
            }
            let weighted: Basic = m2(&squared, &scale)?;
            let pair: SingularPair = SingularPair {
                right: combined,
                squared: reduce(&weighted)?,
                left: images,
                scaled: reduce(&m2(&weighted, unknown)?)?,
            };
            for e in pair
                .right
                .iter()
                .chain(pair.left.iter())
                .chain([&pair.squared, &pair.scaled])
            {
                result.used(e)?;
            }
            formulas.push(pair);
        }
        let factor: Basic = if size < 4 {
            field.value(&coefficients, unknown)?
        } else {
            cleared(&coefficients, unknown)?
        };
        let unit_vector = |entries: &[Basic], length: &Basic| -> PolyResult<ExprMatrix> {
            Ok(ExprMatrix::column(
                entries
                    .iter()
                    .map(|e| crate::polys::rationaltools::together(&normal(&d2(e, length)?)?, false, true))
                    .collect::<PolyResult<_>>()?,
            ))
        };
        for value in roots_of_factor(&factor, unknown)? {
            for pair in &formulas {
                let (vector, image): (ExprMatrix, ExprMatrix) = if size == 1 {
                    let length: Basic = sqrt(&factored(&pair.squared)?)?;
                    let vector: ExprMatrix = unit_vector(&pair.right, &length)?;
                    let longer: Basic = sqrt(&factored(&pair.scaled)?)?;
                    (vector, unit_vector(&pair.left, &longer)?)
                } else {
                    let length: Basic = sqrt(&at(&pair.squared, unknown, &value)?)?;
                    let vector: ExprMatrix = ExprMatrix::column(
                        pair.right
                            .iter()
                            .map(|e| d2(&at(e, unknown, &value)?, &length))
                            .collect::<PolyResult<_>>()?,
                    );
                    let longer: Basic = sqrt(&at(&pair.scaled, unknown, &value)?)?;
                    let image: ExprMatrix = ExprMatrix::column(
                        pair.left
                            .iter()
                            .map(|e| d2(&at(e, unknown, &value)?, &longer))
                            .collect::<PolyResult<_>>()?,
                    );
                    (vector, image)
                };
                result.left.push(image);
                result
                    .sigma
                    .push(sqrt(&if size == 1 { factored(&value)? } else { value.clone() })?);
                result.right.push(vector);
            }
        }
    }
    Ok(result)
}

/// The conjugate transpose, in the field (`_star`).
fn star(m: &ExprMatrix, field: &LocusField) -> PolyResult<ExprMatrix> {
    let mut entries: Vec<Basic> = Vec::new();
    for j in 0..m.cols {
        for i in 0..m.rows {
            entries.push(field.conjugate(m.at(i, j))?);
        }
    }
    ExprMatrix::new(m.cols, m.rows, entries)
}

/// The decomposition with `size` columns of a matrix of polynomials (with
/// rational coefficients, or rational numbers and `I`) at the generic
/// point of the zeros of `relation` (of the space of the symbols, without
/// a relation): block by block ([`field_block`]), with orthonormal vectors
/// of the null spaces for the singular values which are zero there, and
/// the polynomials where it fails (`_field_parts`).
#[allow(clippy::mutable_key_type)]
fn field_parts(m: &ExprMatrix, size: usize, relation: Option<&Basic>) -> PolyResult<Generic> {
    let zero: Basic = int(0);
    let mut unit_symbol: Option<Basic> = None;
    let mut inner: ExprMatrix = m.clone();
    let mut back: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    let mut names: Vec<String> = Vec::new();
    for e in &m.entries {
        for s in e.free_symbols() {
            if s.is_symbol() {
                names.push(symbol_name(&s));
            }
        }
    }
    if let Some(relation) = relation {
        names.extend(symbols_of(relation).iter().map(symbol_name));
    }
    let fresh = |base: &str| -> String {
        let (mut name, mut k): (String, usize) = (base.to_string(), 0);
        while names.contains(&name) {
            name = format!("{}{}", base, k);
            k += 1;
        }
        name
    };
    if m.has(&imaginary_unit()) {
        let symbol: Basic = crate::core::symbol::Symbol::new(&fresh("_i"), &[]).0;
        let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
        rule.insert(imaginary_unit(), symbol.clone());
        inner = m.xreplace(&rule);
        back.insert(symbol.clone(), imaginary_unit());
        unit_symbol = Some(symbol);
    }
    let field: LocusField = LocusField::new(relation, unit_symbol.as_ref())?;
    inner = inner.applyfunc(&|e: &Basic| field.normal(e))?;
    let unknown: Basic = crate::core::symbol::Symbol::new(&fresh("_lambda"), &[]).0;
    let mut result: Generic = Generic::default();
    let mut spectra: Vec<(Spectrum, bool, Vec<usize>, Vec<usize>)> = Vec::new();
    let mut in_rows: Vec<usize> = Vec::new();
    let mut in_cols: Vec<usize> = Vec::new();
    for (rows, cols) in blocks(&inner) {
        in_rows.extend(rows.iter().cloned());
        in_cols.extend(cols.iter().cloned());
        let mut entries: Vec<Basic> = Vec::new();
        for i in &rows {
            for j in &cols {
                entries.push(inner.at(*i, *j).clone());
            }
        }
        let block: ExprMatrix = ExprMatrix::new(rows.len(), cols.len(), entries)?;
        let flipped: bool = block.cols > block.rows;
        let decomposed: ExprMatrix = if flipped { star(&block, &field)? } else { block };
        let spectrum: Spectrum = field_block(&decomposed, &field, &unknown)?;
        let (left, right) = if flipped {
            (&spectrum.right, &spectrum.left)
        } else {
            (&spectrum.left, &spectrum.right)
        };
        result.left.extend(left.iter().map(|u| embedded(u, &rows, m.rows)));
        result.sigma.extend(spectrum.sigma.iter().cloned());
        result.right.extend(right.iter().map(|v| embedded(v, &cols, m.cols)));
        spectra.push((spectrum, flipped, rows, cols));
    }
    if result.sigma.len() > size {
        return Err(PolyError::Arithmetic(format!(
            "{} singular values which are not zero for {} columns",
            result.sigma.len(),
            size
        )));
    }
    let missing: usize = size - result.sigma.len();
    // the null spaces: the unit vectors of the rows and columns of zeros, then vectors of the blocks
    let mut left_null: Vec<ExprMatrix> = (0..m.rows)
        .filter(|i| !in_rows.contains(i))
        .map(|i| unit(m.rows, i))
        .take(missing)
        .collect();
    let mut right_null: Vec<ExprMatrix> = (0..m.cols)
        .filter(|j| !in_cols.contains(j))
        .map(|j| unit(m.cols, j))
        .take(missing)
        .collect();
    for (spectrum, flipped, rows, cols) in spectra.iter_mut() {
        let (block_rows, block_cols): (usize, usize) = (spectrum.m.rows, spectrum.m.cols);
        let rank_here: usize = block_cols - spectrum.nullity;
        for of_block in [true, false] {
            // of the block as it was decomposed: its null space, or that of its conjugate transpose
            let (target, indices, total): (&mut Vec<ExprMatrix>, &Vec<usize>, usize) = if of_block != *flipped {
                (&mut right_null, &*cols, m.cols)
            } else {
                (&mut left_null, &*rows, m.rows)
            };
            let available: usize = (if of_block { block_cols } else { block_rows }) - rank_here;
            let count: usize = available.min(missing - target.len());
            if count > 0 {
                for v in spectrum.nulls(count, of_block)? {
                    target.push(embedded(&v, indices, total));
                }
            }
        }
    }
    if left_null.len() < missing || right_null.len() < missing {
        return Err(PolyError::Arithmetic(format!(
            "null spaces of {} without {} dimensions",
            m.repr(),
            missing
        )));
    }
    result.left.extend(left_null);
    result.sigma.extend(std::iter::repeat(zero).take(missing));
    result.right.extend(right_null);
    for (spectrum, _, _, _) in &spectra {
        for e in &spectrum.exceptional {
            if !result.exceptional.contains(e) {
                result.exceptional.push(e.clone());
            }
        }
    }
    if !back.is_empty() {
        result.left = result.left.iter().map(|u| u.xreplace(&back)).collect();
        result.right = result.right.iter().map(|v| v.xreplace(&back)).collect();
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize, entries: &[&str]) -> ExprMatrix {
        let parsed: Vec<Basic> = entries
            .iter()
            .map(|e| crate::core::parsing::parse(e, true).expect("parsed"))
            .collect();
        ExprMatrix::new(rows, cols, parsed).expect("a matrix")
    }

    #[test]
    fn ordered_singular_values() {
        // without `ordered` they are sqrt(a**2), 2 at every a
        let (_, s, _) = svd(&matrix(2, 2, &["a", "0", "0", "2"]), true).unwrap();
        assert_eq!(
            s.at(0, 0).to_string(),
            "Piecewise((2, Eq(a, 0)), (sqrt(a**2), a <= -2), (2, a <= 2), (sqrt(a**2), True))"
        );
        // the order is not decided with two symbols
        assert!(matches!(
            svd(&matrix(2, 2, &["a", "0", "0", "b"]), true),
            Err(PolyError::NotImplemented(_))
        ));
    }

    #[test]
    fn insertion_is_stable() {
        let values: [i32; 5] = [2, 1, 2, 0, 1];
        let order: Vec<usize> = sorted_indices(5, &|j, k| Ok((values[j] - values[k]).signum())).unwrap();
        assert_eq!(order, vec![3, 1, 4, 0, 2]);
    }

    #[test]
    fn generic_rank_three_with_a_symbol() {
        // the doctest of svd: the cases at t = 0
        let (u, s, _) = svd(&matrix(3, 3, &["1", "t", "0", "0", "1", "0", "0", "0", "t"]), false).unwrap();
        assert_eq!(
            s.at(0, 0).to_string(),
            "Piecewise((1, Eq(t, 0)), (sqrt(t**2/2 + sqrt(t**2*(t**2 + 4))/2 + 1), True))"
        );
        assert_eq!(s.at(2, 2).to_string(), "Piecewise((0, Eq(t, 0)), (sqrt(t**2), True))");
        assert_eq!(u.at(2, 2).to_string(), "Piecewise((1, Eq(t, 0)), (t/sqrt(t**2), True))");
    }

    #[test]
    fn square_roots_of_rationals_over_their_field() {
        let (u, s, v) = svd(&matrix(2, 2, &["sqrt(2)", "2", "1", "sqrt(2)"]), false).unwrap();
        assert_eq!(u.repr(), "ExprMatrix([[sqrt(6)/3], [sqrt(3)/3]])");
        assert_eq!(s.repr(), "ExprMatrix([[3]])");
        assert_eq!(v.repr(), "ExprMatrix([[sqrt(3)/3], [sqrt(6)/3]])");
    }

    #[test]
    fn cases_on_a_curve_which_is_not_a_graph() {
        // svd raised NotImplementedError: the rank is 1 on the circle a**2 + b**2 = 1, which is not the graph of
        // a polynomial (the doctest of svd)
        let (_, s, _) = svd(&matrix(2, 2, &["a", "b - 1", "b + 1", "-a"]), false).unwrap();
        assert_eq!(s.at(1, 1).args()[1].to_string(), "(0, Eq(a**2 + b**2, 1))");
    }

    #[test]
    fn cases_with_symbols_and_the_imaginary_unit() {
        // svd of a matrix with symbols and I raised NotImplementedError: the Hermitian matrix M^* M over the
        // rational functions of the symbols and I; the singular values at a = 0 are sqrt(2) and 0
        let (_, s, _) = svd(&matrix(2, 2, &["a", "I", "0", "1"]), false).unwrap();
        let a: Basic = crate::core::symbol::Symbol::new("a", &[]).0;
        let at_zero: ExprMatrix = s.subs(&[(a, int(0))]).unwrap();
        assert_eq!(at_zero.repr(), "ExprMatrix([[sqrt(2), 0], [0, 0]])");
    }

    #[test]
    fn real_expressions_as_symbols() {
        // svd raised NotImplementedError: sin(x) of a real x is a new real symbol, with its cases
        let x: Basic = crate::core::symbol::Symbol::new("x", &[(crate::core::assumptions::Predicate::real, true)]).0;
        let sine: Basic = crate::functions::elementary::trigonometric::sin(&x).unwrap();
        let m: ExprMatrix = ExprMatrix::new(2, 2, vec![sine, int(1), int(0), int(1)]).unwrap();
        let (u, s, v) = svd(&m, false).unwrap();
        let shown: String = format!("{} {} {}", u.repr(), s.repr(), v.repr());
        assert!(shown.contains("Eq(sin(x), 0)"), "{}", shown);
        // an expression which is not known to be real is refused
        match svd(&matrix(2, 2, &["sqrt(x)", "x", "0", "1"]), false) {
            Err(PolyError::NotImplemented(_)) => {}
            other => panic!("{:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn refusals_of_the_general_method() {
        for (entries, expected) in [
            (
                // (1/a is decomposed by clearing the denominators since the noon round)
                ["sqrt(a)", "1", "0", "0", "1", "a", "1", "0", "1"],
                "not known to be real",
            ),
            (
                ["b", "a - b", "b", "b**2", "b", "-a", "a**2", "a + b", "0"],
                "may change where",
            ),
        ] {
            match svd(&matrix(3, 3, &entries), false) {
                Err(PolyError::NotImplemented(message)) => assert!(message.contains(expected), "{}", message),
                other => panic!("{:?}", other.map(|_| ())),
            }
        }
    }
}
