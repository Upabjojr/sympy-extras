//! Port of `sympy_extras/matrices/svd.py`: singular values (the square
//! roots of the eigenvalues of `M^T M`) and the singular value
//! decomposition of a rational matrix, the right singular vectors
//! orthogonalised in the extension `QQ[t]/(factor)` and the real roots of
//! cubics in trigonometric form.

use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::matrices::dense::ExprMatrix;
use crate::matrices::eigen::{
    characteristic_factors, column, eigenvalues, extension, field_nullspace, fresh_symbol, shifted, sqrt, Ext, ExtElem,
    Field, RationalEntries,
};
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
            for root in real_roots(&factor, &unknown)? {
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

fn orthogonal<F: Field>(f: &Ext<F>, vectors: Vec<Vec<ExtElem<F>>>) -> PolyResult<Vec<(Vec<ExtElem<F>>, ExtElem<F>)>> {
    let dot = |u: &[ExtElem<F>], v: &[ExtElem<F>]| -> ExtElem<F> {
        let mut total = f.zero();
        for (a, b) in u.iter().zip(v.iter()) {
            if !a.is_empty() && !b.is_empty() {
                total = f.add(&total, &f.mul(a, b));
            }
        }
        total
    };
    let mut done: Vec<(Vec<ExtElem<F>>, ExtElem<F>)> = Vec::new();
    for vector in vectors {
        let mut current = vector;
        for (other, norm) in &done {
            let factor = f.mul(&dot(&current, other), &f.invert(norm)?);
            if !factor.is_empty() {
                current = current
                    .iter()
                    .zip(other.iter())
                    .map(|(a, b)| f.sub(a, &f.mul(&factor, b)))
                    .collect();
            }
        }
        let norm = dot(&current, &current);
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
        return Err(PolyError::NotImplemented(format!(
            "the roots of {} are not expressed in radicals",
            factor
        )));
    }
    Ok(found.iter().map(|(r, _)| r.clone()).collect())
}

fn singular_vectors<F: Field>(field: &F, g: &ExprMatrix) -> PolyResult<Vec<(Basic, ExprMatrix)>> {
    let unknown: Basic = fresh_symbol(g);
    let (_, factors) = characteristic_factors(g, &unknown)?;
    let mut pairs: Vec<(Basic, ExprMatrix)> = Vec::new();
    for (factor, _) in &factors {
        if crate::core::subs::subs(factor, &unknown, &int(0))? == int(0) {
            continue;
        }
        let f = extension(field, factor, &unknown)?;
        let basis = orthogonal::<F>(&f, field_nullspace(&shifted(field, &f, g)?)?)?;
        for value in real_roots(factor, &unknown)? {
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

/// `M = U*S*V^T` for a rational matrix, or a matrix with symbols taken
/// to be real (`svd`).
pub fn svd(m: &ExprMatrix) -> PolyResult<(ExprMatrix, ExprMatrix, ExprMatrix)> {
    if !m.entries.iter().all(|e| e.is_rational_class())
        && m.entries.iter().any(|e| !e.free_symbols().is_empty())
        && !m.entries.iter().any(|e| e.preorder().iter().any(|n| n.is_float()))
    {
        return symbolic_svd(m);
    }
    if !m.entries.iter().all(|e| e.is_rational_class()) {
        return Err(PolyError::NotImplemented(
            "the singular value decomposition of a matrix whose entries are not rational numbers".to_string(),
        ));
    }
    let pairs = singular_vectors(&RationalEntries::new(), &gram(m)?)?;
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
    use crate::core::assumptions::Predicate;
    if let Some(z) = crate::core::expr::is(e, Predicate::zero) {
        return Ok(!z);
    }
    let question: Basic = crate::core::relational::ne(&e.xreplace(&real_dummies(e)), &int(0))?;
    let timeout: Option<f64> = crate::settings::settings().timeout;
    let found = crate::timeout::attempt_within(timeout, || crate::assumptions::ask::ask(&question, &[], None))?;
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
    let generic: usize = crate::matrices::linalg::rank(m)?;
    if generic == 1 {
        return rank_one_svd(m);
    }
    if generic == 2 && m.cols == 2 {
        return two_column_svd(m);
    }
    Err(not_done(format!(
        "the singular value decomposition of a matrix with symbols of rank {} with {} rows and {} columns (done: rank 1, two rows, two columns)",
        generic, m.rows, m.cols
    )))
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
