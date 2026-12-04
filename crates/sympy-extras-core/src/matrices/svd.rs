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

/// `M = U*S*V^T` for a rational matrix, a matrix of polynomials in one
/// real algebraic number, or a matrix with symbols taken to be real
/// (`svd`).
pub fn svd(m: &ExprMatrix) -> PolyResult<(ExprMatrix, ExprMatrix, ExprMatrix)> {
    if m.entries.iter().any(|e| e.preorder().iter().any(|n| n.is_float())) {
        return Err(crate::error::not_ported(
            "the singular value decomposition of a matrix of floats",
        ));
    }
    exact_svd(m)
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

/// The decomposition of a matrix without floats (`_svd` with
/// `numerical=False`).
fn exact_svd(m: &ExprMatrix) -> PolyResult<Triple> {
    let pairs: Vec<(Basic, ExprMatrix)> = if m.entries.iter().all(|e| e.is_rational_class()) {
        singular_vectors(&RationalEntries::new(), &gram(m)?)?
    } else if m
        .entries
        .iter()
        .map(is_gaussian)
        .collect::<PolyResult<Vec<bool>>>()?
        .iter()
        .all(|g| *g)
    {
        return Err(crate::error::not_ported(
            "the singular value decomposition of a matrix of Gaussian rationals",
        ));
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

/// The compact decomposition of a matrix of numbers which are polynomials
/// with rational coefficients in one real algebraic number: the square
/// root of a positive rational number or a real root of a polynomial
/// (`CRootOf`, `IndexedRoot`), see `svd_numberfield` (`_real_field_svd`).
fn real_field_svd_of(m: &ExprMatrix) -> PolyResult<Triple> {
    use crate::core::basic::Head;
    use crate::matrices::svd_numberfield::{real_embeddings, real_field_svd, Embedding, RealField};
    let refusal = || {
        PolyError::NotImplemented(
            "the singular value decomposition of a matrix whose entries are not rational numbers, rational numbers and I, polynomials in one real algebraic number (a square root of a rational number, a real CRootOf or IndexedRoot), or expressions with symbols"
                .to_string(),
        )
    };
    let half: Basic = Basic::half();
    let mut kernels: Vec<Basic> = Vec::new();
    for e in &m.entries {
        for node in e.preorder() {
            if kernels.contains(&node) {
                continue;
            }
            let root: bool = matches!(node.head(), Head::ComplexRootOf(_) | Head::IndexedRoot);
            if root || (node.is_pow() && node.args()[1] == half && node.args()[0].is_rational_class()) {
                kernels.push(node);
            }
        }
    }
    if kernels.len() != 1 || crate::core::expr::is(&kernels[0], crate::core::assumptions::Predicate::real) != Some(true)
    {
        return Err(refusal());
    }
    let kernel: Basic = kernels[0].clone();
    let a: Basic = crate::core::symbol::Dummy::new("a", &[]).0;
    let index: usize;
    let field: RealField;
    match kernel.head() {
        Head::ComplexRootOf(data) => {
            let Some((polynomial, k)) = crate::polys::complexrootof::polynomial_root(&kernel)? else {
                return Err(refusal());
            };
            index = k;
            field = real_embeddings(
                &crate::core::subs::subs(&polynomial.as_expr()?, &data.variable, &a)?,
                &a,
            )?;
        }
        Head::IndexedRoot => {
            // the minimal polynomial and the index among its real roots
            let Some((polynomial, k)) = crate::polys::cad::indexedroot::polynomial_root(&kernel)? else {
                return Err(refusal());
            };
            index = k;
            field = real_embeddings(
                &crate::core::subs::subs(&polynomial.as_expr()?, &polynomial.gens[0], &a)?,
                &a,
            )?;
        }
        _ => {
            // irreducible: the core takes the squares out of the square root of a rational number
            index = 1;
            field = real_embeddings(&s2(&crate::core::power::pow(&a, &int(2))?, &kernel.args()[0])?, &a)?;
            if field.embeddings.len() != 2 || field.embeddings.iter().any(|e| e.value.is_rational_class()) {
                return Err(refusal());
            }
        }
    }
    if index >= field.embeddings.len() {
        return Err(refusal());
    }
    let embedding: &Embedding = &field.embeddings[index];
    #[allow(clippy::mutable_key_type)]
    let mut rule: std::collections::HashMap<Basic, Basic> = std::collections::HashMap::new();
    rule.insert(kernel.clone(), a.clone());
    let mut entries: Vec<Basic> = Vec::new();
    for e in &m.entries {
        let replaced: Basic = e.xreplace(&rule);
        if crate::core::logic::is_boolean(&replaced) {
            return Err(refusal());
        }
        entries.push(replaced);
    }
    let one: RealField = RealField {
        generator: a,
        polynomial: field.polynomial.clone(),
        embeddings: vec![Embedding {
            low: embedding.low.clone(),
            high: embedding.high.clone(),
            value: kernel,
        }],
    };
    match real_field_svd(&ExprMatrix::new(m.rows, m.cols, entries)?, &one, None) {
        Ok(mut found) => Ok(found.remove(0)),
        Err(error) if is_refusal(&error) => Err(refusal()),
        Err(error) => Err(error),
    }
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
    let generic: usize = crate::matrices::linalg::rank(m)?;
    if generic == 1 {
        return rank_one_svd(m);
    }
    if generic == 2 && m.cols == 2 {
        return match two_column_svd(m) {
            Err(error) if is_refusal(&error) => {
                // the cases which the formulas of two columns do not write: by the general method, where it applies
                match general_svd(m, generic, &mut Cache::default()) {
                    Err(other) if is_refusal(&other) => Err(error),
                    found => found,
                }
            }
            found => found,
        };
    }
    general_svd(m, generic, &mut Cache::default())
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

/// The matrix with expanded entries, which must be polynomials in symbols
/// with rational coefficients (`_polynomial_matrix`).
fn polynomial_matrix(m: &ExprMatrix) -> PolyResult<ExprMatrix> {
    let mut entries: Vec<Basic> = Vec::new();
    for e in &m.entries {
        let expanded: Basic = expand(e)?;
        let symbols: Vec<Basic> = symbols_of(&expanded);
        let mut coefficients: Option<Vec<Basic>> = Some(vec![expanded.clone()]);
        if !symbols.is_empty() {
            coefficients = match crate::polys::polytools::Poly::new(&expanded, &symbols).and_then(|p| p.coeffs()) {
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
                "the singular value decomposition of a matrix with symbols by cases is written for entries which are polynomials in the symbols with rational coefficients: {}",
                e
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

fn refused(m: &ExprMatrix, blocking: &[Basic]) -> PolyError {
    let shown: Vec<String> = blocking.iter().map(|f| f.to_string()).collect();
    not_done(format!(
        "the singular vectors of {} may change where {} vanishes: the cases are written where a symbol is a polynomial in the others there (declare the symbols positive or nonzero when that excludes it)",
        m.repr(),
        shown.join(" or ")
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
        if !blocking.is_empty() && !numbers_only(&symbols, &blocking) {
            return Err(refused(m, &blocking));
        }
        Ok(polynomial)
    };
    // the cheapest first: the trailing coefficients, the resultants, the discriminants
    let mut trailing: Vec<Basic> = Vec::new();
    for (factor, _) in &factors {
        trailing.push(needed(
            expand(&crate::core::subs::subs(factor, &unknown, &zero)?)?,
            cache,
        )?);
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
            discriminants.push(vec![needed(
                crate::polys::polytools::discriminant_expr(factor, unknowns)?,
                cache,
            )?]);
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
        let (u, s, v) = exact_svd(m)?;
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
/// at all the real values of the symbols: the formulas of the generic
/// rank, completed with orthonormal vectors of the null spaces of `M` and
/// `M^T` for the singular values which are 0 identically, and, where a
/// polynomial which the formulas need not to vanish does, the
/// decomposition of the matrix with a symbol replaced by its value there,
/// as cases (`_general_svd`).
fn general_svd(m: &ExprMatrix, size: usize, cache: &mut Cache) -> PolyResult<Triple> {
    use crate::matrices::svd_numberfield::{real_embeddings, real_field_svd, Embedding, RealField};
    let m: ExprMatrix = polynomial_matrix(m)?;
    let mut generic: Generic = generic_svd(&m, cache)?;
    let zero: Basic = int(0);
    let missing: usize = size.saturating_sub(generic.sigma.len());
    let mut exceptional: Vec<Basic> = generic.exceptional.clone();
    if missing > 0 {
        let (right, first) = completion(&m, missing)?;
        let (left, second) = completion(&m.transpose(), missing)?;
        generic.left.extend(left);
        generic.sigma.extend(std::iter::repeat(zero.clone()).take(missing));
        generic.right.extend(right);
        generic.exceptional = Vec::new();
        exceptional.push(first);
        exceptional.push(second);
    }
    let mut cases: Vec<Case> = Vec::new();
    let mut blocking: Vec<Basic> = Vec::new();
    for polynomial in &exceptional {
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
    let symbols: Vec<Basic> = matrix_symbols(&m);
    if !blocking.is_empty() && !numbers_only(&symbols, &blocking) {
        return Err(refused(&m, &blocking));
    }
    let mut found: Vec<(Basic, Triple)> = Vec::new();
    for case in &cases {
        let decomposition: Triple = general_svd(&m.subs(&[(case.symbol.clone(), case.value.clone())])?, size, cache)?;
        found.push((case.condition.clone(), decomposition));
    }
    for factor in &blocking {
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
        let decompositions: Vec<Triple> = match real_field_svd(&m, &restricted, Some(size)) {
            Ok(d) => d,
            Err(error) if is_refusal(&error) => return Err(refused(&m, std::slice::from_ref(factor))),
            Err(error) => return Err(error),
        };
        for (embedding, decomposition) in admitted_roots.iter().zip(decompositions) {
            found.push((crate::core::relational::eq(x, &embedding.value)?, decomposition));
        }
    }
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
    fn generic_rank_three_with_a_symbol() {
        // the doctest of svd: the cases at t = 0
        let (u, s, _) = svd(&matrix(3, 3, &["1", "t", "0", "0", "1", "0", "0", "0", "t"])).unwrap();
        assert_eq!(
            s.at(0, 0).to_string(),
            "Piecewise((1, Eq(t, 0)), (sqrt(t**2/2 + sqrt(t**2*(t**2 + 4))/2 + 1), True))"
        );
        assert_eq!(s.at(2, 2).to_string(), "Piecewise((0, Eq(t, 0)), (sqrt(t**2), True))");
        assert_eq!(u.at(2, 2).to_string(), "Piecewise((1, Eq(t, 0)), (t/sqrt(t**2), True))");
    }

    #[test]
    fn square_roots_of_rationals_over_their_field() {
        let (u, s, v) = svd(&matrix(2, 2, &["sqrt(2)", "2", "1", "sqrt(2)"])).unwrap();
        assert_eq!(u.repr(), "ExprMatrix([[sqrt(6)/3], [sqrt(3)/3]])");
        assert_eq!(s.repr(), "ExprMatrix([[3]])");
        assert_eq!(v.repr(), "ExprMatrix([[sqrt(3)/3], [sqrt(6)/3]])");
    }

    #[test]
    fn refusals_of_the_general_method() {
        for (entries, expected) in [
            (
                ["1/a", "1", "0", "0", "1", "a", "1", "0", "1"],
                "polynomials in the symbols",
            ),
            (["a", "b", "1", "1", "a", "b", "b", "1", "a"], "may change where"),
        ] {
            match svd(&matrix(3, 3, &entries)) {
                Err(PolyError::NotImplemented(message)) => assert!(message.contains(expected), "{}", message),
                other => panic!("{:?}", other.map(|_| ())),
            }
        }
    }
}
