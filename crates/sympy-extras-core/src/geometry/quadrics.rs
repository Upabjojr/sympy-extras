//! Port of `sympy_extras/geometry/quadrics.py`: classification of conics
//! and quadrics `x^T A x + 2 b^T x + c = 0` by the ranks and signatures of
//! `A` and of the extended matrix `[[A, b], [b^T, c]]` (by Descartes' rule
//! of signs on the characteristic polynomial, exact for a real symmetric
//! matrix; for `M` of a central conic or quadric from the inertia of `A` and
//! the sign of `det M/det A`; at a sample point of the parameters when the
//! product of the nonzero eigenvalues has a known sign; and otherwise by
//! Sylvester's law of inertia), with the center, and for the central conics the canonical
//! form, the semi-axes and the eccentricity, for the parabola its
//! parameter.

use crate::core::assumptions::Predicate;
use crate::core::basic::Basic;
use crate::core::expr::is;
use crate::error::{value_error, PolyError, PolyResult};
use crate::matrices::decompositions::inertia;
use crate::matrices::dense::ExprMatrix;
use crate::matrices::eigen::sqrt;
use crate::matrices::linalg::{charpoly_coefficients, det, linear_solve, normal};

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
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn shown(v: &[Basic]) -> String {
    format!(
        "[{}]",
        v.iter().map(|s| s.to_string()).collect::<Vec<String>>().join(", ")
    )
}

/// `(A, M)`: the matrix of the quadratic part and the extended matrix
/// (`quadric_matrices`).
pub fn quadric_matrices(equation: &Basic, variables: &[Basic]) -> PolyResult<(ExprMatrix, ExprMatrix)> {
    let polynomial: Basic = crate::core::function::expand_default(equation)?;
    let n: usize = variables.len();
    let half: Basic = d2(&int(1), &int(2))?;
    let at_origin = |e: &Basic| -> R {
        let mut e: Basic = e.clone();
        for v in variables {
            e = crate::core::subs::subs(&e, v, &int(0))?;
        }
        Ok(e)
    };
    let first: Vec<Basic> = variables
        .iter()
        .map(|v| crate::core::function::derivative(&polynomial, v))
        .collect::<PolyResult<_>>()?;
    let mut a: Vec<Vec<Basic>> = Vec::new();
    for f in &first {
        a.push(
            variables
                .iter()
                .map(|v| normal(&m2(&crate::core::function::derivative(f, v)?, &half)?))
                .collect::<PolyResult<_>>()?,
        );
    }
    let b: Vec<Basic> = first
        .iter()
        .map(|f| normal(&m2(&at_origin(f)?, &half)?))
        .collect::<PolyResult<_>>()?;
    let c: Basic = normal(&at_origin(&polynomial)?)?;
    let not_quadratic = || {
        value_error(format!(
            "{} is not a polynomial of degree at most two in {}",
            equation,
            shown(variables)
        ))
    };
    if a.iter()
        .flatten()
        .any(|e| e.free_symbols().iter().any(|s| variables.contains(s)))
    {
        return Err(not_quadratic());
    }
    let mut rebuilt: Basic = c.clone();
    for i in 0..n {
        rebuilt = a2(&rebuilt, &m2(&m2(&int(2), &b[i])?, &variables[i])?)?;
        for j in 0..n {
            rebuilt = a2(&rebuilt, &m2(&m2(&a[i][j], &variables[i])?, &variables[j])?)?;
        }
    }
    if normal(&s2(&rebuilt, &polynomial)?)? != int(0) {
        return Err(not_quadratic());
    }
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for i in 0..n {
        let mut row: Vec<Basic> = a[i].clone();
        row.push(b[i].clone());
        rows.push(row);
    }
    let mut last: Vec<Basic> = b.clone();
    last.push(c);
    rows.push(last);
    Ok((ExprMatrix::from_rows(&a)?, ExprMatrix::from_rows(&rows)?))
}

/// The numbers of positive, negative and zero eigenvalues.
type Inertia = (usize, usize, usize);

/// The sign of `e` (`-1`, `0`, `1`) when the core decides it, `None`
/// otherwise (`_sign`).
fn sign(e: &Basic) -> PolyResult<Option<i32>> {
    let value: Basic = normal(e)?;
    Ok(if value == int(0) {
        Some(0)
    } else if is(&value, Predicate::positive) == Some(true) {
        Some(1)
    } else if is(&value, Predicate::negative) == Some(true) {
        Some(-1)
    } else {
        None
    })
}

/// The coefficients of the characteristic polynomial, `None` when they are
/// not computed (a `NotImplementedError`, a `ValueError` or a `TypeError`).
fn characteristic(m: &ExprMatrix) -> PolyResult<Option<Vec<Basic>>> {
    match charpoly_coefficients(m) {
        Ok(coefficients) => Ok(Some(coefficients)),
        Err(PolyError::NotImplemented(message)) if message.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(message))
        }
        Err(PolyError::NotImplemented(_) | PolyError::Value(_) | PolyError::Type(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The number of sign changes, zeros skipped.
fn changes(sequence: &[i32]) -> usize {
    let nonzero: Vec<i32> = sequence.iter().copied().filter(|s| *s != 0).collect();
    nonzero.windows(2).filter(|w| w[0] != w[1]).count()
}

/// The inertia of the real symmetric matrix `m` (its parameters real) from
/// the signs of the coefficients of its characteristic polynomial, `None`
/// when they do not decide it (`_charpoly_inertia`).
///
/// The roots of the characteristic polynomial of a real symmetric matrix are
/// all real, and for such a polynomial Descartes' rule of signs is exact: the
/// number of positive roots is the number of sign changes of its coefficients
/// (zeros skipped), the number of negative ones that of `p(-x)`, and the
/// multiplicity of the root 0 the number of trailing zero coefficients. A
/// coefficient whose sign is not known takes every sign (and 0): the inertia
/// is the one which all the sign patterns of a polynomial with real roots
/// give (`x**2 - (a - b)*x - a*b` has one positive and one negative root
/// whatever the sign of `a - b`). The coefficients are the sums of the
/// principal minors, invariants which simplify where the entries of a pivoted
/// elimination do not (a rotated conic with parameters).
fn charpoly_inertia(m: &ExprMatrix) -> PolyResult<Option<Inertia>> {
    if m.entries
        .iter()
        .any(|e| e.free_symbols().iter().any(|s| is(s, Predicate::real) != Some(true)))
    {
        // a complex parameter: the matrix need not have real eigenvalues
        return Ok(None);
    }
    let Some(coefficients) = characteristic(m)? else {
        return Ok(None);
    };
    let known: Vec<Option<i32>> = coefficients.iter().map(sign).collect::<PolyResult<_>>()?;
    let unknown: Vec<usize> = (0..known.len()).filter(|k| known[*k].is_none()).collect();
    if unknown.len() > 4 {
        return Ok(None);
    }
    let n: usize = known.len() - 1;
    let mut found: Option<Inertia> = None;
    for choice in 0..3usize.pow(unknown.len() as u32) {
        let mut signs: Vec<i32> = known.iter().map(|s| s.unwrap_or(0)).collect();
        let mut rest: usize = choice;
        for k in &unknown {
            signs[*k] = (rest % 3) as i32 - 1;
            rest /= 3;
        }
        let zero: usize = signs[1..].iter().rev().take_while(|s| **s == 0).count();
        let reflected: Vec<i32> = signs
            .iter()
            .enumerate()
            .map(|(k, s)| if (n - k) % 2 == 0 { *s } else { -*s })
            .collect();
        let inertia: Inertia = (changes(&signs), changes(&reflected), zero);
        if inertia.0 + inertia.1 + inertia.2 != n {
            continue; // not the signs of a polynomial whose roots are all real
        }
        if found.is_some_and(|f| f != inertia) {
            return Ok(None);
        }
        found = Some(inertia);
    }
    Ok(found)
}

/// A value of the real symbol `s` in the interval which its assumptions
/// allow, `None` when they do not allow an interval (no real symbol, an
/// integer, a rational, a nonzero real) (`_sample_value`).
fn sample_value(s: &Basic) -> Option<Basic> {
    let yes = |p: Predicate| is(s, p) == Some(true);
    if !yes(Predicate::real) || yes(Predicate::integer) || yes(Predicate::rational) || yes(Predicate::irrational) {
        return None;
    }
    if yes(Predicate::positive) || yes(Predicate::nonnegative) {
        return Some(int(1));
    }
    if yes(Predicate::negative) || yes(Predicate::nonpositive) {
        return Some(int(-1));
    }
    if yes(Predicate::nonzero) || yes(Predicate::zero) {
        return None;
    }
    Some(int(0))
}

/// The inertia of `m` at a sample point of its parameters, when it is the
/// same at every point: `None` otherwise (`_sampled_inertia`).
///
/// The parameters range over a connected set (each over the interval of its
/// assumptions) where the entries are continuous (their denominators have a
/// known sign). The trailing coefficients of the characteristic polynomial
/// which are identically zero give the zero eigenvalues, present everywhere;
/// the last nonzero coefficient is, up to its sign, the product of the other
/// eigenvalues: when its sign is known it vanishes nowhere, so that no
/// eigenvalue changes its sign over the connected set, and the inertia there
/// is that of any point.
fn sampled_inertia(m: &ExprMatrix) -> PolyResult<Option<Inertia>> {
    let mut values: Vec<(Basic, Basic)> = Vec::new();
    for e in &m.entries {
        for s in e.free_symbols() {
            if !s.is_symbol() {
                return Ok(None);
            }
            if values.iter().any(|(known, _)| *known == s) {
                continue;
            }
            let Some(value) = sample_value(&s) else {
                return Ok(None);
            };
            values.push((s, value));
        }
        let (_, denominator) = crate::core::expr::as_numer_denom(&normal(e)?)?;
        if matches!(sign(&denominator)?, None | Some(0)) {
            return Ok(None);
        }
    }
    if values.is_empty() {
        return Ok(None);
    }
    let Some(coefficients) = characteristic(m)? else {
        return Ok(None);
    };
    let coefficients: Vec<Basic> = coefficients.iter().map(normal).collect::<PolyResult<_>>()?;
    let n: usize = coefficients.len() - 1;
    let zero: usize = coefficients[1..].iter().rev().take_while(|c| **c == int(0)).count();
    if matches!(sign(&coefficients[n - zero])?, None | Some(0)) {
        return Ok(None);
    }
    match inertia(&m.subs(&values)?) {
        Ok(found) => Ok(Some(found).filter(|f| f.2 == zero)),
        Err(PolyError::Value(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The inertia of `m`: by the characteristic polynomial, at a sample point of
/// the parameters, then by a congruence (`ValueError` when no sign is known)
/// (`_inertia`).
fn inertia_of(m: &ExprMatrix) -> PolyResult<Inertia> {
    if let Some(found) = charpoly_inertia(m)? {
        return Ok(found);
    }
    if let Some(found) = sampled_inertia(m)? {
        return Ok(found);
    }
    inertia(m)
}

/// The inertias of `a` and of `m`. When `det A` is not zero, `M` is congruent
/// to the block diagonal matrix of `A` and the Schur complement
/// `det M / det A` (the constant of the equation in the coordinates of the
/// centre), whose sign completes the inertia of `A` (`_inertias`).
fn inertias(a: &ExprMatrix, m: &ExprMatrix) -> PolyResult<(Inertia, Inertia)> {
    let of_a: Inertia = inertia_of(a)?;
    if of_a.2 == 0 {
        if let Some(s) = sign(&d2(&det(m)?, &det(a)?)?)? {
            let of_m: Inertia = (
                of_a.0 + usize::from(s > 0),
                of_a.1 + usize::from(s < 0),
                usize::from(s == 0),
            );
            return Ok((of_a, of_m));
        }
    }
    Ok((of_a, inertia_of(m)?))
}

/// `ValueError` unless every coefficient of the equation (entry of `m`) is
/// known to be real: the signatures, and the kinds read from them, are those
/// of the real zero set of a real equation; the shortcuts by the
/// characteristic polynomial and by the Schur complement would otherwise
/// classify complex equations (`x**2 + y**2 + 2*I*x - 2`, whose real points
/// are `(0, +-sqrt(2))`, as a circle) (`_check_real`).
fn check_real(equation: &Basic, m: &ExprMatrix) -> PolyResult<()> {
    for e in &m.entries {
        if is(&normal(e)?, Predicate::real) != Some(true) {
            return Err(value_error(format!(
                "the coefficient {} of {} is not known to be real",
                e, equation
            )));
        }
    }
    Ok(())
}

/// `(rank, |positive - negative|)` of `a` and of `m` (`_signatures`).
fn signatures(a: &ExprMatrix, m: &ExprMatrix) -> PolyResult<((usize, usize), (usize, usize))> {
    let (of_a, of_m) = inertias(a, m)?;
    let signature = |i: Inertia| (i.0 + i.1, i.0.abs_diff(i.1));
    Ok((signature(of_a), signature(of_m)))
}

/// A classified conic (`Conic`).
#[derive(Debug, Clone)]
pub struct Conic {
    pub kind: String,
    pub center: Option<Vec<Basic>>,
    pub semi_axes: Option<(Basic, Basic)>,
    pub eccentricity: Option<Basic>,
    pub parameter: Option<Basic>,
    pub canonical: Option<(Basic, Basic, Basic)>,
}

/// A classified quadric (`Quadric`).
#[derive(Debug, Clone)]
pub struct Quadric {
    pub kind: String,
    pub center: Option<Vec<Basic>>,
}

fn center(a: &ExprMatrix, m: &ExprMatrix) -> PolyResult<Option<Vec<Basic>>> {
    let n: usize = a.rows;
    if det(a)? == int(0) {
        return Ok(None);
    }
    let rhs: Vec<Basic> = (0..n).map(|i| neg(m.at(i, n))).collect::<PolyResult<_>>()?;
    let Some(solution) = linear_solve(a, &ExprMatrix::column(rhs))? else {
        return Ok(None);
    };
    Ok(Some((0..n).map(|i| solution.particular.at(i, 0).clone()).collect()))
}

fn conic_kind(a: &ExprMatrix, m: &ExprMatrix) -> PolyResult<&'static str> {
    let ((rank_a, sign_a), (rank_m, sign_m)) = signatures(a, m)?;
    Ok(match rank_m {
        3 => {
            if rank_a == 2 {
                if sign_a == 0 {
                    "hyperbola"
                } else if sign_m == 3 {
                    "empty set"
                } else if *a.at(0, 1) == int(0) && normal(&s2(a.at(0, 0), a.at(1, 1))?)? == int(0) {
                    "circle"
                } else {
                    "ellipse"
                }
            } else {
                "parabola"
            }
        }
        2 => match rank_a {
            2 => {
                if sign_a == 2 {
                    "point"
                } else {
                    "two intersecting lines"
                }
            }
            1 => {
                if sign_m == 0 {
                    "two parallel lines"
                } else {
                    "empty set"
                }
            }
            _ => "line",
        },
        1 => {
            if rank_a == 1 {
                "double line"
            } else {
                "empty set"
            }
        }
        _ => "plane",
    })
}

/// The kind of a conic with its invariants (`classify_conic`).
pub fn classify_conic(equation: &Basic, x: &Basic, y: &Basic) -> PolyResult<Conic> {
    let (a, m) = quadric_matrices(equation, &[x.clone(), y.clone()])?;
    check_real(equation, &m)?;
    let kind: &str = conic_kind(&a, &m)?;
    let c = center(&a, &m)?;
    let mut conic = Conic {
        kind: kind.to_string(),
        center: c,
        semi_axes: None,
        eccentricity: None,
        parameter: None,
        canonical: None,
    };
    if matches!(kind, "ellipse" | "circle" | "hyperbola") {
        let (delta, big) = (det(&a)?, det(&m)?);
        let trace: Basic = normal(&a2(a.at(0, 0), a.at(1, 1))?)?;
        let root: Basic = sqrt(&normal(&s2(&pw(&trace, &int(2))?, &m2(&int(4), &delta)?)?)?)?;
        let first: Basic = normal(&d2(&s2(&trace, &root)?, &int(2))?)?;
        let second: Basic = normal(&d2(&a2(&trace, &root)?, &int(2))?)?;
        let constant: Basic = normal(&d2(&big, &delta)?)?;
        conic.canonical = Some((first.clone(), second.clone(), constant.clone()));
        let squares: Vec<Basic> = vec![
            normal(&d2(&neg(&constant)?, &first)?)?,
            normal(&d2(&neg(&constant)?, &second)?)?,
        ];
        // which square is the transverse (or the major) one follows from the signs, known from the
        // inertia of A and M: `first` is the smaller eigenvalue of A; the core cannot always tell
        // the sign of the squares themselves, which contain a square root
        let ((positive_a, _, _), (_, negative_m, _)) = inertias(&a, &m)?;
        if kind == "hyperbola" {
            // det A < 0: the constant det M/det A is positive exactly when det M < 0, and then the
            // square -constant/first (first < 0) is the positive one
            let (transverse, conjugate) = if negative_m % 2 == 1 {
                (&squares[0], &squares[1])
            } else {
                (&squares[1], &squares[0])
            };
            conic.semi_axes = Some((sqrt(transverse)?, sqrt(&normal(&neg(conjugate)?)?)?));
            conic.eccentricity = Some(sqrt(&normal(&s2(&int(1), &d2(conjugate, transverse)?)?)?)?);
        } else {
            // A positive definite: -constant/first is the larger square; negative definite: the smaller
            let (larger, smaller) = if positive_a == 2 {
                (&squares[0], &squares[1])
            } else {
                (&squares[1], &squares[0])
            };
            conic.semi_axes = Some((sqrt(larger)?, sqrt(smaller)?));
            conic.eccentricity = Some(sqrt(&normal(&s2(&int(1), &d2(smaller, larger)?)?)?)?);
        }
    } else if kind == "parabola" {
        let trace: Basic = normal(&a2(a.at(0, 0), a.at(1, 1))?)?;
        conic.parameter = Some(sqrt(&normal(&d2(&neg(&det(&m)?)?, &pw(&trace, &int(3))?)?)?)?);
    }
    Ok(conic)
}

fn quadric_kind(a: &ExprMatrix, m: &ExprMatrix) -> PolyResult<&'static str> {
    let ((rank_a, sign_a), (rank_m, sign_m)) = signatures(a, m)?;
    Ok(match rank_m {
        4 => {
            if rank_a == 3 {
                if sign_a == 3 {
                    if sign_m == 2 {
                        "ellipsoid"
                    } else {
                        "empty set"
                    }
                } else if sign_m == 0 {
                    "hyperboloid of one sheet"
                } else {
                    "hyperboloid of two sheets"
                }
            } else if sign_a == 2 {
                "elliptic paraboloid"
            } else {
                "hyperbolic paraboloid"
            }
        }
        3 => match rank_a {
            3 => {
                if sign_a == 3 {
                    "point"
                } else {
                    "cone"
                }
            }
            2 => {
                if sign_a == 0 {
                    "hyperbolic cylinder"
                } else if sign_m == 1 {
                    "elliptic cylinder"
                } else {
                    "empty set"
                }
            }
            _ => "parabolic cylinder",
        },
        2 => match rank_a {
            2 => {
                if sign_a == 2 {
                    "line"
                } else {
                    "two intersecting planes"
                }
            }
            1 => {
                if sign_m == 0 {
                    "two parallel planes"
                } else {
                    "empty set"
                }
            }
            _ => "plane",
        },
        1 => {
            if rank_a == 1 {
                "double plane"
            } else {
                "empty set"
            }
        }
        _ => "space",
    })
}

/// The kind of a quadric with its center (`classify_quadric`).
pub fn classify_quadric(equation: &Basic, x: &Basic, y: &Basic, z: &Basic) -> PolyResult<Quadric> {
    let (a, m) = quadric_matrices(equation, &[x.clone(), y.clone(), z.clone()])?;
    check_real(equation, &m)?;
    Ok(Quadric {
        kind: quadric_kind(&a, &m)?.to_string(),
        center: center(&a, &m)?,
    })
}
