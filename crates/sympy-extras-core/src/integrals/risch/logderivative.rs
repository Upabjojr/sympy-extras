//! Port of `sympy_extras/integrals/risch/logderivative.py`: logarithmic
//! derivatives of radicals with parameters, the complete parametric
//! logarithmic derivative problem of the Risch algorithm.
//!
//! Let `K = k(t)` be the field of the current level of a tower of monomials
//! over `C(x)` and `LD_Q(K) = {Dv/(n*v) : v in K*, n in ZZ, n != 0}` the
//! `QQ`-vector space of the logarithmic derivatives of `K`-radicals. Given
//! `f, w1, ..., wr` in `K`, [`log_derivative_space`] computes the set of the
//! `c` in `QQ**r` such that `f - c1*w1 - ... - cr*wr` is in `LD_Q(K)`: an
//! affine subspace of `QQ**r`, returned as a [`QAffine`], or `None` when it
//! is empty. With `r == 1` and `w1 == Dtheta/theta` for a hyperexponential
//! monomial `theta` over `K` this decides the parametric logarithmic
//! derivative problem of Section 7.3 of Bronstein's book, for which the book
//! gives only a heuristic; [`parametric_log_deriv_complete`] returns the
//! solution `(n, m, v)` with the least `n`.
//!
//! It is the in-field recognition of logarithmic derivatives of
//! `k(t)`-radicals of Section 5.12 of Bronstein's book run with the constants
//! `c` as unknowns, level by level. `g = Dv/(n*v)` exactly when
//!
//! 1. `g` has no pole at a special polynomial and at most simple poles at the
//!    normal ones;
//! 2. the residues of `g` at the roots of its normal denominator `d` are
//!    rational numbers; then the proper part of `g` is determined by them,
//!    and the polynomial part of `Sum(r_tau*D(t - tau)/(t - tau))` by traces
//!    of elements of `k[t]/(d)` (Euler--Jacobi);
//! 3. the polynomial part left is the logarithmic derivative of a radical of
//!    a product of special polynomials and of an element of `k`.
//!
//! The conditions 1 and 3 are linear equations over `k` for the constants,
//! whose constant solutions are given by `ConstantSystem` (Section 7.1) and
//! whose rational solutions by writing the constants in a basis over `QQ`
//! ([`rational_constant_solutions`]). The condition 2 is linear too: where no
//! `w_j` has a pole the residues of `f` are tested with the Rothstein--Trager
//! resultant; at the other poles the denominator is factored over `k` and the
//! residue must be a rational constant for each irreducible factor.
//!
//! The parameters of the integrand are generic (transcendental over `QQ`).
//! Numerical constants are written in a basis over `QQ` only when that is a
//! theorem ([`super::constants`]): `I` and the square roots of the integers
//! exactly; the exponentials of algebraic numbers (Lindemann--Weierstrass);
//! `pi` and the logarithms of rational numbers, in linear forms (Baker's
//! theorem: `log(2)`, `log(3)` and `pi` are linearly independent over the
//! algebraic numbers, `log(4) == 2*log(2)`); the powers of one transcendental
//! number. An equation which needs more (`pi` and `E`, whose linear
//! independence over `QQ` is an open problem, Euler's constant, not known to
//! be irrational) raises `NotImplementedError`, unless
//! `settings().assume_schanuel` is on (Schanuel's conjecture decides it).
//!
//! The hidden relations between the constants (`E == exp(1/2)**2`, `log(4) ==
//! 2*log(2)`) are removed from `f`, the `w_j` and the derivations of the tower
//! together before anything is factored ([`normal_tower`]), and the
//! factorizations keep that normal form (the kernels of the constants are
//! symbols while they go through expressions): the residues at the roots of `t
//! - exp(1/2)` and of `t**2 - E` are then compared at the same places.

#![allow(clippy::mutable_key_type)]

use std::collections::BTreeSet;
use std::fmt;

use super::constants::{is_algebraic_generator, normalize_constants};
use super::polymatrix::FieldMatrix;
use super::prde::{constant_system, is_log_deriv_k_t_radical_in_field, Fraction2};
use super::rde::{below, rational_roots};
use super::risch::{derivation, frac_in, splitfactor, unique_dummy, Case, DifferentialExtension};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::core::function::expand_default;
use crate::error::{PolyError, PolyResult, PolysErrorKind};
use crate::numbers::{denom, numer, Int, Rat};

pub use super::constants::QVector;

fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}

fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value("an integer too large".to_string()))
}

// ---------------------------------------------------------------------
// affine subspaces of QQ**n

/// A nonempty affine subspace `point + span(basis)` of `QQ**dim`, the basis
/// linearly independent (`QAffine`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QAffine {
    pub dim: usize,
    pub point: QVector,
    pub basis: Vec<QVector>,
}

impl QAffine {
    /// The subspace of a point and a basis (`QAffine.__init__`).
    pub fn new(dim: usize, point: QVector, basis: Vec<QVector>) -> QAffine {
        QAffine { dim, point, basis }
    }

    /// The whole of `QQ**dim` (`QAffine.full`).
    pub fn full(dim: usize) -> QAffine {
        let basis: Vec<QVector> = (0..dim)
            .map(|i| (0..dim).map(|j| if i == j { Rat::ONE } else { Rat::ZERO }).collect())
            .collect();
        QAffine::new(dim, vec![Rat::ZERO; dim], basis)
    }

    /// The projection on the first `r` coordinates (`QAffine.project`).
    pub fn project(&self, r: usize) -> QAffine {
        let cut: Vec<QVector> = self.basis.iter().map(|v| v[..r].to_vec()).collect();
        QAffine::new(r, self.point[..r].to_vec(), independent(&cut, r))
    }

    /// The image of `inner` (a subspace of the coordinates of the basis)
    /// under `lam -> point + Sum(lam_i*basis_i)` (`QAffine.compose`).
    pub fn compose(&self, inner: &QAffine) -> PolyResult<QAffine> {
        if inner.dim != self.basis.len() {
            return Err(PolyError::Value("the dimensions do not match".to_string()));
        }
        let image = |lam: &QVector, origin: bool| -> QVector {
            let mut out: QVector = if origin {
                self.point.clone()
            } else {
                vec![Rat::ZERO; self.dim]
            };
            for (li, b) in lam.iter().zip(&self.basis) {
                if *li != Rat::ZERO {
                    for (k, value) in out.iter_mut().enumerate() {
                        *value = &*value + li * &b[k];
                    }
                }
            }
            out
        };
        let vectors: Vec<QVector> = inner.basis.iter().map(|v| image(v, false)).collect();
        Ok(QAffine::new(
            self.dim,
            image(&inner.point, true),
            independent(&vectors, self.dim),
        ))
    }
}

impl fmt::Display for QAffine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vec = |v: &QVector| -> String {
            let items: Vec<String> = v.iter().map(|q| q.to_string()).collect();
            format!("({}{}", items.join(", "), if v.len() == 1 { ",)" } else { ")" })
        };
        let basis: Vec<String> = self.basis.iter().map(vec).collect();
        write!(
            f,
            "QAffine(point={}, basis=({}{}))",
            vec(&self.point),
            basis.join(", "),
            if basis.len() == 1 { "," } else { "" }
        )
    }
}

/// The reduced row echelon form over `QQ` of the first `ncols` columns (the
/// other columns carried along) and the pivot columns (`_rref`).
fn rref(rows: &[QVector], ncols: usize) -> (Vec<QVector>, Vec<usize>) {
    let mut rows: Vec<QVector> = rows.to_vec();
    let mut pivots: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    for j in 0..ncols {
        let Some(p) = (k..rows.len()).find(|i| rows[*i][j] != Rat::ZERO) else {
            continue;
        };
        rows.swap(k, p);
        let inv: Rat = Rat::ONE / rows[k][j].clone();
        let pivot: QVector = rows[k].iter().map(|e| e * &inv).collect();
        rows[k] = pivot.clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != k && row[j] != Rat::ZERO {
                let m: Rat = row[j].clone();
                for (a, b) in row.iter_mut().zip(&pivot) {
                    *a = &*a - &m * b;
                }
            }
        }
        pivots.push(j);
        k += 1;
        if k == rows.len() {
            break;
        }
    }
    (rows, pivots)
}

/// A basis of the span of `vectors` (`_independent`).
fn independent(vectors: &[QVector], dim: usize) -> Vec<QVector> {
    if vectors.is_empty() {
        return Vec::new();
    }
    let (rows, pivots) = rref(vectors, dim);
    rows[..pivots.len()].to_vec()
}

/// The rational solutions of the linear equations `Sum(a_j*c_j) == b` (each
/// given as `(a, b)`), `None` when they are inconsistent (`_q_solve`).
fn q_solve(equations: &[(QVector, Rat)], n: usize) -> Option<QAffine> {
    if equations.is_empty() {
        return Some(QAffine::full(n));
    }
    let augmented: Vec<QVector> = equations
        .iter()
        .map(|(a, b)| {
            let mut row: QVector = a.clone();
            row.push(b.clone());
            row
        })
        .collect();
    let (rows, pivots) = rref(&augmented, n);
    if rows[pivots.len()..].iter().any(|row| row[n] != Rat::ZERO) {
        return None;
    }
    let mut point: QVector = vec![Rat::ZERO; n];
    for (i, j) in pivots.iter().enumerate() {
        point[*j] = rows[i][n].clone();
    }
    let mut basis: Vec<QVector> = Vec::new();
    for free in 0..n {
        if pivots.contains(&free) {
            continue;
        }
        let mut v: QVector = vec![Rat::ZERO; n];
        v[free] = Rat::ONE;
        for (i, j) in pivots.iter().enumerate() {
            v[*j] = -rows[i][free].clone();
        }
        basis.push(v);
    }
    Some(QAffine::new(n, point, basis))
}

// ---------------------------------------------------------------------
// rational solutions of linear systems over the constants

/// The value of an `Integer`.
pub(crate) fn integer_of(e: &Basic) -> Option<Int> {
    e.as_rational().filter(|q| denom(q) == Int::ONE).map(numer)
}

/// `I` or the square root of an integer: the algebraic generators of the
/// field (`_is_algebraic`).
pub(crate) fn is_algebraic(g: &Basic) -> bool {
    is_algebraic_generator(g)
}

/// The equations over `QQ` equivalent to `Sum(row[j]*c_j) == rhs` for
/// rational `c_j`, the entries constants: the coefficients of the monomials
/// of the constants once the denominators are cleared and the numerical
/// constants written in the normal form of [`super::constants`].
///
/// The monomials in the parameters, `I` and the square roots of the integers
/// are independent over `QQ` (the parameters are generic); the numerical
/// constants are split where a theorem proves the linear independence of
/// their monomials (Lindemann--Weierstrass for the exponentials of algebraic
/// numbers, Baker for `pi` and the logarithms of rational numbers); otherwise
/// `NotImplementedError` is raised (see
/// [`super::constants::independence_obstacle`]) (`rational_equations`).
pub fn rational_equations(row: &[RationalFunction], rhs: &RationalFunction) -> PolyResult<Vec<(QVector, Rat)>> {
    super::constants::rational_equations(row, rhs)
}

/// The rational solutions `c` in `QQ**n` of the linear system
/// `Sum(rows[i][j]*c_j) == rhs[i]` over the field of the current level.
///
/// `ConstantSystem` (Section 7.1 of Bronstein's book) gives an equivalent
/// system over the constants, written in a basis over `QQ` by
/// [`rational_equations`]. `None` when there is no solution
/// (`rational_constant_solutions`).
pub fn rational_constant_solutions(
    rows: &[Vec<RationalFunction>],
    rhs: &[RationalFunction],
    n: usize,
    de: &DifferentialExtension,
) -> PolyResult<Option<QAffine>> {
    if rows.is_empty() {
        return Ok(Some(QAffine::full(n)));
    }
    if n == 0 {
        return Ok(if rhs.iter().all(|v| v.is_zero()) {
            Some(QAffine::full(0))
        } else {
            None
        });
    }
    // the numerical constants in their normal form (log(4) is 2*log(2), E is
    // exp(1/2)**2 next to exp(1/2)), so that the elimination does not divide by
    // a hidden zero
    let elements: Vec<RationalFunction> = rows.iter().flatten().chain(rhs).cloned().collect();
    let flat: Vec<RationalFunction> = normalize_constants(&elements, &de.T)?;
    let normal_rows: Vec<Vec<RationalFunction>> = flat[..rows.len() * n].chunks(n).map(<[_]>::to_vec).collect();
    let a: FieldMatrix = FieldMatrix::from_rows(&normal_rows, n)?;
    let u: FieldMatrix = FieldMatrix::column(&flat[rows.len() * n..]);
    let (b, v) = constant_system(&a, &u, de)?;
    if v.flat().iter().any(|e| e.has(&de.T)) {
        // Ax == u has no constant solution
        return Ok(None);
    }
    let mut equations: Vec<(QVector, Rat)> = Vec::new();
    for i in 0..b.rows {
        equations.extend(rational_equations(b.row(i).flat(), v.entry(i as i64, 0)?)?);
    }
    Ok(q_solve(&equations, n))
}

// ---------------------------------------------------------------------
// polynomials of k[t]

/// The index into `DE.T` of the current level (`_top`).
fn top(de: &DifferentialExtension) -> usize {
    (de.T.len() as i64 + de.level) as usize
}

/// The algebraic generators (`I`, `sqrt(2)`, ...) of the constant field of
/// the current level extended by `elements` (`field_constants`).
pub fn field_constants(de: &DifferentialExtension, elements: &[RationalFunction]) -> Vec<Basic> {
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    let below_current = de.D[..=top(de)].iter().flat_map(|d| d.rep.iter());
    for e in elements.iter().chain(below_current) {
        found.extend(e.gens.iter().filter(|g| is_algebraic(g)).cloned());
    }
    sorted_by_name(found)
}

/// `sorted(found, key=str)`.
fn sorted_by_name(found: BTreeSet<Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = found.into_iter().collect();
    found.sort_by_cached_key(|g| g.to_string());
    found
}

/// The monic irreducible factors over `k` of `p` in `k[t]`, `k` the field of
/// the lower levels with the algebraic constants `algebraic`, with their
/// multiplicities.
///
/// The polynomial is factored over `QQ(algebraic)` as a polynomial in all its
/// generators (an irreducible polynomial of positive degree in `t` is
/// irreducible over the field of the others by Gauss's lemma)
/// (`irreducible_factors`).
pub fn irreducible_factors(
    p: &TowerPoly,
    de: &DifferentialExtension,
    algebraic: &[Basic],
) -> PolyResult<Vec<(TowerPoly, usize)>> {
    let t: Basic = de.t.clone();
    // the kernels of the constants (exp(1/2), log(2)) as symbols: the
    // factorization goes through expressions, where exp(1/2)**2 of the normal form
    // of the constants would become the kernel E again
    let given: &TowerPoly = p;
    let (p, back) = protected(given)?;
    let p: &TowerPoly = &p;
    let (numerator, _) = crate::core::expr::as_numer_denom(&p.as_expr()?)?;
    let factors: Vec<(Basic, usize)> = if !algebraic.is_empty() {
        match crate::polys::numberfieldpolys::ext_factor_list_expr(&expand_default(&numerator)?, &[], algebraic) {
            Ok((_, factors)) => factors,
            Err(PolyError::Polys(PolysErrorKind::CoercionFailed, message)) => {
                // (the callers pass the algebraic numbers of the field, see
                // field_constants(): an algebraic number of p outside
                // QQ(algebraic), or one which is not I or a square root)
                let names: Vec<String> = algebraic.iter().map(|a| a.to_string()).collect();
                return Err(not_implemented(format!(
                    "the factorization of {} over QQ({}) failed: {}",
                    p,
                    names.join(", "),
                    message
                )));
            }
            Err(e) => return Err(e),
        }
    } else {
        let (_, found) = crate::polys::polytools::factor_list(&numerator, &[])?;
        let mut factors: Vec<(Basic, usize)> = Vec::new();
        for (g, k) in found {
            match integer_of(&k).and_then(|k| usize::try_from(&k).ok()) {
                Some(k) => factors.push((g, k)),
                // (factor_list() gives Integer multiplicities)
                None => {
                    return Err(PolyError::Type(format!(
                        "the multiplicity {} of the factor {} is not an integer",
                        k, g
                    )))
                }
            }
        }
        factors
    };
    let mut out: Vec<(TowerPoly, usize)> = Vec::new();
    for (g, k) in factors {
        if !g.free_symbols().contains(&t) {
            continue;
        }
        let mut q: TowerPoly = TowerPoly::from_expr(&g, &t)?;
        if q.degree(Some(&t)) <= 0 {
            continue;
        }
        if !back.is_empty() {
            q = replaced(&q, &back)?;
        }
        out.push((q.monic()?, k));
    }
    let mut check: TowerPoly = TowerPoly::one(&t);
    for (q, k) in &out {
        check = check.mul(&q.pow(*k))?;
    }
    // (the polynomial with its kernels again)
    let p: &TowerPoly = given;
    if check != p.monic()? {
        // a consistency check: the factors over QQ(algebraic) of the numerator,
        // with the constants of the coefficients as variables, multiply to the
        // monic p
        let factors: Vec<String> = out
            .iter()
            .map(|(q, _)| Ok(q.as_expr()?.to_string()))
            .collect::<PolyResult<_>>()?;
        return Err(not_implemented(format!(
            "the factorization of {} over the tower failed: the product of the factors [{}] is not the polynomial",
            p,
            factors.join(", ")
        )));
    }
    Ok(out)
}

/// `p` with the generators of its coefficients replaced.
fn replaced(p: &TowerPoly, rule: &[(Basic, RationalFunction)]) -> PolyResult<TowerPoly> {
    let rep: Vec<RationalFunction> = p.rep.iter().map(|c| c.xreplace(rule)).collect::<PolyResult<_>>()?;
    Ok(TowerPoly::new(rep, &p.gen))
}

/// `p` with the generators of its coefficients which are neither symbols nor
/// algebraic numbers replaced by dummies, and the rule which restores them
/// (`_protected`).
fn protected(p: &TowerPoly) -> PolyResult<(TowerPoly, Vec<(Basic, RationalFunction)>)> {
    let kernels: BTreeSet<Basic> = p
        .rep
        .iter()
        .flat_map(|c| &c.gens)
        .filter(|g| !g.is_symbol() && !is_algebraic(g))
        .cloned()
        .collect();
    if kernels.is_empty() {
        return Ok((p.clone(), Vec::new()));
    }
    let mut forward: Vec<(Basic, RationalFunction)> = Vec::new();
    let mut back: Vec<(Basic, RationalFunction)> = Vec::new();
    for g in sorted_by_name(kernels) {
        let d: Basic = unique_dummy("kernel");
        forward.push((g.clone(), RationalFunction::generator(&d)));
        back.push((d, RationalFunction::generator(&g)));
    }
    Ok((replaced(p, &forward)?, back))
}

/// The coefficient and the irreducible factors with their multiplicities of
/// the polynomial expression `e` over the number field of its algebraic
/// numbers (`I` and square roots of integers): `NotImplementedError` when the
/// factorization fails (`field_factors`).
pub fn field_factors(e: &Basic) -> PolyResult<(Basic, Vec<(Basic, Basic)>)> {
    let atoms: BTreeSet<Basic> = e.preorder().into_iter().filter(is_algebraic).collect();
    if atoms.is_empty() {
        // over QQ (the number field layer refuses a field without an algebraic
        // number: "no algebraic coefficients")
        return crate::polys::polytools::factor_list(e, &[]);
    }
    match crate::polys::numberfieldpolys::ext_factor_list_expr(&expand_default(e)?, &[], &sorted_by_name(atoms)) {
        Ok((c, factors)) => Ok((c, factors.into_iter().map(|(g, k)| (g, Basic::int(k as i64))).collect())),
        Err(PolyError::Polys(PolysErrorKind::CoercionFailed, message)) => Err(not_implemented(format!(
            "the factorization of {} failed: {}",
            e, message
        ))),
        Err(error) => Err(error),
    }
}

/// `Sum(h(tau))` over the roots `tau` of the monic square-free `d`
/// (Euler--Jacobi: `Sum(g(tau)/d'(tau))` is the coefficient of
/// `t**(deg(d) - 1)` of `g mod d`) (`_trace`).
pub(crate) fn trace(h: &TowerPoly, d: &TowerPoly) -> PolyResult<RationalFunction> {
    Ok(h.mul(&d.diff(None)?)?.rem(d)?.nth(d.degree(None) - 1))
}

/// Whether `h(tau)` is a rational number at every root `tau` of the monic
/// square-free `d` (`deg(h) < deg(d)`): the Rothstein--Trager resultant
/// `res_t(d, z - h)` has rational coefficients and rational roots only
/// (`_rational_residues`).
fn rational_residues(h: &TowerPoly, d: &TowerPoly) -> PolyResult<bool> {
    let z: Basic = unique_dummy("z");
    let zt: TowerPoly = TowerPoly::ground(&RationalFunction::generator(&z), &d.gen)?;
    let resultant: RationalFunction = d.resultant(&zt.sub(h)?)?;
    let Some(chi) = TowerPoly::from_element(&resultant, &z)? else {
        return Ok(false);
    };
    if chi.degree(None) < 1 {
        return Ok(false);
    }
    let chi: TowerPoly = chi.monic()?;
    if !chi.all_coeffs().iter().all(|c| c.is_rational()) {
        return Ok(false);
    }
    Ok(rational_roots(&chi)?.len() as i64 == chi.degree(None))
}

fn fraction(e: &RationalFunction, de: &DifferentialExtension) -> PolyResult<Fraction2> {
    frac_in(e, &de.t, true)
}

/// `Sum(coefficients_j*parts_j)` (`_combine`).
fn combine(parts: &[RationalFunction], coefficients: &[Rat]) -> PolyResult<RationalFunction> {
    let mut total: RationalFunction = RationalFunction::zero();
    for (p, c) in parts.iter().zip(coefficients) {
        if *c != Rat::ZERO {
            total = total.add(&p.mul(&RationalFunction::from_fraction(c))?)?;
        }
    }
    Ok(total)
}

/// `f - Sum(c_j*w_j)` with `c == point + Sum(lam_i*basis_i)`, as
/// `f' - Sum(lam_i*w'_i)` (`_substituted`).
fn substituted(
    f: &RationalFunction,
    ws: &[RationalFunction],
    s: &QAffine,
) -> PolyResult<(RationalFunction, Vec<RationalFunction>)> {
    let first: RationalFunction = f.sub(&combine(ws, &s.point)?)?;
    let rest: Vec<RationalFunction> = s.basis.iter().map(|b| combine(ws, b)).collect::<PolyResult<_>>()?;
    Ok((first, rest))
}

/// [`substituted`] for polynomials (`_substituted_polys`).
fn substituted_polys(p0: &TowerPoly, ps: &[TowerPoly], s: &QAffine) -> PolyResult<(TowerPoly, Vec<TowerPoly>)> {
    let comb = |v: &QVector| -> PolyResult<TowerPoly> {
        let mut total: TowerPoly = TowerPoly::zero(&p0.gen);
        for (p, c) in ps.iter().zip(v) {
            if *c != Rat::ZERO {
                total = total.add(&p.mul_ground(&RationalFunction::from_fraction(c)))?;
            }
        }
        Ok(total)
    };
    let first: TowerPoly = p0.sub(&comb(&s.point)?)?;
    let rest: Vec<TowerPoly> = s.basis.iter().map(comb).collect::<PolyResult<_>>()?;
    Ok((first, rest))
}

// ---------------------------------------------------------------------
// the space of the parameters

/// The rational `c` such that `f - Sum(c_j*ws[j])` is the logarithmic
/// derivative of a `K`-radical, `K` the field of the current level of `DE`:
/// an affine subspace of `QQ**len(ws)`, or `None` when there is none (a
/// proof, up to the generic values of the parameters).
///
/// `algebraic` are the algebraic generators of the constant field (`I`,
/// `sqrt(2)`, ...); by default those of the tower up to the current level, of
/// `f` and of `ws`. `NotImplementedError` for monomials other than primitive,
/// hyperexponential and hypertangent ones, and when a factorization or a
/// `QQ`-basis of the constants is not available (`log_derivative_space`).
pub fn log_derivative_space(
    f: &RationalFunction,
    ws: &[RationalFunction],
    de: &mut DifferentialExtension,
    algebraic: Option<&[Basic]>,
) -> PolyResult<Option<QAffine>> {
    let (f, ws, mut copy) = normal_tower(f, ws, de)?;
    let de: &mut DifferentialExtension = copy.as_mut().unwrap_or(de);
    let algebraic: Vec<Basic> = match algebraic {
        Some(given) => given.to_vec(),
        None => {
            let mut elements: Vec<RationalFunction> = vec![f.clone()];
            elements.extend(ws.iter().cloned());
            field_constants(de, &elements)
        }
    };
    space(&f, &ws, de, &algebraic)
}

/// `f`, `ws` and the tower with their numerical constants in the joint normal form
/// of [`normalize_constants`] (`E == exp(1/2)**2` next to `exp(1/2)`, `log(4) ==
/// 2*log(2)`): the in-field algorithms factor, divide and take residues in the
/// field, where hidden relations between its generators would be missed. The tower
/// is `None` when the derivations of `de` do not change (`de` itself in the
/// Python), otherwise a copy at the same level (`normal_tower`).
#[allow(clippy::type_complexity)]
pub fn normal_tower(
    f: &RationalFunction,
    ws: &[RationalFunction],
    de: &DifferentialExtension,
) -> PolyResult<(RationalFunction, Vec<RationalFunction>, Option<DifferentialExtension>)> {
    let coefficients: Vec<RationalFunction> = de.D.iter().flat_map(|d| d.rep.iter().cloned()).collect();
    let mut flat: Vec<RationalFunction> = vec![f.clone()];
    flat.extend(ws.iter().cloned());
    flat.extend(coefficients.iter().cloned());
    let mut flat: Vec<RationalFunction> = normalize_constants(&flat, &de.T)?;
    let normal: Vec<RationalFunction> = flat.split_off(ws.len() + 1);
    let nws: Vec<RationalFunction> = flat.split_off(1);
    let nf: RationalFunction = flat.swap_remove(0);
    if coefficients == normal {
        return Ok((nf, nws, None));
    }
    let mut derivations: Vec<TowerPoly> = Vec::new();
    let mut rest: &[RationalFunction] = &normal;
    for d in &de.D {
        let (own, after) = rest.split_at(d.rep.len());
        derivations.push(TowerPoly::new(own.to_vec(), &d.gen));
        rest = after;
    }
    Ok((nf, nws, Some(de.with_derivations(derivations)?)))
}

/// A row of the linear system: the coefficients of the parameters, those of
/// the auxiliary unknowns and the right-hand side.
struct Rows {
    rows: Vec<Vec<RationalFunction>>,
    /// The coefficients of the auxiliary unknowns, row by row.
    aux_rows: Vec<Vec<RationalFunction>>,
    rhs: Vec<RationalFunction>,
    /// The number of the auxiliary unknowns, after the parameters.
    aux: usize,
}

impl Rows {
    /// The coefficients `nth(e)` of the polynomials: `Sum(c_j*p_j[e]) ==
    /// p_0[e]`, with a new auxiliary unknown of the given coefficient.
    fn push(&mut self, polys: &[TowerPoly], e: i64, unknown: Option<RationalFunction>) {
        self.rows.push(polys[1..].iter().map(|p| p.nth(e)).collect());
        self.rhs.push(polys[0].nth(e));
        match unknown {
            None => self.aux_rows.push(Vec::new()),
            Some(coefficient) => {
                let mut row: Vec<RationalFunction> = vec![RationalFunction::zero(); self.aux];
                row.push(coefficient);
                self.aux_rows.push(row);
                self.aux += 1;
            }
        }
    }
}

fn space(
    f: &RationalFunction,
    ws: &[RationalFunction],
    de: &mut DifferentialExtension,
    algebraic: &[Basic],
) -> PolyResult<Option<QAffine>> {
    crate::timeout::check()?;
    let case: Case = de.case;
    if !matches!(case, Case::Base | Case::Primitive | Case::Exp | Case::Tan) {
        return Err(not_implemented(format!(
            "The logarithmic derivatives of radicals are not implemented for the {} case.",
            case.name()
        )));
    }
    let t: Basic = de.t.clone();
    let mut f: RationalFunction = f.clone();
    let mut ws: Vec<RationalFunction> = ws.to_vec();
    let r: usize = ws.len();
    let mut outer: QAffine = QAffine::full(r);
    let one: RationalFunction = RationalFunction::one();
    let t2_1: TowerPoly = TowerPoly::from_list(&[one.clone(), RationalFunction::zero(), one.clone()], &t);
    let t_1: TowerPoly = TowerPoly::monomial(&t, 1, &one);

    // 1. No pole at the special polynomials, no multiple normal pole: the
    // numerator l*g of g == f - Sum(c_j*w_j) over the common denominator l
    // vanishes modulo Z == l/radical(normal part of l).
    let mut fracs: Vec<Fraction2> = vec![fraction(&f, de)?];
    for w in &ws {
        fracs.push(fraction(w, de)?);
    }
    let common = |fracs: &[Fraction2]| -> PolyResult<TowerPoly> {
        let mut l: TowerPoly = fracs[0].1.clone();
        for (_, wd) in &fracs[1..] {
            l = l.lcm(wd)?;
        }
        l.monic()
    };
    let l: TowerPoly = common(&fracs)?;
    let (ln, ls) = splitfactor(&l, de, false)?;
    let z: TowerPoly = ls.mul(&ln.gcd(&ln.diff(None)?)?)?;
    if z.degree(None) > 0 {
        let remainders: Vec<TowerPoly> = fracs
            .iter()
            .map(|(a, d)| a.mul(&l.quo(d)?)?.rem(&z))
            .collect::<PolyResult<_>>()?;
        let mut system: Rows = Rows {
            rows: Vec::new(),
            aux_rows: Vec::new(),
            rhs: Vec::new(),
            aux: 0,
        };
        for i in 0..z.degree(None) {
            system.push(&remainders, i, None);
        }
        let Some(s) = rational_constant_solutions(&system.rows, &system.rhs, r, de)? else {
            return Ok(None);
        };
        let (f1, ws1) = substituted(&f, &ws, &s)?;
        f = f1;
        ws = ws1;
        outer = s;
        fracs = vec![fraction(&f, de)?];
        for w in &ws {
            fracs.push(fraction(w, de)?);
        }
    }
    let s: usize = ws.len();

    // 2. the residues at the simple normal poles, and the polynomial parts
    let d: TowerPoly = common(&fracs)?;
    let mut ps: Vec<TowerPoly> = Vec::new();
    let mut us: Vec<TowerPoly> = Vec::new();
    for (a, den) in &fracs {
        let (p, u) = a.mul(&d.quo(den)?)?.div(&d)?;
        ps.push(p);
        us.push(u);
    }
    let mut system: Rows = Rows {
        rows: Vec::new(),
        aux_rows: Vec::new(),
        rhs: Vec::new(),
        aux: 0,
    };
    if d.degree(None) > 0 {
        let inv: TowerPoly = derivation(&d, de, false)?.invert(&d)?;
        let rho: Vec<TowerPoly> = us.iter().map(|u| u.mul(&inv)?.rem(&d)).collect::<PolyResult<_>>()?;
        let mut df: TowerPoly = d.clone();
        for rj in &rho[1..] {
            df = df.gcd(rj)?;
        }
        let df: TowerPoly = df.monic()?;
        let dw: TowerPoly = d.quo(&df)?;
        if df.degree(None) > 0 && !rational_residues(&rho[0].rem(&df)?, &df)? {
            // the residues of f where no w_j has a pole are not all rational
            return Ok(None);
        }
        if dw.degree(None) > 0 {
            for (p, _) in irreducible_factors(&dw, de, algebraic)? {
                let h: Vec<TowerPoly> = rho.iter().map(|rj| rj.rem(&p)).collect::<PolyResult<_>>()?;
                for e in 1..p.degree(None) {
                    system.push(&h, e, None);
                }
                system.push(&h, 0, Some(one.clone()));
            }
        }
        if case == Case::Exp {
            let eta: RationalFunction = de.d.quo(&t_1)?.as_element()?;
            for (p, rj) in ps.iter_mut().zip(&rho) {
                *p = p.sub(&TowerPoly::ground(&eta.mul(&trace(rj, &d)?)?, &t)?)?;
            }
        } else if case == Case::Tan {
            let eta: RationalFunction = de.d.quo(&t2_1)?.as_element()?;
            for (p, rj) in ps.iter_mut().zip(&rho) {
                let correction: TowerPoly = TowerPoly::from_list(
                    &[eta.mul(&trace(rj, &d)?)?, eta.mul(&trace(&t_1.mul(rj)?.rem(&d)?, &d)?)?],
                    &t,
                );
                *p = p.sub(&correction)?;
            }
        }
    }

    // 3. the polynomial part: the logarithmic derivative of a radical of
    // special polynomials and of an element of k
    let has_i: bool = algebraic.contains(&Basic::imaginary_unit());
    let degree: i64 = ps.iter().map(|p| p.degree(None)).max().unwrap_or(0).max(0);
    let low: i64 = match case {
        Case::Primitive | Case::Exp => 1,
        Case::Tan => 2,
        _ => 0,
    };
    for e in low..=degree {
        system.push(&ps, e, None);
    }
    let mut eta_tan: RationalFunction = RationalFunction::zero();
    if case == Case::Tan {
        eta_tan = de.d.quo(&t2_1)?.as_element()?;
        // P[1] == b == (2*e)*eta (e == the exponent of t**2 + 1 over n), or
        // (e1 + e2)*eta with sqrt(-1) in k
        let coefficient: RationalFunction = if has_i {
            eta_tan.clone()
        } else {
            eta_tan.mul(&RationalFunction::from_int(&Int::from(2)))?
        };
        system.push(&ps, 1, Some(coefficient));
    }
    let aux: usize = system.aux;
    let full_rows: Vec<Vec<RationalFunction>> = system
        .rows
        .iter()
        .zip(&system.aux_rows)
        .map(|(row, arow)| {
            let mut full: Vec<RationalFunction> = row.clone();
            full.extend(arow.iter().cloned());
            full.resize(s + aux, RationalFunction::zero());
            full
        })
        .collect();
    let Some(s2) = rational_constant_solutions(&full_rows, &system.rhs, s + aux, de)? else {
        return Ok(None);
    };
    let sub: QAffine = s2.project(s);
    let (p0, pl) = substituted_polys(&ps[0], &ps[1..], &sub)?;
    outer = outer.compose(&sub)?;
    if case == Case::Base {
        return Ok(Some(outer));
    }

    // 4. recursion into k
    let f1: RationalFunction = p0.nth(0);
    let mut ws1: Vec<RationalFunction> = pl.iter().map(|p| p.nth(0)).collect();
    if case == Case::Exp {
        ws1.push(de.d.quo(&t_1)?.as_element()?);
    } else if case == Case::Tan && has_i {
        ws1.push(eta_tan.mul(&RationalFunction::imaginary_unit())?);
    }
    let s3: Option<QAffine> = below(de, |de| {
        for e in std::iter::once(&f1).chain(&ws1) {
            check_down(e, de)?;
        }
        space(&f1, &ws1, de, algebraic)
    })?;
    match s3 {
        None => Ok(None),
        Some(s3) => Ok(Some(outer.compose(&s3.project(pl.len()))?)),
    }
}

/// `ValueError` for an element which is not in the field of the level below
/// (`_down`).
fn check_down(e: &RationalFunction, de: &DifferentialExtension) -> PolyResult<()> {
    if e.has(&de.T[top(de) + 1..]) {
        return Err(PolyError::Value(format!(
            "{} is not in the field of the level below",
            e
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------
// the parametric logarithmic derivative problem

/// The parametric logarithmic derivative problem (Section 7.3 of Bronstein's
/// book), decided: a solution `(n, m, v)` of `n*f == Dv/v + m*w` with `n > 0`
/// the least, `m` in `ZZ` and `v` in `K*`, or `None` when there is none.
///
/// `m/n` is the point of [`log_derivative_space`] (unique when `w` is the
/// logarithmic derivative `Dtheta/theta` of a monomial `theta` over `K`:
/// otherwise `theta` would be algebraic over `K`, Theorem 5.1.2); `n` and `v`
/// are then those of [`is_log_deriv_k_t_radical_in_field`] for `N*f - M*w`,
/// `m/n == M/N` in lowest terms. When `w` is itself in `LD_Q(K)` (which the
/// callers never pass) the solution returned is one of them
/// (`parametric_log_deriv_complete`).
pub fn parametric_log_deriv_complete(
    fa: &TowerPoly,
    fd: &TowerPoly,
    wa: &TowerPoly,
    wd: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<(i64, i64, RationalFunction)>> {
    let f: RationalFunction = fa.as_element()?.div(&fd.as_element()?)?;
    let w: RationalFunction = wa.as_element()?.div(&wd.as_element()?)?;
    // (the constants in their normal form, for the confirmation below too)
    let (f, mut ws, mut copy) = normal_tower(&f, &[w], de)?;
    let w: RationalFunction = ws.swap_remove(0);
    let de: &mut DifferentialExtension = copy.as_mut().unwrap_or(de);
    let Some(s) = log_derivative_space(&f, std::slice::from_ref(&w), de, None)? else {
        return Ok(None);
    };
    let c: Rat = s.point[0].clone();
    let (big_m, big_n): (Int, Int) = (numer(&c), denom(&c));
    let difference: RationalFunction = f
        .mul(&RationalFunction::from_int(&big_n))?
        .sub(&w.mul(&RationalFunction::from_int(&big_m))?)?;
    let (ga, gd) = fraction(&difference, de)?;
    let Some((q, v)) = is_log_deriv_k_t_radical_in_field(&ga, &gd, de, None)? else {
        return Err(not_implemented(format!(
            "parametric_log_deriv_complete(): the logarithmic derivative found for m/n == {} was not confirmed.",
            c
        )));
    };
    if q <= 0 || v.is_zero() {
        return Err(not_implemented(format!(
            "parametric_log_deriv_complete(): unexpected radical {}, {}.",
            q, v
        )));
    }
    let big_q: Int = Int::from(q);
    Ok(Some((small(&(&big_q * &big_n))?, small(&(&big_q * &big_m))?, v)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> Rat {
        Rat::from(Int::from(n))
    }

    #[test]
    fn affine_subspaces() {
        let s: QAffine = QAffine::new(2, vec![q(1), q(0)], vec![vec![q(0), q(1)]]);
        assert_eq!(s.project(1).to_string(), "QAffine(point=(1,), basis=())");
        let inner: QAffine = QAffine::new(1, vec![q(3)], Vec::new());
        assert_eq!(
            s.compose(&inner).unwrap(),
            QAffine::new(2, vec![q(1), q(3)], Vec::new())
        );
        assert!(s.compose(&QAffine::full(2)).is_err());
        assert_eq!(QAffine::full(1).to_string(), "QAffine(point=(0,), basis=((1,),))");
    }

    #[test]
    fn rational_systems() {
        // c1 + c2 == 2
        let solution: QAffine = q_solve(&[(vec![q(1), q(1)], q(2))], 2).unwrap();
        assert_eq!(solution, QAffine::new(2, vec![q(2), q(0)], vec![vec![q(-1), q(1)]]));
        // c1 == 1 and c1 == 2
        assert!(q_solve(&[(vec![q(1)], q(1)), (vec![q(1)], q(2))], 1).is_none());
    }
}
