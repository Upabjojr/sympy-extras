//! Port of `sympy_extras/integrals/risch/parametric.py`: parametric elementary
//! integration, and the Risch algorithm over towers with monomials which are not
//! elementary over the field below them (`erf`, `Ei`, `li`, `Si` and the like,
//! given as monomials by hand).
//!
//! # The problem
//!
//! Let `K = k(t)` be a differential field of the Risch algorithm and `t` a
//! primitive (`Dt` in `k`), hyperexponential (`Dt/t` in `k`) or hypertangent
//! (`Dt/(t**2 + 1)` in `k`) monomial over `k`, with no new constant. The
//! integration algorithm reduces an integrand of `K` to an element `f` of `k`
//! whose integral over `K` is to be decided. By Liouville's theorem, `f` has an
//! elementary integral over `K` if and only if there is a constant `c` such that
//! `f - c*Dt` (`t` primitive), `f - c*Dt/t` (`t` hyperexponential) or `f -
//! c*Dt/(t**2 + 1)` (`t` hypertangent) has an elementary integral over `k`
//! (Bronstein, Sections 5.8, 5.9 and 5.10: for an elementary integral `v +
//! Sum(c_i*log(u_i))` of `f` over `K`, the poles of `v` and the logarithms of the
//! normal polynomials of `K` cancel, `v` is `c*t + v0` with a constant `c` in the
//! primitive case, the `u_i` are `t**n_i*w_i` with `w_i` in `k` in the
//! hyperexponential case, `c == Sum(c_i*n_i)`, and powers of `t + sqrt(-1)` and `t -
//! sqrt(-1)` times elements of `k` in the hypertangent case, whose logarithmic
//! derivatives are `eta*(t -+ sqrt(-1))`). When `t` is a logarithm (`Dt == Da/a`),
//! an exponential (`Dt/t == Da`) or a tangent (`Dt/(t**2 + 1) == Da`) the term
//! `c*Dt` has an elementary integral itself and `c == 0` does; when `t` is not
//! elementary over `k`, `c` matters: the integral of `x*erf(x)` over `QQ(x,
//! exp(-x**2), erf(x))` is elementary, its remainder `-x**2*exp(-x**2)/2` over
//! `QQ(x, exp(-x**2))` is not.
//!
//! [`elementary_space`] decides the *parametric elementary integration problem*:
//! given `f, g_1, ..., g_m` in `K`, the set of the constants `c` such that `f -
//! Sum(c_i*g_i)` has an elementary integral over `K`, an affine subspace of `C**m`
//! (the elementary integrands form a vector space over the constants), or `None`
//! when it is empty. It runs the steps of the integration algorithm with the `c_i`
//! as unknowns, every step being linear in them:
//!
//! 1. Hermite reduction (Section 5.3), of each of `f` and the `g_i`.
//! 2. The residues (Section 5.6, Theorem 5.6.1): the simple part `A/d` (`d` normal
//!    and square-free) has an elementary integral only if its residues `rho(alpha)
//!    == (A/Dd)(alpha)` at the roots `alpha` of `d` are constants. `rho(alpha)` lies
//!    in the algebraic extension `k(alpha)`, whose derivation is `D(alpha) ==
//!    -kappa(d)(alpha)/d'(alpha)` (`kappa` the derivation of the coefficients):
//!    `D(rho(alpha)) == 0` at every root is `kappa(rho) - rho'*kappa(d)/d' == 0 mod
//!    d` for `rho == A*(Dd)**-1 mod d`, a linear condition on the `c_i` over `k`,
//!    whose constant solutions are given by `ConstantSystem` (Section 7.1). The
//!    simple part is then `D(Sum(rho(alpha)*log(t - alpha)))`, up to
//!    `eta*Sum(rho(alpha))` in the hyperexponential case `Dt == eta*t` and
//!    `eta*Sum(rho(alpha)*(t + alpha))` in the hypertangent case `Dt == eta*(t**2 +
//!    1)` (traces, linear too).
//! 3. The special part: in the hypertangent case, the powers of `t**2 + 1` in the
//!    denominators, removed by the coupled differential system (5.20) of Section
//!    5.10, here a parametric Risch differential equation over `k(sqrt(-1))` whose
//!    solutions are split into real and imaginary parts (`sqrt(-1)` not in `k`;
//!    `NotImplementedError` otherwise).
//! 4. The polynomial part `p == Sum(a_j*t**j)`: in the primitive case (Section 5.8)
//!    `a_j == Dv_j + (j + 1)*v_{j+1}*Dt` from the top down, the parametric limited
//!    integration problem (Section 7.2) of `a_j` with `Dt` and the unknowns; in the
//!    hyperexponential case (Section 5.9) `a_j == Dv_j + j*eta*v_j` for `j != 0`, a
//!    parametric Risch differential equation (Section 7.1); in the hypertangent case
//!    (Section 5.10) the polynomial reduction leaves `r1*t + r0`, where `r1/(2*eta)`
//!    (the coefficient of `log(t**2 + 1)`) must be a constant, a linear condition
//!    again.
//! 5. The coefficient of `t**0` recursively over `k`, with the extra unknown `c` of
//!    `c*Dt`, `c*Dt/t` or `c*Dt/(t**2 + 1)` above (none for the monomials labeled as
//!    logarithms, exponentials, tangents or arc-tangents).
//!
//! Over `C(x)` every rational function has an elementary integral. The other
//! monomials (`other_linear`, `other_nonlinear`) are not handled
//! (`NotImplementedError`).
//!
//! [`integrate_unlabeled`] is the Risch algorithm over a tower given by hand: when
//! the remainder handed down past a monomial `t` which is not labeled `exp`, `log`,
//! `tan` or `atan` in `DE.exts` has no elementary integral over `k`, the constant
//! `c` above is found (or proved not to exist) with [`elementary_space`].
//!
//! References: M. Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd
//! edition, Springer, 2005: Chapter 5 (the integration algorithm), Section 7.1
//! (`ConstantSystem`, the parametric Risch differential equation), Section 7.2
//! (limited integration); M. F. Singer, B. D. Saunders, B. F. Caviness, "An
//! extension of Liouville's theorem on integration in finite terms", SIAM J. Comput.
//! 14 (1985): integration over towers with `erf` and `Ei`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::constants::normalize_constants;
use super::logderivative::trace;
use super::polymatrix::FieldMatrix;
use super::prde::{constant_system, limited_integrate_reduce, param_risch_de, prde_normalized_solve, Fraction2};
use super::rde::{below, order_at};
use super::risch::{
    add, as_poly_1t, atan, derivation, derivation_element, element, frac_in, hermite_reduce,
    integrate_hyperexponential, integrate_hypertangent, integrate_primitive, log, mul, non_elementary_integral,
    polynomial_reduce, quotient, ratint_pair, sqrt_minus_one_in_field, subs_seq, t2_plus_1, unsupported_constant, Case,
    DifferentialExtension, LaurentPolynomial,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::{Basic, Head};
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

/// A vector of `C**n` (`Vector`).
pub type Vector = Vec<RationalFunction>;

fn zero() -> RationalFunction {
    RationalFunction::zero()
}

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

fn unit_vector(n: usize, i: usize) -> Vector {
    (0..n)
        .map(|j| if i == j { RationalFunction::one() } else { zero() })
        .collect()
}

// ---------------------------------------------------------------------
// affine subspaces of C**n

/// The set `point + span(basis)` of `C**dim`, `C` the constants of the field (the
/// basis vectors need not be independent) (`CAffine`).
#[derive(Clone, Debug, PartialEq)]
pub struct CAffine {
    pub dim: usize,
    pub point: Vector,
    pub basis: Vec<Vector>,
}

impl CAffine {
    /// `CAffine.__init__`.
    pub fn new(dim: usize, point: Vector, basis: Vec<Vector>) -> CAffine {
        CAffine { dim, point, basis }
    }

    /// The whole of `C**dim` (`CAffine.full`).
    pub fn full(dim: usize) -> CAffine {
        CAffine::new(dim, vec![zero(); dim], (0..dim).map(|i| unit_vector(dim, i)).collect())
    }

    /// The projection on the first `r` coordinates (`CAffine.project`).
    pub fn project(&self, r: usize) -> CAffine {
        let basis: Vec<Vector> = self
            .basis
            .iter()
            .filter(|b| b[..r].iter().any(|e| !e.is_zero()))
            .map(|b| b[..r].to_vec())
            .collect();
        CAffine::new(r, self.point[..r].to_vec(), basis)
    }

    /// `point + Sum(lam_i*basis_i)` (without the point if not `origin`)
    /// (`CAffine.image`).
    pub fn image(&self, lam: &[RationalFunction], origin: bool) -> PolyResult<Vector> {
        let mut out: Vector = if origin {
            self.point.clone()
        } else {
            vec![zero(); self.dim]
        };
        for (li, b) in lam.iter().zip(&self.basis) {
            if li.is_zero() {
                continue;
            }
            for (value, bk) in out.iter_mut().zip(b) {
                if !bk.is_zero() {
                    *value = value.add(&li.mul(bk)?)?;
                }
            }
        }
        Ok(out)
    }

    /// The image of `inner` (a subset of the coordinates `lam` of the basis) under
    /// `lam -> point + Sum(lam_i*basis_i)`; its basis is indexed like the one of
    /// `inner` (the zero vectors kept) (`CAffine.compose`).
    pub fn compose(&self, inner: &CAffine) -> PolyResult<CAffine> {
        if inner.dim != self.basis.len() {
            return Err(PolyError::Value("the dimensions do not match".to_string()));
        }
        let basis: Vec<Vector> = inner
            .basis
            .iter()
            .map(|v| self.image(v, false))
            .collect::<PolyResult<_>>()?;
        Ok(CAffine::new(self.dim, self.image(&inner.point, true)?, basis))
    }
}

impl fmt::Display for CAffine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |v: &Vector| -> String {
            let items: Vec<String> = v.iter().map(|e| e.to_string()).collect();
            format!("[{}]", items.join(", "))
        };
        let basis: Vec<String> = self.basis.iter().map(list).collect();
        write!(f, "CAffine(point={}, basis=[{}])", list(&self.point), basis.join(", "))
    }
}

/// The constant solutions `c` of `Sum(rows[i][j]*c_j) == rhs[i]` over the field of
/// the current level (`ConstantSystem`, Section 7.1), `None` when there is none
/// (`_constant_solutions`).
pub(super) fn constant_solutions(
    rows: &[Vector],
    rhs: &[RationalFunction],
    n: usize,
    de: &DifferentialExtension,
) -> PolyResult<Option<CAffine>> {
    if rows.is_empty() {
        return Ok(Some(CAffine::full(n)));
    }
    if n == 0 {
        return Ok(rhs.iter().all(|v| v.is_zero()).then(|| CAffine::full(0)));
    }
    // the numerical constants in their normal form: no division by a hidden zero
    // such as log(4) - 2*log(2)
    let elements: Vec<RationalFunction> = rows.iter().flatten().chain(rhs).cloned().collect();
    let flat: Vec<RationalFunction> = normalize_constants(&elements, &de.T)?;
    let (left, right) = flat.split_at(rows.len() * n);
    let normal_rows: Vec<Vector> = left.chunks(n).map(<[_]>::to_vec).collect();
    let (b, v) = constant_system(
        &FieldMatrix::from_rows(&normal_rows, n)?,
        &FieldMatrix::column(right),
        de,
    )?;
    if v.flat().iter().any(|e| e.has(&de.T)) {
        return Ok(None);
    }
    let (r, pivots) = b.row_join(&v)?.rref()?;
    if pivots.contains(&n) {
        return Ok(None);
    }
    let mut point: Vector = vec![zero(); n];
    for (i, j) in pivots.iter().enumerate() {
        point[*j] = r.entry(i as i64, n as i64)?.clone();
    }
    let mut basis: Vec<Vector> = Vec::new();
    for free in 0..n {
        if pivots.contains(&free) {
            continue;
        }
        let mut vector: Vector = unit_vector(n, free);
        for (i, j) in pivots.iter().enumerate() {
            let e: &RationalFunction = r.entry(i as i64, free as i64)?;
            if !e.is_zero() {
                vector[*j] = e.neg();
            }
        }
        basis.push(vector);
    }
    Ok(Some(CAffine::new(n, point, basis)))
}

/// The solutions with `c_0 == 1` of a homogeneous parametric problem.
pub(super) struct NullspaceSlice {
    pub(super) point_c: Vector,
    pub(super) basis_c: Vec<Vector>,
    point_d: Vector,
    basis_d: Vec<Vector>,
}

/// From a basis `W` of the solutions `(c_0, c_1, ..., c_m, d_1, ...)` of a homogeneous
/// parametric problem, those with `c_0 == 1`: `(point_c, basis_c, point_d, basis_d)`
/// with `c == (c_1, ..., c_m)`; `None` when `c_0` vanishes on all of them
/// (`_nullspace_slice`).
pub(super) fn nullspace_slice(w: &[FieldMatrix], m: usize) -> PolyResult<Option<NullspaceSlice>> {
    let Some(position) = w.iter().position(|v| !v.element(0).is_zero()) else {
        return Ok(None);
    };
    let inverse: RationalFunction = w[position].element(0).invert()?;
    let p: Vector = w[position]
        .flat()
        .iter()
        .map(|e| e.mul(&inverse))
        .collect::<PolyResult<_>>()?;
    let mut basis_c: Vec<Vector> = Vec::new();
    let mut basis_d: Vec<Vector> = Vec::new();
    for (k, v) in w.iter().enumerate() {
        if k == position {
            continue;
        }
        let v: &[RationalFunction] = v.flat();
        let reduced: Vector = if v[0].is_zero() {
            v.to_vec()
        } else {
            v.iter()
                .zip(&p)
                .map(|(a, b)| a.sub(&v[0].mul(b)?))
                .collect::<PolyResult<_>>()?
        };
        basis_c.push(reduced[1..m + 1].to_vec());
        basis_d.push(reduced[m + 1..].to_vec());
    }
    Ok(Some(NullspaceSlice {
        point_c: p[1..m + 1].to_vec(),
        basis_c,
        point_d: p[m + 1..].to_vec(),
        basis_d,
    }))
}

// ---------------------------------------------------------------------
// families f + Sum(u_k*e_k)

/// The elements `e0 + Sum(u_k*es[k])` of the field, affine in the unknown constants
/// `u` (`_Family`).
pub(super) struct Family {
    pub(super) e0: RationalFunction,
    pub(super) es: Vec<RationalFunction>,
}

impl Family {
    /// The family of a nonempty list `e0, es...`.
    pub(super) fn of(mut elements: Vec<RationalFunction>) -> Family {
        let e0: RationalFunction = elements.remove(0);
        Family { e0, es: elements }
    }

    pub(super) fn elements(&self) -> Vec<&RationalFunction> {
        std::iter::once(&self.e0).chain(&self.es).collect()
    }

    /// The family in the coordinates `lam` of `u == point + Sum(lam_i*basis_i)`
    /// (`_Family.substitute`).
    pub(super) fn substitute(&self, s: &CAffine) -> PolyResult<Family> {
        let zero: RationalFunction = zero();
        Ok(Family {
            e0: combine(&self.e0, &self.es, &s.point)?,
            es: s
                .basis
                .iter()
                .map(|b| combine(&zero, &self.es, b))
                .collect::<PolyResult<_>>()?,
        })
    }
}

/// `e0 + Sum(u_k*es[k])` (`_combine`).
fn combine(e0: &RationalFunction, es: &[RationalFunction], u: &[RationalFunction]) -> PolyResult<RationalFunction> {
    let mut total: RationalFunction = e0.clone();
    for (e, c) in es.iter().zip(u) {
        if !c.is_zero() && !e.is_zero() {
            total = total.add(&e.mul(c)?)?;
        }
    }
    Ok(total)
}

/// Whether the monomial `DE.T[index]` is labeled as a logarithm, an exponential, a
/// tangent or an arc-tangent in `DE.exts` (`_labeled`).
fn labeled(de: &DifferentialExtension, index: usize) -> bool {
    index > 0 && matches!(de.exts.get(index - 1), Some(Some(_)))
}

/// `_current_index`.
pub(super) fn current_index(de: &DifferentialExtension) -> usize {
    (de.T.len() as i64 + de.level).max(0) as usize
}

/// `Dt/t` of a hyperexponential monomial `t`.
pub(super) fn exponential_eta(de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    de.d.quo(&TowerPoly::monomial(&de.t, 1, &RationalFunction::one()))?
        .as_element()
}

/// `Dt/(t**2 + 1)` of a hypertangent monomial `t`.
fn tangent_eta(de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    de.d.exquo(&t2_plus_1(&de.t))?.as_element()
}

/// The `Dt` (primitive), `Dt/t` (hyperexponential) or `Dt/(t**2 + 1)` (hypertangent)
/// of the monomial `t` of the current level when it is not labeled (the term `c*Dt`
/// of the module documentation), `None` otherwise (`_direction`).
pub(super) fn direction(de: &DifferentialExtension) -> PolyResult<Option<RationalFunction>> {
    if labeled(de, current_index(de)) {
        return Ok(None);
    }
    Ok(match de.case {
        Case::Primitive => Some(de.d.as_element()?),
        Case::Exp => Some(exponential_eta(de)?),
        Case::Tan => Some(tangent_eta(de)?),
        _ => None,
    })
}

/// The integral over `k(t)` of [`direction`]: `t`, `log(t)` or `atan(t)`
/// (`_direction_integral`).
fn direction_integral(de: &DifferentialExtension) -> PolyResult<Basic> {
    match de.case {
        Case::Primitive => Ok(de.t.clone()),
        Case::Exp => log(&de.t),
        _ => atan(&de.t),
    }
}

// ---------------------------------------------------------------------
// the space of the parameters

/// The constants `c` such that `f - Sum(c_i*G[i])` has an elementary integral over
/// the field of the current level of `DE`: an affine subspace of `C**len(G)`
/// ([`CAffine`]), or `None` when there is none (a proof: see the module
/// documentation).
///
/// `NotImplementedError` for the levels which are not primitive, hyperexponential,
/// hypertangent or `C(x)`. `x**2*exp(-x**2) - c*exp(-x**2)` has an elementary integral
/// exactly for `c == 1/2`, `exp(-x**2)/x - c*exp(-x**2)` for no `c`
/// (`elementary_space`).
pub fn elementary_space(
    f: &RationalFunction,
    g: &[RationalFunction],
    de: &mut DifferentialExtension,
) -> PolyResult<Option<CAffine>> {
    let family: Family = Family {
        e0: f.clone(),
        es: g.iter().map(RationalFunction::neg).collect(),
    };
    space(family, de)
}

/// The constants `u` for which `F.e0 + Sum(u_k*F.es[k])` has an elementary integral
/// over the field of the current level (`_space`).
fn space(family: Family, de: &mut DifferentialExtension) -> PolyResult<Option<CAffine>> {
    crate::timeout::check()?;
    let n: usize = family.es.len();
    let case: Case = de.case;
    if case == Case::Base {
        // every rational function has an elementary integral
        return Ok(Some(CAffine::full(n)));
    }
    let t: Basic = de.t.clone();
    if !matches!(case, Case::Primitive | Case::Exp | Case::Tan) {
        return Err(PolyError::NotImplemented(format!(
            "the parametric elementary integration over a {} monomial ({}) is not implemented",
            case.name(),
            t
        )));
    }
    let gen: [Basic; 1] = [t.clone()];
    if !family.elements().iter().any(|e| e.has(&gen)) {
        return down(&family, de);
    }
    if case == Case::Tan {
        let numerators: Vec<TowerPoly> = family
            .elements()
            .iter()
            .map(|e| TowerPoly::from_element_strict(&e.numerator()?, &t))
            .collect::<PolyResult<_>>()?;
        if sqrt_minus_one_in_field(de, &numerators.iter().collect::<Vec<_>>()) {
            return Err(PolyError::NotImplemented(format!(
                "the parametric elementary integration over the hypertangent monomial {} with sqrt(-1) in the field \
                 is not implemented",
                t
            )));
        }
    }

    // 1. Hermite reduction
    let mut simple: Vec<Fraction2> = Vec::new();
    let mut rest: Vec<RationalFunction> = Vec::new();
    for e in family.elements() {
        let (ea, ed) = frac_in(e, &t, true)?;
        let (_, h, r) = hermite_reduce(&ea, &ed, de)?;
        simple.push(h);
        rest.push(quotient(&r.0, &r.1)?);
    }

    // 2. the residues at the normal poles
    let mut d: TowerPoly = TowerPoly::one(&t);
    for (_, hd) in &simple {
        d = d.lcm(hd)?;
    }
    let d: TowerPoly = d.monic()?;
    let mut outer: CAffine = CAffine::full(n);
    let family: Family = if d.degree(None) > 0 {
        let inverse: TowerPoly = derivation(&d, de, false)?.invert(&d)?;
        let rho: Vec<TowerPoly> = simple
            .iter()
            .map(|(ha, hd)| ha.mul(&d.quo(hd)?)?.mul(&inverse)?.rem(&d))
            .collect::<PolyResult<_>>()?;
        let kd: TowerPoly = derivation(&d, de, true)?;
        let dpinv: TowerPoly = d.diff(None)?.invert(&d)?;
        let deltas: Vec<TowerPoly> = rho
            .iter()
            .map(|r| {
                derivation(r, de, true)?
                    .sub(&r.diff(None)?.mul(&kd)?.mul(&dpinv)?)?
                    .rem(&d)
            })
            .collect::<PolyResult<_>>()?;
        let rows: Vec<Vector> = (0..d.degree(None))
            .map(|i| deltas[1..].iter().map(|delta| delta.nth(i)).collect())
            .collect();
        let rhs: Vector = (0..d.degree(None)).map(|i| deltas[0].nth(i).neg()).collect();
        let Some(s) = constant_solutions(&rows, &rhs, n, de)? else {
            return Ok(None);
        };
        if case == Case::Exp {
            // Sum(rho(alpha)*D(t - alpha)/(t - alpha)) == simple part +
            // eta*Sum(rho(alpha))
            let eta: RationalFunction = exponential_eta(de)?;
            for (r, rh) in rest.iter_mut().zip(&rho) {
                *r = r.sub(&eta.mul(&trace(rh, &d)?)?)?;
            }
        } else if case == Case::Tan {
            // D(t - alpha)/(t - alpha) == eta*(t + alpha) + (Dd/d')(alpha)/(t -
            // alpha)
            let eta: RationalFunction = tangent_eta(de)?;
            let tt: TowerPoly = TowerPoly::monomial(&t, 1, &RationalFunction::one());
            let te: RationalFunction = RationalFunction::generator(&t);
            for (r, rh) in rest.iter_mut().zip(&rho) {
                let sum: RationalFunction = te.mul(&trace(rh, &d)?)?.add(&trace(&rh.mul(&tt)?.rem(&d)?, &d)?)?;
                *r = r.sub(&eta.mul(&sum)?)?;
            }
        }
        let found: Family = Family::of(rest).substitute(&s)?;
        outer = s;
        found
    } else {
        Family::of(rest)
    };

    // 3. the polynomial part
    let found: Option<CAffine> = match case {
        Case::Primitive => primitive_polynomial(&family, de)?,
        Case::Exp => hyperexponential_polynomial(&family, de)?,
        _ => hypertangent_reduced(family, de)?,
    };
    match found {
        None => Ok(None),
        Some(found) => Ok(Some(outer.compose(&found)?)),
    }
}

/// The family in `k` (no `t`): recursively over `k`, with the extra unknown of `c*Dt`
/// or `c*Dt/t` when `t` is not labeled (`_down`).
fn down(family: &Family, de: &mut DifferentialExtension) -> PolyResult<Option<CAffine>> {
    let mut es: Vec<RationalFunction> = family.es.clone();
    es.extend(direction(de)?);
    let e0: RationalFunction = family.e0.clone();
    let found: Option<CAffine> = below(de, |de| space(Family { e0, es }, de))?;
    Ok(found.map(|s| s.project(family.es.len())))
}

/// The solutions of a limited integration problem, `c` and `v` affine in the same
/// parameters.
pub(super) struct LimitedSpace {
    pub(super) point_c: Vector,
    pub(super) basis_c: Vec<Vector>,
    pub(super) point_v: RationalFunction,
    pub(super) basis_v: Vec<RationalFunction>,
}

/// All the solutions of the limited integration problem `f == Dv + Sum(c_i*ws[i])`
/// (Section 7.2) over the field of the current level: `(point_c, basis_c, point_v,
/// basis_v)`, `c` and `v` affine in the same parameters; `None` when there is none
/// (`_limited_space`).
pub(super) fn limited_space(
    f: &RationalFunction,
    ws: &[RationalFunction],
    de: &mut DifferentialExtension,
) -> PolyResult<Option<LimitedSpace>> {
    let t: Basic = de.t.clone();
    let (fa, fd) = frac_in(f, &t, true)?;
    let (fa, fd) = (fa.mul_ground(&fd.LC().invert()?), fd.monic()?);
    let g: Vec<Fraction2> = ws.iter().map(|w| frac_in(w, &t, true)).collect::<PolyResult<_>>()?;
    let (a, b, h, n, first, v) = limited_integrate_reduce(&fa, &fd, &g, de)?;
    let mut right: Vec<Fraction2> = vec![first];
    right.extend(v);
    let (hs, c) = prde_normalized_solve(&a, &b, &right, &h, de, Some(n))?;
    let Some(found) = nullspace_slice(&c.nullspace()?, ws.len())? else {
        return Ok(None);
    };
    let value = |d: &Vector| -> PolyResult<RationalFunction> {
        let mut total: RationalFunction = zero();
        for (di, (ha, hd)) in d.iter().zip(&hs) {
            if !di.is_zero() {
                total = total.add(&di.mul(&quotient(ha, hd)?)?)?;
            }
        }
        Ok(total)
    };
    Ok(Some(LimitedSpace {
        point_v: value(&found.point_d)?,
        basis_v: found.basis_d.iter().map(value).collect::<PolyResult<_>>()?,
        point_c: found.point_c,
        basis_c: found.basis_c,
    }))
}

/// The polynomial part in the primitive case (`IntegratePrimitivePolynomial` of
/// Section 5.8 with the unknowns): `a_m == Dv + e*Dt` from the top degree down, `v` in
/// `k` and `e` a constant, then `t**0` (`_primitive_polynomial`).
fn primitive_polynomial(family: &Family, de: &mut DifferentialExtension) -> PolyResult<Option<CAffine>> {
    let t: Basic = de.t.clone();
    let mut p0: TowerPoly = TowerPoly::from_element_strict(&family.e0, &t)?;
    let mut ps: Vec<TowerPoly> = family
        .es
        .iter()
        .map(|e| TowerPoly::from_element_strict(e, &t))
        .collect::<PolyResult<_>>()?;
    let mut outer: CAffine = CAffine::full(family.es.len());
    let dt: RationalFunction = de.d.as_element()?;
    let tt: RationalFunction = RationalFunction::generator(&t);
    loop {
        crate::timeout::check()?;
        let m: i64 = ps.iter().map(|p| p.degree(None)).fold(p0.degree(None), i64::max);
        if m <= 0 {
            break;
        }
        let a0: RationalFunction = p0.nth(m);
        // a0 + Sum(u_k*a_k) == Dv + e*Dt: the limited integration of a0 with the
        // special elements Dt and -a_k
        let mut ws: Vec<RationalFunction> = vec![dt.clone()];
        ws.extend(ps.iter().map(|p| p.nth(m).neg()));
        let Some(found) = below(de, |de| limited_space(&a0, &ws, de))? else {
            return Ok(None);
        };
        // the new unknowns: the parameters of this solution space
        let step: CAffine = CAffine::new(
            ps.len(),
            found.point_c[1..].to_vec(),
            found.basis_c.iter().map(|b| b[1..].to_vec()).collect(),
        );
        outer = outer.compose(&step)?;
        let new_poly = |origin: bool, c: &Vector, v: &RationalFunction| -> PolyResult<TowerPoly> {
            let mut total: TowerPoly = if origin { p0.clone() } else { TowerPoly::zero(&t) };
            for (ck, p) in c[1..].iter().zip(&ps) {
                if !ck.is_zero() {
                    total = total.add(&p.mul_ground(ck))?;
                }
            }
            // minus D(e*t**(m + 1)/(m + 1) + v*t**m)
            let q: RationalFunction = c[0]
                .mul(&tt.pow(m + 1)?)?
                .div(&rf_int(m + 1))?
                .add(&v.mul(&tt.pow(m)?)?)?;
            total.sub(&TowerPoly::from_element_strict(
                &derivation_element(&q, de, false)?,
                &t,
            )?)
        };
        let new_p0: TowerPoly = new_poly(true, &found.point_c, &found.point_v)?;
        let new_ps: Vec<TowerPoly> = found
            .basis_c
            .iter()
            .zip(&found.basis_v)
            .map(|(bc, bv)| new_poly(false, bc, bv))
            .collect::<PolyResult<_>>()?;
        p0 = new_p0;
        ps = new_ps;
        if p0.degree(None) >= m || ps.iter().any(|p| p.degree(None) >= m) {
            // a RuntimeError in Python
            return Err(PolyError::Arithmetic(
                "the parametric integration of a primitive polynomial did not lower its degree".to_string(),
            ));
        }
    }
    let constant: Family = Family {
        e0: p0.nth(0),
        es: ps.iter().map(|p| p.nth(0)).collect(),
    };
    match down(&constant, de)? {
        None => Ok(None),
        Some(inner) => Ok(Some(outer.compose(&inner)?)),
    }
}

/// The Laurent polynomial part in the hyperexponential case
/// (`IntegrateHyperexponentialPolynomial` of Section 5.9 with the unknowns): `a_j ==
/// Dv + j*eta*v` for `j != 0`, then `t**0` (`_hyperexponential_polynomial`).
fn hyperexponential_polynomial(family: &Family, de: &mut DifferentialExtension) -> PolyResult<Option<CAffine>> {
    let t: Basic = de.t.clone();
    let eta: RationalFunction = exponential_eta(de)?;
    let mut l0: LaurentPolynomial = as_poly_1t(&family.e0, &t)?;
    let mut ls: Vec<LaurentPolynomial> = family.es.iter().map(|e| as_poly_1t(e, &t)).collect::<PolyResult<_>>()?;
    let mut outer: CAffine = CAffine::full(family.es.len());
    let degrees: BTreeSet<i64> = std::iter::once(&l0)
        .chain(&ls)
        .flat_map(|l| l.coefficients.keys().copied())
        .filter(|j| *j != 0)
        .collect();
    for j in degrees {
        crate::timeout::check()?;
        let found: Option<NullspaceSlice> = below(de, |de| {
            let (ja, jd) = frac_in(&eta.mul(&rf_int(j))?, &de.t, true)?;
            let g: Vec<Fraction2> = std::iter::once(&l0)
                .chain(&ls)
                .map(|l| frac_in(&l.nth(j), &de.t, true))
                .collect::<PolyResult<_>>()?;
            let (_, c) = param_risch_de(&ja, &jd, &g, de)?;
            // (the solutions are those of C*(c, d) == 0, of the equation Dv +
            // j*eta*v == c_0*a0_j + Sum(c_k*a_k,j))
            nullspace_slice(&c.nullspace()?, ls.len())
        })?;
        let Some(found) = found else {
            return Ok(None);
        };
        let new_l0: LaurentPolynomial = laurent_combination(&l0, &ls, &found.point_c, true, j)?;
        let new_ls: Vec<LaurentPolynomial> = found
            .basis_c
            .iter()
            .map(|bc| laurent_combination(&l0, &ls, bc, false, j))
            .collect::<PolyResult<_>>()?;
        outer = outer.compose(&CAffine::new(ls.len(), found.point_c, found.basis_c))?;
        l0 = new_l0;
        ls = new_ls;
    }
    let constant: Family = Family {
        e0: l0.nth(0),
        es: ls.iter().map(|l| l.nth(0)).collect(),
    };
    match down(&constant, de)? {
        None => Ok(None),
        Some(inner) => Ok(Some(outer.compose(&inner)?)),
    }
}

/// `(a, b)` with `e == a + I*b` (`I` not in the field of `a` and `b`; the canonical
/// denominators are free of `I`) (`_split_i`).
fn split_i(e: &RationalFunction) -> PolyResult<(RationalFunction, RationalFunction)> {
    let i: Basic = Basic::imaginary_unit();
    Ok((e.subs(&i, &zero())?, e.diff(&i)?))
}

/// The reduced part in the hypertangent case (`IntegrateHypertangentReduced` of Section
/// 5.10 with the unknowns, `sqrt(-1)` not in `k`), then the polynomial part.
///
/// At the highest power `m` of `t**2 + 1` in the denominators, `p*(t**2 + 1)**m == a*t +
/// b mod t**2 + 1` and `(c*t + d)/(t**2 + 1)**m` removes it when `Dc - 2*m*eta*d == a`
/// and `Dd + 2*m*eta*c == b` (the coupled system (5.20)), that is `Dy + 2*m*eta*I*y == a +
/// I*b` for `y == c + I*d` in `k(I)`: the parametric Risch differential equation over
/// `k(I)` (Section 7.1), whose solutions are split into their real and imaginary parts
/// to keep the unknowns in the constants of `k` (`_hypertangent_reduced`).
fn hypertangent_reduced(family: Family, de: &mut DifferentialExtension) -> PolyResult<Option<CAffine>> {
    let mut family: Family = family;
    let t: Basic = de.t.clone();
    let h2: TowerPoly = t2_plus_1(&t);
    let eta: RationalFunction = tangent_eta(de)?;
    let mut outer: CAffine = CAffine::full(family.es.len());
    let tt: RationalFunction = RationalFunction::generator(&t);
    let i_rf: RationalFunction = RationalFunction::imaginary_unit();
    loop {
        crate::timeout::check()?;
        let mut fractions: Vec<(TowerPoly, TowerPoly, i64)> = Vec::new();
        for e in family.elements() {
            let (fa, fd) = frac_in(e, &t, true)?;
            let order: i64 = order_at(&fd, &h2, &t)?;
            fractions.push((fa, fd, order));
        }
        let m: i64 = fractions.iter().map(|(_, _, order)| *order).max().unwrap_or(0);
        if m <= 0 {
            break;
        }
        let mut ws: Vec<RationalFunction> = Vec::new();
        for (fa, fd, order) in &fractions {
            if *order == m {
                let r: TowerPoly = fa.mul(&h2.pow(m as usize))?.exquo(fd)?.rem(&h2)?;
                ws.push(r.nth(1).add(&i_rf.mul(&r.nth(0))?)?);
            } else {
                ws.push(zero());
            }
        }
        let n: usize = family.es.len();
        let (hs, c) = below(de, |de| {
            let (fa, fd) = frac_in(&eta.mul(&i_rf)?.mul(&rf_int(2 * m))?, &de.t, true)?;
            let g: Vec<Fraction2> = ws.iter().map(|w| frac_in(w, &de.t, true)).collect::<PolyResult<_>>()?;
            param_risch_de(&fa, &fd, &g, de)
        })?;
        let nh: usize = hs.len();
        // C*(c_0, ..., c_n, e_1, ..., e_r) == 0 with the c real and the e complex:
        // the real and the imaginary parts of the rows, in the unknowns (c, Re(e),
        // Im(e))
        let mut rows: Vec<Vector> = Vec::new();
        for k in 0..c.rows {
            let row: Vec<(RationalFunction, RationalFunction)> =
                c.row(k).flat().iter().map(split_i).collect::<PolyResult<_>>()?;
            let (reals, complexes) = row.split_at(n + 1);
            let mut real: Vector = reals.iter().map(|(a, _)| a.clone()).collect();
            real.extend(complexes.iter().map(|(a, _)| a.clone()));
            real.extend(complexes.iter().map(|(_, b)| b.neg()));
            let mut imaginary: Vector = reals.iter().map(|(_, b)| b.clone()).collect();
            imaginary.extend(complexes.iter().map(|(_, b)| b.clone()));
            imaginary.extend(complexes.iter().map(|(a, _)| a.clone()));
            rows.push(real);
            rows.push(imaginary);
        }
        let width: usize = n + 1 + 2 * nh;
        let w: Vec<FieldMatrix> = if rows.is_empty() {
            (0..width)
                .map(|j| FieldMatrix::column(&unit_vector(width, j)))
                .collect()
        } else {
            FieldMatrix::from_rows(&rows, width)?.nullspace()?
        };
        let Some(found) = nullspace_slice(&w, n)? else {
            return Ok(None);
        };
        let removed = |origin: bool, c: &Vector, e: &Vector| -> PolyResult<RationalFunction> {
            let start: RationalFunction = if origin { family.e0.clone() } else { zero() };
            let total: RationalFunction = combine(&start, &family.es, c)?;
            let mut y: RationalFunction = zero();
            for (j, (ha, hd)) in hs.iter().enumerate() {
                let coefficient: RationalFunction = e[j].add(&i_rf.mul(&e[nh + j])?)?;
                if !coefficient.is_zero() {
                    y = y.add(&coefficient.mul(&quotient(ha, hd)?)?)?;
                }
            }
            let (yr, yi) = split_i(&y)?;
            let q0: RationalFunction = yr.mul(&tt)?.add(&yi)?.div(&h2.as_element()?.pow(m)?)?;
            total.sub(&derivation_element(&q0, de, false)?)
        };
        let e0: RationalFunction = removed(true, &found.point_c, &found.point_d)?;
        let es: Vec<RationalFunction> = found
            .basis_c
            .iter()
            .zip(&found.basis_d)
            .map(|(bc, bd)| removed(false, bc, bd))
            .collect::<PolyResult<_>>()?;
        family = Family { e0, es };
        outer = outer.compose(&CAffine::new(n, found.point_c, found.basis_c))?;
    }

    // the polynomial part (IntegrateHypertangentPolynomial): p == Dq + r1*t + r0, where
    // c == r1/(2*eta) must be a constant (the coefficient of log(t**2 + 1)); r0 is
    // handed down
    let mut parts: Vec<TowerPoly> = Vec::new();
    let mut cs: Vec<RationalFunction> = Vec::new();
    for e in family.elements() {
        let r: TowerPoly = polynomial_reduce(&TowerPoly::from_element_strict(e, &t)?, de)?.1;
        cs.push(r.nth(1).div(&eta.mul(&rf_int(2))?)?);
        parts.push(r);
    }
    let count: usize = family.es.len();
    let solutions: Option<CAffine> = below(de, |de| {
        let derivatives: Vec<RationalFunction> = cs
            .iter()
            .map(|c| derivation_element(c, de, false))
            .collect::<PolyResult<_>>()?;
        constant_solutions(&[derivatives[1..].to_vec()], &[derivatives[0].neg()], count, de)
    })?;
    let Some(s) = solutions else {
        return Ok(None);
    };
    let reduced: Family = Family::of(parts.iter().map(|r| r.nth(0)).collect()).substitute(&s)?;
    match down(&reduced, de)? {
        None => Ok(None),
        Some(inner) => Ok(Some(outer.compose(&s)?.compose(&inner)?)),
    }
}

/// `L0 + Sum(c_k*Ls[k])` (without `L0` if not `origin`) without its term in `t**j`
/// (`_laurent_combination`).
pub(super) fn laurent_combination(
    l0: &LaurentPolynomial,
    ls: &[LaurentPolynomial],
    c: &Vector,
    origin: bool,
    j: i64,
) -> PolyResult<LaurentPolynomial> {
    let mut coefficients: BTreeMap<i64, RationalFunction> = if origin {
        l0.coefficients.clone()
    } else {
        BTreeMap::new()
    };
    for (ck, l) in c.iter().zip(ls) {
        if ck.is_zero() {
            continue;
        }
        for (i, a) in &l.coefficients {
            let value: RationalFunction = coefficients.get(i).cloned().unwrap_or_else(zero).add(&ck.mul(a)?)?;
            coefficients.insert(*i, value);
        }
    }
    coefficients.remove(&j);
    Ok(LaurentPolynomial::new(coefficients, &l0.gen))
}

// ---------------------------------------------------------------------
// the integration over a tower with monomials which are not labeled

/// Whether a monomial of the tower is not labeled `exp`, `log`, `tan` or `atan` in
/// `DE.exts` (a tower given by hand, with nonelementary monomials such as `erf` or
/// `Ei`) (`has_unlabeled_monomials`).
pub fn has_unlabeled_monomials(de: &DifferentialExtension) -> bool {
    (1..de.T.len()).any(|i| !labeled(de, i))
}

/// The integral of `DE.fa/DE.fd` over the tower `DE`, `(ans, i)` as
/// [`super::risch::risch_integrate_separate`]: `ans` elementary and `i` a
/// `NonElementaryIntegral` (proved) or `0`.
///
/// The integration algorithm of Bronstein's Chapter 5, level by level, where the
/// remainder in `k` handed down past a primitive or hyperexponential monomial `t` which
/// is not labeled is the one `f - c*Dt` (or `f - c*Dt/t`) with the constant `c` of
/// [`elementary_space`] (see the module documentation): `c == 0` is tried first, the
/// space of the `c` only when the remainder is not elementary for it. `f` is the
/// integrand as given (the answer `Integral(f)` when nothing is integrated).
///
/// `NotImplementedError` for the monomials which are not labeled and neither primitive
/// nor hyperexponential, when the remainder has no elementary integral with `c == 0`
/// (`integrate_unlabeled`).
pub fn integrate_unlabeled(f: &Basic, de: &mut DifferentialExtension, conds: &str) -> PolyResult<(Basic, Basic)> {
    let (fa, fd) = (de.fa.clone(), de.fd.clone());
    let (ans, i) = integrate(&fa, &fd, de, conds)?;
    let result: Basic = de.restore_hyperbolic(&de.restore_sincos(&subs_seq(&ans, &de.backsubs)?, true)?, true)?;
    if !is_integral(&i) {
        return Ok((result, Basic::zero()));
    }
    if result == Basic::zero() {
        let rest: Basic = non_elementary_integral(f, &de.x)?;
        return Ok((result, rest));
    }
    let function: Basic = de.restore_hyperbolic(
        &de.restore_sincos(&subs_seq(&i.args()[0], &de.backsubs)?, false)?,
        false,
    )?;
    Ok((result, non_elementary_integral(&function, &i.args()[1])?))
}

fn is_integral(i: &Basic) -> bool {
    matches!(i.head(), Head::NonElementaryIntegral)
}

/// `(ans, i)` for `fa/fd` over the field of the current level (`_integrate`).
pub(super) fn integrate(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &mut DifferentialExtension,
    conds: &str,
) -> PolyResult<(Basic, Basic)> {
    crate::timeout::check()?;
    let case: Case = de.case;
    let gen: [Basic; 1] = [de.t.clone()];
    if case != Case::Base && !fa.has(&gen) && !fd.has(&gen) {
        return hand_down(&quotient(fa, fd)?, de, conds);
    }
    let (fa, fd) = fa.cancel(fd)?;
    let (ans, i, b): (Basic, Basic, bool) = match case {
        Case::Base => {
            let ans: Basic = ratint_pair(&fa.as_expr()?, &fd.as_expr()?, &de.x)?;
            return Ok((ans, Basic::zero()));
        }
        Case::Exp => integrate_hyperexponential(&fa, &fd, de, conds)?,
        Case::Primitive => integrate_primitive(&fa, &fd, de)?,
        Case::Tan => integrate_hypertangent(&fa, &fd, de)?,
        _ => {
            return Err(PolyError::NotImplemented(
                "Only exponential, logarithmic, hypertangent and primitive extensions are currently supported."
                    .to_string(),
            ))
        }
    };
    if !b {
        // a proof over k(t) whatever k is (Bronstein, Sections 5.6, 5.8, 5.9, 5.10: no
        // step assumes that k is elementary)
        return Ok((ans, i));
    }
    let (lower, rest) = hand_down(&element(&i)?, de, conds)?;
    Ok((add(&[ans, lower])?, rest))
}

/// `(ans, i)` for `g` in `k` over `k(t)`, `t` the monomial of the current level
/// (`_hand_down`).
fn hand_down(g: &RationalFunction, de: &mut DifferentialExtension, conds: &str) -> PolyResult<(Basic, Basic)> {
    let is_labeled: bool = labeled(de, current_index(de));
    let along: Option<RationalFunction> = direction(de)?;
    let first: PolyResult<(Basic, Basic)> = below(de, |de| {
        let (ga, gd) = frac_in(g, &de.t, true)?;
        integrate(&ga, &gd, de, conds)
    });
    match &first {
        Err(e) if !unsupported_constant(e) => return first,
        Ok((_, i)) if !is_integral(i) => return first,
        // the derivative of t is a logarithmic derivative or a derivative in k: g has
        // an elementary integral over k(t) iff it has one over k
        _ if is_labeled => return first,
        _ => {}
    }
    let Some(along) = along else {
        first?;
        return Err(PolyError::NotImplemented(format!(
            "Deciding the integral of {} over the monomial {}, which is neither labeled nor primitive nor \
             hyperexponential (D{} == {}), is not implemented.",
            g.as_expr()?,
            de.t,
            de.t,
            de.d.as_expr()?
        )));
    };
    let Some(s) = below(de, |de| elementary_space(g, std::slice::from_ref(&along), de))? else {
        // no constant c makes g - c*direction elementary over k: by Liouville's theorem
        // (module documentation) g has no elementary integral over k(t)
        return match first {
            Err(_) => Ok((Basic::zero(), non_elementary_integral(&g.as_expr()?, &de.x)?)),
            proved => proved,
        };
    };
    if first.is_err() && (s.point[0].is_zero() || s.basis.iter().any(|b| !b[0].is_zero())) {
        // c == 0 is in the space: the refusal stands
        return first;
    }
    let c: &RationalFunction = &s.point[0];
    let term: Basic = mul(&[c.as_expr()?, direction_integral(de)?])?;
    let remainder: RationalFunction = g.sub(&c.mul(&along)?)?;
    let (lower, rest) = below(de, |de| {
        let (ga, gd) = frac_in(&remainder, &de.t, true)?;
        integrate(&ga, &gd, de, conds)
    })?;
    if is_integral(&rest) {
        return Err(PolyError::NotImplemented(format!(
            "The integration of {} over {} found no elementary integral for the constant {} of its parametric problem.",
            g.as_expr()?,
            de.t,
            c.as_expr()?
        )));
    }
    Ok((add(&[term, lower])?, rest))
}

#[cfg(test)]
mod tests {
    use super::super::risch::Extension;
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    fn poly(e: &str, t: &str) -> TowerPoly {
        TowerPoly::from_expr(&parse(e), &parse(t)).unwrap()
    }

    #[test]
    fn projections() {
        let s: CAffine = CAffine::new(2, vec![rf_int(1), rf_int(2)], vec![vec![rf_int(2), rf_int(1)]]);
        assert_eq!(s.project(1).to_string(), "CAffine(point=[1], basis=[[2]])");
    }

    #[test]
    fn the_constant_of_a_gaussian() {
        let mut de: DifferentialExtension = DifferentialExtension::manual(
            vec![poly("1", "x"), poly("-2*x*t", "t")],
            vec![Some(Extension::Exp)],
            vec![Some(parse("-x**2"))],
            None,
            None,
            None,
        );
        let r = |e: &str| element(&parse(e)).unwrap();
        let s: Option<CAffine> = elementary_space(&r("x**2*t"), &[r("t")], &mut de).unwrap();
        assert_eq!(s.unwrap().point, vec![r("1/2")]);
        assert_eq!(elementary_space(&r("t/x"), &[r("t")], &mut de).unwrap(), None);
    }

    #[test]
    fn an_error_function_as_a_monomial() {
        // t1 == exp(-x**2) and t2 == sqrt(pi)*erf(x)/2 (Dt2 == t1), not labeled
        let mut de: DifferentialExtension = DifferentialExtension::manual(
            vec![poly("1", "x"), poly("-2*x*t1", "t1"), poly("t1", "t2")],
            vec![Some(Extension::Exp), None],
            vec![Some(parse("-x**2")), None],
            None,
            Some(poly("x*t2", "t2")),
            None,
        );
        let (ans, rest) = integrate_unlabeled(&parse("x*t2"), &mut de, "piecewise").unwrap();
        assert_eq!(ans, parse("t1*x/4 + t2*x**2/2 - t2/4"));
        assert_eq!(rest, Basic::zero());
    }

    /// The types of the monomials `t1` and `t2` (not labeled), their derivatives and the
    /// argument of `t1`.
    type Given = (Extension, &'static str, &'static str, &'static str);

    const ERF: Given = (Extension::Exp, "-2*x*t1", "t1", "-x**2");
    const EI: Given = (Extension::Exp, "t1", "t1/x", "x");
    const LI: Given = (Extension::Log, "1/x", "1/t1", "x");
    const SI: Given = (Extension::Tan, "(1 + t1**2)/2", "2*t1/(x*(1 + t1**2))", "x/2");
    const TAN: Given = (Extension::Exp, "t1", "t1/x*(1 + t2**2)", "x");
    const EXP: Given = (Extension::Exp, "2*x*t1", "t1*t2", "x**2");

    // (the answers of the Python for `integrals/risch/tests/test_round29_R2.py`)
    #[test]
    fn integrals_over_unlabeled_monomials() {
        let mut wrong: Vec<String> = Vec::new();
        for ((ext, d1, d2, arg), f, answer, rest) in [
            (ERF, "t2*x", "t1*x/4 + t2*x**2/2 - t2/4", "0"),
            (ERF, "t1*x**2", "-t1*x/2 + t2/2", "0"),
            (ERF, "t1", "t2", "0"),
            (ERF, "t2*x**3", "t1*(2*x**3 + 3*x)/16 + t2*x**4/4 - 3*t2/16", "0"),
            (ERF, "t2", "t1/2 + t2*x", "0"),
            (ERF, "t1*t2", "t2**2/2", "0"),
            (ERF, "t1/x", "0", "Integral(t1/x, x)"),
            (ERF, "t2/x**2", "-t2/x", "Integral(t1/x, x)"),
            (ERF, "t2**2", "t1*t2 + t2**2*x", "Integral(-t1**2, x)"),
            (EI, "t1/x", "t2", "0"),
            (EI, "t1/x**2", "-t1/x + t2", "0"),
            (EI, "t2", "-t1 + t2*x", "0"),
            (EI, "t1**2/x", "0", "Integral(t1**2/x, x)"),
            (LI, "1/t1", "t2", "0"),
            (LI, "t1**(-2)", "t2 - x/t1", "0"),
            (LI, "t2/x", "t1*t2 - x", "0"),
            (LI, "t2", "t2*x", "Integral(-x/t1, x)"),
            (SI, "2*t1/(x*(t1**2 + 1))", "t2", "0"),
            (SI, "t2", "t2*x + 2/(t1**2 + 1)", "0"),
            (SI, "t2*x", "t2*x**2/2 - x/2 + (-t1 + x)/(t1**2 + 1)", "0"),
            (
                SI,
                "2*t1/(x*(t1**2 + 1)) + (1 - t1**2)/(t1**2 + 1)",
                "2*t1/(t1**2 + 1) + t2",
                "0",
            ),
            (
                SI,
                "2*t1/(x**2*(t1**2 + 1))",
                "0",
                "Integral(2*t1/(x**2*(t1**2 + 1)), x)",
            ),
            (
                SI,
                "(1 - t1**2)/(x*(t1**2 + 1))",
                "0",
                "Integral((1 - t1**2)/(x*(t1**2 + 1)), x)",
            ),
            (TAN, "t1/x", "atan(t2)", "0"),
            (TAN, "t1*t2**2/x", "t2 - atan(t2)", "0"),
            (EXP, "t1 + 1", "x + log(t2)", "0"),
            (EXP, "t1*t2", "t2", "0"),
            (EXP, "t1**2*x", "t1**2/4", "0"),
            (EXP, "t1/x", "0", "Integral(t1/x, x)"),
        ] {
            let (fa, fd) = frac_in(&element(&parse(f)).unwrap(), &parse("t2"), true).unwrap();
            let mut de: DifferentialExtension = DifferentialExtension::manual(
                vec![poly("1", "x"), poly(d1, "t1"), poly(d2, "t2")],
                vec![Some(ext), None],
                vec![Some(parse(arg)), None],
                None,
                Some(fa),
                Some(fd),
            );
            let found = integrate_unlabeled(&parse(f), &mut de, "piecewise");
            let text: String = found.map_or_else(|e| format!("{:?}", e), |(a, i)| format!("({}, {})", a, i));
            if text != format!("({}, {})", answer, rest) {
                wrong.push(format!("{} {}: {}", d2, f, text));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
