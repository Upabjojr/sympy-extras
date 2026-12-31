//! Port of `sympy_extras/integrals/risch/logarithmic_integrals.py`.
//!
//! Integration in finite terms with logarithmic integrals: antiderivatives
//! `elementary + Sum(c_i*Ei(u_i))`, or a proof that there is none (Cherry's
//! decision procedure, with the parametric integration of
//! `parametric`).
//!
//! # The theorem
//!
//! Let `F = C(x, t_1, ..., t_n)` be a transcendental elementary extension of
//! `C(x)` (each `t_i` a logarithm `Dt_i == Da_i/a_i` or an exponential
//! `Dt_i == Da_i*t_i` over the field below it) with no new constant, and
//! `f` in `F`.  By the theorem of Singer, Saunders and Caviness [SSC]
//! (the logarithmic integrals) and Cherry [Cherry86], `f` has an
//! antiderivative in an extension of `F` by elementary functions and
//! logarithmic integrals `li(w) == Ei(log(w))` if and only if:
//!
//! ```text
//! f == Dv + Sum(c_i*Du_i/u_i) + Sum(d_i*Dw_i/z_i),   Dz_i == Dw_i/w_i,
//! ```
//!
//! with `v`, `u_i`, `w_i`, `z_i` in `F` (the constants extended by
//! algebraic numbers) and constants `c_i`, `d_i`: the last terms are the
//! derivatives of `d_i*exp(-b_i)*Ei(z_i)` when `w_i == exp(z_i - b_i)`.
//! By the structure theorem of Risch (Bronstein, Theorem 9.3.1), `z_i ==
//! b_i + Sum(r_k*g_k)` with rational `r_k`, a constant `b_i` and `g_k`
//! the logarithms `t_k` and the arguments `a_k` of the exponentials of
//! the tower.  Once the finitely many possible `z_i` are known, the
//! `d_i` are the unknowns of a parametric elementary integration problem,
//! which `elementary_space` decides; the `z_i` are found
//! level by level, along the steps of the integration algorithm
//! (`_li_space` follows `elementary_space` step by
//! step and adds the candidates of each level to the family of integrands):
//!
//! - **A logarithm** `t` over `k` (`Dt == Da/a`).  A term whose `z`
//!   involves `t`, `z == R*(t - alpha)`, is a simple fraction in `t`
//!   with the residue `d*W` at its root, `W == exp(z)` up to a constant,
//!   an element of `k`; the simple part of the integrand (after Hermite
//!   reduction) has the residues `rho(alpha) == c(alpha) + Sum(d_R*W**R)`
//!   at the roots of its denominator.  The roots of an irreducible factor
//!   `p` (degree `m`) of that denominator are then `alpha == sigma/m +
//!   gamma` with `p(t + sigma/m)` of constant coefficients (its roots
//!   `gamma`) and `sigma/m` in the span of the `g_k` of `k` and the
//!   constants (the structure theorem, `_structure_solve`); the `R` with
//!   `exp(R*(t - sigma/m))` in `k` are the multiples of a least rational
//!   `r0` (from the factorizations of the arguments of the logarithms:
//!   `exp(log(x**2)/2) == x`), and the multiples which can occur are
//!   bounded by the degrees of the residues in a generator on which
//!   `W1 == exp(r0*(t - sigma/m))` depends (the valuations of
//!   `c + Sum(d_r*W1**r)` at the zeros and the poles of `W1`).  The
//!   terms over the conjugate roots `gamma` are summed by traces, as in
//!   the Rothstein--Trager resultant: `Sum(gamma**j/(s - gamma)) ==
//!   (s**j*P'(s) rem P(s))/P(s)`.  This step is complete over any `k`.
//! - **An exponential** `t == exp(a)` over `k`.  A term whose `W`
//!   involves `t`, `W == t**j*prod(t_k**q_k)`, `z == u + b` with `u ==
//!   j*a + Sum(q_k*a_k)`, lies in `k*t**j` and enters the Risch
//!   differential equation of the coefficient of `t**j`.  When `a` and
//!   the arguments of all the exponentials below are rational functions of
//!   `x` and the field below has no logarithm, `u` is a rational function
//!   and the equation splits along the monomials `prod(t_k**q_k)` (the
//!   derivation keeps the normal parts and the Laurent coefficients apart):
//!   over `C(x)`, `Dy + Du*y == c - Sum(d_b*Du/(u + b))` has no solution
//!   when `u + b` vanishes where `c` has no pole (a simple pole which
//!   `Dy + Du*y` cannot make), so the `b` are the roots of the resultants
//!   `res_x(P, numer(u) + b*denom(u))` over the irreducible factors `P`
//!   of the denominator of `c`, and `-u(oo)` when `u + b` has no finite
//!   zero (`Ei(1/x)`): complete.  The residues at the normal poles are those
//!   of the elementary integrals (the terms of the logarithmic integrals are
//!   in the Laurent part), a proof over any `k`.  In the other towers (an
//!   exponential over a logarithm or over an exponential of an exponential,
//!   `exp(exp(x))`) the same resultants, those of the whole coefficients
//!   and the term `b == 0` (a zero of `u` on a special polynomial, as
//!   `Ei(exp(x))` has) are tried, and a failure in the Laurent part is no
//!   proof.
//! - **The base field** `C(x)`: every rational function has an elementary
//!   integral.
//!
//! Every antiderivative returned is checked by differentiation
//! (`is_antiderivative`); the
//! verdict "none" is given only when every level visited is one of the
//! complete cases above.  The pairs `Ei(I*u)`, `Ei(-I*u)` are written as
//! `Si(u)` and `Ci(u)`, the pairs `Ei(u)`, `Ei(-u)` as `Shi(u)` and
//! `Chi(u)`, and `Ei(log(w))` as `li(w)` (the same derivatives).
//!
//! # Behaviour decisions
//!
//! - Integrands with real coefficients whose antiderivative needs `Ei` of
//!   complex arguments, such as `exp(x)/(x**2 + 1)`, get that answer (a
//!   sum of complex conjugates, real on the real line):
//!   `I*exp(-I)*Ei(x + I)/2 - I*exp(I)*Ei(x - I)/2`.  `Ei` of complex
//!   arguments is a special function of the class; refusing it would make
//!   the class depend on the field of the constants.
//! - `Ei(z)` is used rather than `li(exp(z))`: `Ei(2*log(x))` is an
//!   antiderivative of `x/log(x)` for every complex `x`, where
//!   `li(x**2)` is one only where `log(x**2) == 2*log(x)`.  `Ei(log(w))` is written
//!   `li(w)` (`D(li(w)) == Dw/log(w)` exactly).
//! - Integrands with parameters are integrated for generic values (the
//!   parameters are transcendental constants of the field), and the isolated
//!   values where the answer is undefined while the integrand is not get
//!   `Piecewise` cases, the integrand integrated again there
//!   ([`crate::special_values::with_special_values`]): `exp(a*x)/x`
//!   gives `Piecewise((Ei(a*x), Ne(a, 0)), (log(x), True))`.  The verdict
//!   "none" is given only without parameters: `exp(a*x)/log(x)` has no
//!   antiderivative for `a != 0` and `li(x)` at `a == 0`, and the values
//!   where one appears are not looked for ("undecided").
//! - Trigonometric integrands are rewritten through complex exponentials
//!   (the tower of `exp(I*x)`), the hyperbolic ones through real ones;
//!   tangents and arc-tangents as monomials, algebraic functions and
//!   monomials which are not labeled are refused (`'undecided'`).
//!
//! This module is original code (no part of it is ported from SymPy).
//!
//! # References
//!
//! - [SSC] M. F. Singer, B. D. Saunders, B. F. Caviness, "An extension of
//!   Liouville's theorem on integration in finite terms", SIAM J. Comput.
//!   14 (1985) 966--990.
//! - [Cherry86] G. W. Cherry, "Integration in finite terms with special
//!   functions: the logarithmic integral", SIAM J. Comput. 15 (1986) 1--21.
//! - [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
//!   Functions*, 2nd edition, Springer, 2005: Chapter 5, Section 7.1 and
//!   Section 9.3 (the structure theorems).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet};

use super::super::manualintegrate::f1;
use super::logderivative::{field_constants, field_factors, integer_of, irreducible_factors, trace};
use super::parametric::{
    constant_solutions, current_index, direction, elementary_space, exponential_eta, integrate, laurent_combination,
    limited_space, nullspace_slice, CAffine, Family, Vector,
};
use super::polymatrix::FieldMatrix;
use super::prde::{log_generators, param_risch_de, parts_of, structure_solve, structure_tower, Fraction2, Kind};
use super::rde::below;
use super::risch::{
    add, as_poly_1t, derivation, derivation_element, exp, frac_in, hermite_reduce, int, integer_lcm, is_fn, mul, pw,
    quotient, subs_seq, unique_dummy, unsupported_constant, Case, DifferentialExtension, Extension, LaurentPolynomial,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::{Basic, Function};
use crate::core::expr::{factors_of, terms_of};
use crate::core::function::expand_default as expand;
use crate::core::printing::could_extract_minus_sign;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, numer, rat_from_int, rat_from_parts, Int, Rat};
use crate::orderedmap::OrderedMap;

type R = PolyResult<Basic>;

fn zero() -> RationalFunction {
    RationalFunction::zero()
}

fn one() -> RationalFunction {
    RationalFunction::one()
}

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

fn neg(e: &Basic) -> R {
    mul(&[int(-1), e.clone()])
}

fn ei(e: &Basic) -> R {
    f1(Function::Ei, e)
}

/// A `RuntimeError` in Python.
fn inconsistent(message: String) -> PolyError {
    PolyError::Arithmetic(message)
}

fn not_implemented(message: String) -> PolyError {
    PolyError::NotImplemented(message)
}

/// The exponent as a machine integer.
fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value(format!("the exponent {} is too large", n)))
}

/// The verdicts of [`li_integrate`] (`Verdict`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Found,
    None,
    Undecided,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Found => "found",
            Verdict::None => "none",
            Verdict::Undecided => "undecided",
        }
    }
}

/// The result of [`li_integrate`]: `antiderivative` (elementary functions and `Ei`, `li`,
/// `Si`, `Ci`, `Shi`, `Chi`) when the verdict is `Found`; `None` when it is proved that there
/// is no such antiderivative (`reason` names the theorem); `Undecided` otherwise
/// (`LiIntegral`).
#[derive(Clone, Debug, PartialEq)]
pub struct LiIntegral {
    pub antiderivative: Option<Basic>,
    pub verdict: Verdict,
    pub reason: String,
}

/// A sum `Sum(gamma**power*Dw_gamma/z_gamma)` of terms of the theorem over the roots
/// `gamma` of the polynomial `polynomial` in `variable` (constant coefficients) as an
/// element of the tower, with `body` the integral of `Dw_gamma/z_gamma` (in the symbols of
/// the tower); the candidates of one `family` share the polynomial and the body (the
/// integral of a combination is one sum over the roots) (`_Candidate`).
struct Candidate {
    element: RationalFunction,
    polynomial: Basic,
    variable: Basic,
    body: Basic,
    power: i64,
    family: usize,
}

/// The candidates found along the recursion, and whether every level visited is one where
/// they are proved to be all (the verdict `None` needs it) (`_Collector`).
struct Collector {
    candidates: Vec<Candidate>,
    complete: bool,
    notes: Vec<String>,
    families: usize,
}

impl Collector {
    fn new() -> Collector {
        Collector {
            candidates: Vec::new(),
            complete: true,
            notes: Vec::new(),
            families: 0,
        }
    }

    /// A new family number (`_Collector.family`).
    fn family(&mut self) -> usize {
        self.families += 1;
        self.families
    }

    /// `_Collector.incomplete`.
    fn incomplete(&mut self, why: String) {
        self.complete = false;
        if !self.notes.contains(&why) {
            self.notes.push(why);
        }
    }
}

// ---------------------------------------------------------------------
// the tower

/// The argument `a_i` of the monomial `DE.T[i]` (`exp(a_i)` or `log(a_i)`) as an element
/// (`_extarg`).
fn extarg(de: &DifferentialExtension, i: usize) -> PolyResult<RationalFunction> {
    match i.checked_sub(1).and_then(|k| de.extargs.get(k)) {
        Some(Some(argument)) => RationalFunction::from_expr(argument),
        _ => Err(not_implemented(format!(
            "the monomial {} has no argument in the tower",
            de.T[i]
        ))),
    }
}

/// `Exp` or `Log` for a labeled exponential or logarithm with its argument, `None` for the
/// other monomials (`_kind`).
fn kind(de: &DifferentialExtension, i: usize) -> Option<Extension> {
    let k: usize = i.checked_sub(1)?;
    de.extargs.get(k)?.as_ref()?;
    match (de.exts.get(k)?.as_ref()?, de.cases[i]) {
        (Extension::Exp, Case::Exp) => Some(Extension::Exp),
        (Extension::Log, Case::Primitive) => Some(Extension::Log),
        _ => None,
    }
}

/// Whether the candidates of the exponential `DE.T[index]` are proved to be all: its
/// argument and those of all the monomials below, all exponentials, are rational functions
/// of `x` (module documentation) (`_exponential_level_complete`).
fn exponential_level_complete(de: &DifferentialExtension, index: usize) -> PolyResult<bool> {
    for i in 1..=index {
        if kind(de, i) != Some(Extension::Exp) || extarg(de, i)?.has(&de.T[1..]) {
            return Ok(false);
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------
// the recursion: elementary_space with the candidates of each level

/// The constants `u` for which `F.e0 + Sum(u_k*F.es[k])` has an integral elementary over the
/// field of the current level with the candidates of [`Collector`] (those of this level and
/// below are added along the way and projected out); `None` when there is none. The steps
/// are those of [`elementary_space`] (`_li_space`).
fn li_space(
    family: Family,
    de: &mut DifferentialExtension,
    out: &mut Collector,
    extend: bool,
) -> PolyResult<Option<CAffine>> {
    crate::timeout::check()?;
    let n: usize = family.es.len();
    let case: Case = de.case;
    if case == Case::Base {
        return Ok(Some(CAffine::full(n)));
    }
    let index: usize = current_index(de);
    let Some(kind) = kind(de, index) else {
        return Err(not_implemented(format!(
            "the monomial {} (D{} == {}) is neither a labeled exponential nor a labeled logarithm",
            de.t,
            de.t,
            de.d.as_expr()?
        )));
    };
    let t: Basic = de.t.clone();
    if !family.elements().iter().any(|e| e.has(std::slice::from_ref(&t))) {
        return li_down(&family, de, out);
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

    // 2. the residues at the normal poles, with the terms of the logarithmic integrals of
    // this level when t is a logarithm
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
        if extend && kind == Extension::Log {
            let new: Vec<RationalFunction> = log_candidates(&rho, &d, de, out)?;
            if !new.is_empty() {
                let mut es: Vec<RationalFunction> = family.es;
                es.extend(new.iter().map(RationalFunction::neg));
                let found: Option<CAffine> = li_space(Family { e0: family.e0, es }, de, out, false)?;
                return Ok(found.map(|s| s.project(n)));
            }
        }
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
            // a residue which is not a constant plus the residues of the candidates
            // (Bronstein, Theorem 5.6.1; the module documentation)
            return Ok(None);
        };
        if case == Case::Exp {
            let eta: RationalFunction = exponential_eta(de)?;
            for (r, rh) in rest.iter_mut().zip(&rho) {
                *r = r.sub(&eta.mul(&trace(rh, &d)?)?)?;
            }
        }
        let found: Family = Family::of(rest).substitute(&s)?;
        outer = s;
        found
    } else {
        Family::of(rest)
    };

    // 3. the polynomial part
    let found: Option<CAffine> = if case == Case::Primitive {
        li_primitive_polynomial(&family, de, out)?
    } else {
        li_hyperexponential_polynomial(&family, de, out)?
    };
    match found {
        None => Ok(None),
        Some(found) => Ok(Some(outer.compose(&found)?)),
    }
}

/// The family in `k` (no `t`), recursively over `k` (`_li_down`).
fn li_down(family: &Family, de: &mut DifferentialExtension, out: &mut Collector) -> PolyResult<Option<CAffine>> {
    let mut es: Vec<RationalFunction> = family.es.clone();
    es.extend(direction(de)?);
    let e0: RationalFunction = family.e0.clone();
    let found: Option<CAffine> = below(de, |de| li_space(Family { e0, es }, de, out, true))?;
    Ok(found.map(|s| s.project(family.es.len())))
}

/// The polynomial part over a logarithm (Section 5.8): `a_m == Dv + e*Dt` from the top
/// degree down by parametric limited integration (the terms of the logarithmic integrals
/// do not enter it: those of this level are proper fractions, those below are in `k`),
/// then `t**0` (`_li_primitive_polynomial`).
fn li_primitive_polynomial(
    family: &Family,
    de: &mut DifferentialExtension,
    out: &mut Collector,
) -> PolyResult<Option<CAffine>> {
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
        let mut ws: Vec<RationalFunction> = vec![dt.clone()];
        ws.extend(ps.iter().map(|p| p.nth(m).neg()));
        let Some(found) = below(de, |de| limited_space(&a0, &ws, de))? else {
            return Ok(None);
        };
        let step: CAffine = CAffine::new(
            ps.len(),
            found.point_c[1..].to_vec(),
            found.basis_c.iter().map(|b| b[1..].to_vec()).collect(),
        );
        outer = outer.compose(&step)?;
        // P0 + Sum(c_k*Ps[k]) (without P0 if not origin) minus D(c_0*t**(m + 1)/(m + 1) +
        // v*t**m) (_reduced_polynomial)
        let reduced = |origin: bool, c: &Vector, v: &RationalFunction| -> PolyResult<TowerPoly> {
            let mut total: TowerPoly = if origin { p0.clone() } else { TowerPoly::zero(&t) };
            for (ck, p) in c[1..].iter().zip(&ps) {
                if !ck.is_zero() {
                    total = total.add(&p.mul_ground(ck))?;
                }
            }
            let q: RationalFunction = c[0]
                .mul(&tt.pow(m + 1)?)?
                .div(&rf_int(m + 1))?
                .add(&v.mul(&tt.pow(m)?)?)?;
            total.sub(&TowerPoly::from_element_strict(
                &derivation_element(&q, de, false)?,
                &t,
            )?)
        };
        let new_p0: TowerPoly = reduced(true, &found.point_c, &found.point_v)?;
        let new_ps: Vec<TowerPoly> = found
            .basis_c
            .iter()
            .zip(&found.basis_v)
            .map(|(bc, bv)| reduced(false, bc, bv))
            .collect::<PolyResult<_>>()?;
        p0 = new_p0;
        ps = new_ps;
        if p0.degree(None) >= m || ps.iter().any(|p| p.degree(None) >= m) {
            return Err(inconsistent(
                "the parametric integration of a primitive polynomial did not lower its degree".to_string(),
            ));
        }
    }
    let constant: Family = Family {
        e0: p0.nth(0),
        es: ps.iter().map(|p| p.nth(0)).collect(),
    };
    match li_down(&constant, de, out)? {
        None => Ok(None),
        Some(inner) => Ok(Some(outer.compose(&inner)?)),
    }
}

/// The Laurent polynomial part over an exponential (Section 5.9): `a_j == Dv + j*eta*v` for
/// `j != 0` by the parametric Risch differential equation, with the terms of the
/// logarithmic integrals of this level of degree `j` as more unknowns, then `t**0`
/// (`_li_hyperexponential_polynomial`).
fn li_hyperexponential_polynomial(
    family: &Family,
    de: &mut DifferentialExtension,
    out: &mut Collector,
) -> PolyResult<Option<CAffine>> {
    let t: Basic = de.t.clone();
    let n: usize = family.es.len();
    let eta: RationalFunction = exponential_eta(de)?;
    let mut l0: LaurentPolynomial = as_poly_1t(&family.e0, &t)?;
    let mut ls: Vec<LaurentPolynomial> = family.es.iter().map(|e| as_poly_1t(e, &t)).collect::<PolyResult<_>>()?;
    let degrees: BTreeSet<i64> = std::iter::once(&l0)
        .chain(&ls)
        .flat_map(|l| l.coefficients.keys().copied())
        .filter(|j| *j != 0)
        .collect();
    let index: usize = current_index(de);
    if !degrees.is_empty() && !exponential_level_complete(de, index)? {
        // (the residues at the normal poles were decided: the terms of the logarithmic
        // integrals are in the Laurent part)
        out.incomplete(format!(
            "the exponential {} is not over C(x) through exponentials of rational functions only",
            de.Tfuncs[index - 1].apply(&de.x)?
        ));
    }
    for j in &degrees {
        let coefficients: Vec<RationalFunction> = std::iter::once(&l0).chain(&ls).map(|l| l.nth(*j)).collect();
        for g in exponential_candidates(&coefficients, *j, de, out)? {
            ls.push(LaurentPolynomial::new(BTreeMap::from([(*j, g.neg())]), &t));
        }
    }
    let mut outer: CAffine = CAffine::full(ls.len());
    for j in degrees {
        crate::timeout::check()?;
        let found = below(de, |de| {
            let (ja, jd) = frac_in(&eta.mul(&rf_int(j))?, &de.t, true)?;
            let g: Vec<Fraction2> = std::iter::once(&l0)
                .chain(&ls)
                .map(|l| frac_in(&l.nth(j), &de.t, true))
                .collect::<PolyResult<_>>()?;
            let c: FieldMatrix = param_risch_de(&ja, &jd, &g, de)?.1;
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
    match li_down(&constant, de, out)? {
        None => Ok(None),
        Some(inner) => Ok(Some(outer.compose(&inner)?.project(n))),
    }
}

// ---------------------------------------------------------------------
// the candidates over a logarithm

/// The terms `W*Z*(s**j*P'(s) rem P(s))/P(s)` of the logarithm `t` of the current level
/// (module documentation), for the residues `rho` (one for each member of the family,
/// modulo the squarefree `d`): recorded in `out` and returned (`_log_candidates`).
fn log_candidates(
    rho: &[TowerPoly],
    d: &TowerPoly,
    de: &mut DifferentialExtension,
    out: &mut Collector,
) -> PolyResult<Vec<RationalFunction>> {
    let t: Basic = de.t.clone();
    let index: usize = current_index(de);
    let an: RationalFunction = extarg(de, index)?;
    let below_t: Vec<Basic> = de.T[..index].to_vec();
    let constants: Vec<RationalFunction> = rho.iter().chain([d]).flat_map(|r| r.rep.iter().cloned()).collect();
    let algebraic: Vec<Basic> = field_constants(de, &constants);
    let factors: Vec<(TowerPoly, usize)> = match irreducible_factors(d, de, &algebraic) {
        Ok(factors) => factors,
        Err(error) if unsupported_constant(&error) => {
            out.incomplete(error.to_string());
            return Ok(Vec::new());
        }
        Err(error) => return Err(error),
    };
    let dt: RationalFunction = de.d.as_element()?;
    let tt: RationalFunction = RationalFunction::generator(&t);
    let mut found: Vec<RationalFunction> = Vec::new();
    for (p, _) in factors {
        crate::timeout::check()?;
        let m: i64 = p.degree(None);
        let pieces: Vec<TowerPoly> = rho.iter().map(|r| r.rem(&p)).collect::<PolyResult<_>>()?;
        if !pieces.iter().any(|piece| piece.rep.iter().any(|c| c.has(&below_t))) {
            // constant residues: no logarithmic integral has its pole there
            continue;
        }
        let shift: RationalFunction = p.nth(m - 1).div(&rf_int(-m))?;
        let shifted: TowerPoly = p.compose_shift(&shift);
        if shifted.rep.iter().any(|c| c.has(&de.T)) {
            // the roots do not differ by constants
            continue;
        }
        let Some(radical) = radical(&an, &dt, &shift, de, out)? else {
            continue;
        };
        let Some(y) = below_t.iter().rev().find(|g| radical.w1.has(std::slice::from_ref(*g))) else {
            // (a StopIteration in Python: W1 is not a constant)
            return Err(inconsistent(format!("the radical {} is a constant", radical.w1)));
        };
        let mut bound: i64 = 0;
        for piece in &pieces {
            for c in &piece.compose_shift(&shift).rep {
                if !c.is_zero() {
                    bound = bound.max(c.degree(y)).max(c.denominator()?.degree(y));
                }
            }
        }
        let s: RationalFunction = tt.sub(&shift)?;
        let s_expr: Basic = s.as_expr()?;
        let gamma: Basic = unique_dummy("gamma");
        let polynomial: Basic = TowerPoly::new(shifted.rep.clone(), &gamma).as_expr()?;
        let sp: TowerPoly = TowerPoly::from_element_strict(&s, &t)?;
        for r in -bound..=bound {
            if r == 0 {
                continue;
            }
            crate::timeout::check()?;
            let big_r: Basic = Basic::from_rational(&radical.r0 * rat_from_int(&Int::from(r)));
            let w: RationalFunction = radical.w1.pow(r)?;
            // the constant W*exp(-R*s), the exponentials of the tower in one exp
            // (exp(x)*exp(-x - 1) == exp(-1))
            let mut factors: Vec<Basic> = Vec::new();
            let mut exponents: Vec<Basic> = Vec::new();
            for (base, k, argument) in &radical.powers {
                match argument {
                    None => factors.push(pw(&base.as_expr()?, &int(k * r))?),
                    Some(argument) => exponents.push(mul(&[int(k * r), argument.as_expr()?])?),
                }
            }
            let exponent: Basic = add(&exponents)?;
            factors.push(exp(&add(&[
                exponent,
                mul(&[int(-1), big_r.clone(), s_expr.clone()])?,
            ])?)?);
            let kappa: Basic = mul(&factors)?;
            let body: Basic = mul(&[
                kappa,
                exp(&mul(&[big_r.clone(), gamma.clone()])?)?,
                ei(&mul(&[big_r, add(&[s_expr.clone(), neg(&gamma)?])?])?)?,
            ])?;
            let family: usize = out.family();
            for j in 0..m {
                let numerator: TowerPoly = sp.pow(j as usize).mul(&p.diff(None)?)?.rem(&p)?;
                let element: RationalFunction = w
                    .mul(&radical.z)?
                    .mul(&numerator.as_element()?)?
                    .div(&p.as_element()?)?;
                out.candidates.push(Candidate {
                    element: element.clone(),
                    polynomial: polynomial.clone(),
                    variable: gamma.clone(),
                    body: body.clone(),
                    power: j,
                    family,
                });
                found.push(element);
            }
        }
    }
    Ok(found)
}

/// The factors `base**e` of a product, with the argument `a` of `base == exp(a)` for the
/// exponentials of the tower.
type Bases = Vec<(RationalFunction, Rat, Option<RationalFunction>)>;

/// The answer of [`radical`].
struct Radical {
    r0: Rat,
    w1: RationalFunction,
    z: RationalFunction,
    /// (`_Powers`)
    powers: Vec<(RationalFunction, i64, Option<RationalFunction>)>,
}

/// `(r0, W1, Z, powers)` for the logarithm `t == log(an)` of the current level and the
/// shift `sigma/m` of the roots of a factor: `Z == D(t - shift)`, `r0` the least positive
/// rational with `exp(r0*(t - shift))` in `k` up to a constant and `W1` that element, the
/// product of the `base**k` of `powers` (`(base, k, a)`, with `a` the argument of `base ==
/// exp(a)` for the exponentials of the tower); `None` when there is none (`shift` is not in
/// the span of the logarithms and of the arguments of the exponentials of `k` and the
/// constants, by the structure theorem) (`_radical`).
fn radical(
    an: &RationalFunction,
    dt: &RationalFunction,
    shift: &RationalFunction,
    de: &mut DifferentialExtension,
    out: &mut Collector,
) -> PolyResult<Option<Radical>> {
    below(de, |de| {
        let dshift: RationalFunction = derivation_element(shift, de, false)?;
        let tower = structure_tower(de, &[], true)?;
        if !tower.tans.is_empty() || !tower.atans.is_empty() {
            return Err(not_implemented("tangents and arc-tangents in the tower".to_string()));
        }
        let generators = log_generators(de, &tower)?;
        let Some(us) = structure_solve(&parts_of(&generators, de)?, &dshift, de)? else {
            return Ok(None);
        };
        // exp(R*(t - shift)) == an**R*prod(m_i**(-R*u_i)) up to a constant, m_i the
        // multiplicative terms (arguments of the logarithms, exponentials themselves)
        let mut bases: Bases = Vec::new();
        add_factors(&mut bases, an, &Rat::ONE, de)?;
        for (g, ui) in generators.iter().zip(&us) {
            if ui.is_zero() {
                continue;
            }
            let e: Rat = -ui.clone();
            match g.kind {
                Kind::Exp => {
                    let base: RationalFunction = RationalFunction::generator(&de.T[g.index]);
                    add_base(&mut bases, base, &e, Some(g.additive_element(de)?), de)?;
                }
                Kind::Log => add_factors(&mut bases, &g.multiplicative_element(de)?, &e, de)?,
                Kind::Tan | Kind::Atan => {
                    let name: &str = if matches!(g.kind, Kind::Tan) { "tan" } else { "atan" };
                    return Err(not_implemented(format!(
                        "the generator {} of the structure theorem",
                        name
                    )));
                }
            }
        }
        let (mut denominators, mut numerators): (Int, Int) = (Int::ONE, Int::ZERO);
        for (_, e, _) in &bases {
            if !e.is_zero() {
                denominators = integer_lcm(&denominators, &denom(e));
                numerators = integer_gcd(&numerators, &numer(e));
            }
        }
        if numerators.is_zero() {
            out.incomplete(format!(
                "a logarithm of the tower differs from {} by a constant",
                shift.as_expr()?
            ));
            return Ok(None);
        }
        let r0: Rat = rat_from_parts(denominators, numerators);
        let mut w1: RationalFunction = one();
        let mut powers: Vec<(RationalFunction, i64, Option<RationalFunction>)> = Vec::new();
        for (base, e, argument) in bases {
            let k: Rat = &r0 * e;
            if denom(&k) != Int::ONE {
                return Err(inconsistent(format!("the exponent {} is not an integer", k)));
            }
            let k: i64 = small(&numer(&k))?;
            if k != 0 {
                w1 = w1.mul(&base.pow(k)?)?;
                powers.push((base, k, argument));
            }
        }
        let z: RationalFunction = dt.sub(&dshift)?;
        let expected: RationalFunction = w1.mul(&z)?.mul(&RationalFunction::from_fraction(&r0))?;
        if !derivation_element(&w1, de, false)?.sub(&expected)?.is_zero() {
            // (D(an)/an != Dt: a logarithm of the tower which is not log(an) itself)
            return Err(not_implemented(format!(
                "the logarithm {} of the tower is not log({})",
                de.T[current_index(de) + 1],
                an.as_expr()?
            )));
        }
        Ok(Some(Radical { r0, w1, z, powers }))
    })
}

fn integer_gcd(a: &Int, b: &Int) -> Int {
    use dashu_base::Gcd;
    if a.is_zero() && b.is_zero() {
        return Int::ZERO;
    }
    Int::from(a.gcd(b))
}

/// `base**e` into the product `bases` (a base equal to one there up to a constant factor
/// adds its exponent to it); `argument` the argument of `base == exp(argument)` for an
/// exponential of the tower (`_add_base`).
fn add_base(
    bases: &mut Bases,
    base: RationalFunction,
    e: &Rat,
    argument: Option<RationalFunction>,
    de: &DifferentialExtension,
) -> PolyResult<()> {
    for (b, f, _) in bases.iter_mut() {
        if !base.div(b)?.has(&de.T) {
            *f = &*f + e;
            return Ok(());
        }
    }
    bases.push((base, e.clone(), argument));
    Ok(())
}

/// `a**e` into the product `bases`, through the irreducible factors of `a` (constants left
/// out) (`_add_factors`).
fn add_factors(bases: &mut Bases, a: &RationalFunction, e: &Rat, de: &DifferentialExtension) -> PolyResult<()> {
    for (part, sign) in [(a.numerator()?, 1), (a.denominator()?, -1)] {
        if !part.has(&de.T) {
            continue;
        }
        for (factor, k) in field_factors(&part.as_expr()?)?.1 {
            let p: RationalFunction = RationalFunction::from_expr(&factor)?;
            if p.has(&de.T) {
                let Some(k) = integer_of(&k) else {
                    return Err(inconsistent(format!(
                        "the multiplicity {} of a factor is not an integer",
                        k
                    )));
                };
                add_base(bases, p, &(e * rat_from_int(&(k * Int::from(sign)))), None, de)?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// the candidates over an exponential

/// The coefficients by multidegree in the exponentials.
type Parts<T> = BTreeMap<Vec<i64>, T>;

/// `family` into `families` unless it is there.
fn push_new(families: &mut Vec<TowerPoly>, family: TowerPoly) {
    if !families.contains(&family) {
        families.push(family);
    }
}

/// The coefficients `g` in `k` of the terms `g*t**j` of the logarithmic integrals
/// `exp(-b)*Ei(u + b)` of degree `j` in the exponential `t` of the current level, for the
/// coefficients of `t**j` of the members of the family (module documentation): recorded in
/// `out` (as `g*t**j`) and returned (`_exponential_candidates`).
fn exponential_candidates(
    coefficients: &[RationalFunction],
    j: i64,
    de: &DifferentialExtension,
    out: &mut Collector,
) -> PolyResult<Vec<RationalFunction>> {
    let index: usize = current_index(de);
    let complete: bool = exponential_level_complete(de, index)?;
    let a: RationalFunction = extarg(de, index)?;
    let mut gens: Vec<Basic> = Vec::new();
    let mut args: Vec<RationalFunction> = Vec::new();
    for i in (1..index).filter(|i| kind(de, *i) == Some(Extension::Exp)) {
        gens.push(de.T[i].clone());
        args.push(extarg(de, i)?);
    }
    let mut parts: Parts<Vec<RationalFunction>> = BTreeMap::new();
    for c in coefficients {
        if c.is_zero() {
            continue;
        }
        for (q, cq) in laurent_parts(c, &gens)? {
            if !cq.is_zero() {
                parts.entry(q).or_default().push(cq);
            }
        }
        if !complete {
            // u not in C(x): the poles of the whole coefficient
            // (exp(exp(x))*exp(x)/(exp(x) + 1), Ei(exp(x) + 1))
            parts.entry(vec![0; gens.len()]).or_default().push(c.clone());
        }
    }
    let b: Basic = unique_dummy("b");
    let tj: RationalFunction = RationalFunction::generator(&de.t).pow(j)?;
    let mut found: Vec<RationalFunction> = Vec::new();
    for (q, cs) in &parts {
        crate::timeout::check()?;
        let mut u: RationalFunction = a.mul(&rf_int(j))?;
        let mut monomial: RationalFunction = one();
        for ((qi, gen), ai) in q.iter().zip(&gens).zip(&args) {
            if *qi != 0 {
                u = u.add(&ai.mul(&rf_int(*qi))?)?;
                monomial = monomial.mul(&RationalFunction::generator(gen).pow(*qi)?)?;
            }
        }
        if !u.has(&de.T) {
            continue;
        }
        let du: RationalFunction = derivation_element(&u, de, false)?;
        let mut families: Vec<TowerPoly> = Vec::new();
        for p in denominator_factors(cs, de)? {
            for zeros in zero_families(&p, &u, &b, de)? {
                push_new(&mut families, zeros);
            }
        }
        if let Some(infinity) = value_at_infinity(&u, de)? {
            // u + b vanishing at x == oo, where the equation can have its simple poles
            // (Ei(1/x) for exp(1/x))
            push_new(&mut families, TowerPoly::from_list(&[one(), infinity], &b));
        }
        if !complete {
            // a zero of u on a special polynomial (Ei(exp(x)))
            push_new(&mut families, TowerPoly::monomial(&b, 1, &one()));
        }
        let u_expr: Basic = u.as_expr()?;
        let minus_u: RationalFunction = u.neg();
        for r in families {
            let value: RationalFunction = r.eval(&minus_u);
            if value.is_zero() {
                continue;
            }
            let body: Basic = mul(&[exp(&neg(&b)?)?, ei(&add(&[u_expr.clone(), b.clone()])?)?])?;
            let family: usize = out.family();
            let polynomial: Basic = r.as_expr()?;
            for jj in 0..r.degree(None) {
                let numerator: TowerPoly = TowerPoly::monomial(&b, jj as usize, &one())
                    .mul(&r.diff(None)?)?
                    .rem(&r)?;
                let g: RationalFunction = monomial.mul(&du)?.mul(&numerator.eval(&minus_u))?.neg().div(&value)?;
                out.candidates.push(Candidate {
                    element: g.mul(&tj)?,
                    polynomial: polynomial.clone(),
                    variable: b.clone(),
                    body: body.clone(),
                    power: jj,
                    family,
                });
                found.push(g);
            }
        }
    }
    Ok(found)
}

/// The value of the rational function `u` of `x` at `x == oo`, `None` when `u` has a pole
/// there or is not a rational function of `x` alone (`_value_at_infinity`).
fn value_at_infinity(u: &RationalFunction, de: &DifferentialExtension) -> PolyResult<Option<RationalFunction>> {
    if u.has(&de.T[1..]) {
        return Ok(None);
    }
    let x: &Basic = &de.x;
    let (numerator, denominator) = (u.numerator()?, u.denominator()?);
    let (n, m) = (numerator.degree(x), denominator.degree(x));
    if n > m {
        return Ok(None);
    }
    if n < m {
        return Ok(Some(zero()));
    }
    let top: RationalFunction = TowerPoly::from_element_strict(&numerator, x)?.LC();
    Ok(Some(top.div(&TowerPoly::from_element_strict(&denominator, x)?.LC())?))
}

/// The Laurent polynomial part of `e` in all the generators `gens` (exponential
/// monomials), as its coefficients by multidegree; the normal parts are left out
/// (`_laurent_parts`).
fn laurent_parts(e: &RationalFunction, gens: &[Basic]) -> PolyResult<Parts<RationalFunction>> {
    let Some((y, others)) = gens.split_first() else {
        return Ok(BTreeMap::from([(Vec::new(), e.clone())]));
    };
    let split: BTreeMap<i64, RationalFunction> = if e.has(std::slice::from_ref(y)) {
        laurent_split(e, y)?
    } else {
        BTreeMap::from([(0, e.clone())])
    };
    let mut result: Parts<RationalFunction> = BTreeMap::new();
    for (m, c) in split {
        for (q, cq) in laurent_parts(&c, others)? {
            let mut degrees: Vec<i64> = vec![m];
            degrees.extend(q);
            result.insert(degrees, cq);
        }
    }
    Ok(result)
}

/// `c` added to the coefficient of `i`, which is removed when it vanishes.
fn put(result: &mut BTreeMap<i64, RationalFunction>, i: i64, c: &RationalFunction) -> PolyResult<()> {
    let total: RationalFunction = match result.get(&i) {
        Some(old) => old.add(c)?,
        None => c.clone(),
    };
    if total.is_zero() {
        result.remove(&i);
    } else {
        result.insert(i, total);
    }
    Ok(())
}

/// The coefficients of the Laurent polynomial part of `e` in `y`: `A/(y**m*B) == A*U/B +
/// A*V/y**m` for `U*y**m + V*B == 1` (`_laurent_split`).
fn laurent_split(e: &RationalFunction, y: &Basic) -> PolyResult<BTreeMap<i64, RationalFunction>> {
    let (a, b) = frac_in(e, y, false)?;
    let m: usize = b.rep.iter().rev().take_while(|c| c.is_zero()).count();
    let ym: TowerPoly = TowerPoly::monomial(y, m, &one());
    let b0: TowerPoly = b.quo(&ym)?;
    let mut result: BTreeMap<i64, RationalFunction> = BTreeMap::new();
    if b0.degree(None) == 0 {
        let inverse: RationalFunction = b0.LC().invert()?;
        for (i, c) in a.terms() {
            put(&mut result, i as i64 - m as i64, &c.mul(&inverse)?)?;
        }
        return Ok(result);
    }
    let (s, v, h) = ym.gcdex(&b0)?;
    if h.degree(None) != 0 {
        return Err(inconsistent(format!(
            "the special and the normal parts of {} are not coprime",
            e.as_expr()?
        )));
    }
    let hinverse: RationalFunction = h.LC().invert()?;
    for (i, c) in a.mul(&v)?.terms() {
        put(&mut result, i as i64 - m as i64, &c.mul(&hinverse)?)?;
    }
    for (i, c) in a.mul(&s)?.mul_ground(&hinverse).quo(&b0)?.terms() {
        put(&mut result, i as i64, &c)?;
    }
    Ok(result)
}

/// The irreducible factors (over the constants of the tower) of the denominators of `cs`
/// which are not constants, each once (`_denominator_factors`).
fn denominator_factors(cs: &[RationalFunction], de: &DifferentialExtension) -> PolyResult<Vec<RationalFunction>> {
    let mut factors: Vec<RationalFunction> = Vec::new();
    for c in cs {
        let den: RationalFunction = c.denominator()?;
        if !den.has(&de.T) {
            continue;
        }
        for (factor, _) in field_factors(&den.as_expr()?)?.1 {
            let p: RationalFunction = RationalFunction::from_expr(&factor)?;
            let mut new: bool = p.has(&de.T);
            for q in &factors {
                new = new && p.div(q)?.has(&de.T);
            }
            if new {
                factors.push(p);
            }
        }
    }
    Ok(factors)
}

/// The monic irreducible polynomials (constant coefficients) of the constants `b` for which
/// `u + b` vanishes on the irreducible `P`: the factors of `res_y(P, numer(u) +
/// b*denom(u))`, `y` the highest generator of `P`; none when that resultant does not have
/// constant coefficients (`_zero_families`).
fn zero_families(
    p: &RationalFunction,
    u: &RationalFunction,
    b: &Basic,
    de: &DifferentialExtension,
) -> PolyResult<Vec<TowerPoly>> {
    let Some(y) = de.T.iter().rev().find(|g| p.has(std::slice::from_ref(*g))) else {
        // (a StopIteration in Python: the callers give nonconstant factors)
        return Err(inconsistent(format!("the factor {} is a constant", p)));
    };
    let pp: TowerPoly = TowerPoly::from_element_strict(p, y)?;
    let (un, ud) = frac_in(u, y, false)?;
    let shifted: TowerPoly = un.add(&ud.mul_ground(&RationalFunction::generator(b)))?;
    let Some(r) = TowerPoly::from_element(&pp.resultant(&shifted)?, b)? else {
        return Ok(Vec::new());
    };
    if r.degree(None) < 1 {
        return Ok(Vec::new());
    }
    let r: TowerPoly = r.monic()?;
    if r.rep.iter().any(|c| c.has(&de.T)) {
        return Ok(Vec::new());
    }
    let mut families: Vec<TowerPoly> = Vec::new();
    for (factor, _) in field_factors(&r.as_expr()?)?.1 {
        let f: TowerPoly = TowerPoly::from_expr(&factor, b)?;
        if f.degree(None) >= 1 {
            push_new(&mut families, f.monic()?);
        }
    }
    Ok(families)
}

// ---------------------------------------------------------------------
// the answer

/// `(c, v)` for a term `c*Ei(v)` with `c` free of `x` (`_ei_term`).
fn ei_term(term: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (eis, others): (Vec<Basic>, Vec<Basic>) = factors_of(term).into_iter().partition(|f| is_fn(f, &[Function::Ei]));
    let [found] = eis.as_slice() else {
        return Ok(None);
    };
    let rest: Basic = mul(&others)?;
    if rest.has(x) {
        return Ok(None);
    }
    Ok(Some((rest, found.args()[0].clone())))
}

/// The terms `c1*Ei(I*u) + c2*Ei(-I*u)` of `e` as `(c1 + c2)*Ci(u) + I*(c1 - c2)*Si(u)`,
/// `c1*Ei(u) + c2*Ei(-u)` as `(c1 + c2)*Chi(u) + (c1 - c2)*Shi(u)` and `c*Ei(log(w))` as
/// `c*li(w)`: the same derivatives (`D(Ci(u)) == cos(u)*Du/u`, ...) (`_special_forms`).
fn special_forms(e: &Basic, x: &Basic) -> R {
    let i: Basic = Basic::imaginary_unit();
    let mut coefficients: OrderedMap<Basic, Basic> = OrderedMap::new();
    let mut terms: Vec<Basic> = Vec::new();
    for term in terms_of(e) {
        let Some((c, v)) = ei_term(&term, x)? else {
            terms.push(term);
            continue;
        };
        let v: Basic = expand(&v)?;
        let total: Basic = match coefficients.get(&v) {
            Some(old) => add(&[old.clone(), c])?,
            None => c,
        };
        coefficients.insert(v, total);
    }
    let mut done: Vec<Basic> = Vec::new();
    for (v, c1) in coefficients.iter() {
        if done.contains(v) {
            continue;
        }
        done.push(v.clone());
        let w: Basic = expand(&neg(v)?)?;
        let opposite: Option<&Basic> = coefficients.get(&w).filter(|_| !done.contains(&w));
        let Some(c2) = opposite else {
            if is_fn(v, &[Function::Log]) && v.args().len() == 1 {
                terms.push(mul(&[c1.clone(), f1(Function::LogIntegral, &v.args()[0])?])?);
            } else {
                terms.push(mul(&[c1.clone(), ei(v)?])?);
            }
            continue;
        };
        done.push(w.clone());
        let sum: Basic = add(&[c1.clone(), c2.clone()])?;
        // p - m for the argument u of the coefficient p
        let difference = |p: &Basic, m: &Basic| -> R { add(&[p.clone(), neg(m)?]) };
        let iu: Basic = expand(&mul(&[int(-1), i.clone(), v.clone()])?)?;
        if v.has(&i) && !iu.has(&i) {
            let (u, d): (Basic, Basic) = if could_extract_minus_sign(&iu) {
                (expand(&neg(&iu)?)?, difference(c2, c1)?)
            } else {
                (iu, difference(c1, c2)?)
            };
            terms.push(mul(&[trigonometric_form(&sum)?, f1(Function::Ci, &u)?])?);
            terms.push(mul(&[
                trigonometric_form(&mul(&[i.clone(), d])?)?,
                f1(Function::Si, &u)?,
            ])?);
        } else if !v.has(&i) {
            let (u, d): (Basic, Basic) = if could_extract_minus_sign(v) {
                (w, difference(c2, c1)?)
            } else {
                (v.clone(), difference(c1, c2)?)
            };
            terms.push(mul(&[expand(&sum)?, f1(Function::Chi, &u)?])?);
            terms.push(mul(&[expand(&d)?, f1(Function::Shi, &u)?])?);
        } else {
            terms.push(mul(&[c1.clone(), ei(v)?])?);
            terms.push(mul(&[c2.clone(), ei(&w)?])?);
        }
    }
    add(&terms)
}

const TRIGONOMETRIC: [Function; 6] = [
    Function::Sin,
    Function::Cos,
    Function::Tan,
    Function::Cot,
    Function::Sec,
    Function::Csc,
];

/// `expand(e.rewrite(cos))`.
fn cosines(e: &Basic) -> R {
    let hints = crate::core::rewriting::RewriteHints::default();
    expand(&crate::core::rewriting::rewrite(e, &[], "cos", &hints)?)
}

/// The coefficient `c` expanded, its exponentials of imaginary arguments as cosines and
/// sines when that takes `I` away (`I*exp(I*a*b)/2 - I*exp(-I*a*b)/2` is `-sin(a*b)`)
/// (`_trigonometric`).
fn trigonometric_form(c: &Basic) -> R {
    let i: Basic = Basic::imaginary_unit();
    let c: Basic = expand(c)?;
    if !c.has(&i) {
        return Ok(c);
    }
    let real: Basic = cosines(&c)?;
    Ok(if real.has(&i) { c } else { real })
}

/// `_undecided`.
fn undecided(reason: String) -> PolyResult<LiIntegral> {
    Ok(LiIntegral {
        antiderivative: None,
        verdict: Verdict::Undecided,
        reason,
    })
}

/// [`li_integrate`] without the time limit for generic values of the parameters (treated as
/// transcendental constants of the field): an antiderivative right where it is defined, the
/// verdict "none" only without parameters (`_li_integrate`).
fn li_integrate_unlimited(f: &Basic, x: &Basic) -> PolyResult<LiIntegral> {
    let parameters: bool = f.free_symbols().iter().any(|s| s != x);
    let trigonometric: bool = f.preorder().iter().any(|n| is_fn(n, &TRIGONOMETRIC));
    let mut de: DifferentialExtension =
        match DifferentialExtension::new(f, x, "exp", true, trigonometric.then_some(true)) {
            Ok(de) => de,
            Err(error) if unsupported_constant(&error) => {
                return undecided(format!("no transcendental elementary tower: {}", error))
            }
            Err(error) => return Err(error),
        };
    for i in 1..de.T.len() {
        if kind(&de, i).is_none() {
            return undecided(format!(
                "the monomial {} is neither a labeled exponential nor a labeled logarithm",
                de.Tfuncs[i - 1].apply(x)?
            ));
        }
    }
    let fe: RationalFunction = quotient(&de.fa, &de.fd)?;
    let mut out: Collector = Collector::new();
    let family: Family = Family {
        e0: fe.clone(),
        es: Vec::new(),
    };
    match li_space(family, &mut de, &mut out, true) {
        Ok(Some(_)) => {}
        Ok(None) if out.complete && parameters => {
            // (exp(a*x)/log(x) has none for a != 0, li(x) at a = 0: the
            // values of the parameters where it has one are not looked for)
            return undecided(
                "no antiderivative in elementary functions and logarithmic integrals for generic values of the \
                 parameters (the theorem of Singer, Saunders and Caviness, Cherry's procedure over the field of the \
                 parameters); special values not decided"
                    .to_string(),
            );
        }
        Ok(None) if out.complete => {
            return Ok(LiIntegral {
                antiderivative: None,
                verdict: Verdict::None,
                reason: "no antiderivative in elementary functions and logarithmic integrals (the theorem of Singer, \
                         Saunders and Caviness, Cherry's procedure)"
                    .to_string(),
            })
        }
        Ok(None) => {
            return undecided(format!(
                "no antiderivative with the candidates found; {}",
                out.notes.join("; ")
            ))
        }
        Err(error) if unsupported_constant(&error) => return undecided(error.to_string()),
        Err(error) => return Err(error),
    }
    let candidates: Vec<Candidate> = out.candidates;
    let elements: Vec<RationalFunction> = candidates.iter().map(|c| c.element.clone()).collect();
    let space: CAffine = match elementary_space(&fe, &elements, &mut de) {
        Ok(Some(space)) => space,
        Ok(None) => {
            return Err(inconsistent(format!(
                "the parametric integration of {} with its logarithmic integrals is inconsistent",
                f
            )))
        }
        Err(error) if unsupported_constant(&error) => return undecided(error.to_string()),
        Err(error) => return Err(error),
    };
    let mut g: RationalFunction = fe;
    // (the candidates of one family are consecutive and numbered in the order found)
    let mut families: BTreeMap<usize, Vec<(Basic, &Candidate)>> = BTreeMap::new();
    for (c, candidate) in space.point.iter().zip(&candidates) {
        if c.is_zero() {
            continue;
        }
        g = g.sub(&c.mul(&candidate.element)?)?;
        families
            .entry(candidate.family)
            .or_default()
            .push((c.as_expr()?, candidate));
    }
    let mut special: Basic = Basic::zero();
    for members in families.values() {
        let first: &Candidate = members[0].1;
        let mut coefficient: Vec<Basic> = Vec::new();
        for (c, member) in members {
            coefficient.push(mul(&[c.clone(), pw(&member.variable, &int(member.power))?])?);
        }
        let summand: Basic = mul(&[add(&coefficient)?, first.body.clone()])?;
        let sum: Basic = crate::polys::rootoftools::root_sum(
            &first.polynomial,
            Some((&first.variable, &summand)),
            Some(&first.variable),
            true,
            true,
        )?;
        special = add(&[special, sum])?;
    }
    let (ga, gd) = frac_in(&g, &de.t, true)?;
    let (ans, rest) = match integrate(&ga, &gd, &mut de, "piecewise") {
        Ok(pair) => pair,
        Err(error) if unsupported_constant(&error) => return undecided(error.to_string()),
        Err(error) => return Err(error),
    };
    if rest != Basic::zero() {
        return Err(inconsistent(format!(
            "the elementary part of the integral of {} is not elementary",
            f
        )));
    }
    let mut elementary: Basic =
        de.restore_hyperbolic(&de.restore_sincos(&subs_seq(&ans, &de.backsubs)?, true)?, true)?;
    let i: Basic = Basic::imaginary_unit();
    if trigonometric && elementary.has(&i) && !f.has(&i) {
        // the exponentials exp(I*u) of the tower as cosines and sines
        let real: Basic = cosines(&elementary)?;
        if !real.has(&i) {
            elementary = real;
        }
    }
    special = subs_seq(&subs_seq(&special, &de.backsubstitutions()?)?, &de.backsubs)?;
    let result: Basic = add(&[elementary, special_forms(&special, x)?])?;
    let result: Basic = crate::integrals::indefinite::real_form(&result, f, x, &[])?;
    if crate::integrals::indefinite::is_antiderivative(&result, f, x, &[])? != Some(true) {
        return undecided(format!("the antiderivative {} found did not check", result));
    }
    Ok(LiIntegral {
        antiderivative: Some(result),
        verdict: Verdict::Found,
        reason: "elementary functions and logarithmic integrals".to_string(),
    })
}

/// The antiderivative of `f` in elementary functions and logarithmic integrals (`Ei`, `li`;
/// `Si`, `Ci`, `Shi`, `Chi` for the pairs of conjugate or opposite arguments), or the proof
/// that there is none, for `f` in a transcendental elementary tower of exponentials and
/// logarithms over `C(x)` (trigonometric functions through complex exponentials). See the
/// module documentation for the algorithm and the cases it decides; under the time limit of
/// the settings (`li_integrate`).
///
/// The verdict is `Found` with the antiderivative (checked by differentiation; with
/// parameters, the cases of their isolated values where it is undefined), `None` (proved: the
/// theorem of Singer, Saunders and Caviness and the candidates of every level; not given with
/// parameters), or `Undecided` with the reason. `exp(x)*log(x)` has the antiderivative
/// `exp(x)*log(x) - Ei(x)`; `exp(x)/log(x)` and `log(x)/(x + 1)` (a dilogarithm) have none.
pub fn li_integrate(f: &Basic, x: &Basic) -> PolyResult<LiIntegral> {
    let seconds: Option<f64> = crate::settings::settings().timeout;
    let Some(mut found) = crate::timeout::attempt_within(seconds, || li_integrate_unlimited(f, x))? else {
        return undecided("the time limit was reached".to_string());
    };
    if let Some(antiderivative) = &found.antiderivative {
        if f.free_symbols().iter().any(|s| s != x) {
            found.antiderivative = Some(with_cases(antiderivative, f, x)?);
        }
    }
    Ok(found)
}

/// `F`, an antiderivative of `f` for generic values of its parameters, with the cases of the
/// isolated values where it is undefined and the integrand is not (`Ei(a*x)` at `a = 0`,
/// `Ei(x + sqrt(a))` and `1/sqrt(a)` at `a = 0`), the integrand integrated again there
/// ([`crate::special_values::with_special_values`], the convention of `docs/conventions.md`)
/// (`_with_cases`).
fn with_cases(big_f: &Basic, f: &Basic, x: &Basic) -> R {
    use crate::special_values::{defined_problem, replaced, with_special_values_and_algebraic_points, Point};
    let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_cached_key(super::polylogarithms::symbol_name);
    let at_point =
        |point: &Point, _: &[Basic]| -> PolyResult<Option<Basic>> { li_antiderivative(&replaced(f, point)?, x) };
    let defined = |point: &Point| -> bool {
        replaced(f, point).is_ok_and(|at| defined_problem(&at, std::slice::from_ref(x)))
    };
    with_special_values_and_algebraic_points(
        big_f,
        &parameters,
        &[],
        &at_point,
        Some(&defined),
        true,
        None,
        false,
        None,
        false,
        &[],
        crate::special_values::MAX_POINTS,
        true,
    )
}

/// An antiderivative of `f` in elementary functions and logarithmic integrals found by
/// [`li_integrate`], `None` when there is none or it is not decided: `exp(-2)*Ei(2*x + 2)`
/// for `exp(2*x)/(x + 1)`, `Ei(2*log(x))` for `x/log(x)` (`li_antiderivative`).
pub fn li_antiderivative(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    Ok(li_integrate(f, x)?.antiderivative)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    #[test]
    fn laurent_polynomial_parts() {
        // (x + 1)/(y*(y + 1)) == (x + 1)/y - (x + 1)/(y + 1)
        let e: RationalFunction = RationalFunction::from_expr(&parse("(x + 1)/(y*(y + 1)) + x*y")).unwrap();
        let parts: Vec<(i64, String)> = laurent_split(&e, &parse("y"))
            .unwrap()
            .into_iter()
            .map(|(k, c)| (k, c.to_string()))
            .collect();
        assert_eq!(parts, vec![(-1, "x + 1".to_string()), (1, "x".to_string())]);
    }

    #[test]
    fn logarithmic_integrals() {
        let x: Basic = parse("x");
        for (f, answer) in [
            ("exp(x)/x**2", "Ei(x) - exp(x)/x"),
            ("1/log(x)**2", "-x/log(x) + li(x)"),
            ("exp(2*x)/(x + 1)", "exp(-2)*Ei(2*x + 2)"),
            ("sin(x)/x", "Si(x)"),
        ] {
            assert_eq!(li_antiderivative(&parse(f), &x).unwrap(), Some(parse(answer)), "{}", f);
        }
        assert_eq!(
            li_integrate(&parse("exp(x)/log(x)"), &x).unwrap().verdict,
            Verdict::None
        );
    }
}
