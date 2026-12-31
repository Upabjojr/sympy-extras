//! Port of `sympy_extras/integrals/risch/nonlinear.py`: integration over the
//! monomials which are neither primitive, nor hyperexponential, nor hypertangent:
//! linear monomials `Dt == eta*t + beta` (`beta != 0`) and nonlinear ones (`deg(Dt) >=
//! 2`) other than the hypertangents, such as the Riccati monomials `Dt == t**2 + x` (`t
//! == Ai'(x)/Ai(x)` up to sign) or `Dt == t**3 - 2`.
//!
//! [`integrate_other_monomial`] follows the integration algorithm of Bronstein's book,
//! Chapter 5, for a general monomial (its Sections 5.3 to 5.6 are written for any
//! monomial, Sections 5.8 to 5.11 specialise the last step):
//!
//! 1. Hermite reduction (Section 5.3) gives `f == Dg1 + h + r`, `h` simple with a normal
//!    denominator, `r` reduced (special denominator and a polynomial part).
//! 2. The residue criterion (Section 5.6, Theorem 5.6.1) either proves that `f` has no
//!    elementary integral or gives `g2` with `h - Dg2` in `k[t]`.
//! 3. At each special irreducible polynomial `p == t - alpha` (all of `Sirr`, of degree
//!    one and of the first kind: [`super::specials::degree_one_special_primes`]) `D(b/p**m)
//!    == (Db - m*(Dp/p)*b)/p**m` keeps the order of the pole, so the principal part of an
//!    elementary integral at `p` is the unique solution of Risch differential equations over
//!    `k` ([`super::risch::reduce_at_linear_special_prime`]); a missing solution proves that
//!    the integral is not elementary.
//! 4. What is left is a polynomial `P`. By Liouville's theorem an elementary integral of
//!    `P` over `k(t)` is `v + Sum(c_i*log(p_i)) + (logarithms of elements of k)` with `v` in
//!    `k[t]` (a pole of `v` at a normal prime gives `Dv` a pole of order 2 at least, at a
//!    special one a pole of the same order) and `p_i` in `Sirr` (a normal factor of an
//!    argument of a logarithm gives a simple pole). For a nonlinear `t`, polynomial reduction
//!    (Section 5.4) writes `P == Dq1 + q2` with `deg(q2) < deg(Dt)`; `deg(Dv) == deg(v) +
//!    deg(Dt) - 1` for `v` of positive degree, so `v` is in `k` and `q2 -
//!    Sum(c_i*Dp_i/p_i)` must be in `k`: a linear system over the constants for the `c_i`.
//!    For a linear `t` the coefficients of `v` solve Risch differential equations over `k`,
//!    from the highest degree down (in `s == t - alpha`, a hyperexponential monomial, when
//!    `Sirr == {t - alpha}`); without a special polynomial `deg(v) <= deg(P) + 1` (`deg(Dv)
//!    >= deg(v) - 1`, the top coefficient of degree `deg(P) + 1` a solution of the
//!    homogeneous equation: `t == x*log(x)`, `Dt == t/x + 1`, `D(t**2/x**2) == 2*t/x**2`).
//! 5. The remaining element `w` of `k` is returned to be integrated over `k`: `f` has an
//!    elementary integral over `k(t)` if and only if `w + Sum(e_j*eps_j)` has one over `k`
//!    for some constants `e_j`, where the `eps_j` in `k` are the free directions of step 4
//!    (the combinations of the `Dp_i/p_i` in `k`, and the derivatives of the polynomials `z`
//!    of positive degree with `Dz` in `k`). Over `k == C(x)` every element has an elementary
//!    integral and `w` is returned as it is; over other fields the `e_j` are found, or
//!    proved not to exist, by the parametric elementary integration over `k`
//!    ([`elementary_space`], `NotImplementedError` for the fields it does not handle), and
//!    `w + Sum(e_j*eps_j)` is returned.
//!
//! The special polynomials must be known: `NotImplementedError` (from
//! [`super::specials::degree_one_special_primes`]) for a monomial whose special polynomials
//! are not computed, or one of the second kind. They are: the special polynomials of degree
//! one; those with constant coefficients of `Dt == eta*P(t)`; for a Riccati monomial over
//! `QQ(x)`, those of the complete Kovacic cases 1 and 2 ([`super::riccati`]), with a
//! polynomial of degree 2 irreducible over `Qbar(x)`, and over Liouvillian towers when the
//! coefficients of `Dt` are in `QQ(x)`; for `deg(Dt) >= 3` over `QQ(x)`, none when the
//! residues and the divisors at infinity prove it (`Dt == t**3 + x`, `t**3 + x*t + 1`:
//! [`no_algebraic_solution_orbits`]).
//!
//! The caller ([`super::risch::risch_integrate_separate`]) integrates an integrand of `k`
//! over `k(t)` too, for the free directions of step 5, unless `k` is `C(x)`.
//!
//! Reference: M. Bronstein, *Symbolic Integration I: Transcendental Functions*, 2nd edition,
//! Springer, 2005: Chapter 5.

use std::collections::BTreeMap;

use super::parametric::elementary_space;
use super::polymatrix::FieldMatrix;
use super::prde::{constant_system, is_deriv_in_field, param_risch_de, Fraction2};
use super::ratsols::{rational_solutions, MAX_DEGREE};
use super::rde::below;
use super::riccati::riccati_specials;
use super::risch::{
    add, back, derivation, derivative_of_fraction, frac_in, fraction_expr, hermite_reduce, in_t, log, mul,
    non_elementary_integral, polynomial_reduce, quotient, ratint_pair, reduce_at_linear_special_prime,
    residue_derivation_element, residue_reduce, residue_reduce_to_basic, subs_seq, unique_dummy, DifferentialExtension,
};
use super::specials::{
    constant_coefficient_specials, degree_one_special_primes, is_base_level, no_algebraic_solution_orbits,
    PrimesAndOthers, SpecialPrime,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::Int;

/// The answer `(g, i, b)` of an integration over one monomial.
type Integrated = (Basic, Basic, bool);
/// Substitutions done one after the other (`Substitutions`).
type Substitutions = [(Basic, Basic)];

fn zero() -> RationalFunction {
    RationalFunction::zero()
}

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

/// `Sum(a_i*b_i)` of the pairs.
fn dot<'a>(pairs: impl Iterator<Item = (&'a RationalFunction, &'a RationalFunction)>) -> PolyResult<RationalFunction> {
    let mut total: RationalFunction = zero();
    for (a, b) in pairs {
        if !a.is_zero() && !b.is_zero() {
            total = total.add(&a.mul(b)?)?;
        }
    }
    Ok(total)
}

/// The polynomial with the coefficients of `1, t, t**2, ...`.
fn from_ascending(coefficients: &[RationalFunction], t: &Basic) -> TowerPoly {
    let descending: Vec<RationalFunction> = coefficients.iter().rev().cloned().collect();
    TowerPoly::from_list(&descending, t)
}

/// A `NotImplementedError` of the algorithm (a missing port goes through).
fn not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(NOT_PORTED_PREFIX))
}

/// Whether `e` (in `k`) is `Du` for some `u` in `k` (`_is_derivative_in_k`).
fn is_derivative_in_k(e: &RationalFunction, de: &mut DifferentialExtension) -> PolyResult<bool> {
    if e.is_zero() {
        return Ok(true);
    }
    below(de, |de| {
        let (ea, ed) = frac_in(e, &de.t, true)?;
        Ok(is_deriv_in_field(&ea, &ed, de)?.is_some())
    })
}

/// The answer that the integral of `f - Dg` is not elementary over `k(t)`.
fn not_elementary(
    ans: Basic,
    rest: &RationalFunction,
    s: &Substitutions,
    de: &DifferentialExtension,
) -> PolyResult<Integrated> {
    Ok((ans, non_elementary_integral(&back(rest, s)?, &de.x)?, false))
}

/// Integration over a linear monomial (`Dt == eta*t + beta`, `beta != 0`, not
/// hyperexponential) or a nonlinear one other than a hypertangent.
///
/// Given a monomial `t` over `k` of one of these kinds and `f == a/d` in `k(t)`, return `g`
/// elementary over `k(t)`, `i` and `b` such that `i == f - Dg` is in `k` and `f` has an
/// elementary integral over `k(t)` if and only if `i` has one over `k` when `b` is true, and
/// `i` is a `NonElementaryIntegral` of `f - Dg`, proven not elementary over `k(t)`, when `b`
/// is false (the protocol of [`super::risch::integrate_hypertangent`]). See the module
/// documentation for the algorithm and the proofs.
///
/// For `t == Ai'(x)/Ai(x)`, `Dt == x - t**2`: `x - t**2 + 2*t == Dt + 2*t`, and `2*t` has no
/// elementary integral over `Q(x, t)` (`t` has no special polynomial and is not in `k`; its
/// integral is `2*log(Ai(x))`): `(t, Integral(2*t, x), False)`
/// (`integrate_other_monomial`).
pub fn integrate_other_monomial(
    a: &TowerPoly,
    d: &TowerPoly,
    de: &mut DifferentialExtension,
    z: Option<&Basic>,
) -> PolyResult<Integrated> {
    let z: Basic = z.cloned().unwrap_or_else(|| unique_dummy("z"));
    let s: Vec<(Basic, Basic)> = de.backsubstitutions()?;
    let (a, d) = in_t(a, de)?.cancel(&in_t(d, de)?)?;
    let f: RationalFunction = quotient(&a, &d)?;

    let (g1, h, r) = hermite_reduce(&a, &d, de)?;
    let (g2, ok) = residue_reduce(&h.0, &h.1, de, Some(&z), true)?;
    let mut ans: Basic = add(&[
        subs_seq(&fraction_expr(&g1.0, &g1.1)?, &s)?,
        residue_reduce_to_basic(&g2, de, &z)?,
    ])?;
    if !ok {
        // Theorem 5.6.1 of Bronstein's book: no elementary integral
        let rest: RationalFunction = f
            .sub(&derivative_of_fraction(&g1.0, &g1.1, de)?)?
            .sub(&residue_derivation_element(&g2, de, &z)?)?;
        return not_elementary(ans, &rest, &s, de);
    }

    // step 3: the special part, prime by prime
    let pe: RationalFunction = quotient(&h.0, &h.1)?
        .sub(&residue_derivation_element(&g2, de, &z)?)?
        .add(&quotient(&r.0, &r.1)?)?;
    let (mut ra, mut rd) = frac_in(&pe, &de.t, true)?;
    let degree: i64 = de.d.degree(None);
    let ((primes, others), quadratics) = special_polynomials(de, &ra, &rd)?;
    for other in others.iter().chain(&quadratics) {
        let Some((qa, qd, w)) = reduce_at_other_special(&ra, &rd, other, de)? else {
            // as at the primes of degree one: the principal part is unique
            return not_elementary(ans, &quotient(&ra, &rd)?, &s, de);
        };
        ra = qa;
        rd = qd;
        ans = add(&[ans, back(&w, &s)?])?;
    }
    for prime in &primes {
        let Some((qa, qd, w)) = reduce_at_linear_special_prime(&ra, &rd, &prime.alpha, de)? else {
            // the principal part at a special prime of the first kind is that of the
            // derivative of the rational part (module documentation)
            return not_elementary(ans, &quotient(&ra, &rd)?, &s, de);
        };
        ra = qa;
        rd = qd;
        ans = add(&[ans, back(&w, &s)?])?;
    }
    let (poly, remainder) = ra.div(&rd)?;
    if !remainder.is_zero() {
        return Err(PolyError::Value(format!(
            "{}/{} has poles at primes other than the special ones of {}",
            ra, rd, de.t
        )));
    }
    if degree >= 2 {
        nonlinear_polynomial(&poly, &primes, &others, &quadratics, ans, de, &s)
    } else {
        linear_polynomial(&poly, &primes, ans, de, &s)
    }
}

/// The special irreducible polynomials of `DE.t`, all of the first kind, as `((primes,
/// others), quadratics)`: those of degree one ([`degree_one_special_primes`]), those of
/// higher degree with constant coefficients of `Dt == eta*P(t)` over `C(x)`
/// ([`constant_coefficient_specials`], whose roots are constants), and the special polynomial
/// of degree 2 of a Riccati monomial over `QQ(x)` whose roots are of degree 2 over `Qbar(x)`
/// ([`riccati_specials`], first kind: over the field of its roots `theta1`, `theta2` the
/// quotient `(t - theta1)/(t - theta2)` is a hyperexponential monomial). For a monomial with
/// `deg(Dt) >= 3` whose special polynomials are not known otherwise, `Sirr` is empty when the
/// count of the residues of [`no_algebraic_solution_orbits`] proves it. `NotImplementedError` when
/// they are not known (`_special_polynomials`).
fn special_polynomials(
    de: &mut DifferentialExtension,
    ra: &TowerPoly,
    rd: &TowerPoly,
) -> PolyResult<(PrimesAndOthers, Vec<TowerPoly>)> {
    let delta: i64 = de.d.degree(None);
    if delta >= 2 {
        if let Some(found) = constant_coefficient_specials(de)? {
            return Ok((found, Vec::new()));
        }
    }
    if delta > 2 {
        if no_algebraic_solution_orbits(de)? {
            return Ok(((Vec::new(), Vec::new()), Vec::new()));
        }
        return Err(PolyError::NotImplemented(format!(
            "The special polynomials of the nonlinear monomial {} with Dt == {} are not known.",
            de.t,
            de.d.as_expr()?
        )));
    }
    match degree_one_special_primes(de, &[ra, rd]) {
        Ok(primes) => Ok(((primes, Vec::new()), Vec::new())),
        Err(e) if not_implemented(&e) && delta == 2 && is_base_level(de) => match riccati_specials(de)?.quadratic {
            None => Err(e),
            Some(quadratic) => Ok(((Vec::new(), Vec::new()), vec![quadratic])),
        },
        Err(e) => Err(e),
    }
}

/// The solution `b` (a polynomial of degree less than `deg(p)`) of `D(b) - r*b == c` in the
/// residue field `K == C(x)[t]/(p)` of a special irreducible `p` over `C(x)`, or `None` when
/// there is none; the solution is assumed unique (`p` of the first kind and `r ==
/// m*(Dp/p)`, `m != 0`).
///
/// `D` acts on `K` (`p` divides `Dp`): `D(Sum(beta_l*t**l)) == Sum(beta_l'*t**l) +
/// Sum(beta_l*(l*t**(l - 1)*Dt mod p))`, the second sum 0 when `p` has constant coefficients
/// (`Dt` is then 0 modulo `p`). So the coefficients `beta` of `b` solve `beta' == A*beta +
/// gamma`, `A` the matrix of the multiplication by `r` less that of `t**l -> l*t**(l - 1)*Dt
/// mod p` in the basis `1, t, ..., t**(deg(p) - 1)`. With the rows `R_0 == e_0`, `R_(i + 1) == R_i' + R_i*A`
/// (`beta_0^(i) == R_i*beta + g_i`), `R_m == Sum(lam_i*R_i)` gives the scalar equation
/// `beta_0^(m) - Sum(lam_i*beta_0^(i)) == g_m - Sum(lam_i*g_i)`, equivalent to the system
/// when the `R_i` (`i < m`) are independent; its rational solutions
/// ([`rational_solutions`]) give `beta_0`, and `beta` is `W**-1*(beta_0^(i) - g_i)`.
/// `NotImplementedError` when the `R_i` are dependent (`_residue_rde`).
fn residue_rde(
    c: &TowerPoly,
    r: &TowerPoly,
    p: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<TowerPoly>> {
    let x: &Basic = &de.T[0];
    let t: &Basic = &de.t;
    let m: usize = p.degree(None) as usize;
    let dt: TowerPoly = in_t(&de.d, de)?.rem(p)?;
    // the column l: the coefficients of r*t**l - l*t**(l - 1)*Dt modulo p
    let images: Vec<TowerPoly> = (0..m)
        .map(|l| {
            let mut image: TowerPoly = r.mul(&TowerPoly::monomial(t, l, &RationalFunction::one()))?;
            if l > 0 {
                image = image.sub(&TowerPoly::monomial(t, l - 1, &rf_int(l as i64)).mul(&dt)?)?;
            }
            image.rem(p)
        })
        .collect::<PolyResult<_>>()?;
    let columns: Vec<Vec<RationalFunction>> = images
        .iter()
        .map(|image| (0..m).map(|j| image.nth(j as i64)).collect())
        .collect();
    let gamma: Vec<RationalFunction> = (0..m).map(|j| c.nth(j as i64)).collect();
    let mut rows: Vec<Vec<RationalFunction>> = vec![(0..m)
        .map(|l| if l == 0 { RationalFunction::one() } else { zero() })
        .collect()];
    let mut shifts: Vec<RationalFunction> = vec![zero()];
    for i in 0..m {
        crate::timeout::check()?;
        let next: Vec<RationalFunction> = (0..m)
            .map(|l| rows[i][l].diff(x)?.add(&dot(rows[i].iter().zip(&columns[l]))?))
            .collect::<PolyResult<_>>()?;
        let shift: RationalFunction = shifts[i].diff(x)?.add(&dot(rows[i].iter().zip(&gamma))?)?;
        rows.push(next);
        shifts.push(shift);
    }
    // lam with R_m == Sum(lam_i*R_i): the system W^T*lam == R_m
    let w: FieldMatrix = FieldMatrix::from_rows(&rows[..m], m)?;
    let (reduced, pivots) = w.transpose().row_join(&FieldMatrix::column(&rows[m]))?.rref()?;
    if pivots.len() < m || pivots.contains(&m) {
        return Err(PolyError::NotImplemented(
            "_residue_rde(): the first coefficient is not a cyclic vector".to_string(),
        ));
    }
    let last = |matrix: &FieldMatrix| -> PolyResult<Vec<RationalFunction>> {
        (0..m).map(|i| Ok(matrix.entry(i as i64, m as i64)?.clone())).collect()
    };
    let lam: Vec<RationalFunction> = last(&reduced)?;
    let mut ops: Vec<RationalFunction> = lam.iter().map(RationalFunction::neg).collect();
    ops.push(RationalFunction::one());
    let rhs: RationalFunction = shifts[m].sub(&dot(lam.iter().zip(&shifts))?)?;
    for (cs, y) in rational_solutions(&[(ops, vec![rhs])], 1, x, MAX_DEGREE)? {
        if cs[0].is_zero() {
            continue;
        }
        let mut derivatives: Vec<RationalFunction> = vec![y.div(&cs[0])?];
        for i in 1..m {
            derivatives.push(derivatives[i - 1].diff(x)?);
        }
        let right: Vec<RationalFunction> = derivatives
            .iter()
            .zip(&shifts)
            .map(|(a, b)| a.sub(b))
            .collect::<PolyResult<_>>()?;
        let (solved, _) = w.row_join(&FieldMatrix::column(&right))?.rref()?;
        let beta: Vec<RationalFunction> = last(&solved)?;
        let b: TowerPoly = from_ascending(&beta, t);
        let check: TowerPoly = derivation(&b, de, false)?.sub(&r.mul(&b)?)?.sub(c)?.rem(p)?;
        if !check.is_zero() {
            // a RuntimeError in Python
            return Err(PolyError::Arithmetic(
                "_residue_rde(): the solution of the scalar equation does not solve the system".to_string(),
            ));
        }
        return Ok(Some(b));
    }
    Ok(None)
}

/// `(qa, qd, w)` with `ra/rd - Dw == qa/qd` without a pole at the special irreducible `p` of
/// degree 2 or more with constant coefficients, `w` a sum of terms `b/p**M` (`deg(b) <
/// deg(p)`), or `None` when there is none: `D(b/p**M) == (Db - M*(Dp/p)*b)/p**M`, so the
/// coefficient of `p**-M` at the highest order `M` solves the equation of [`residue_rde`] in
/// the residue field, whose homogeneous equation has only 0 (`p` of the first kind, see
/// [`constant_coefficient_specials`]): the principal part of an integral at `p` is unique
/// (`_reduce_at_other_special`).
pub(crate) fn reduce_at_other_special(
    ra: &TowerPoly,
    rd: &TowerPoly,
    p: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(TowerPoly, TowerPoly, RationalFunction)>> {
    let s: TowerPoly = derivation(p, de, false)?.exquo(p)?;
    let (mut ra, mut rd) = ra.cancel(rd)?;
    let mut w: RationalFunction = zero();
    loop {
        crate::timeout::check()?;
        let mut order: i64 = 0;
        let mut rest: TowerPoly = rd.clone();
        while rest.degree(None) > 0 {
            let (q, r) = rest.div(p)?;
            if !r.is_zero() {
                break;
            }
            rest = q;
            order += 1;
        }
        if order == 0 {
            return Ok(Some((ra, rd, w)));
        }
        let c: TowerPoly = ra.mul(&rest.invert(p)?)?.rem(p)?;
        let Some(b) = residue_rde(&c, &s.mul_ground(&rf_int(order)), p, de)? else {
            return Ok(None);
        };
        let bd: TowerPoly = p.pow(order as usize);
        w = w.add(&quotient(&b, &bd)?)?;
        let dba: TowerPoly = bd
            .mul(&derivation(&b, de, false)?)?
            .sub(&b.mul(&derivation(&bd, de, false)?)?)?;
        let dbd: TowerPoly = bd.pow(2);
        let (na, nd) = ra.mul(&dbd)?.sub(&dba.mul(&rd)?)?.cancel(&rd.mul(&dbd)?)?;
        ra = na;
        rd = nd;
    }
}

/// Step 4 of the module documentation for a nonlinear `t`. `others` are the special
/// irreducible polynomials of degree 3 or more of a monomial `Dt == eta*P(t)` (`P` with
/// constant coefficients, see [`constant_coefficient_specials`]): the logarithms of the
/// factors `t - r` of such a `p` over the algebraic closure have the derivatives `eta*P/(t -
/// r)`, which span `(Dt/p)*C[t]` of degree less than `deg(p)` over the closure (Lagrange's
/// interpolation), and over `C` itself for a right hand side over `k`; the combination
/// `(Dt/p)*R(t)` is the derivative of the integral of `R(t)/p(t)` in `t` (`D(F(t)) ==
/// F'(t)*Dt`), whose logarithms are those of the factors. `quadratics` are special
/// polynomials irreducible over `Cbar(x)` ([`special_polynomials`]): one logarithm each.
///
/// Over a field `k` other than `C(x)` the combinations of the logarithms whose derivatives
/// lie in `k` (the free directions `eps_j`) leave a choice: `f` has an elementary integral iff
/// `w - Sum(e_j*eps_j)` has one over `k` for some constants `e_j`. The `e_j` are found, or
/// proved not to exist, by the parametric elementary integration over `k`
/// ([`elementary_space`]); when there are none, `w` itself has no elementary integral over
/// `k`, and handing it down gives the right verdict (`_nonlinear_polynomial`).
fn nonlinear_polynomial(
    p: &TowerPoly,
    primes: &[SpecialPrime],
    others: &[TowerPoly],
    quadratics: &[TowerPoly],
    ans: Basic,
    de: &mut DifferentialExtension,
    s: &Substitutions,
) -> PolyResult<Integrated> {
    let (q1, q2) = polynomial_reduce(p, de)?;
    let mut ans: Basic = add(&[ans, back(&q1.as_element()?, s)?])?;
    let delta: usize = de.d.degree(None) as usize;
    let d: TowerPoly = in_t(&de.d, de)?;
    let t: Basic = de.t.clone();
    let mut logs: Vec<TowerPoly> = primes.iter().map(|prime| prime.dp_over_p.clone()).collect();
    for other in others {
        let cofactor: TowerPoly = d.exquo(other)?;
        for j in 0..other.degree(None) as usize {
            logs.push(cofactor.mul(&TowerPoly::monomial(&t, j, &RationalFunction::one()))?);
        }
    }
    for q in quadratics {
        logs.push(dlog(q, de)?);
    }
    let n: usize = logs.len();
    // sum(c_i*Dp_i/p_i) - lam*q2 has no term of positive degree
    let matrix: FieldMatrix = FieldMatrix::from_function(delta - 1, n + 1, |j, i| {
        let e: i64 = j as i64 + 1;
        if i < n {
            logs[i].nth(e)
        } else {
            q2.nth(e).neg()
        }
    });
    let (b, _) = constant_system(&matrix, &FieldMatrix::zeros(matrix.rows, 1), de)?;
    let kernel: Vec<FieldMatrix> = b.nullspace()?;
    let Some(particular) = kernel.iter().find(|v| !v.element(n).is_zero()) else {
        // no constants c_i make q2 - Sum(c_i*Dp_i/p_i) an element of k
        return not_elementary(ans, &q2.as_element()?, s, de);
    };
    let scale: RationalFunction = particular.element(n).invert()?;
    let mut c: Vec<RationalFunction> = (0..n)
        .map(|i| particular.element(i).mul(&scale))
        .collect::<PolyResult<_>>()?;
    if !is_base_level(de) && n > 0 {
        c = free_directions(c, &q2, &logs, &b, de)?;
    }
    let mut w: TowerPoly = q2;
    for (ci, dlog) in c.iter().zip(&logs) {
        if !ci.is_zero() {
            w = w.sub(&dlog.mul_ground(ci))?;
        }
    }
    for (ci, prime) in c.iter().zip(primes) {
        if !ci.is_zero() {
            let logarithm: Basic = log(&back(&prime.p.as_element()?, s)?)?;
            ans = add(&[ans, mul(&[ci.as_expr()?, logarithm])?])?;
        }
    }
    let mut start: usize = primes.len();
    for other in others {
        let end: usize = start + other.degree(None) as usize;
        let r: TowerPoly = from_ascending(&c[start..end], &t);
        start = end;
        if !r.is_zero() {
            let part: Basic = ratint_pair(&r.as_expr()?, &other.as_expr()?, &t)?;
            ans = add(&[ans, subs_seq(&part, s)?])?;
        }
    }
    for (ci, q) in c[start..].iter().zip(quadratics) {
        if !ci.is_zero() {
            let logarithm: Basic = log(&back(&q.as_element()?, s)?)?;
            ans = add(&[ans, mul(&[ci.as_expr()?, logarithm])?])?;
        }
    }
    if w.degree(None) > 0 {
        // a RuntimeError in Python
        return Err(PolyError::Arithmetic(
            "_nonlinear_polynomial(): the logarithmic part did not reduce q2 to k".to_string(),
        ));
    }
    // the part left in k in the symbols of the tower, as the caller reads it with frac_in()
    // (it was back-substituted before round 30: a ValueError on the functions of the lower
    // levels when it was not 0)
    Ok((ans, w.nth(0).as_expr()?, true))
}

/// `Dq/q` for a special polynomial `q` (a polynomial) (`_dlog`).
fn dlog(q: &TowerPoly, de: &DifferentialExtension) -> PolyResult<TowerPoly> {
    derivation(q, de, false)?.exquo(q)
}

/// The coefficients `c` of the logarithms, moved along the free directions (the combinations
/// `v` of the logarithms whose derivatives `eps_v` lie in `k`) so that the part left in `k` has
/// an elementary integral over `k` when some choice has one (see [`nonlinear_polynomial`]). The
/// directions which are derivatives in `k` change nothing; `NotImplementedError` from
/// [`elementary_space`] when the parametric problem over `k` is not implemented
/// (`_free_directions`).
fn free_directions(
    c: Vec<RationalFunction>,
    q2: &TowerPoly,
    logs: &[TowerPoly],
    b: &FieldMatrix,
    de: &mut DifferentialExtension,
) -> PolyResult<Vec<RationalFunction>> {
    let constants: Vec<RationalFunction> = logs.iter().map(|dlog| dlog.nth(0)).collect();
    let w0: RationalFunction = q2.nth(0).sub(&dot(c.iter().zip(&constants))?)?;
    let mut directions: Vec<Vec<RationalFunction>> = Vec::new();
    let mut eps: Vec<RationalFunction> = Vec::new();
    let rows: Vec<usize> = (0..b.rows).collect();
    let cols: Vec<usize> = (0..logs.len()).collect();
    for v in b.submatrix(&rows, &cols).nullspace()? {
        let e: RationalFunction = dot(constants.iter().zip(v.flat()))?;
        if !is_derivative_in_k(&e, de)? {
            directions.push(v.flat().to_vec());
            eps.push(e);
        }
    }
    if eps.is_empty() {
        return Ok(c);
    }
    let Some(space) = below(de, |de| elementary_space(&w0, &eps, de))? else {
        // w0 - Sum(e_j*eps_j) has no elementary integral over k for any e_j: neither has w0,
        // which the caller hands down
        return Ok(c);
    };
    let mut moved: Vec<RationalFunction> = c;
    for (ej, direction) in space.point.iter().zip(&directions) {
        if !ej.is_zero() {
            for (ci, vi) in moved.iter_mut().zip(direction) {
                *ci = ci.add(&ej.mul(vi)?)?;
            }
        }
    }
    Ok(moved)
}

/// Step 4 of the module documentation for a linear `t`: `v` in `k[t]` with `p - Dv` in `k`,
/// by the parametric Risch differential equations of its coefficients
/// (`_linear_polynomial`).
fn linear_polynomial(
    p: &TowerPoly,
    primes: &[SpecialPrime],
    ans: Basic,
    de: &mut DifferentialExtension,
    s: &Substitutions,
) -> PolyResult<Integrated> {
    let t: Basic = de.t.clone();
    let d: TowerPoly = in_t(&de.d, de)?;
    let (eta, mut beta) = (d.nth(1), d.nth(0));
    let alpha: Option<&RationalFunction> = primes.first().map(|prime| &prime.alpha);
    let mut p: TowerPoly = p.clone();
    if let Some(alpha) = alpha {
        // in s == t - alpha: Ds == eta*s
        p = shifted_back(&p, &alpha.neg())?;
        beta = zero();
    }
    let m: i64 = p.degree(None);
    // deg(v) <= m + 1 when Sirr is empty: deg(Dv) >= deg(v) - 1, since the top two
    // coefficients of Dv vanish only if t + a, a == r_(n - 1)/(n*r_n), is hyperexponential
    // (D(r_n*(t + a)**n) == n*r_n*(t + a)**(n - 1)*(D(t + a) - eta*(t + a)) when D(r_n) ==
    // -n*eta*r_n); then r_(m + 1) solves D(r) + (m + 1)*eta*r == 0 (t == x*log(x), Dt == t/x +
    // 1: D(t**2/x**2) == 2*t/x**2; deg(v) <= m was assumed before round 30, a wrong
    // nonelementary verdict). In s == t - alpha, D(r*s**j) == (Dr + j*eta*r)*s**j and deg(v)
    // <= m.
    let top: i64 = if alpha.is_some() { m } else { m + 1 };
    // the coefficients r_j of v (j == 1, ..., top), affine in the parameters lam_0 (== 1 in
    // the end), lam_1, ...: r[j][l] is the coefficient of lam_l
    let mut r: BTreeMap<i64, Vec<RationalFunction>> = BTreeMap::new();
    let mut nparams: usize = 1;
    for j in (1..=top).rev() {
        crate::timeout::check()?;
        // D(r_j) + j*eta*r_j == p_j - (j + 1)*beta*r_(j + 1)
        let mut g: Vec<RationalFunction> = (0..nparams).map(|l| if l == 0 { p.nth(j) } else { zero() }).collect();
        if let Some(above) = r.get(&(j + 1)) {
            for (gl, rl) in g.iter_mut().zip(above) {
                *gl = gl.sub(&rl.mul(&beta)?.mul(&rf_int(j + 1))?)?;
            }
        }
        let (hs, a) = below(de, |de| {
            let (fa, fd) = frac_in(&eta.mul(&rf_int(j))?, &de.t, true)?;
            let fractions: Vec<Fraction2> = g.iter().map(|gl| frac_in(gl, &de.t, true)).collect::<PolyResult<_>>()?;
            let (h, a) = param_risch_de(&fa, &fd, &fractions, de)?;
            let hs: Vec<RationalFunction> = h.iter().map(|(ha, hd)| quotient(ha, hd)).collect::<PolyResult<_>>()?;
            Ok((hs, a))
        })?;
        let kernel: Vec<FieldMatrix> = a.nullspace()?;
        for row in r.values_mut() {
            let mapped: Vec<RationalFunction> = kernel
                .iter()
                .map(|v| dot(v.flat()[..nparams].iter().zip(row.iter())))
                .collect::<PolyResult<_>>()?;
            *row = mapped;
        }
        let new_row: Vec<RationalFunction> = kernel
            .iter()
            .map(|v| dot(v.flat()[nparams..].iter().zip(&hs)))
            .collect::<PolyResult<_>>()?;
        r.insert(j, new_row);
        let lam0: Vec<RationalFunction> = kernel.iter().map(|v| v.element(0).clone()).collect();
        nparams = kernel.len();
        // keep lam_0 first: change the basis so that only the first vector has a nonzero
        // lam_0
        let Some(pivot) = lam0.iter().position(|l| !l.is_zero()) else {
            // p - Dv is not in k for any v in k[t] of degree top at most (module
            // documentation)
            let rest: TowerPoly = match alpha {
                None => p,
                Some(alpha) => shifted_back(&p, alpha)?,
            };
            return not_elementary(ans, &rest.as_element()?, s, de);
        };
        let scale: RationalFunction = lam0[pivot].invert()?;
        for row in r.values_mut() {
            let first: RationalFunction = row[pivot].mul(&scale)?;
            let mut changed: Vec<RationalFunction> = vec![first.clone()];
            for k in (0..nparams).filter(|k| *k != pivot) {
                changed.push(row[k].sub(&first.mul(&lam0[k])?)?);
            }
            *row = changed;
        }
    }
    // the polynomial of the coefficients of lam_l
    let member = |l: usize| -> TowerPoly {
        let mut ascending: Vec<RationalFunction> = vec![zero()];
        ascending.extend((1..=top).map(|j| r.get(&j).map_or_else(zero, |row| row[l].clone())));
        from_ascending(&ascending, &t)
    };
    let mut ans: Basic = ans;
    let mut v: TowerPoly = member(0);
    let mut w: RationalFunction = p.nth(0).sub(&beta.mul(&v.nth(1))?)?;
    if !is_base_level(de) {
        // the free directions (module documentation, step 5): the polynomials z_l of positive
        // degree with D(z_l) == beta*z_l.nth(1) in k (the other vectors of the kernel), and
        // log(s), D(log(s)) == eta, at a special prime; never derivatives in k for the z_l
        // (z_l - y would be a new constant), changing nothing when eta is one
        let zs: Vec<TowerPoly> = (1..nparams).map(member).collect();
        let mut eps: Vec<RationalFunction> = zs.iter().map(|z| beta.mul(&z.nth(1))).collect::<PolyResult<_>>()?;
        if alpha.is_some() && !is_derivative_in_k(&eta, de)? {
            eps.push(eta.clone());
        }
        if eps.iter().any(|e| !e.is_zero()) {
            // None: w - Sum(e_j*eps_j) has no elementary integral over k for any e_j, so
            // neither has w, which is handed down
            if let Some(space) = below(de, |de| elementary_space(&w, &eps, de))? {
                for (j, ej) in space.point.iter().enumerate() {
                    if ej.is_zero() {
                        continue;
                    }
                    w = w.sub(&eps[j].mul(ej)?)?;
                    if let Some(z) = zs.get(j) {
                        v = v.add(&z.mul_ground(ej))?;
                    } else {
                        let shift: RationalFunction = alpha.map_or_else(zero, RationalFunction::neg);
                        let linear: TowerPoly = TowerPoly::from_list(&[RationalFunction::one(), shift], &t);
                        let logarithm: Basic = log(&back(&linear.as_element()?, s)?)?;
                        ans = add(&[ans, mul(&[ej.as_expr()?, logarithm])?])?;
                    }
                }
            }
        }
    }
    if let Some(alpha) = alpha {
        v = shifted_back(&v, alpha)?;
    }
    let ans: Basic = add(&[ans, back(&v.as_element()?, s)?])?;
    // in the symbols of the tower (see nonlinear_polynomial)
    Ok((ans, w.as_expr()?, true))
}

/// `p(t - alpha)`: a polynomial in `s == t - alpha` in `t` (`_shifted_back`).
fn shifted_back(p: &TowerPoly, alpha: &RationalFunction) -> PolyResult<TowerPoly> {
    let linear: TowerPoly = TowerPoly::from_list(&[RationalFunction::one(), alpha.neg()], &p.gen);
    let mut result: TowerPoly = TowerPoly::zero(&p.gen);
    for coefficient in p.all_coeffs() {
        result = result.mul(&linear)?.add(&TowerPoly::ground(&coefficient, &p.gen)?)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    fn poly(e: &str) -> TowerPoly {
        TowerPoly::from_expr(&parse(e), &parse("t")).unwrap()
    }

    /// The integral of `f` in `Q(x, t)` with `Dt == dt`.
    fn integrated(dt: &str, f: &str) -> String {
        let dx: TowerPoly = TowerPoly::from_expr(&Basic::one(), &parse("x")).unwrap();
        let mut de: DifferentialExtension =
            DifferentialExtension::manual(vec![dx, poly(dt)], Vec::new(), Vec::new(), None, None, None);
        let (g, i, b) = integrate_other_monomial(&poly(f), &poly("1"), &mut de, None).unwrap();
        format!("({}, {}, {})", g, i, b)
    }

    #[test]
    fn riccati_monomials() {
        assert_eq!(integrated("x - t**2", "x - t**2 + 2*t"), "(t, Integral(2*t, x), false)");
        assert_eq!(integrated("1 - t**2", "t"), "(-log(t - 1), -1, true)");
    }

    #[test]
    fn shifts() {
        assert_eq!(shifted_back(&poly("t**2"), &rf_int(1)).unwrap(), poly("(t - 1)**2"));
    }

    // (the answers of the Python for `integrals/risch/tests/test_round29_R1.py`)
    #[test]
    fn integrals_over_other_monomials() {
        let x: Basic = parse("x");
        let mut wrong: Vec<String> = Vec::new();
        for (dt, f, answer, rest) in [
            ("1 - t**2", "t", "-x - log(t - 1)", "0"),
            ("1 - t**2", "1/(t - 1)", "-x/2 + 1/(2*t - 2)", "0"),
            ("1 - t**2", "(t - 1)**(-2)", "x/4 + (2 - t)/(4*t**2 - 8*t + 4)", "0"),
            ("1 - t**2", "t**3 + t", "-t**2/2 - 2*x - 2*log(t - 1)", "0"),
            ("t**2 - 2", "t", "sqrt(2)*x + log(t + sqrt(2))", "0"),
            ("-t**2 + x**2 + 1", "t", "-x**2/2 - log(t - x)", "0"),
            ("-t**2 + x**2 + 1", "t + (t + x)/(t - x)", "-x**2/2 - log(t - x) - 1/(-t + x)", "0"),
            ("t**2 + 1/x", "t**2 + 1/x", "t", "0"),
            ("t**2", "t", "log(x) + log((t*x + 1)/x)", "0"),
            ("t**3 - 2", "t", "2**(2/3)*log(t - 2**(1/3))/6 - 2**(2/3)*log(t**2 + 2**(1/3)*t + 2**(2/3))/12 + 2**(2/3)*sqrt(3)*atan(2**(2/3)*sqrt(3)*t/3 + sqrt(3)/3)/6", "0"),
            ("t**3 - 2", "3*t**2*(t**3 - 2) + x", "t**3 + x**2/2", "0"),
            ("t**3 - 2", "t**2 + 2*t + 1/x", "log(x) + (1/3 - 2**(2/3)/6)*log(t**2 + 2**(1/3)*t + 2**(2/3)) + (1/3 + 2**(2/3)/3)*log(t - 9*(1/3 + 2**(2/3)/3)**2/2 + 1/2 + 2**(2/3)) + 2**(2/3)*sqrt(3)*atan(2**(2/3)*sqrt(3)*t/3 + sqrt(3)/3)/3", "0"),
            ("t**3 - 2", "1/(t**3 - 2)", "-t/(6*t**3 - 12) - x/3", "0"),
            ("t**3 - 2", "x/(t**3 - 2)", "-x**2/6 + (-t**2 - 6*t*x)/(36*t**3 - 72) - 2**(2/3)*log(t - 2**(1/3))/216 + 2**(2/3)*log(t**2 + 2**(1/3)*t + 2**(2/3))/432 - 2**(2/3)*sqrt(3)*atan(2**(2/3)*sqrt(3)*t/3 + sqrt(3)/3)/216", "0"),
            ("-a + t**2", "1/(-a + t**2)", "-t/(-2*a**2 + 2*a*t**2) - x/(2*a)", "0"),
            ("-a + t**2", "x/(-a + t**2)", "(-2*t*x - 1)/(-4*a**2 + 4*a*t**2) - x**2/(4*a)", "0"),
            ("t**3 - 2", "x/(t**3 - 2)**2 + (t**2 - 2*x)/(t**3 - 2)", "29*x**2/72 + 31*2**(2/3)*log(t - 2**(1/3))/2592 - 31*2**(2/3)*log(t**2 + 2**(1/3)*t + 2**(2/3))/5184 + 31*2**(2/3)*sqrt(3)*atan(2**(2/3)*sqrt(3)*t/3 + sqrt(3)/3)/2592 + (31*t**5 + 174*t**4*x - 144*t**3 - 65*t**2 - 384*t*x + 288)/(432*t**6 - 1728*t**3 + 1728)", "0"),
            ("-a + t**2", "t", "log(-a + t**2)/2", "0"),
            ("-a + t**2", "t**3", "a*log(-a + t**2)/2 + t**2/2", "0"),
            ("-a + t**2", "1/(t - 1)", "x/(a - 1) + log(-a + t**2)/(2*(a - 1)) - log(t - 1)/(a - 1)", "0"),
            ("-a**2 + t**2", "(-a + t)**(-2)", "(-2*a + t)/(4*a**4 - 8*a**3*t + 4*a**2*t**2) + x/(4*a**2)", "0"),
            ("-a**2 + t**2", "t", "-a*x + log(-a + t)", "0"),
            ("(-a + t)*(-b + t)*(t + 1)", "t", "a*x + log(-b + t)/(b + 1) - log(t + 1)/(b + 1)", "0"),
            ("-a + t**3", "t", "RootSum(27*_t**3*a - 1, Lambda(_t, _t*log(-9*_t**2*a + t)))", "0"),
            ("t + x", "t", "t - x**2/2 + 1", "0"),
            ("t + x", "1/(t + x + 1)", "-1/(t + x + 1)", "0"),
            ("t + x", "t**2 + t*x", "t**2/2 - 1/2", "0"),
            ("t + x", "t + (t + x + 1)**(-2)", "t - x**2/2 + 1 - 1/(2*t**2 + 4*t*x + 4*t + 2*x**2 + 4*x + 2)", "0"),
            ("t/x + 1", "t", "t*x/2 - x**2/4", "0"),
            ("t/x + 1", "t**2", "t**2*x/3 - 2*t*x**2/9 + 2*x**3/27", "0"),
            ("t + 1/x", "t", "t - log(x)", "0"),
            ("-t**2 + x**2 + 1", "(t - x)**(-2)", "0", "Integral((t - x)**(-2), x)"),
            ("-t**2 + x", "t*x + 1", "0", "Integral(t*x + 1, x)"),
            ("-t**2 + x", "-t**2 + 2*t + x", "t", "Integral(2*t, x)"),
            ("-t**2 + x", "1/(t + x)", "0", "Integral(1/(t + x), x)"),
            ("2*x*(t - 1)*(t**3 - 2)", "1/(t - 1)", "0", "Integral(1/(t - 1), x)"),
            ("t + 1/x", "t**2", "0", "Integral(t**2, x)"),
            ("t**3 - 2", "t*x", "0", "Integral(t*x, x)"),
            ("t**3 - 2", "1/(x*(t**3 - 2))", "0", "Integral(1/(x*(t**3 - 2)), x)"),
            ("x*(t**3 - 2)", "1/(t**3 - 2)", "0", "Integral(1/(t**3 - 2), x)"),
            ("x*(-a + t**2)", "t", "0", "Integral(t, x)"),
            ("t + x", "1/(x*(t + x + 1))", "0", "Integral(1/(x*(t + x + 1)), x)"),
            ("t + 1/x", "t*x + 1/(t + 1)", "0", "Integral(t*x + 1/(t + 1), x)"),
        ] {
            let dx: TowerPoly = TowerPoly::from_expr(&Basic::one(), &x).unwrap();
            let integrand: RationalFunction = RationalFunction::from_expr(&parse(f)).unwrap();
            let (fa, fd) = frac_in(&integrand, &parse("t"), true).unwrap();
            let de: DifferentialExtension =
                DifferentialExtension::manual(vec![dx, poly(dt)], Vec::new(), Vec::new(), None, Some(fa), Some(fd));
            let found = super::super::risch::risch_integrate_separate(&parse(f), &x, Some(de), "log", None, "piecewise");
            let text: String = found.map_or_else(|e| format!("{:?}", e), |(a, i)| format!("({}, {})", a, i));
            if text != format!("({}, {})", answer, rest) {
                wrong.push(format!("{} {}: {}", dt, f, text));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
