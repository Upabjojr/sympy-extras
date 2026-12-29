//! Port of `sympy_extras/integrals/risch/cancellation.py`: the cancellation
//! cases of the polynomial (parametric) Risch differential equation which
//! Bronstein's book leaves out.
//!
//! The equation `Dq + b*q == c`, or its parametric form `Dq + b*q ==
//! Sum(ci*qi)` with constant `ci`, has to be solved in `k[t]` with `deg(q) <=
//! n`. Sections 6.6 and 7.1 of Bronstein's book give the cancellation cases
//! for a primitive, hyperexponential or hypertangent `t` only, the last one
//! with `sqrt(-1)` not in `k`. This module adds:
//!
//! * **Projection at a constant special point.** If `alpha` is a constant
//!   with `Dt == 0` at `t == alpha`, then `p == t - alpha` is a special
//!   polynomial and `D` commutes with the evaluation at `alpha`: `q(alpha)`
//!   solves the (parametric) Risch differential equation `Dw + b(alpha)*w ==
//!   Sum(ci*qi(alpha))` over `k`, and `h == (q - q(alpha))/p` solves `Dh + (b +
//!   Dp/p)*h == ...` with the degree bound `n - 1`. Solving the projected
//!   equations parametrically keeps every solution, so the recursion is a
//!   decision procedure for any `b` and `n` ([`prde_cancel_special`],
//!   [`cancel_special`]). It solves the hypertangent case with `sqrt(-1)` in
//!   `k` and the nonlinear monomials whose derivative has a rational root.
//! * **A root outside the field.** A root `alpha` of an irreducible quadratic
//!   factor of `Dt` over `QQ` is a constant of `k(alpha)`; the equation is
//!   solved there, and the solutions in `k` are recovered by the conjugation
//!   `alpha -> alpha'` ([`prde_cancel_conjugate`]). [`special_points`] lists
//!   the points, [`prde_cancel_at`] and [`cancel_at`] choose.
//! * **General linear monomials.** For `Dt == a*t + b0` and `b` in `k` the
//!   coefficient of `t**i` of a solution solves a Risch differential equation
//!   over `k` with `b + i*a`: the parametric descent of
//!   [`prde_cancel_liouvillian`] applies with `eta == a`; [`cancel_linear`] is
//!   its non parametric form, with [`linear_cancel_bound`] the degree bound
//!   when none is given.
//!
//! A non parametric equation is solved through its parametric form with one
//! right hand side `c`: a solution is a vector of the nullspace of the
//! constraint matrix whose first entry is `1`. This needs no uniqueness of
//! the solutions of the projected equations.
//!
//! * **A linear differential equation over C(x).** For a nonlinear monomial
//!   over `k == C(x)` without such a root (a Riccati monomial `Dt == t**2 + x`,
//!   an irreducible cubic `Dt == t**3 - 2`, a root depending on a parameter `Dt
//!   == t**2 - a`) the coefficients of `q` below the leading one `y` are linear
//!   differential expressions in `y`, and the low coefficients of the equation
//!   are linear differential equations for `y` over `C(x)`, whose rational
//!   solutions are computed by Abramov's algorithm ([`prde_cancel_ode`],
//!   [`super::ratsols`]).
//!
//! What is still missing: a nonlinear monomial over a field other than `C(x)`
//! without a constant root of `Dt` of degree at most 2 over `QQ`. There the
//! linear differential equation has coefficients in `k` and its solutions in
//! `k` are not computed ([`prde_cancel_nonlinear`] raises
//! `NotImplementedError`); Bronstein gives no algorithm (Section 6.6 treats the
//! hypertangent case only).

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet};

use super::logderivative::is_algebraic;
use super::polymatrix::FieldMatrix;
use super::prde::{all_coefficients_above, param_risch_de, parametric_log_deriv, prde_cancel_liouvillian, Fraction2};
use super::ratsols::{apply_operator, rational_solutions, OperatorEquation, MAX_DEGREE};
use super::rde::{below, is_oo, risch_de, Degree};
use super::risch::{derivation, frac_in, in_t, is_non_elementary, non_elementary, DifferentialExtension};
use super::specials::is_base_level;
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};
use crate::polys::domains::integerring::ZZ;

/// A constant root of `Dt` and, when it is not in the field, the algebraic
/// generator (`I` or `sqrt(p)`) whose conjugation fixes the field and moves
/// the root (`SpecialPoint`).
pub type SpecialPoint = (RationalFunction, Option<Basic>);

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

fn el(f: &Fraction2) -> PolyResult<RationalFunction> {
    f.0.as_element()?.div(&f.1.as_element()?)
}

/// The derivations of the tower at or below the current level.
fn derivations(de: &DifferentialExtension) -> &[TowerPoly] {
    let top: usize = (de.T.len() as i64 + de.level) as usize;
    &de.D[..=top]
}

/// Whether `sqrt(-1)` is in the field: whether `I` appears in `polys` (the
/// data of an equation) or in the derivations of the tower at or below the
/// current level.
///
/// When it does not, the constants may be taken real and `sqrt(-1)` is not in
/// the field, as Bronstein's hypertangent algorithms require (`field_has_i`).
pub fn field_has_i(de: &DifferentialExtension, polys: &[&TowerPoly]) -> bool {
    let i: [Basic; 1] = [Basic::imaginary_unit()];
    polys.iter().any(|p| p.has(&i)) || derivations(de).iter().any(|d| d.has(&i))
}

/// The algebraic constants (`I`, `sqrt(p)` for primes `p`) among the
/// generators of `polys` and of the derivations of the tower at or below the
/// current level: they generate the algebraic constants of the field
/// (`_algebraic_generators`).
fn algebraic_generators(de: &DifferentialExtension, polys: &[&TowerPoly]) -> PolyResult<BTreeSet<Basic>> {
    let mut found: BTreeSet<Basic> = BTreeSet::new();
    for p in polys.iter().copied().chain(derivations(de)) {
        found.extend(p.as_element()?.gens.iter().filter(|g| is_algebraic(g)).cloned());
    }
    Ok(found)
}

/// The primitive polynomial over `ZZ` (dense, in the generator of `d`) whose
/// roots are the roots of `d` for every value of the other generators: the
/// gcd of the polynomials in the generator multiplying each monomial of the
/// others (`[1]` when there is none) (`_constant_part`).
fn constant_part(d: &TowerPoly) -> PolyResult<Vec<Int>> {
    let a: RationalFunction = d.as_element()?;
    let Some(i) = a.gens.iter().position(|g| *g == d.gen) else {
        return Ok(vec![Int::ONE]);
    };
    let mut components: BTreeMap<Vec<u32>, BTreeMap<u32, Int>> = BTreeMap::new();
    for (m, c) in a.numer.terms.iter() {
        let key: Vec<u32> = m.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, e)| *e).collect();
        components.entry(key).or_default().insert(m[i], c.clone());
    }
    let mut g: Vec<Int> = Vec::new();
    for terms in components.values() {
        let top: u32 = terms.keys().next_back().copied().unwrap_or(0);
        let dense: Vec<Int> = (0..=top)
            .rev()
            .map(|k| terms.get(&k).cloned().unwrap_or(Int::ZERO))
            .collect();
        g = if g.is_empty() {
            dense
        } else {
            crate::polys::euclidtools::dup_gcd(&g, &dense, &ZZ)
        };
        if g.len() <= 1 {
            return Ok(vec![Int::ONE]);
        }
    }
    Ok(g)
}

/// The constant roots `alpha` of `Dt` (roots for every value of the
/// parameters of its coefficients) which [`prde_cancel_at`] can project at:
/// the rational ones in increasing order, then the roots of the irreducible
/// quadratic factors over `QQ`, each with `None` when it is in the field and
/// otherwise with an algebraic generator `g` (`I` or `sqrt(p)`) of
/// `sqrt(discriminant)` which is not in the field (`polys` are the data of
/// the equation; see [`field_has_i`]).
///
/// `t - alpha` is a special polynomial: `D(t - alpha) == Dt` is a multiple of
/// it (`special_points`).
pub fn special_points(de: &DifferentialExtension, polys: &[&TowerPoly]) -> PolyResult<Vec<SpecialPoint>> {
    let d: TowerPoly = in_t(&de.d, de)?;
    let g: Vec<Int> = constant_part(&d)?;
    if g.len() <= 1 {
        return Ok(Vec::new());
    }
    let present: BTreeSet<Basic> = algebraic_generators(de, polys)?;
    let mut rational: BTreeSet<Rat> = BTreeSet::new();
    let mut points: Vec<SpecialPoint> = Vec::new();
    let (_, factors) = crate::polys::factortools::dup_zz_factor(&g, &ZZ)?;
    for (f, _) in &factors {
        if let [a, b] = &f[..] {
            rational.insert(-Rat::from(b.clone()) / Rat::from(a.clone()));
        } else if let [a, b, c] = &f[..] {
            let discriminant: Int = b * b - Int::from(4) * a * c;
            let root: RationalFunction = RationalFunction::from_expr(&crate::core::power::pow(
                &Basic::integer(discriminant),
                &super::risch::small_rational(1, 2),
            )?)?;
            let missing: Option<Basic> = root.gens.iter().find(|h| !present.contains(h)).cloned();
            for sign in [-1, 1] {
                let theta: RationalFunction = RationalFunction::from_int(&-b.clone())
                    .add(&root.mul(&rf_int(sign))?)?
                    .div(&RationalFunction::from_int(&(Int::from(2) * a)))?;
                points.push((theta, missing.clone()));
            }
        }
    }
    let mut found: Vec<SpecialPoint> = rational
        .iter()
        .map(|r| (RationalFunction::from_fraction(r), None))
        .collect();
    // the roots in the field first
    let (inside, outside): (Vec<SpecialPoint>, Vec<SpecialPoint>) = points.into_iter().partition(|p| p.1.is_none());
    found.extend(inside);
    found.extend(outside);
    Ok(found)
}

/// The constants `alpha` of the field with `Dt == 0` at `t == alpha` which
/// [`prde_cancel_special`] can project at without extending the constants:
/// the points of [`special_points`] in the field (`constant_roots`).
pub fn constant_roots(de: &DifferentialExtension, polys: &[&TowerPoly]) -> PolyResult<Vec<RationalFunction>> {
    Ok(special_points(de, polys)?
        .into_iter()
        .filter(|(_, g)| g.is_none())
        .map(|(alpha, _)| alpha)
        .collect())
}

/// Parametric polynomial Risch differential equation by projection at a
/// constant special point.
///
/// Given an integer `n`, `b` and `Q == [q1, ..., qm]` in `k[t]`, and an
/// element `alpha` of `k` with `D(alpha) == Dt` at `t == alpha` (a constant root
/// of `Dt`, see [`constant_roots`], or any other solution in `k` of the
/// differential equation of `t`, such as the rational solutions of a Riccati
/// equation: [`super::specials::riccati_special_primes`]), return `H == [h1,
/// ..., hr]` in `k[t]` and a matrix `A` with `m + r` columns and constant
/// entries such that `Dq + b*q == Sum(ci*qi)` has a solution `q` in `k[t]`
/// with `deg(q) <= n` and constant `ci` if and only if `q == Sum(dj*hj)` with
/// `(c1, ..., cm, d1, ..., dr)` a constant solution of `A*x == 0`.
///
/// `p == t - alpha` divides `Dp == Dt - D(alpha)` (`p` is special), and for `q`
/// in `k[t]` the value `w == q(alpha)` in `k` has `Dw == (Dq)(alpha)`: writing
/// `Dq == q^D + q'*Dt` (`q^D` the derivation of the coefficients), `Dw ==
/// q^D(alpha) + q'(alpha)*D(alpha)` and `D(alpha) == Dt(alpha)`. So `w` solves
/// `Dw + b(alpha)*w == Sum(ci*qi(alpha))`: the parametric Risch differential
/// equation over `k` gives `w == Sum(dj*wj)` under
/// constraints on `(c, d)`. Then `h == (q - w)/p` is in `k[t]` with `deg(h)
/// <= n - 1` and `Dh + (b + Dp/p)*h` is `Sum(ci*(qi quo p)) - Sum(dj*((D(wj) +
/// b*wj) quo p))`: the remainders by `p` add up to the projected equation,
/// which the constraints make zero. The recursion ends at `n < 0`, where
/// `Sum(ci*qi) == 0` is required. No condition on `b` is needed
/// (`prde_cancel_special`).
pub fn prde_cancel_special(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
    alpha: &RationalFunction,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    crate::timeout::check()?;
    if is_oo(n) {
        return Err(PolyError::Value(
            "n must be a finite integer in prde_cancel_special().".to_string(),
        ));
    }
    let t: Basic = de.t.clone();
    let b: TowerPoly = in_t(b, de)?;
    let q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let m: usize = q.len();
    if n < 0 {
        // only q == 0: Sum(ci*qi) == 0
        let a0: FieldMatrix = all_coefficients_above(&q, 0, de)?;
        return Ok((Vec::new(), if a0.rows > 0 { a0 } else { FieldMatrix::zeros(1, m) }));
    }
    let p: TowerPoly = TowerPoly::from_list(&[RationalFunction::one(), alpha.neg()], &t);
    let (s, remainder) = derivation(&p, de, false)?.div(&p)?; // Dp/p
    if !remainder.is_zero() {
        return Err(PolyError::Value(format!(
            "t - ({}) is not a special polynomial in prde_cancel_special().",
            alpha
        )));
    }
    let divisions: Vec<(TowerPoly, TowerPoly)> = q.iter().map(|qi| qi.div(&p)).collect::<PolyResult<_>>()?;
    let b_alpha: RationalFunction = b.eval(alpha);
    let (values, a) = below(de, |de| {
        let (ba, bd) = frac_in(&b_alpha, &de.t, false)?;
        let g: Vec<Fraction2> = divisions
            .iter()
            .map(|(_, rem)| frac_in(&rem.nth(0), &de.t, false))
            .collect::<PolyResult<_>>()?;
        let (w, a) = param_risch_de(&ba, &bd, &g, de)?;
        let values: Vec<RationalFunction> = w.iter().map(el).collect::<PolyResult<_>>()?;
        Ok((values, a))
    })?;
    let mut h: Vec<TowerPoly> = values
        .iter()
        .map(|w| TowerPoly::ground(w, &t))
        .collect::<PolyResult<_>>()?;
    let mut qnew: Vec<TowerPoly> = divisions.into_iter().map(|(quo, _)| quo).collect();
    for r in &h {
        qnew.push(derivation(r, de, false)?.add(&b.mul(r)?)?.div(&p)?.0.neg());
    }
    let (h2, m2) = prde_cancel_special(&b.add(&s)?, &qnew, n - 1, de, alpha)?;
    for hh in &h2 {
        h.push(p.mul(hh)?);
    }
    let matrix: FieldMatrix = a.row_join(&FieldMatrix::zeros(a.rows, h2.len()))?.col_join(&m2)?;
    Ok((h, matrix))
}

/// A solution `q == Sum(dj*hj)` of an equation `Dq + b*q == c` from the
/// answer `(H, A)` of its parametric form `Dq + b*q == c1*c` (a nullspace
/// vector of `A` with `c1 == 1`), or `NonElementaryIntegralException` when
/// every solution has `c1 == 0` (`particular_solution`).
pub fn particular_solution(h: &[TowerPoly], a: &FieldMatrix, de: &DifferentialExtension) -> PolyResult<TowerPoly> {
    for v in a.nullspace()? {
        let c1: &RationalFunction = v.element(0);
        if c1.is_zero() {
            continue;
        }
        let mut q: TowerPoly = TowerPoly::zero(&de.t);
        for (j, hj) in h.iter().enumerate() {
            let dj: &RationalFunction = v.element(1 + j);
            if !dj.is_zero() {
                q = q.add(&in_t(hj, de)?.mul_ground(&dj.div(c1)?))?;
            }
        }
        return Ok(q);
    }
    Err(non_elementary(
        "The equation has no polynomial solution of the given degree.",
    ))
}

/// Polynomial Risch differential equation by projection at a constant special
/// point: either `NonElementaryIntegralException`, in which case `Dq + b*q ==
/// c` has no solution in `k[t]` with `deg(q) <= n`, or such a solution.
/// Solved through [`prde_cancel_special`] with the one right hand side `c`
/// (`cancel_special`).
pub fn cancel_special(
    b: &TowerPoly,
    c: &TowerPoly,
    n: Degree,
    de: &mut DifferentialExtension,
    alpha: &RationalFunction,
) -> PolyResult<TowerPoly> {
    let (h, a) = prde_cancel_special(b, std::slice::from_ref(c), n, de, alpha)?;
    particular_solution(&h, &a, de)
}

/// [`prde_cancel_special`] at a root `alpha` of `Dt` which is not in the
/// field: the constants extended by the algebraic generator `g` (`I` or
/// `sqrt(p)`, which is not in the field, and whose conjugation `g -> -g` moves
/// `alpha` to the other root of its quadratic factor).
///
/// The computation is over `k(alpha)`, on which the conjugation `sigma` acts
/// as the automorphism `alpha -> alpha'` with the fixed field `k`. The data
/// are fixed by `sigma`, so `sigma` maps the solutions `(c, q)` over the
/// extended constants to solutions, and those in `k` are spanned by `rho(v)`
/// and `rho(alpha*v)`, `rho(v) == (v + sigma(v))/2`, for the solutions `v`
/// given by the nullspace of the extended answer. The answer is `H` the `q`
/// of these and `A == [1 | -C]`, `C` the matrix of their `c`. (The multiplier
/// is `alpha`, not `g`, which need not be in `k(alpha)`: `g == I` for `alpha
/// == I*sqrt(2)`.) (`prde_cancel_conjugate`)
pub fn prde_cancel_conjugate(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
    alpha: &RationalFunction,
    g: &Basic,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let (h, a) = prde_cancel_special(b, q, n, de, alpha)?;
    let m: usize = q.len();
    let minus: RationalFunction = RationalFunction::from_expr(g)?.neg();
    let two: RationalFunction = rf_int(2);
    let rho = |e: &RationalFunction| -> PolyResult<RationalFunction> { e.add(&e.subs(g, &minus)?)?.div(&two) };
    let mut cs: Vec<Vec<RationalFunction>> = Vec::new();
    let mut qs: Vec<TowerPoly> = Vec::new();
    for v in a.nullspace()? {
        for w in [&RationalFunction::one(), alpha] {
            let c: Vec<RationalFunction> = (0..m).map(|i| rho(&v.element(i).mul(w)?)).collect::<PolyResult<_>>()?;
            cs.push(c);
            let mut total: TowerPoly = TowerPoly::zero(&de.t);
            for (j, hj) in h.iter().enumerate() {
                let qj: &RationalFunction = v.element(m + j);
                if !qj.is_zero() {
                    total = total.add(&in_t(hj, de)?.mul_ground(&qj.mul(w)?))?;
                }
            }
            let coefficients: Vec<RationalFunction> = total.all_coeffs().iter().map(&rho).collect::<PolyResult<_>>()?;
            qs.push(TowerPoly::from_list(&coefficients, &de.t));
        }
    }
    let l: usize = qs.len();
    if l == 0 {
        return Ok((Vec::new(), FieldMatrix::eye(m)));
    }
    let matrix: FieldMatrix = FieldMatrix::from_function(m, m + l, |i, j| {
        if j >= m {
            cs[j - m][i].neg()
        } else if i == j {
            RationalFunction::one()
        } else {
            RationalFunction::zero()
        }
    });
    Ok((qs, matrix))
}

/// The parametric equation by the projection at a point of
/// [`special_points`]: [`prde_cancel_special`] at a root in the field,
/// [`prde_cancel_conjugate`] at one outside (`prde_cancel_at`).
pub fn prde_cancel_at(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
    point: &SpecialPoint,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    match point {
        (alpha, None) => prde_cancel_special(b, q, n, de, alpha),
        (alpha, Some(g)) => prde_cancel_conjugate(b, q, n, de, alpha, g),
    }
}

/// The equation `Dq + b*q == c` (`deg(q) <= n`) by the projection at a point
/// of [`special_points`] (see [`prde_cancel_at`]), or
/// `NonElementaryIntegralException` when there is no solution (`cancel_at`).
pub fn cancel_at(
    b: &TowerPoly,
    c: &TowerPoly,
    n: Degree,
    de: &mut DifferentialExtension,
    point: &SpecialPoint,
) -> PolyResult<TowerPoly> {
    let (h, a) = prde_cancel_at(b, std::slice::from_ref(c), n, de, point)?;
    particular_solution(&h, &a, de)
}

/// `b0 - n*eta*t` for a hypertangent `t` with `Dt == eta*(t**2 + 1)`
/// (`_tan_b`).
fn tan_b(b0: &TowerPoly, n: i64, de: &DifferentialExtension) -> PolyResult<TowerPoly> {
    let square: TowerPoly = TowerPoly::from_list(
        &[
            RationalFunction::one(),
            RationalFunction::zero(),
            RationalFunction::one(),
        ],
        &de.t,
    );
    let eta: RationalFunction = in_t(&de.d, de)?.exquo(&square)?.as_element()?;
    let slope: RationalFunction = eta.mul(&RationalFunction::generator(&de.t))?.mul(&rf_int(n))?;
    TowerPoly::from_element_strict(&in_t(b0, de)?.as_element()?.sub(&slope)?, &de.t)
}

/// The parametric tangent cancellation case `Dq + (b0 - n*eta*t)*q ==
/// Sum(ci*qi)` (`Dt == eta*(t**2 + 1)`, `b0` in `k`, `deg(q) <= n`) by the
/// projection at `t == sqrt(-1)`, a constant root of `Dt`: the answer of
/// [`super::prde::prde_cancel_tan`] when `sqrt(-1)` is in `k`, where its
/// coupled system does not apply (`prde_cancel_tan_projected`).
pub fn prde_cancel_tan_projected(
    b0: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    if is_oo(n) {
        return Err(PolyError::Value(
            "n must be a finite integer in prde_cancel_tan_projected().".to_string(),
        ));
    }
    let b: TowerPoly = tan_b(b0, n, de)?;
    prde_cancel_special(&b, q, n, de, &RationalFunction::imaginary_unit())
}

/// The tangent cancellation case `Dq + (b0 - n*eta*t)*q == c` by the
/// projection at `t == sqrt(-1)` ([`cancel_special`]): the answer of
/// [`super::rde::cancel_tan`] when `sqrt(-1)` is in `k`
/// (`cancel_tan_projected`).
pub fn cancel_tan_projected(
    b0: &TowerPoly,
    c: &TowerPoly,
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<TowerPoly> {
    if is_oo(n) {
        return Err(PolyError::Value(
            "n must be a finite integer in cancel_tan_projected().".to_string(),
        ));
    }
    let b: TowerPoly = tan_b(b0, n, de)?;
    cancel_special(&b, c, n, de, &RationalFunction::imaginary_unit())
}

/// A bound on the degree of the solutions in `k[t]` of `Dq + b*q == c` for a
/// linear monomial `Dt == a*t + b0` (`a != 0`) and `b` in `k`.
///
/// `Dq + b*q` has degree at most `deg(q)`. If a solution has degree `N >
/// deg(c) + 1`, its coefficients of `t**N` and `t**(N - 1)` give `D(qN) ==
/// -(b + N*a)*qN` and `D(q(N-1)) + (b + (N - 1)*a)*q(N-1) + N*b0*qN == 0`, so `y ==
/// q(N-1)/qN` has `Dy - a*y == -N*b0`: `alpha == -y/N` is in `k` with
/// `D(alpha) == a*alpha + b0`, and `s == t - alpha` is hyperexponential.
/// Without such `alpha` (a Risch differential equation over `k`) the bound is
/// `deg(c) + 1`. With it, `q` is a polynomial of the same degree in `s`, and
/// the bound of `RdeBoundDegreeExp` (Section 6.3 of Bronstein's book) over
/// `k[s]` applies: `max(deg(c), m)` when `-b == Dz/z + m*a` for `z` in `k*` and
/// an integer `m`, `deg(c)` otherwise (`linear_cancel_bound`).
pub fn linear_cancel_bound(b: &TowerPoly, c: &TowerPoly, de: &mut DifferentialExtension) -> PolyResult<Degree> {
    let t: Basic = de.t.clone();
    let (b, c) = (in_t(b, de)?, in_t(c, de)?);
    let d: TowerPoly = in_t(&de.d, de)?;
    if d.degree(Some(&t)) != 1 || b.degree(Some(&t)) > 0 {
        return Err(PolyError::Value(
            "linear_cancel_bound() needs Dt linear in t and b in k.".to_string(),
        ));
    }
    let dc: i64 = if c.is_zero() { 0 } else { c.degree(Some(&t)) };
    let (a, b0) = (d.nth(1), d.nth(0));
    let minus_b: RationalFunction = b.nth(0).neg();
    below(de, |de| {
        let (fa, fd) = frac_in(&a.neg(), &de.t, false)?;
        let (ga, gd) = frac_in(&b0, &de.t, false)?;
        match risch_de(&fa, &fd, &ga, &gd, de) {
            Ok(_) => {}
            Err(e) if is_non_elementary(&e) => return Ok(dc + 1),
            Err(e) => return Err(e),
        }
        let (ea, ed) = frac_in(&a, &de.t, false)?;
        let (ba, bd) = frac_in(&minus_b, &de.t, false)?;
        Ok(match parametric_log_deriv(&ba, &bd, &ea, &ed, de)? {
            Some((1, m, _)) => dc.max(m),
            _ => dc,
        })
    })
}

/// Polynomial Risch differential equation, cancellation case, for a general
/// linear monomial.
///
/// Given `Dt == a*t + b0` (`a` and `b0` in `k`, `a != 0`), an integer `n` or
/// `+oo`, `b` in `k` and `c` in `k[t]`, either
/// `NonElementaryIntegralException`, in which case `Dq + b*q == c` has no
/// solution in `k[t]` with `deg(q) <= n`, or such a solution. The coefficients
/// of `t**n, ..., t**0` of `q` solve Risch differential equations over `k` with
/// `b + i*a`, parametrically ([`prde_cancel_liouvillian`] with the one right
/// hand side `c`); an infinite `n` is replaced by [`linear_cancel_bound`]
/// (`cancel_linear`).
pub fn cancel_linear(b: &TowerPoly, c: &TowerPoly, n: Degree, de: &mut DifferentialExtension) -> PolyResult<TowerPoly> {
    if c.is_zero() {
        return in_t(c, de);
    }
    let n: Degree = if is_oo(n) { linear_cancel_bound(b, c, de)? } else { n };
    let (h, a) = prde_cancel_liouvillian(b, std::slice::from_ref(c), n, de)?;
    particular_solution(&h, &a, de)
}

/// `q == Sum(ops[l]*y^(l)) + Sum(c_i*cs[i])`: a coefficient of a solution as an
/// affine expression in the leading coefficient `y` and the constants `c_i` of a
/// parametric equation (`Affine`).
#[derive(Clone, Debug)]
struct Affine {
    ops: Vec<RationalFunction>,
    cs: Vec<RationalFunction>,
}

impl Affine {
    /// `_affine_add`.
    fn add(&self, other: &Affine) -> PolyResult<Affine> {
        let zero: RationalFunction = RationalFunction::zero();
        let ops: Vec<RationalFunction> = (0..self.ops.len().max(other.ops.len()))
            .map(|l| {
                self.ops
                    .get(l)
                    .unwrap_or(&zero)
                    .add(other.ops.get(l).unwrap_or(&zero))
            })
            .collect::<PolyResult<_>>()?;
        let cs: Vec<RationalFunction> = self
            .cs
            .iter()
            .zip(&other.cs)
            .map(|(u, v)| u.add(v))
            .collect::<PolyResult<_>>()?;
        Ok(Affine { ops, cs })
    }

    /// `_affine_scale`.
    fn scale(&self, k: &RationalFunction) -> PolyResult<Affine> {
        Ok(Affine {
            ops: self.ops.iter().map(|e| e.mul(k)).collect::<PolyResult<_>>()?,
            cs: self.cs.iter().map(|e| e.mul(k)).collect::<PolyResult<_>>()?,
        })
    }

    /// `D` of the expression over `C(x)` (`Dx == 1`, the `c_i` constants):
    /// `D(a*y^(l)) == a'*y^(l) + a*y^(l + 1)` (`_affine_derivative`).
    fn derivative(&self, x: &Basic) -> PolyResult<Affine> {
        let mut ops: Vec<RationalFunction> = vec![RationalFunction::zero(); self.ops.len() + 1];
        for (l, e) in self.ops.iter().enumerate() {
            if !e.is_zero() {
                ops[l] = ops[l].add(&e.diff(x)?)?;
                ops[l + 1] = ops[l + 1].add(e)?;
            }
        }
        Ok(Affine {
            ops,
            cs: self.cs.iter().map(|e| e.diff(x)).collect::<PolyResult<_>>()?,
        })
    }
}

/// The equation `Dq + b*q == Sum(ci*qi)` of [`prde_cancel_ode`]: the
/// coefficients of its left side minus the right one, as affine expressions.
struct Coefficients<'a> {
    x: Basic,
    d: &'a TowerPoly,
    delta: i64,
    b: &'a TowerPoly,
    q: &'a [TowerPoly],
    n: i64,
}

impl Coefficients<'_> {
    /// The coefficient of `t**e` without the term of `q_skip`, `solution` the
    /// coefficients of the solution known so far.
    fn at(&self, e: i64, skip: Option<i64>, solution: &BTreeMap<i64, Affine>) -> PolyResult<Affine> {
        let mut total: Affine = Affine {
            ops: Vec::new(),
            cs: self.q.iter().map(|qi| qi.nth(e).neg()).collect(),
        };
        let known = |j: i64| -> PolyResult<&Affine> {
            solution
                .get(&j)
                .ok_or_else(|| PolyError::Value(format!("the coefficient {} of the solution is not known", j)))
        };
        if e <= self.n {
            total = total.add(&known(e)?.derivative(&self.x)?)?;
        }
        for j in (e - self.delta + 1).max(0)..=self.n.min(e + 1) {
            if Some(j) == skip {
                continue;
            }
            let mut factor: RationalFunction = self.d.nth(e - j + 1).mul(&rf_int(j))?;
            if e - j < self.delta && e - j >= 0 {
                factor = factor.add(&self.b.nth(e - j))?;
            }
            if !factor.is_zero() {
                total = total.add(&known(j)?.scale(&factor)?)?;
            }
        }
        Ok(total)
    }
}

/// The parametric cancellation case of a nonlinear monomial over `C(x)` by a
/// linear differential equation for the leading coefficient.
///
/// `t` is a monomial over `k == C(x)` with `Dt == Sum(d_i*t**i)` of degree
/// `delta >= 2`, `b` in `k[t]` has degree `delta - 1` and `lc(b) == -n*lc(Dt)`:
/// the leading coefficients of `Dq` and `b*q` cancel for `q` of degree `n`.
/// Returns `(H, A)` as [`prde_cancel_special`] does, for `Dq + b*q ==
/// Sum(ci*qi)` with `deg(q) <= n`.
///
/// The coefficient of `t**e` of `Dq + b*q - Sum(ci*qi)` is `D(q_e) +
/// Sum((j*d_(e - j + 1) + b_(e - j))*q_j) - C_e`, where the lowest index `j == e
/// - delta + 1` has the coefficient `(j - n)*d_delta`, nonzero for `j < n`. So
/// the equations of the degrees `n + delta - 2`, ..., `delta - 1` give `q_(n -
/// 1)`, ..., `q_0` as linear differential expressions in `y == q_n` and the
/// `c_i`; the equations of the degrees `delta - 2`, ..., `0` are then linear
/// differential equations for `y` over `C(x)` (the first one of order `n + 1`),
/// and those above `n + delta - 2` linear conditions on the `c_i`. Their
/// rational solutions ([`rational_solutions`]) are all the solutions. This needs
/// no special polynomial (Bronstein's book solves the cancellation case of the
/// hypertangent monomials only, Section 6.6; for the Riccati monomial `Dt == x -
/// t**2`, `t == Ai'(x)/Ai(x)`, the equation is that of the symmetric powers of
/// Airy's operator) (`prde_cancel_ode`).
pub fn prde_cancel_ode(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    if is_oo(n) || !is_base_level(de) {
        return Err(PolyError::Value(
            "prde_cancel_ode() needs a finite n and a monomial over C(x)".to_string(),
        ));
    }
    let x: Basic = de.T[0].clone();
    let t: Basic = de.t.clone();
    let d: TowerPoly = in_t(&de.d, de)?;
    let delta: i64 = d.degree(None);
    let b: TowerPoly = in_t(b, de)?;
    let q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let m: usize = q.len();
    if delta < 2 || b.degree(None) != delta - 1 || !b.LC().add(&d.LC().mul(&rf_int(n))?)?.is_zero() {
        return Err(PolyError::Value(
            "prde_cancel_ode() needs deg(b) == deg(Dt) - 1 and lc(b) == -n*lc(Dt)".to_string(),
        ));
    }
    let coefficients: Coefficients = Coefficients {
        x: x.clone(),
        d: &d,
        delta,
        b: &b,
        q: &q,
        n,
    };
    let mut solution: BTreeMap<i64, Affine> = BTreeMap::new();
    solution.insert(
        n,
        Affine {
            ops: vec![RationalFunction::one()],
            cs: vec![RationalFunction::zero(); m],
        },
    );
    for e in ((delta - 1)..=(n + delta - 2)).rev() {
        crate::timeout::check()?;
        let j0: i64 = e - delta + 1;
        let rest: Affine = coefficients.at(e, Some(j0), &solution)?;
        let factor: RationalFunction = d.LC().mul(&rf_int(j0 - n))?.invert()?.neg();
        solution.insert(j0, rest.scale(&factor)?);
    }
    let top: i64 = q
        .iter()
        .filter(|qi| !qi.is_zero())
        .map(|qi| qi.degree(None))
        .fold(n + delta - 1, i64::max);
    let mut equations: Vec<OperatorEquation> = Vec::new();
    for e in (0..delta - 1).chain(n + delta - 1..=top) {
        let found: Affine = coefficients.at(e, None, &solution)?;
        equations.push((found.ops, found.cs.iter().map(RationalFunction::neg).collect()));
    }
    let mut cs: Vec<Vec<RationalFunction>> = Vec::new();
    let mut qs: Vec<TowerPoly> = Vec::new();
    for (c, y) in rational_solutions(&equations, m, &x, MAX_DEGREE)? {
        let mut found: Vec<RationalFunction> = Vec::new();
        for affine in solution.range(0..).rev().map(|(_, affine)| affine) {
            let mut value: RationalFunction = apply_operator(&affine.ops, &y, &x)?;
            for (ci, part) in c.iter().zip(&affine.cs) {
                if !ci.is_zero() && !part.is_zero() {
                    value = value.add(&ci.mul(part)?)?;
                }
            }
            found.push(value);
        }
        cs.push(c);
        qs.push(TowerPoly::from_list(&found, &t));
    }
    if qs.is_empty() {
        return Ok((Vec::new(), FieldMatrix::eye(m)));
    }
    let matrix: FieldMatrix = FieldMatrix::from_function(m, m + qs.len(), |i, j| {
        if j >= m {
            cs[j - m][i].neg()
        } else if i == j {
            RationalFunction::one()
        } else {
            RationalFunction::zero()
        }
    });
    Ok((qs, matrix))
}

/// The parametric cancellation case of a nonlinear monomial (`deg(b) == deg(Dt)
/// - 1`, `n == -lc(b)/lc(Dt)`), as [`prde_cancel_special`] answers it: by the
/// projection at a constant root of `Dt` ([`special_points`]), over `C(x)` by the
/// linear differential equation of the leading coefficient
/// ([`prde_cancel_ode`]). `NotImplementedError` otherwise (over other fields
/// without a constant root of `Dt`) (`prde_cancel_nonlinear`).
pub fn prde_cancel_nonlinear(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let data: Vec<&TowerPoly> = std::iter::once(b).chain(q).collect();
    if let Some(point) = special_points(de, &data)?.first() {
        return prde_cancel_at(b, q, n, de, point);
    }
    if is_base_level(de) {
        return prde_cancel_ode(b, q, n, de);
    }
    Err(PolyError::NotImplemented(
        "The cancellation case of a nonlinear monomial over a field other than C(x) without a constant root of its \
         derivative is not implemented: it asks for the solutions in k of linear differential equations."
            .to_string(),
    ))
}

/// The non parametric form of [`prde_cancel_nonlinear`]: a solution of `Dq + b*q
/// == c` with `deg(q) <= n`, or `NonElementaryIntegralException` when there is
/// none (`cancel_nonlinear`).
pub fn cancel_nonlinear(
    b: &TowerPoly,
    c: &TowerPoly,
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<TowerPoly> {
    let (h, a) = prde_cancel_nonlinear(b, std::slice::from_ref(c), n, de)?;
    particular_solution(&h, &a, de)
}
