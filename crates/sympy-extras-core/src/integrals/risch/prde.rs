//! Port of `sympy_extras/integrals/risch/prde.py`: the parametric Risch
//! differential equation (Bronstein, chapter 7), limited integration, the
//! parametric logarithmic derivative problem and the structure theorems
//! (`is_deriv_k`, `is_log_deriv_k_t_radical` and their tangent analogues).

#![allow(non_snake_case, clippy::type_complexity, clippy::too_many_arguments)]

use super::constants::normalize_constants;
use super::logderivative::rational_constant_solutions;
use super::polymatrix::FieldMatrix;
use super::rde::{
    below, bound_degree, finite, is_oo, no_cancel_equal_applies, order_at, order_at_oo, rational_roots,
    special_denom_cancel_bound, weak_normalizer, Degree,
};
use super::risch::{
    derivation, derivation_element, frac_in, frac_in_pair, gcdex_diophantine, in_t, residue_derivation_element,
    residue_reduce, splitfactor, unique_dummy, Case, DifferentialExtension, Extension,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{Int, Rat};

/// A fraction of polynomials `(numerator, denominator)`.
pub type Fraction2 = (TowerPoly, TowerPoly);
/// Pairs `(term, coefficient)`.
pub type Terms = Vec<(Basic, Basic)>;

fn zero() -> RationalFunction {
    RationalFunction::zero()
}
fn one() -> RationalFunction {
    RationalFunction::one()
}
fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}
fn el(a: &TowerPoly, d: &TowerPoly) -> PolyResult<RationalFunction> {
    a.as_element()?.div(&d.as_element()?)
}
fn poly(e: &RationalFunction, de: &DifferentialExtension) -> PolyResult<TowerPoly> {
    TowerPoly::from_element_strict(e, &de.t)
}
fn number(q: &Rat) -> Basic {
    Basic::from_rational(q.clone())
}
fn lcm_polys(polys: &[TowerPoly], start: &TowerPoly) -> PolyResult<TowerPoly> {
    let mut acc: TowerPoly = start.clone();
    for p in polys {
        acc = acc.lcm(p)?;
    }
    Ok(acc)
}
fn ilcm(a: &Int, b: &Int) -> Int {
    use dashu_base::Gcd;
    if *a == Int::ZERO || *b == Int::ZERO {
        return Int::ZERO;
    }
    let g: Int = Int::from(a.gcd(b));
    let v: Int = (a / &g) * b;
    if v < Int::ZERO {
        -v
    } else {
        v
    }
}
fn denominator(r: &Rat) -> Int {
    crate::numbers::denom(r)
}
fn numerator(r: &Rat) -> Int {
    crate::numbers::numer(r)
}
fn to_i64(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::Value("an integer too large".to_string()))
}
fn t2_1(t: &Basic) -> TowerPoly {
    TowerPoly::from_list(&[one(), zero(), one()], t)
}
fn monomial_t(t: &Basic) -> TowerPoly {
    TowerPoly::monomial(t, 1, &one())
}
fn imaginary() -> RationalFunction {
    RationalFunction::imaginary_unit()
}
fn caught_not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// The normal part of the denominator, parametric (`prde_normal_denom`).
pub fn prde_normal_denom(
    fa: &TowerPoly,
    fd: &TowerPoly,
    g: &[Fraction2],
    de: &DifferentialExtension,
) -> PolyResult<(TowerPoly, Fraction2, Vec<Fraction2>, TowerPoly)> {
    // dn is the normal part of the denominator of f in lowest terms
    // (sympy/sympy#32193 RD2)
    let (fa, fd) = in_t(fa, de)?.cancel(&in_t(fd, de)?)?;
    let (dn, _ds) = splitfactor(&fd, de, false)?;
    let gds: Vec<TowerPoly> = g.iter().map(|(_, d)| in_t(d, de)).collect::<PolyResult<_>>()?;
    let gd: TowerPoly = lcm_polys(&gds, &TowerPoly::one(&de.t))?;
    let (en, _es) = splitfactor(&gd, de, false)?;
    let p: TowerPoly = dn.gcd(&en)?;
    let h: TowerPoly = en.gcd(&en.diff(Some(&de.t))?)?.quo(&p.gcd(&p.diff(Some(&de.t))?)?)?;
    let a: TowerPoly = dn.mul(&h)?;
    let c: TowerPoly = a.mul(&h)?;
    let ba: TowerPoly = a.mul(&fa)?.sub(&dn.mul(&derivation(&h, de, false)?)?.mul(&fd)?)?;
    let (ba, bd) = ba.cancel(&fd)?;
    let mut out: Vec<Fraction2> = Vec::new();
    for (ga, gd_) in g {
        out.push(c.mul(&in_t(ga, de)?)?.cancel(&in_t(gd_, de)?)?);
    }
    Ok((a, (ba, bd), out, h))
}

/// The real and imaginary parts of `ba/bd` at `gen = sqrt(-1)`
/// (`real_imag`): `(real, imag, denominator)`.
pub fn real_imag(ba: &TowerPoly, bd: &TowerPoly, gen: &Basic) -> PolyResult<(TowerPoly, TowerPoly, TowerPoly)> {
    let parts = |p: &TowerPoly| -> PolyResult<(RationalFunction, RationalFunction)> {
        let (mut real, mut imag) = (zero(), zero());
        for (k, c) in p.as_poly_strict(gen)?.terms() {
            match k % 4 {
                0 => real = real.add(&c)?,
                2 => real = real.sub(&c)?,
                1 => imag = imag.add(&c)?,
                _ => imag = imag.sub(&c)?,
            }
        }
        Ok((real, imag))
    };
    let (bd_real, bd_imag) = parts(bd)?;
    let (ba_real, ba_imag) = parts(ba)?;
    let real_part: TowerPoly = TowerPoly::ground(&ba_real.mul(&bd_real)?.add(&ba_imag.mul(&bd_imag)?)?, gen)?;
    let imag_part: TowerPoly = TowerPoly::ground(&ba_imag.mul(&bd_real)?.sub(&ba_real.mul(&bd_imag)?)?, gen)?;
    let denom: TowerPoly = TowerPoly::ground(&bd_real.mul(&bd_real)?.add(&bd_imag.mul(&bd_imag)?)?, gen)?;
    Ok((real_part, imag_part, denom))
}

/// The special part of the denominator, parametric (`prde_special_denom`).
///
/// For the linear monomials (`other_linear`), the hypertangent monomials with
/// `sqrt(-1)` in the field and the nonlinear monomials whose special
/// polynomials are known to be of degree one and of the first kind, the
/// special polynomials are treated as `t` is in the hyperexponential case
/// ([`super::specials::prde_special_denom_degree_one`]), and so are those of
/// higher degree with constant coefficients (`t**3 - 2`, `t**2 - a` over
/// `C(x)`); a nonlinear monomial whose special polynomials are not known raises
/// `NotImplementedError`.
pub fn prde_special_denom(
    a: &TowerPoly,
    ba: &TowerPoly,
    bd: &TowerPoly,
    g: &[Fraction2],
    de: &mut DifferentialExtension,
    case: Option<Case>,
) -> PolyResult<(TowerPoly, TowerPoly, Vec<Fraction2>, TowerPoly)> {
    let case: Case = case.unwrap_or(de.case);
    if matches!(case, Case::Tan | Case::OtherLinear | Case::OtherNonlinear) {
        use super::specials::{has_sqrt_minus_one, prde_special_denom_degree_one, special_primes_and_others};
        let mut polys: Vec<&TowerPoly> = vec![a, ba, bd];
        for (ga, gd) in g {
            polys.push(ga);
            polys.push(gd);
        }
        if case != Case::Tan || has_sqrt_minus_one(de, &polys) {
            let (primes, others) = special_primes_and_others(de, &polys)?;
            return prde_special_denom_degree_one(a, ba, bd, g, &primes, de, &others);
        }
    }
    let p: TowerPoly = match case {
        Case::Exp => monomial_t(&de.t),
        Case::Tan => t2_1(&de.t),
        Case::Primitive | Case::Base => {
            return Ok((a.clone(), ba.quo(bd)?, g.to_vec(), TowerPoly::one(&de.t)));
        }
        // treated above
        Case::OtherLinear | Case::OtherNonlinear => {
            return Err(PolyError::Value(format!("unexpected case {}", case.name())));
        }
    };
    let t: Basic = de.t.clone();
    let nb: Degree = order_at(ba, &p, &t)? - order_at(bd, &p, &t)?;
    let mut nc: Degree = super::rde::OO;
    for (ga, gd) in g {
        nc = nc.min(order_at(ga, &p, &t)? - order_at(gd, &p, &t)?);
    }
    let mut n: Degree = 0.min(nc - 0.min(nb));
    if nb == 0 {
        n = special_denom_cancel_bound(a, ba, bd, n, de, case)?;
    }
    let big_n: Degree = 0.max(-nb);
    let p_n: TowerPoly = p.pow(big_n as usize);
    let pn: TowerPoly = p.pow((-n) as usize);
    let big_a: TowerPoly = a.mul(&p_n)?;
    let big_b: TowerPoly = ba.mul(&p_n.quo(bd)?)?.add(
        &a.mul(&derivation(&p, de, false)?.quo(&p)?)?
            .mul(&p_n)?
            .mul_ground(&rf_int(n)),
    )?;
    let mut out: Vec<Fraction2> = Vec::new();
    for (ga, gd) in g {
        out.push(in_t(ga, de)?.mul(&p_n)?.mul(&pn)?.cancel(&in_t(gd, de)?)?);
    }
    Ok((big_a, big_b, out, pn))
}

/// The linear constraints on the constants for the parametric equation
/// (`prde_linear_constraints`).
pub fn prde_linear_constraints(
    g: &[Fraction2],
    de: &DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let m: usize = g.len();
    let gds: Vec<TowerPoly> = g.iter().map(|(_, d)| in_t(d, de)).collect::<PolyResult<_>>()?;
    let d: TowerPoly = lcm_polys(&gds[1..], &gds[0])?;
    let mut q: Vec<(TowerPoly, TowerPoly)> = Vec::new();
    for (ga, gd) in g {
        q.push(in_t(ga, de)?.mul(&d.quo(&in_t(gd, de)?)?)?.div(&d)?);
    }
    let big_m: FieldMatrix = if !q.iter().all(|(_, r)| r.is_zero()) {
        let n: i64 = q.iter().map(|(_, r)| r.degree(Some(&de.t))).max().unwrap_or(0);
        FieldMatrix::from_function((n + 1) as usize, m, |i, j| q[j].1.nth(i as i64))
    } else {
        FieldMatrix::new(0, m, Vec::new())?
    };
    Ok((q.into_iter().map(|(a, _)| a).collect(), big_m))
}

/// The quotients by `d` and the linear constraints making the remainders
/// zero (`poly_linear_constraints`).
pub fn poly_linear_constraints(p: &[TowerPoly], d: &TowerPoly) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let m: usize = p.len();
    let divs: Vec<(TowerPoly, TowerPoly)> = p.iter().map(|pi| pi.div(d)).collect::<PolyResult<_>>()?;
    let q: Vec<TowerPoly> = divs.iter().map(|(a, _)| a.clone()).collect();
    let r: Vec<TowerPoly> = divs.into_iter().map(|(_, b)| b).collect();
    let big_m: FieldMatrix = if !r.iter().all(|ri| ri.is_zero()) {
        let n: i64 = r.iter().map(|ri| ri.degree(None)).max().unwrap_or(0);
        FieldMatrix::from_function((n + 1) as usize, m, |i, j| r[j].nth(i as i64))
    } else {
        FieldMatrix::new(0, m, Vec::new())?
    };
    Ok((q, big_m))
}

/// The system `A x = u` made one over the constants (`constant_system`).
pub fn constant_system(
    a: &FieldMatrix,
    u: &FieldMatrix,
    de: &DifferentialExtension,
) -> PolyResult<(FieldMatrix, FieldMatrix)> {
    if a.is_empty() {
        return Ok((a.clone(), u.clone()));
    }
    let (au, _) = a.row_join(u)?.rref()?;
    let rows: Vec<usize> = (0..au.rows).collect();
    let mut big_a: FieldMatrix = au.submatrix(&rows, &(0..au.cols - 1).collect::<Vec<_>>());
    let mut big_u: FieldMatrix = au.submatrix(&rows, &[au.cols - 1]);
    let d = |x: &RationalFunction| derivation_element(x, de, false);
    let passes: usize = (au.rows + 1) * (au.cols + 1) * (de.T.len() + 1) + 10;
    let mut done: bool = false;
    for _ in 0..passes {
        crate::timeout::check()?;
        let mut found: Option<(usize, usize)> = None;
        'search: for j in 0..big_a.cols {
            for i in 0..big_a.rows {
                if big_a.entry(i as i64, j as i64)?.has(&de.T) {
                    found = Some((i, j));
                    break 'search;
                }
            }
        }
        let Some((i, j)) = found else {
            done = true;
            break;
        };
        let ri: FieldMatrix = big_a.row(i);
        let daij: RationalFunction = d(big_a.entry(i as i64, j as i64)?)?;
        let rm1: FieldMatrix = ri.applyfunc(|e| d(e)?.div(&daij))?;
        let um1: RationalFunction = d(big_u.entry(i as i64, 0)?)?.div(&daij)?;
        let aj: FieldMatrix = big_a.col(j);
        big_a = big_a.sub(&aj.mul(&rm1)?)?;
        big_u = big_u.sub(&aj.scale(&um1)?)?;
        big_a = big_a.col_join(&rm1)?;
        big_u = big_u.col_join(&FieldMatrix::column(&[um1]))?;
    }
    if !done {
        return Err(PolyError::Value(
            "constant_system() did not reach a constant system.".to_string(),
        ));
    }
    Ok((big_a, big_u))
}

/// Rothstein's SPDE, parametric (`prde_spde`).
pub fn prde_spde(
    a: &TowerPoly,
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, Vec<TowerPoly>, Vec<TowerPoly>, Degree)> {
    let (a, b) = (in_t(a, de)?, in_t(b, de)?);
    let mut r: Vec<TowerPoly> = Vec::new();
    let mut z: Vec<TowerPoly> = Vec::new();
    for qi in q {
        let (ri, zi) = gcdex_diophantine(&b, &a, &in_t(qi, de)?)?;
        r.push(ri);
        z.push(zi);
    }
    let big_b: TowerPoly = b.add(&derivation(&a, de, false)?)?;
    let mut qq: Vec<TowerPoly> = Vec::new();
    for (ri, zi) in r.iter().zip(&z) {
        qq.push(zi.sub(&derivation(ri, de, false)?)?);
    }
    let n1: Degree = n - a.degree(Some(&de.t));
    Ok((a, big_b, qq, r, n1))
}

fn constraints(q: &[TowerPoly], de: &DifferentialExtension) -> PolyResult<FieldMatrix> {
    let m: usize = q.len();
    let dc: i64 = if q.iter().all(|qi| qi.is_zero()) {
        -1
    } else {
        q.iter().map(|qi| qi.degree(Some(&de.t))).max().unwrap_or(-1)
    };
    let big_m: FieldMatrix = FieldMatrix::from_function((dc + 1) as usize, m, |i, j| q[j].nth(i as i64));
    Ok(constant_system(&big_m, &FieldMatrix::zeros((dc + 1) as usize, 1), de)?.0)
}

fn with_identity(a: FieldMatrix, m: usize) -> PolyResult<FieldMatrix> {
    let c: FieldMatrix = FieldMatrix::eye(m);
    a.row_join(&FieldMatrix::zeros(a.rows, m))?
        .col_join(&c.row_join(&c.neg())?)
}

/// `deg b` large, parametric (`prde_no_cancel_b_large`).
pub fn prde_no_cancel_b_large(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let b: TowerPoly = in_t(b, de)?;
    let mut q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let db: i64 = b.degree(Some(&de.t));
    let m: usize = q.len();
    let mut h: Vec<TowerPoly> = vec![TowerPoly::zero(&de.t); m];
    for big_n in (0..=finite(n)?).rev() {
        for i in 0..m {
            let si: RationalFunction = q[i].nth(big_n + db).div(&b.LC())?;
            let sitn: TowerPoly = TowerPoly::monomial(&de.t, big_n as usize, &si);
            h[i] = h[i].add(&sitn)?;
            q[i] = q[i].sub(&derivation(&sitn, de, false)?)?.sub(&b.mul(&sitn)?)?;
        }
    }
    let a: FieldMatrix = constraints(&q, de)?;
    Ok((h, with_identity(a, m)?))
}

/// `deg b` small, parametric (`prde_no_cancel_b_small`).
pub fn prde_no_cancel_b_small(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let b: TowerPoly = in_t(b, de)?;
    let mut q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let m: usize = q.len();
    let t: Basic = de.t.clone();
    let mut h: Vec<TowerPoly> = vec![TowerPoly::zero(&t); m];
    for big_n in (1..=finite(n)?).rev() {
        for i in 0..m {
            let si: RationalFunction = q[i]
                .nth(big_n + de.d.degree(Some(&t)) - 1)
                .div(&de.d.LC().mul(&rf_int(big_n))?)?;
            let sitn: TowerPoly = TowerPoly::monomial(&t, big_n as usize, &si);
            h[i] = h[i].add(&sitn)?;
            q[i] = q[i].sub(&derivation(&sitn, de, false)?)?.sub(&b.mul(&sitn)?)?;
        }
    }
    if b.degree(Some(&t)) > 0 {
        for i in 0..m {
            let si_p: TowerPoly = TowerPoly::ground(&q[i].nth(b.degree(Some(&t))).div(&b.LC())?, &t)?;
            h[i] = h[i].add(&si_p)?;
            q[i] = q[i].sub(&derivation(&si_p, de, false)?)?.sub(&b.mul(&si_p)?)?;
        }
        let a: FieldMatrix = constraints(&q, de)?;
        return Ok((h, with_identity(a, m)?));
    }
    let (f_polys, big_b): (Vec<TowerPoly>, FieldMatrix) = if de.case != Case::Base {
        let (f, big_b) = below(de, |de| {
            let t0: Basic = de.t.clone();
            let (ba, bd) = frac_in_pair(&b, &TowerPoly::one(&b.gen), &t0, false)?;
            let q0: Vec<Fraction2> = q
                .iter()
                .map(|qi| frac_in(&qi.TC(), &t0, false))
                .collect::<PolyResult<_>>()?;
            param_risch_de(&ba, &bd, &q0, de)
        })?;
        let polys: Vec<TowerPoly> = f
            .iter()
            .map(|(fa, fd)| TowerPoly::from_element_strict(&el(fa, fd)?, &t))
            .collect::<PolyResult<_>>()?;
        (polys, big_b)
    } else {
        let mut row: Vec<RationalFunction> = q.iter().map(|qi| qi.TC()).collect();
        row.push(zero());
        (vec![TowerPoly::one(&t)], FieldMatrix::row_vector(&row))
    };
    let d: i64 = q.iter().map(|qi| qi.degree(Some(&t))).max().unwrap_or(-1);
    let a: FieldMatrix = if d > 0 {
        let big_m: FieldMatrix = FieldMatrix::from_function(d as usize, m, |i, j| q[j].nth(i as i64 + 1));
        constant_system(&big_m, &FieldMatrix::zeros(d as usize, 1), de)?.0
    } else {
        FieldMatrix::new(0, m, Vec::new())?
    };
    let r: usize = f_polys.len();
    let im: FieldMatrix = FieldMatrix::eye(m);
    let a: FieldMatrix = a.row_join(&FieldMatrix::zeros(a.rows, r + m))?;
    let big_b: FieldMatrix = big_b.row_join(&FieldMatrix::zeros(big_b.rows, m))?;
    let c: FieldMatrix = im.row_join(&FieldMatrix::zeros(m, r))?.row_join(&im.neg())?;
    let mut all: Vec<TowerPoly> = f_polys;
    all.extend(h);
    Ok((all, a.col_join(&big_b)?.col_join(&c)?))
}

/// `deg b == deg Dt - 1`, parametric (`prde_no_cancel_b_equal`).
pub fn prde_no_cancel_b_equal(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let b: TowerPoly = in_t(b, de)?;
    let m: usize = q.len();
    let mut q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let t: Basic = de.t.clone();
    let delta: i64 = de.d.degree(Some(&t));
    let lam: RationalFunction = de.d.LC();
    let mc: Option<i64> = b.LC().neg().div(&lam)?.as_int().and_then(|v| i64::try_from(&v).ok());
    let big_m: i64 = match mc {
        Some(v) if v > 0 && v <= n => v,
        _ => -1,
    };
    let mut h: Vec<TowerPoly> = vec![TowerPoly::zero(&t); m];
    let mut big_n: i64 = finite(n)?;
    while big_n > big_m {
        let u: RationalFunction = lam.mul(&rf_int(big_n))?.add(&b.LC())?;
        for i in 0..m {
            let si: RationalFunction = q[i].nth(big_n + delta - 1).div(&u)?;
            let sitn: TowerPoly = TowerPoly::monomial(&t, big_n as usize, &si);
            h[i] = h[i].add(&sitn)?;
            q[i] = q[i].sub(&derivation(&sitn, de, false)?)?.sub(&b.mul(&sitn)?)?;
        }
        big_n -= 1;
    }
    if big_m == -1 {
        let a: FieldMatrix = constraints(&q, de)?;
        return Ok((h, with_identity(a, m)?));
    }
    let (f, big_b) = param_poly_risch_de(&TowerPoly::one(&t), &b, &q, big_m, de)?;
    let r: usize = f.len();
    let bc: FieldMatrix = FieldMatrix::from_function(big_b.rows, m, |i, j| {
        big_b.entry(i as i64, j as i64).cloned().unwrap_or_else(|_| zero())
    });
    let bd: FieldMatrix = FieldMatrix::from_function(big_b.rows, r, |i, j| {
        big_b
            .entry(i as i64, (m + j) as i64)
            .cloned()
            .unwrap_or_else(|_| zero())
    });
    let top: FieldMatrix = FieldMatrix::eye(m)
        .row_join(&FieldMatrix::eye(m).neg())?
        .row_join(&FieldMatrix::zeros(m, r))?;
    let bottom: FieldMatrix = bc.row_join(&FieldMatrix::zeros(big_b.rows, m))?.row_join(&bd)?;
    let mut all: Vec<TowerPoly> = h;
    all.extend(f);
    Ok((all, top.col_join(&bottom)?))
}

/// The cancellation cases of a linear monomial, parametric
/// (`prde_cancel_liouvillian`).
///
/// Given `Dt == a*t + b0` (`a` and `b0` in `k`: a primitive `t` has `a == 0`, a
/// hyperexponential one `b0 == 0`, and the `other_linear` case is a general
/// linear monomial), an integer `n`, `b` in `k` and `q1, ..., qm` in `k[t]`,
/// `h1, ..., hr` in `k[t]` and a matrix `A` with `m + r` columns and constant
/// entries such that `Dq + b*q == Sum(ci*qi)` has a solution `q` in `k[t]` of
/// degree at most `n` with constant `ci` if and only if `q == Sum(dj*hj)` with
/// constant `dj` and `A*(c1, ..., cm, d1, ..., dr) == 0`. The coefficient of
/// `t**i` of `q` solves a parametric Risch differential equation over `k` with
/// `b + i*a`, its right hand side corrected by the coefficients above, from `i
/// == n` down to `0`. `Dq + b*q` has degree at most `deg(q)`, so the
/// coefficients of `Sum(ci*qi)` above `n` must vanish, which the last rows of
/// `A` require.
///
/// The solutions are kept as a basis of the space of the pairs `(c, q)` solving the
/// equation at the degrees done so far ([`Generators`]): each degree solves its
/// equation with one right hand side per element of the basis and replaces the basis by
/// the one of the new solution space. The book's descent appends the new unknowns of
/// each degree to the right hand sides instead, which doubles their number at each
/// degree and at each level of the tower below (a relation matrix of 9862 x 19724
/// entries, out of memory, for `erf(x)*erf(2*x)*erf(3*x)`); the basis has at most `m`
/// elements plus one for each degree done. The answer is `h` the solutions of the basis
/// and `A == [I | -C]`, `C` the constants `c` of the basis: `c == C*d`, `q ==
/// Sum(dj*hj)`.
pub fn prde_cancel_liouvillian(
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    if !matches!(de.case, Case::Primitive | Case::Exp | Case::OtherLinear) {
        return Err(PolyError::Value(format!(
            "case must be 'primitive', 'exp' or 'other_linear', not {}.",
            de.case.name()
        )));
    }
    let b: TowerPoly = in_t(b, de)?;
    let q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let t: Basic = de.t.clone();
    let m0: usize = q.len();
    // The coefficients of Sum(ci*qi) above n (they used to be ignored, so
    // that Dq + q == c1*t**2 with n == 1 over t == exp(x) was accepted with
    // c1 == 1 and q == 0).
    let nn: i64 = finite(n)?;
    let above: FieldMatrix = all_coefficients_above(&q, nn + 1, de)?;
    // The coefficient of t**i satisfies the equation D(q_i) + (b + i*eta)*q_i
    // == rhs_i over k, where eta == a is the coefficient of t in Dt (Dt/t for
    // a hyperexponential t, 0 for a primitive one).
    let eta: RationalFunction = in_t(&de.d, de)?.nth(1);
    if n < 0 {
        return Ok((
            Vec::new(),
            if above.rows > 0 {
                above
            } else {
                FieldMatrix::zeros(1, m0)
            },
        ));
    }
    let b_element: RationalFunction = b.as_element()?;
    let mut basis: Generators = Generators::start(&q, &above, &t)?;
    for i in (0..=nn).rev() {
        crate::timeout::check()?;
        // (with no element left, c == 0 and q has no term of the degrees
        // done: a zero element, whose rows step() drops, so that the
        // homogeneous equations of the lower degrees are solved still)
        basis = basis.padded();
        // (below: assuming that we can solve such problems over k (not k[t]))
        let be: RationalFunction = b_element.add(&eta.mul(&rf_int(i))?)?;
        let coefficients: Vec<RationalFunction> = basis.rhs.iter().map(|r| r.nth(i)).collect();
        let (fi_fractions, ai) = below(de, |de| {
            let (ba, bd) = frac_in(&be, &de.t, false)?;
            let qy: Vec<Fraction2> = coefficients
                .iter()
                .map(|c| frac_in(c, &de.t, false))
                .collect::<PolyResult<_>>()?;
            param_risch_de(&ba, &bd, &qy, de)
        })?;
        let power: TowerPoly = TowerPoly::monomial(&t, i as usize, &one());
        let fi: Vec<TowerPoly> = fi_fractions
            .iter()
            .map(|(fa, fd)| TowerPoly::from_element_strict(&el(fa, fd)?, &t)?.mul(&power))
            .collect::<PolyResult<_>>()?;
        // Substituting q == d*h + q_rest into Dq + b*q == Sum(ci*qi)
        // leaves the residual equation
        // D(q_rest) + b*q_rest == Sum(ci*qi) - d*(D(h) + b*h)
        // (see the equation following (7.17) in Section 7.1; the sign of
        // the b*h term is misprinted as a minus in the 1st edition).
        let images: Vec<TowerPoly> = fi
            .iter()
            .map(|h| derivation(h, de, false)?.add(&b.mul(h)?))
            .collect::<PolyResult<_>>()?;
        let w: Vec<Vec<RationalFunction>> = relation_nullspace(&ai, basis.size() + fi.len())?;
        basis = basis.step(&w, &fi, &images, de)?;
    }
    basis.answer()
}

/// A basis of the solutions `(c, q)` of a parametric equation `Dq + b*q ==
/// Sum(ci*qi)` at the degrees done so far: for each element the constants `c` (`m` of
/// them), the partial solution `q` and the right hand side left, `Sum(ci*qi) - (Dq +
/// b*q)`, whose coefficients at the degrees done are zero. The pairs `(c, q)` of the
/// elements are linearly independent over the constants ([`Generators::step`] keeps them
/// so), so that there are at most `m` of them plus one for each degree done (the
/// homogeneous equation of one degree has a space of solutions of dimension at most one
/// in a field without new constants) (`_Generators`).
struct Generators {
    m: usize,
    constants: Vec<Vec<RationalFunction>>,
    solutions: Vec<TowerPoly>,
    rhs: Vec<TowerPoly>,
    t: Basic,
}

impl Generators {
    fn size(&self) -> usize {
        self.constants.len()
    }

    /// This basis, or a single zero element when it is empty.
    fn padded(self) -> Generators {
        if !self.constants.is_empty() {
            return self;
        }
        let zero_poly: TowerPoly = TowerPoly::zero(&self.t);
        Generators {
            m: self.m,
            constants: vec![vec![zero(); self.m]],
            solutions: vec![zero_poly.clone()],
            rhs: vec![zero_poly],
            t: self.t,
        }
    }

    /// The constants allowed by the constraints `above` (their nullspace), with `q ==
    /// 0`.
    fn start(q: &[TowerPoly], above: &FieldMatrix, t: &Basic) -> PolyResult<Generators> {
        let m: usize = q.len();
        let constants: Vec<Vec<RationalFunction>> = relation_nullspace(above, m)?;
        let rhs: Vec<TowerPoly> = constants
            .iter()
            .map(|c| polynomial_combination(c, q, t))
            .collect::<PolyResult<_>>()?;
        Ok(Generators {
            m,
            solutions: vec![TowerPoly::zero(t); constants.len()],
            constants,
            rhs,
            t: t.clone(),
        })
    }

    /// The basis after one degree: `w` a basis of the constants `(e, d)` (`e` the
    /// coordinates in this basis, `d` those of the new solutions `h`, whose images under
    /// `D + b` are `images`) solving the equation of the degree. Rows reduced with `e`
    /// first: the rows with `e != 0` stay independent (their solutions differ from
    /// independent old ones by terms of a lower degree); of the rows with `e == 0`
    /// (homogeneous solutions of the degree) those whose solution is zero or a constant
    /// multiple of the first one are dropped.
    fn step(
        &self,
        w: &[Vec<RationalFunction>],
        h: &[TowerPoly],
        images: &[TowerPoly],
        de: &DifferentialExtension,
    ) -> PolyResult<Generators> {
        let s: usize = self.size();
        let (rows, pivots) = FieldMatrix::from_rows(w, s + h.len())?.reduced_rows()?;
        let mut constants: Vec<Vec<RationalFunction>> = Vec::new();
        let mut solutions: Vec<TowerPoly> = Vec::new();
        let mut rhs: Vec<TowerPoly> = Vec::new();
        let mut homogeneous: Vec<TowerPoly> = Vec::new();
        for (row, pivot) in rows.iter().zip(&pivots) {
            let entry = |j: usize| -> RationalFunction { row.get(&j).cloned().unwrap_or_else(zero) };
            let e: Vec<RationalFunction> = (0..s).map(entry).collect();
            let d: Vec<RationalFunction> = (s..s + h.len()).map(entry).collect();
            let q: TowerPoly = polynomial_combination(&d, h, &self.t)?;
            let mut c: Vec<RationalFunction> = vec![zero(); self.m];
            for (ej, cj) in e.iter().zip(&self.constants) {
                if !ej.is_zero() {
                    c = c
                        .iter()
                        .zip(cj)
                        .map(|(a, bj)| a.add(&ej.mul(bj)?))
                        .collect::<PolyResult<_>>()?;
                }
            }
            let solution: TowerPoly = polynomial_combination(&e, &self.solutions, &self.t)?.add(&q)?;
            if solution.is_zero() && c.iter().all(|a| a.is_zero()) {
                // no solution (the zero element of padded())
                continue;
            }
            if *pivot >= s {
                // Dq + b*q == 0 at this degree: a constant multiple of an
                // earlier homogeneous solution adds nothing
                let mut known: bool = false;
                for q0 in &homogeneous {
                    if constant_ratio(&q, q0, de)? {
                        known = true;
                        break;
                    }
                }
                if known {
                    continue;
                }
                homogeneous.push(q);
            }
            constants.push(c);
            solutions.push(solution);
            rhs.push(
                polynomial_combination(&e, &self.rhs, &self.t)?.sub(&polynomial_combination(&d, images, &self.t)?)?,
            );
        }
        Ok(Generators {
            m: self.m,
            constants,
            solutions,
            rhs,
            t: self.t.clone(),
        })
    }

    /// `(h, A)` with `A == [I | -C]`: `c == C*d` and `q == Sum(dj*hj)`; `([], I)` when
    /// only `c == 0` is left.
    fn answer(self) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
        let (m, r) = (self.m, self.size());
        if r == 0 {
            return Ok((Vec::new(), FieldMatrix::eye(m)));
        }
        let constants: &[Vec<RationalFunction>] = &self.constants;
        let a: FieldMatrix = FieldMatrix::from_function(m, m + r, |i, j| {
            if j >= m {
                constants[j - m][i].neg()
            } else if j == i {
                one()
            } else {
                zero()
            }
        });
        Ok((self.solutions, a))
    }
}

/// `Sum(coefficients[j]*polys[j])` (`_combination`).
fn polynomial_combination(coefficients: &[RationalFunction], polys: &[TowerPoly], t: &Basic) -> PolyResult<TowerPoly> {
    let mut total: TowerPoly = TowerPoly::zero(t);
    for (c, p) in coefficients.iter().zip(polys) {
        if !c.is_zero() && !p.is_zero() {
            total = total.add(&p.mul_ground(c))?;
        }
    }
    Ok(total)
}

/// Whether `p/q` is a constant (free of the generators of the tower)
/// (`_constant_ratio`).
fn constant_ratio(p: &TowerPoly, q: &TowerPoly, de: &DifferentialExtension) -> PolyResult<bool> {
    Ok(!p.as_element()?.div(&q.as_element()?)?.has(&de.T))
}

/// A basis of the constants `v` of length `width` with `A*v == 0`; a matrix without
/// rows (no relation) allows every `v` (`_relation_nullspace`).
fn relation_nullspace(a: &FieldMatrix, width: usize) -> PolyResult<Vec<Vec<RationalFunction>>> {
    if a.rows == 0 {
        let unit =
            |i: usize| -> Vec<RationalFunction> { (0..width).map(|j| if j == i { one() } else { zero() }).collect() };
        return Ok((0..width).map(unit).collect());
    }
    if a.cols != width {
        return Err(PolyError::Arithmetic(format!(
            "a relation matrix with {} columns for {} unknowns",
            a.cols, width
        )));
    }
    Ok(a.nullspace()?.iter().map(|v| v.flat().to_vec()).collect())
}

/// The constant system of `Sum(ci*qi)` having no term of degree `low` or more:
/// a matrix with `len(Q)` columns (and no rows when the `qi` have degree below
/// `low`) (`_all_coefficients_above`).
pub(crate) fn all_coefficients_above(q: &[TowerPoly], low: i64, de: &DifferentialExtension) -> PolyResult<FieldMatrix> {
    let m: usize = q.len();
    let top: i64 = q
        .iter()
        .filter(|qi| !qi.is_zero())
        .map(|qi| qi.degree(Some(&de.t)))
        .max()
        .unwrap_or(-1);
    if top < low {
        return Ok(FieldMatrix::zeros(0, m));
    }
    let rows: usize = (top - low + 1) as usize;
    let big_m: FieldMatrix = FieldMatrix::from_function(rows, m, |i, j| q[j].nth(low + i as i64));
    Ok(constant_system(&big_m, &FieldMatrix::zeros(rows, 1), de)?.0)
}

/// The hypertangent cancellation case, parametric (`prde_cancel_tan`).
///
/// The remainders mod `t**2 + 1` of any solution satisfy a parametric coupled
/// differential system over `k`, and the quotients satisfy the same kind of equation
/// with `n - 2` in place of `n`. The recursion takes one generator for each element of a
/// basis of the constants `(c, e)` the coupled system allows, rather than all of them,
/// whose number tripled every two degrees.
///
/// When `sqrt(-1)` is in `k` (`I` in `b0`, the `qi` or the derivations of the
/// tower), the coupled system does not apply (it takes real and imaginary
/// parts by conjugation); `t - sqrt(-1)` is then a special polynomial of degree
/// one over `k`, and the projection at `t == sqrt(-1)`
/// ([`super::cancellation::prde_cancel_tan_projected`]) answers instead.
pub fn prde_cancel_tan(
    b0: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let m: usize = q.len();
    if is_oo(n) {
        return Err(PolyError::Value(
            "n must be a finite integer in prde_cancel_tan().".to_string(),
        ));
    }
    let b0: TowerPoly = in_t(b0, de)?;
    let q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let t: Basic = de.t.clone();
    if n > 0 {
        let data: Vec<&TowerPoly> = std::iter::once(&b0).chain(&q).collect();
        if super::cancellation::field_has_i(de, &data) {
            return super::cancellation::prde_cancel_tan_projected(&b0, &q, n, de);
        }
    }
    if n < 0 {
        if q.iter().all(|qi| qi.is_zero()) {
            return Ok((Vec::new(), FieldMatrix::zeros(1, m)));
        }
        let big_n: i64 = q.iter().map(|qi| qi.degree(Some(&t))).max().unwrap_or(0);
        let big_m: FieldMatrix = FieldMatrix::from_function((big_n + 1) as usize, m, |i, j| q[j].nth(i as i64));
        let (a, _) = constant_system(&big_m, &FieldMatrix::zeros(big_m.rows, 1), de)?;
        return Ok((Vec::new(), a));
    }
    if n == 0 {
        let b0e: RationalFunction = b0.as_element()?;
        let coefficients: Vec<RationalFunction> = q.iter().map(|qi| qi.nth(0)).collect();
        let (f, a0) = below(de, |de| {
            let (b0a, b0d) = frac_in(&b0e, &de.t, false)?;
            let qy: Vec<Fraction2> = coefficients
                .iter()
                .map(|c| frac_in(c, &de.t, false))
                .collect::<PolyResult<_>>()?;
            param_risch_de(&b0a, &b0d, &qy, de)
        })?;
        let h: Vec<TowerPoly> = f
            .iter()
            .map(|(fa, fd)| TowerPoly::from_element_strict(&el(fa, fd)?, &t))
            .collect::<PolyResult<_>>()?;
        let r: usize = h.len();
        let mut a: FieldMatrix = a0;
        let big_n: i64 = q.iter().map(|qi| qi.degree(Some(&t))).max().unwrap_or(0);
        if big_n > 0 {
            let big_m: FieldMatrix = FieldMatrix::from_function(big_n as usize, m, |i, j| q[j].nth(i as i64 + 1));
            let (ac, _) = constant_system(&big_m, &FieldMatrix::zeros(big_m.rows, 1), de)?;
            a = a.col_join(&ac.row_join(&FieldMatrix::zeros(ac.rows, r))?)?;
        }
        return Ok((h, a));
    }
    let eta: RationalFunction = de.d.exquo(&t2_1(&t))?.as_element()?;
    let p: TowerPoly = t2_1(&t);
    let tf: RationalFunction = RationalFunction::generator(&t);
    let b0e: RationalFunction = b0.as_element()?;
    let b: TowerPoly = poly(&b0e.sub(&eta.mul(&tf)?.mul(&rf_int(n))?)?, de)?;
    let divs: Vec<(TowerPoly, TowerPoly)> = q.iter().map(|qi| qi.div(&p)).collect::<PolyResult<_>>()?;
    let rems: Vec<(RationalFunction, RationalFunction)> = divs.iter().map(|(_, r)| (r.nth(0), r.nth(1))).collect();
    let (re, an) = below(de, |de| {
        let g: Vec<(Fraction2, Fraction2)> = rems
            .iter()
            .map(|(r0, r1)| Ok((frac_in(r0, &de.t, false)?, frac_in(r1, &de.t, false)?)))
            .collect::<PolyResult<_>>()?;
        let f1 = frac_in(&b0e, &de.t, false)?;
        let f2 = frac_in(&eta.neg().mul(&rf_int(n))?, &de.t, false)?;
        let (r, an) = super::cde::param_coupled_de_system(&f1, &f2, &g, de)?;
        let re: Vec<(RationalFunction, RationalFunction)> = r
            .iter()
            .map(|((ua, ud), (va, vd))| Ok((el(ua, ud)?, el(va, vd)?)))
            .collect::<PolyResult<_>>()?;
        Ok((re, an))
    })?;
    let rp: Vec<TowerPoly> = re
        .iter()
        .map(|(ue, ve)| poly(&ue.add(&ve.mul(&tf)?)?, de))
        .collect::<PolyResult<_>>()?;
    // h == (q - Sum(ej*rj))/p satisfies the same kind of equation with
    // b0 unchanged (b + Dp/p == b0 - (n - 2)*eta*t) and bound n - 2,
    // with generators the quotients by p of the qi and of the
    // residuals -(D(rj) + b*rj); the remainders of the combined right
    // hand side cancel exactly by the An constraints. The generators are
    // those of a basis w == (c, e) of the constants An allows (gaps round,
    // task EP): SymPy's recursion took the m + r quotients as they are,
    // tripling their number every two degrees (483 h for n == 8).
    let quotients: Vec<TowerPoly> = divs.iter().map(|(quo, _)| quo.clone()).collect();
    let residuals: Vec<TowerPoly> = rp
        .iter()
        .map(|rj| Ok(derivation(rj, de, false)?.add(&b.mul(rj)?)?.div(&p)?.0.neg()))
        .collect::<PolyResult<_>>()?;
    let mut w: Vec<Vec<RationalFunction>> = relation_nullspace(&an, m + rp.len())?;
    if w.is_empty() {
        w.push(vec![zero(); m + rp.len()]);
    }
    let qnew: Vec<TowerPoly> = w
        .iter()
        .map(|wk| {
            polynomial_combination(&wk[..m], &quotients, &t)?.add(&polynomial_combination(&wk[m..], &residuals, &t)?)
        })
        .collect::<PolyResult<_>>()?;
    let (h2, m2) = prde_cancel_tan(&b0, &qnew, n - 2, de)?;
    let mut h: Vec<TowerPoly> = w
        .iter()
        .map(|wk| polynomial_combination(&wk[m..], &rp, &t))
        .collect::<PolyResult<_>>()?;
    for hh in &h2 {
        h.push(p.mul(hh)?);
    }
    // the columns c, w, d: c == Sum(wk*c(wk)), and M2 on (w, d)
    let (s, r2) = (w.len(), h2.len());
    let mut big_m: FieldMatrix = FieldMatrix::from_function(m, m + s + r2, |i, j| {
        if j < m {
            if j == i {
                one()
            } else {
                zero()
            }
        } else if j < m + s {
            w[j - m][i].neg()
        } else {
            zero()
        }
    });
    if m2.rows > 0 {
        big_m = big_m.col_join(&FieldMatrix::zeros(m2.rows, m).row_join(&m2)?)?;
    }
    Ok((h, big_m))
}

/// The polynomial solutions of the parametric equation
/// (`param_poly_rischDE`): `(h, A)` with the solutions `sum d_j h_j` for
/// the constants with `A (c, d) = 0`.
pub fn param_poly_risch_de(
    a: &TowerPoly,
    b: &TowerPoly,
    q: &[TowerPoly],
    n: Degree,
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<TowerPoly>, FieldMatrix)> {
    let (mut a, mut b) = (in_t(a, de)?, in_t(b, de)?);
    let mut q: Vec<TowerPoly> = q.iter().map(|qi| in_t(qi, de)).collect::<PolyResult<_>>()?;
    let m: usize = q.len();
    let t: Basic = de.t.clone();
    let mut n: Degree = n;
    if n < 0 {
        if q.iter().all(|qi| qi.is_zero()) {
            return Ok((Vec::new(), FieldMatrix::zeros(1, m)));
        }
        let big_n: i64 = q.iter().map(|qi| qi.degree(Some(&t))).max().unwrap_or(0);
        let big_m: FieldMatrix = FieldMatrix::from_function((big_n + 1) as usize, m, |i, j| q[j].nth(i as i64));
        let (a, _) = constant_system(&big_m, &FieldMatrix::zeros(big_m.rows, 1), de)?;
        return Ok((Vec::new(), a));
    }
    if a.is_ground() {
        let lc: RationalFunction = a.LC();
        b = b.exquo_ground(&lc)?;
        q = q.iter().map(|qi| qi.exquo_ground(&lc)).collect::<PolyResult<_>>()?;
        let dd: i64 = de.d.degree(None);
        if !b.is_zero() && (de.case == Case::Base || b.degree(None) > 0.max(dd - 1)) {
            return prde_no_cancel_b_large(&b, &q, n, de);
        }
        if (b.is_zero() || b.degree(None) < dd - 1) && (de.case == Case::Base || dd >= 2) {
            return prde_no_cancel_b_small(&b, &q, n, de);
        }
        if dd >= 2 && b.degree(None) == dd - 1 && no_cancel_equal_applies(&b, n, de)? {
            return prde_no_cancel_b_equal(&b, &q, n, de);
        }
        // Cancellation cases: the branches above leave b in k for a linear t
        // (deg(Dt) <= 1), and deg(b) == deg(Dt) - 1 with -lc(b)/lc(Dt) == n (a
        // positive integer) for a nonlinear t.
        return match de.case {
            // other_linear (Dt == a*t + b0): the same descent
            Case::Primitive | Case::Exp | Case::OtherLinear => prde_cancel_liouvillian(&b, &q, n, de),
            Case::Tan => {
                // The branches above leave a hypertangent t here only with
                // deg(b) == 1 and -lc(b)/eta == n, a positive integer: b == b0 -
                // n*eta*t with b0 == b.nth(0) in k is the general cancellation
                // case, with sqrt(-1) in k or not (prde_cancel_tan()).
                let eta: RationalFunction = de.d.exquo(&t2_1(&t))?.as_element()?;
                if is_oo(n) || b.degree(Some(&t)) != 1 || !b.nth(1).add(&eta.mul(&rf_int(n))?)?.is_zero() {
                    // a RuntimeError in Python
                    return Err(PolyError::Arithmetic(
                        "param_poly_rischDE() reached the tangent cancellation case with b != b0 - n*eta*t."
                            .to_string(),
                    ));
                }
                prde_cancel_tan(&TowerPoly::ground(&b.nth(0), &t)?, &q, n, de)
            }
            _ => {
                // A nonlinear monomial: the projection at a constant root of Dt, the
                // linear differential equation of the leading coefficient over
                // C(x) (cancellation::prde_cancel_nonlinear); Section 6.6 has the
                // hypertangent case only.
                super::cancellation::prde_cancel_nonlinear(&b, &q, n, de)
            }
        };
    }
    let mut alpha: TowerPoly = TowerPoly::one(&t);
    let mut beta: Vec<TowerPoly> = vec![TowerPoly::zero(&t); m];
    let mut d: TowerPoly = TowerPoly::one(&t);
    while n >= 0 {
        crate::timeout::check()?;
        let (a2, b2, q2, r, n2) = prde_spde(&a, &b, &q, n, de)?;
        a = a2;
        b = b2;
        q = q2;
        n = n2;
        beta = beta
            .iter()
            .zip(&r)
            .map(|(bi, ri)| bi.add(&alpha.mul(ri)?))
            .collect::<PolyResult<_>>()?;
        alpha = alpha.mul(&a)?;
        d = a.gcd(&b)?;
        if !d.is_ground() {
            break;
        }
    }
    let (qq, big_m) = poly_linear_constraints(&q, &d)?;
    let (a_sys, _) = constant_system(&big_m, &FieldMatrix::zeros(big_m.rows, 1), de)?;
    let v: Vec<FieldMatrix> = a_sys.nullspace()?;
    if v.is_empty() {
        return Ok((Vec::new(), FieldMatrix::eye(m)));
    }
    let mqq: FieldMatrix =
        FieldMatrix::row_vector(&qq.iter().map(|qi| qi.as_element()).collect::<PolyResult<Vec<_>>>()?);
    let r: Vec<TowerPoly> = v
        .iter()
        .map(|vj| poly(mqq.mul(vj)?.element(0), de))
        .collect::<PolyResult<_>>()?;
    let mbeta: FieldMatrix =
        FieldMatrix::row_vector(&beta.iter().map(|bi| bi.as_element()).collect::<PolyResult<Vec<_>>>()?);
    let f: Vec<TowerPoly> = v
        .iter()
        .map(|vj| poly(mbeta.mul(vj)?.element(0), de))
        .collect::<PolyResult<_>>()?;
    let (g, big_b) = param_poly_risch_de(&a.quo(&d)?, &b.quo(&d)?, &r, n, de)?;
    let mut h: Vec<TowerPoly> = f;
    for gk in &g {
        h.push(alpha.mul(gk)?);
    }
    // (built at once: joined a column at a time, the matrix was copied each time)
    let (minus, padding) = (FieldMatrix::eye(m).neg(), FieldMatrix::zeros(m, g.len()));
    let mut blocks: Vec<&FieldMatrix> = vec![&minus];
    blocks.extend(&v);
    blocks.push(&padding);
    let mut a_out: FieldMatrix = FieldMatrix::hstack(&blocks)?;
    a_out = a_out.col_join(&FieldMatrix::zeros(big_b.rows, m).row_join(&big_b)?)?;
    Ok((h, a_out))
}

pub(crate) fn prde_normalized_solve(
    big_a: &TowerPoly,
    big_b: &TowerPoly,
    g: &[Fraction2],
    gamma: &TowerPoly,
    de: &mut DifferentialExtension,
    n: Option<Degree>,
) -> PolyResult<(Vec<Fraction2>, FieldMatrix)> {
    let m: usize = g.len();
    let (big_a, big_b, gamma) = (in_t(big_a, de)?, in_t(big_b, de)?, in_t(gamma, de)?);
    let gg: TowerPoly = big_a.gcd(&big_b)?;
    let (a, b) = (big_a.quo(&gg)?, big_b.quo(&gg)?);
    let mut gs: Vec<Fraction2> = Vec::new();
    for (gia, gid) in g {
        gs.push(in_t(gia, de)?.cancel(&in_t(gid, de)?.mul(&gg)?)?);
    }
    let (q, big_m) = prde_linear_constraints(&gs, de)?;
    let (big_m, _) = constant_system(&big_m, &FieldMatrix::zeros(big_m.rows, 1), de)?;
    let v: Vec<FieldMatrix> = big_m.nullspace()?;
    if v.is_empty() {
        return Ok((Vec::new(), FieldMatrix::eye(m)));
    }
    let mq: FieldMatrix = FieldMatrix::row_vector(&q.iter().map(|qi| qi.as_element()).collect::<PolyResult<Vec<_>>>()?);
    let r: Vec<TowerPoly> = v
        .iter()
        .map(|vj| poly(mq.mul(vj)?.element(0), de))
        .collect::<PolyResult<_>>()?;
    let n: Degree = match n {
        Some(n) => n,
        None => bound_degree(&a, &b, &r, de, None)?,
    };
    let (h, relation_b) = param_poly_risch_de(&a, &b, &r, n, de)?;
    // (built at once: joined a column at a time, the matrix was copied each time)
    let (minus, padding) = (FieldMatrix::eye(m).neg(), FieldMatrix::zeros(m, h.len()));
    let mut blocks: Vec<&FieldMatrix> = vec![&minus];
    blocks.extend(&v);
    blocks.push(&padding);
    let mut relation: FieldMatrix = FieldMatrix::hstack(&blocks)?;
    relation = relation.col_join(&FieldMatrix::zeros(relation_b.rows, m).row_join(&relation_b)?)?;
    let w: Vec<FieldMatrix> = relation.nullspace()?;
    let vlen: usize = h.len();
    let mut items: Vec<RationalFunction> = Vec::new();
    for wl in &w {
        let entries: &[RationalFunction] = wl.flat();
        items.extend(entries[..m].iter().cloned());
        if vlen > 0 {
            items.extend(entries[entries.len() - vlen..].iter().cloned());
        }
    }
    let big_m: FieldMatrix = FieldMatrix::new(w.len(), m + vlen, items)?;
    let nsp: Vec<FieldMatrix> = big_m.nullspace()?;
    let rows: Vec<Vec<RationalFunction>> = nsp.iter().map(|ni| ni.flat().to_vec()).collect();
    let c: FieldMatrix = FieldMatrix::from_rows(&rows, m + vlen)?;
    let mut out: Vec<Fraction2> = Vec::new();
    for hk in &h {
        out.push(hk.cancel(&gamma)?);
    }
    Ok((out, c))
}

/// The parametric Risch differential equation (`param_rischDE`).
pub fn param_risch_de(
    fa: &TowerPoly,
    fd: &TowerPoly,
    g: &[Fraction2],
    de: &mut DifferentialExtension,
) -> PolyResult<(Vec<Fraction2>, FieldMatrix)> {
    let (fa, fd) = (in_t(fa, de)?, in_t(fd, de)?);
    let (q, (fa, fd)) = weak_normalizer(&fa, &fd, de)?;
    let mut gamma: TowerPoly = q.clone();
    let mut g2: Vec<Fraction2> = Vec::new();
    for (ga, gd) in g {
        g2.push(q.mul(&in_t(ga, de)?)?.cancel(&in_t(gd, de)?)?);
    }
    let (a, (ba, bd), g3, hn) = prde_normal_denom(&fa, &fd, &g2, de)?;
    gamma = gamma.mul(&hn)?;
    let (big_a, big_b, g4, hs) = prde_special_denom(&a, &ba, &bd, &g3, de, None)?;
    gamma = gamma.mul(&hs)?;
    prde_normalized_solve(&big_a, &big_b, &g4, &gamma, de, None)
}

/// The reduction of limited integration (`limited_integrate_reduce`).
///
/// `S1irr == Sirr` holds for the primitive, hyperexponential and hypertangent
/// monomials and for the linear monomials `Dt == eta*t + beta` (see
/// [`super::specials`]); for those the special part `hs` is the lcm of the
/// special parts of the denominators. For a nonlinear monomial it holds when
/// its special polynomials are known to be of degree one and of the first kind
/// ([`super::specials::degree_one_special_primes`]), and `NotImplementedError`
/// is raised otherwise.
///
/// The degree bound is `N == deg(hn) + deg(hs) + max(0, 1 - deg(Dt) - mu)`,
/// `mu` the least order at infinity of `f` and the `wi`, for the nonlinear and
/// the Liouvillian monomials (the book's). For a linear monomial which is not
/// Liouvillian `deg(Dq) >= deg(q) - 1` for every `q` in `k[t]`, so `N ==
/// deg(hn) + deg(hs) + max(0, 1 - mu)`, the bound of the primitive case, holds:
/// one more than the book's when `t - a0` is hyperexponential, chosen because
/// it needs no differential equation over `k` to be solved.
pub fn limited_integrate_reduce(
    fa: &TowerPoly,
    fd: &TowerPoly,
    g: &[Fraction2],
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, TowerPoly, Degree, Fraction2, Vec<Fraction2>)> {
    let (fa, fd) = (in_t(fa, de)?, in_t(fd, de)?);
    let g: Vec<Fraction2> = g
        .iter()
        .map(|(a, d)| Ok((in_t(a, de)?, in_t(d, de)?)))
        .collect::<PolyResult<_>>()?;
    let (dn, ds) = splitfactor(&fd, de, false)?;
    let e: Vec<(TowerPoly, TowerPoly)> = g
        .iter()
        .map(|(_, gd)| splitfactor(gd, de, false))
        .collect::<PolyResult<_>>()?;
    let en: Vec<TowerPoly> = e.iter().map(|(x, _)| x.clone()).collect();
    let es: Vec<TowerPoly> = e.iter().map(|(_, s)| s.clone()).collect();
    let c: TowerPoly = lcm_polys(&en, &dn)?;
    let hn: TowerPoly = c.gcd(&c.diff(Some(&de.t))?)?;
    if de.case == Case::OtherNonlinear {
        // NotImplementedError when the special polynomials are not known to be
        // of degree one and of the first kind
        let mut data: Vec<&TowerPoly> = vec![&fa, &fd];
        for (ga, gd) in &g {
            data.push(ga);
            data.push(gd);
        }
        super::specials::degree_one_special_primes(de, &data)?;
    }
    let hs: TowerPoly = lcm_polys(&es, &ds)?;
    let a: TowerPoly = hn.mul(&hs)?;
    let b: TowerPoly = derivation(&hn, de, false)?
        .neg()
        .sub(&hn.mul(&derivation(&hs, de, false)?)?.quo(&hs)?)?;
    let mut mu: Degree = order_at_oo(&fa, &fd, &de.t);
    for (ga, gd) in &g {
        mu = mu.min(order_at_oo(ga, gd, &de.t));
    }
    // deg(Dt) == 1 for the linear monomials which are not Liouvillian, for
    // which deg(Dq) >= deg(q) - 1 only
    let delta: i64 = if de.case == Case::OtherLinear {
        0
    } else {
        de.d.degree(Some(&de.t))
    };
    let big_n: Degree = hn.degree(Some(&de.t)) + hs.degree(Some(&de.t)) + 0.max(1 - delta - mu);
    let mut v: Vec<Fraction2> = Vec::new();
    for (ga, gd) in &g {
        v.push(a.neg().mul(&hn)?.mul(ga)?.cancel(gd)?);
    }
    let first: Fraction2 = a.mul(&hn)?.mul(&fa)?.cancel(&fd)?;
    Ok((hn, b, a, big_n, first, v))
}

/// Limited integration (`limited_integrate`): `((ya, yd), c)` with
/// `f = Dy + sum c_i w_i`, `None` when there is none.
pub fn limited_integrate(
    fa: &TowerPoly,
    fd: &TowerPoly,
    g: &[Fraction2],
    de: &mut DifferentialExtension,
) -> PolyResult<Option<(Fraction2, Vec<RationalFunction>)>> {
    let (fa, fd) = (in_t(fa, de)?, in_t(fd, de)?);
    let (fa, fd) = (fa.mul_ground(&fd.LC().invert()?), fd.monic()?);
    let (big_a, b, h, big_n, gg, v) = limited_integrate_reduce(&fa, &fd, g, de)?;
    let mut q: Vec<Fraction2> = vec![gg];
    q.extend(v);
    let (hs, c) = prde_normalized_solve(&big_a, &b, &q, &h, de, Some(big_n))?;
    let w: Vec<FieldMatrix> = c.nullspace()?.into_iter().filter(|w| !w.element(0).is_zero()).collect();
    if w.is_empty() {
        return Ok(None);
    }
    let w0: Vec<RationalFunction> = w[0].div(w[0].element(0))?.flat().to_vec();
    let r: usize = hs.len();
    let m: usize = w0.len() - r - 1;
    let constants: Vec<RationalFunction> = w0[1..m + 1].to_vec();
    let mut y: RationalFunction = zero();
    for i in 0..r {
        y = y.add(&w0[m + 1 + i].mul(&el(&hs[i].0, &hs[i].1)?)?)?;
    }
    let (ya, yd) = frac_in(&y, &de.t, false)?;
    let lc: RationalFunction = yd.LC().invert()?;
    Ok(Some(((ya.mul_ground(&lc), yd.mul_ground(&lc)), constants)))
}

/// `y` with `Dy = f` in the field, `None` when there is none
/// (`is_deriv_in_field`).
pub fn is_deriv_in_field(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<Fraction2>> {
    Ok(limited_integrate(fa, fd, &[], de)?.map(|(y, _)| y))
}

fn solve_c1(ps: &[RationalFunction], qs: &[RationalFunction]) -> PolyResult<Option<RationalFunction>> {
    let mut c: Option<RationalFunction> = None;
    for (p, q) in ps.iter().zip(qs) {
        if !q.is_zero() {
            c = Some(p.div(q)?);
            break;
        }
    }
    let Some(c) = c else { return Ok(None) };
    for (p, q) in ps.iter().zip(qs) {
        if !p.sub(&c.mul(q)?)?.is_zero() {
            return Ok(None);
        }
    }
    Ok(Some(c))
}

fn rational_solution(c: Option<RationalFunction>) -> PolyResult<Option<(i64, i64)>> {
    let Some(c) = c else { return Ok(None) };
    let Some(q) = c.as_fraction() else { return Ok(None) };
    Ok(Some((to_i64(&numerator(&q))?, to_i64(&denominator(&q))?)))
}

fn gcd_i64(a: i64, b: i64) -> i64 {
    if b == 0 {
        a.abs()
    } else {
        gcd_i64(b, a % b)
    }
}

fn heu_tail(
    fa: &TowerPoly,
    fd: &TowerPoly,
    wa: &TowerPoly,
    wd: &TowerPoly,
    big_m: i64,
    big_n: i64,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<(i64, i64, RationalFunction)>> {
    let nfmwa: TowerPoly = fa
        .mul(wd)?
        .mul_ground(&rf_int(big_n))
        .sub(&wa.mul(fd)?.mul_ground(&rf_int(big_m)))?;
    let nfmwd: TowerPoly = fd.mul(wd)?;
    let Some((q, v)) = is_log_deriv_k_t_radical_in_field(&nfmwa, &nfmwd, de, None)? else {
        return Ok(None);
    };
    if q == 0 || v.is_zero() {
        return Ok(None);
    }
    Ok(Some((q * big_n, q * big_m, v)))
}

fn structure_needed() -> PolyError {
    PolyError::NotImplemented(
        "parametric_log_deriv_heu() heuristic failed: the full parametric logarithmic derivative problem (using the structure theorems) is not yet implemented."
            .to_string(),
    )
}

/// The heuristic of the parametric logarithmic derivative problem
/// (`parametric_log_deriv_heu`): `(n, m, v)` with `n f = Dv/v + m w`.
pub fn parametric_log_deriv_heu(
    fa: &TowerPoly,
    fd: &TowerPoly,
    wa: &TowerPoly,
    wd: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<(i64, i64, RationalFunction)>> {
    let (fa, fd, wa, wd) = (in_t(fa, de)?, in_t(fd, de)?, in_t(wa, de)?, in_t(wd, de)?);
    let f: Option<Rat> = el(&fa, &fd)?.as_fraction();
    let w: Option<Rat> = el(&wa, &wd)?.as_fraction();
    if let (Some(f), Some(w)) = (&f, &w) {
        if *f == Rat::ZERO && *w == Rat::ZERO {
            return Ok(Some((1, 0, one())));
        }
        let x: i64 = to_i64(&(numerator(f) * denominator(w)))?;
        let y: i64 = to_i64(&(numerator(w) * denominator(f)))?;
        let g: i64 = gcd_i64(x, y);
        let (x, y) = if g == 0 { (x, y) } else { (x / g, y / g) };
        let (mut n, mut m) = (y, x);
        if n == 0 {
            return Ok(None);
        }
        if n < 0 {
            n = -n;
            m = -m;
        }
        return Ok(Some((n, m, one())));
    }
    let (p, _a) = fa.div(&fd)?;
    let (q, _b) = wa.div(&wd)?;
    let t: Basic = de.t.clone();
    let big_b: i64 = 0.max(de.d.degree(Some(&t)) - 1);
    let big_c: i64 = p.degree(Some(&t)).max(q.degree(Some(&t)));
    if q.degree(Some(&t)) > big_b {
        let ps: Vec<RationalFunction> = (big_b + 1..=big_c).map(|i| p.nth(i)).collect();
        let qs: Vec<RationalFunction> = (big_b + 1..=big_c).map(|i| q.nth(i)).collect();
        let Some((big_m, big_n)) = rational_solution(solve_c1(&ps, &qs)?)? else {
            return Ok(None);
        };
        return heu_tail(&fa, &fd, &wa, &wd, big_m, big_n, de);
    }
    if p.degree(Some(&t)) > big_b {
        return Ok(None);
    }
    let l: TowerPoly = fd.monic()?.lcm(&wd.monic()?)?;
    let (ln, ls) = splitfactor(&l, de, false)?;
    let z: TowerPoly = ls.mul(&ln.gcd(&ln.diff(Some(&t))?)?)?;
    if z.degree(Some(&t)) < 1 {
        if de.case == Case::Base {
            if q.is_zero() {
                if !p.is_zero() {
                    return Ok(None);
                }
                return Err(structure_needed());
            }
            let (mi, ni): (i64, i64) = if p.is_zero() {
                (0, 1)
            } else {
                if p.mul_ground(&q.LC()) != q.mul_ground(&p.LC()) {
                    return Ok(None);
                }
                let Some(cc) = p.LC().div(&q.LC())?.as_fraction() else {
                    return Ok(None);
                };
                (to_i64(&numerator(&cc))?, to_i64(&denominator(&cc))?)
            };
            return heu_tail(&fa, &fd, &wa, &wd, mi, ni, de);
        }
        return Err(structure_needed());
    }
    let (_u1, r1) = fa.mul(&l.quo(&fd)?)?.div(&z)?;
    let (_u2, r2) = wa.mul(&l.quo(&wd)?)?.div(&z)?;
    let ps: Vec<RationalFunction> = (0..z.degree(Some(&t))).map(|i| r1.nth(i)).collect();
    let qs: Vec<RationalFunction> = (0..z.degree(Some(&t))).map(|i| r2.nth(i)).collect();
    let Some((big_m, big_n)) = rational_solution(solve_c1(&ps, &qs)?)? else {
        return Ok(None);
    };
    heu_tail(&fa, &fd, &wa, &wd, big_m, big_n, de)
}

fn term_element(e: Option<&Basic>) -> PolyResult<RationalFunction> {
    match e {
        Some(e) => RationalFunction::from_expr(e),
        None => Err(PolyError::NotImplemented(
            "The structure theorems need the arguments of the monomials of the tower (DE.extargs).".to_string(),
        )),
    }
}

fn term_expr(e: Option<&Basic>) -> PolyResult<Basic> {
    match e {
        Some(e) => Ok(e.clone()),
        None => Err(PolyError::NotImplemented(
            "The structure theorems need the arguments of the monomials of the tower (DE.extargs).".to_string(),
        )),
    }
}

/// The kinds of the generators of the structure theorems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Exp,
    Log,
    Tan,
    Atan,
}

/// A monomial `t_i` of the tower as a generator of the structure theorems:
/// `Exp` (`t_i == exp(a_i)`), `Log` (`t_i == log(a_i)`), or, when `sqrt(-1)` is
/// in the field, `Tan` (`t_i == tan(a_i)`, through `theta_i == exp(2*I*a_i) ==
/// (1 + I*t_i)/(1 - I*t_i)`, a hyperexponential generator of the same field)
/// and `Atan` (`t_i == atan(a_i)`, through `2*I*t_i == log((1 + I*a_i)/(1 -
/// I*a_i))`, a logarithmic one). The parts are the logarithmic derivatives of
/// the multiplicative terms, i.e. the derivatives of the additive ones:
/// `D(additive) == D(multiplicative)/multiplicative`.
///
/// `argument` is the `a_i` when `DE.extargs` does not give it (a monomial which is
/// not labeled, or labeled without its argument; see [`unlabeled_generator`]), and
/// a logarithmic generator with `scale == n` stands for `n*t_i == log(a_i)`
/// (`n*Dt_i == Da_i/a_i`) (`_Generator`).
#[derive(Clone, Debug)]
pub(super) struct Generator {
    pub(super) kind: Kind,
    pub(super) index: usize,
    argument: Option<RationalFunction>,
    scale: i64,
}

impl Generator {
    fn new(kind: Kind, index: usize) -> Generator {
        Generator {
            kind,
            index,
            argument: None,
            scale: 1,
        }
    }

    /// `Generator._argument`.
    fn argument_expr(&self, de: &DifferentialExtension) -> PolyResult<Basic> {
        match &self.argument {
            Some(a) => a.as_expr(),
            None => term_expr(extarg(de, self.index)),
        }
    }

    /// `Generator._argument_element`.
    fn argument_element(&self, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
        match &self.argument {
            Some(a) => Ok(a.clone()),
            None => term_element(extarg(de, self.index)),
        }
    }

    /// `scale*t_i` as an element of the field.
    fn scaled_monomial(&self, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
        RationalFunction::generator(&de.T[self.index]).mul(&rf_int(self.scale))
    }

    /// `2*I*e`.
    fn doubled(e: &RationalFunction) -> PolyResult<RationalFunction> {
        e.mul(&imaginary())?.mul(&rf_int(2))
    }

    fn part(&self, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
        let i: usize = self.index;
        match self.kind {
            Kind::Exp => de.D[i].quo(&monomial_t(&de.T[i]))?.as_element(),
            Kind::Log => de.D[i].as_element()?.mul(&rf_int(self.scale)),
            Kind::Tan => Generator::doubled(&de.D[i].quo(&t2_1(&de.T[i]))?.as_element()?),
            Kind::Atan => Generator::doubled(&de.D[i].as_element()?),
        }
    }

    /// The logarithm of the multiplicative term (up to a constant).
    fn additive(&self, de: &DifferentialExtension) -> PolyResult<Basic> {
        let term: Basic = match self.kind {
            Kind::Exp | Kind::Tan => self.argument_expr(de)?,
            Kind::Log => crate::core::mul::mul(&[Basic::int(self.scale), de.T[self.index].clone()])?,
            Kind::Atan => de.T[self.index].clone(),
        };
        match self.kind {
            Kind::Exp | Kind::Log => Ok(term),
            Kind::Tan | Kind::Atan => crate::core::mul::mul(&[Basic::int(2), Basic::imaginary_unit(), term]),
        }
    }

    pub(super) fn additive_element(&self, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
        match self.kind {
            Kind::Exp => self.argument_element(de),
            Kind::Log => self.scaled_monomial(de),
            Kind::Tan => Generator::doubled(&self.argument_element(de)?),
            Kind::Atan => Generator::doubled(&RationalFunction::generator(&de.T[self.index])),
        }
    }

    /// The exponential of the additive term (up to a constant), an element of
    /// the field.
    pub(super) fn multiplicative_element(&self, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
        let a: RationalFunction = match self.kind {
            Kind::Exp => return Ok(RationalFunction::generator(&de.T[self.index])),
            Kind::Log => return self.argument_element(de),
            Kind::Tan => RationalFunction::generator(&de.T[self.index]),
            Kind::Atan => self.argument_element(de)?,
        };
        let ia: RationalFunction = a.mul(&imaginary())?;
        ia.add(&one())?.div(&one().sub(&ia)?)
    }

    fn multiplicative(&self, de: &DifferentialExtension) -> PolyResult<Basic> {
        match self.kind {
            Kind::Exp => Ok(de.T[self.index].clone()),
            Kind::Log => self.argument_expr(de),
            Kind::Tan | Kind::Atan => self.multiplicative_element(de)?.as_expr(),
        }
    }
}

/// The argument of the monomial `DE.T[i]` given by `DE.extargs` (`_extarg`).
fn extarg(de: &DifferentialExtension, i: usize) -> Option<&Basic> {
    i.checked_sub(1)
        .and_then(|k| de.extargs.get(k))
        .and_then(Option::as_ref)
}

/// The tower at the level of `DE.T[i]` (below the current one), a copy
/// (`_AtLevel`).
fn at_level(de: &DifferentialExtension, i: usize) -> PolyResult<DifferentialExtension> {
    let mut lower: DifferentialExtension = de.clone();
    while lower.T.len() as i64 + lower.level > i as i64 {
        lower.decrement_level()?;
    }
    Ok(lower)
}

/// The generator of the structure theorems for the monomial `t == DE.T[i]` whose
/// argument is not known (not labeled in `DE.exts`, or labeled `exp` or `log`
/// without `DE.extargs`), `None` when it does not contribute;
/// `NotImplementedError` when that is not decided.
///
/// The structure theorems describe `D(K) & LD_QQ(K)` (the elements which are
/// derivatives and logarithmic derivatives of radicals at the same time). For `t`
/// over `k` and `Du == Dv/(n*v)` with `u`, `v` in `k(t)`: the normal poles cancel,
/// and
///
/// - `t` primitive: `u == c*t + u0` with a constant `c` and `u0`, `v` in `k`, so
///   `c*Dt + Du0` is in `LD_QQ(k)`. When `n*Dt == Da/a` for some `a` in `k`
///   (Section 5.12, in-field recognition) `t` is `log(a)/n` up to a constant: a
///   logarithmic generator. When `Dt` has no elementary integral over `k`
///   ([`super::parametric::elementary_space`]) `c == 0` (otherwise `Dt ==
///   (Dv/(n*v) - Du0)/c` would have one): no contribution.
/// - `t` hyperexponential, `Dt == eta*t`: `u == u0` and `v == w*t**m` with `u0`,
///   `w` in `k`, so `Du0 - (m/n)*eta` is in `LD_QQ(k)`. When `eta == Da` for some
///   `a` in `k` (Section 5.12, [`is_deriv_in_field`]) `t` is `exp(a)` up to a
///   constant: an exponential generator. When `eta` has no elementary integral
///   over `k`, `m == 0`: no contribution.
/// - `t` hypertangent with `sqrt(-1)` not in the field: no contribution (as in
///   Corollary 9.3.2 of Bronstein's book, `v == w*(t**2 + 1)**m` and `Dv/v` has
///   the term `2*m*eta*t`).
///
/// The cases in between (an elementary integral which is not of these forms, such
/// as `Dt == 1/(x**2 + 1)`) raise `NotImplementedError` (`_unlabeled_generator`).
fn unlabeled_generator(de: &DifferentialExtension, i: usize, has_i: bool) -> PolyResult<Option<Generator>> {
    let case: Case = de.cases[i];
    let t: &Basic = &de.T[i];
    match case {
        Case::Tan if !has_i => Ok(None),
        Case::Primitive => {
            let beta: RationalFunction = de.D[i].as_element()?;
            let mut lower: DifferentialExtension = at_level(de, i - 1)?;
            let (ba, bd) = frac_in(&beta, &lower.t, true)?;
            if let Some((n, a)) = is_log_deriv_k_t_radical_in_field(&ba, &bd, &mut lower, None)? {
                return Ok(Some(Generator {
                    kind: Kind::Log,
                    index: i,
                    argument: Some(a),
                    scale: n,
                }));
            }
            if super::parametric::elementary_space(&beta, &[], &mut lower)?.is_none() {
                return Ok(None);
            }
            Err(PolyError::NotImplemented(format!(
                "The structure theorems over the primitive monomial {} (D{} == {}), whose derivative has an \
                 elementary integral but is not the logarithmic derivative of a radical, are not implemented.",
                t,
                t,
                beta.as_expr()?
            )))
        }
        Case::Exp => {
            let eta: RationalFunction = de.D[i].quo(&monomial_t(t))?.as_element()?;
            let mut lower: DifferentialExtension = at_level(de, i - 1)?;
            let (ea, ed) = frac_in(&eta, &lower.t, true)?;
            if let Some((a, d)) = is_deriv_in_field(&ea, &ed, &mut lower)? {
                return Ok(Some(Generator {
                    kind: Kind::Exp,
                    index: i,
                    argument: Some(el(&a, &d)?),
                    scale: 1,
                }));
            }
            if super::parametric::elementary_space(&eta, &[], &mut lower)?.is_none() {
                return Ok(None);
            }
            Err(PolyError::NotImplemented(format!(
                "The structure theorems over the hyperexponential monomial {} (D{}/{} == {}), whose logarithmic \
                 derivative has an elementary integral but is not a derivative, are not implemented.",
                t,
                t,
                t,
                eta.as_expr()?
            )))
        }
        _ => Err(PolyError::NotImplemented(format!(
            "The structure theorems need every monomial of the tower labeled as 'exp', 'log', 'tan' or 'atan' in \
             DE.exts, or primitive or hyperexponential: {} (D{} == {}) is not.",
            t,
            t,
            de.D[i].as_expr()?
        ))),
    }
}

/// The generators of the structure theorems for logarithmic derivatives, in
/// the order `E, L` (and `T, A` when `sqrt(-1)` is in the field): Theorem 9.3.1
/// of Bronstein's book over the presentation of the field in which the
/// hypertangent and arc-tangent monomials are replaced by the hyperexponential
/// `exp(2*I*a_i)` and the logarithm `2*I*atan(a_i)`; with `sqrt(-1)` not in the
/// field they do not contribute (Corollary 9.3.2 (i) and (ii)). Then the
/// monomials which are not labeled, or whose argument is not given, at or below
/// the current level ([`unlabeled_generator`]) (`_log_generators`).
pub(super) fn log_generators(de: &DifferentialExtension, tower: &StructureTower) -> PolyResult<Vec<Generator>> {
    let known = |kind: Kind, indices: &[usize]| -> Vec<Generator> {
        indices
            .iter()
            .filter(|i| extarg(de, **i).is_some())
            .map(|i| Generator::new(kind, *i))
            .collect()
    };
    let mut gens: Vec<Generator> = known(Kind::Exp, &tower.exps);
    gens.extend(known(Kind::Log, &tower.logs));
    if tower.has_i {
        gens.extend(tower.tans.iter().map(|i| Generator::new(Kind::Tan, *i)));
        gens.extend(tower.atans.iter().map(|i| Generator::new(Kind::Atan, *i)));
    }
    for i in 1..=current_top(de) {
        let tangent: bool = tower.tans.contains(&i) || tower.atans.contains(&i);
        let labeled: bool = tangent || tower.exps.contains(&i) || tower.logs.contains(&i);
        // (a tangent labeled without its argument: term_expr() raises when needed)
        if tangent || (labeled && extarg(de, i).is_some()) {
            continue;
        }
        gens.extend(unlabeled_generator(de, i, tower.has_i)?);
    }
    Ok(gens)
}

pub(super) fn parts_of(gens: &[Generator], de: &DifferentialExtension) -> PolyResult<Vec<RationalFunction>> {
    gens.iter().map(|g| g.part(de)).collect()
}

fn l_part(de: &DifferentialExtension, indices: &[usize]) -> PolyResult<Vec<RationalFunction>> {
    indices.iter().map(|i| de.D[*i].as_element()).collect()
}

fn t_part(de: &DifferentialExtension, indices: &[usize]) -> PolyResult<Vec<RationalFunction>> {
    indices
        .iter()
        .map(|i| de.D[*i].quo(&t2_1(&de.T[*i]))?.as_element())
        .collect()
}

/// The least common denominator of the rational numbers.
fn common_denominator(fractions: &[Rat]) -> Int {
    fractions.iter().fold(Int::ONE, |n, q| ilcm(&n, &denominator(q)))
}

/// The structure theorems for the parametric logarithmic derivative problem:
/// equation (7.44) of Section 7.3 of Bronstein's book, with `theta` adjoined as
/// an extra hyperexponential generator. With `sqrt(-1)` in the field the
/// hypertangent and arc-tangent monomials take part too, as `exp(2*I*a_i)` and
/// `2*I*atan(a_i)`.
///
/// `(n, m, v)`, or `None`, which means that `f - (m/n)*w` is not a `QQ`-linear
/// combination of the logarithmic derivatives available from the current tower
/// for any `m/n`: this does NOT prove that no solution exists, and `n` need not
/// be the least one. [`parametric_log_deriv`] decides the problem
/// (`parametric_log_deriv_structure`).
pub fn parametric_log_deriv_structure(
    fa: &TowerPoly,
    fd: &TowerPoly,
    wa: &TowerPoly,
    wd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(i64, i64, RationalFunction)>> {
    let gens: Vec<Generator> = log_generators(de, &structure_tower(de, &[fa, fd, wa, wd], true)?)?;
    let parts: Vec<RationalFunction> = parts_of(&gens, de)?;
    let w: RationalFunction = el(wa, wd)?;
    let f: RationalFunction = el(fa, fd)?;
    let mut row: Vec<RationalFunction> = vec![w.clone()];
    row.extend(parts.iter().cloned());
    let n: usize = row.len();
    let Some(s) = rational_constant_solutions(&[row], std::slice::from_ref(&f), n, de)? else {
        // f - (m/n)*w is not a combination of the available logarithmic
        // derivatives for any m/n.
        return Ok(None);
    };
    let n: Int = common_denominator(&s.point);
    let xs: Vec<i64> = s
        .point
        .iter()
        .map(|q| to_i64(&numerator(&(q * Rat::from(n.clone())))))
        .collect::<PolyResult<_>>()?;
    let m: i64 = xs[0];
    let mut v: RationalFunction = one();
    for (g, k) in gens.iter().zip(&xs[1..]) {
        if *k != 0 {
            v = v.mul(&g.multiplicative_element(de)?.pow(*k)?)?;
        }
    }
    // Defensive check of n*f == Dv/v + m*w (Dv/v is the same QQ-linear
    // combination of the generator logarithmic derivatives by construction; the
    // numerical constants in their normal form, log(4) == 2*log(2))
    let mut elements: Vec<RationalFunction> = vec![f, w];
    elements.extend(parts);
    let normal: Vec<RationalFunction> = normalize_constants(&elements, &de.T)?;
    let mut check: RationalFunction = zero();
    for (part, k) in normal[2..].iter().zip(&xs[1..]) {
        check = check.add(&part.mul(&rf_int(*k))?)?;
    }
    let left: RationalFunction = normal[0]
        .mul(&RationalFunction::from_int(&n))?
        .sub(&normal[1].mul(&rf_int(m))?)?;
    if !left.sub(&check)?.is_zero() {
        // a RuntimeError in Python
        return Err(PolyError::Arithmetic(
            "The solution of the structure system failed verification.".to_string(),
        ));
    }
    Ok(Some((to_i64(&n)?, m, v)))
}

/// The parametric logarithmic derivative problem from Section 7.3 of
/// Bronstein's book: `n*f == Dv/v + m*w` for `n, m` in `ZZ`, `n != 0`, and `v` in
/// `k(t)*`. A solution `(n, m, v)` with the least `n > 0`, or `None`, which
/// proves that there is none. The heuristic is tried first; when it fails, the
/// problem is decided by
/// [`super::logderivative::parametric_log_deriv_complete`]. The parameters of
/// the integrand are generic (`parametric_log_deriv`).
pub fn parametric_log_deriv(
    fa: &TowerPoly,
    fd: &TowerPoly,
    wa: &TowerPoly,
    wd: &TowerPoly,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<(i64, i64, RationalFunction)>> {
    match parametric_log_deriv_heu(fa, fd, wa, wd, de) {
        Err(e) if caught_not_implemented(&e) => super::logderivative::parametric_log_deriv_complete(fa, fd, wa, wd, de),
        other => other,
    }
}

/// The index into `DE.T` of the current level.
fn current_top(de: &DifferentialExtension) -> usize {
    (de.T.len() as i64 + de.level) as usize
}

fn tower_has_i(de: &DifferentialExtension, polys: &[&TowerPoly]) -> bool {
    let i_list: [Basic; 1] = [Basic::imaginary_unit()];
    let top: usize = (de.T.len() as i64 + de.level) as usize;
    polys.iter().any(|p| p.has(&i_list)) || de.D[..=top].iter().any(|d| d.has(&i_list))
}

/// The index sets of the tower at the current level (`_structure_tower`): the
/// hyperexponential (`E`), logarithmic (`L`), hypertangent (`T`) and
/// arc-tangent (`A`) monomials, and whether `sqrt(-1)` is in the field (in the
/// tower or in the inputs of the caller), in which case the real version of the
/// theorems (Theorem 9.3.2) does not apply and the hypertangent and arc-tangent
/// monomials are exponentials and logarithms of the complex version (see
/// [`Generator`]).
///
/// The structure theorems of the tangents need every monomial of the tower
/// labeled: `NotImplementedError` otherwise, unless `unlabeled` (the theorems of
/// the exponentials and logarithms, where [`log_generators`] classifies the
/// monomials which are not labeled).
pub(super) struct StructureTower {
    exps: Vec<usize>,
    logs: Vec<usize>,
    pub(super) tans: Vec<usize>,
    pub(super) atans: Vec<usize>,
    has_i: bool,
}

pub(super) fn structure_tower(
    de: &DifferentialExtension,
    polys: &[&TowerPoly],
    unlabeled: bool,
) -> PolyResult<StructureTower> {
    let top: usize = current_top(de);
    if !unlabeled && (0..top).any(|i| !matches!(de.exts.get(i), Some(Some(_)))) {
        return Err(PolyError::NotImplemented(
            "The structure theorems need every monomial of the tower labeled as 'exp', 'log', 'tan' or 'atan' in DE.exts; nonelementary extensions are not supported."
                .to_string(),
        ));
    }
    let keep = |v: Vec<usize>| -> Vec<usize> { v.into_iter().filter(|i| *i <= top).collect() };
    Ok(StructureTower {
        exps: keep(de.indices(Extension::Exp)),
        logs: keep(de.indices(Extension::Log)),
        tans: keep(de.indices(Extension::Tan)),
        atans: keep(de.indices(Extension::Atan)),
        has_i: tower_has_i(de, polys),
    })
}

/// The rational coefficients `ri` with `rhs == Sum(ri*parts_i)`, or `None`,
/// which means that `rhs` is not a rational combination of `parts`. The
/// rational solutions are those of [`rational_constant_solutions`]: a
/// coefficient with a parameter in it (the `v` of `exp(v*log(x))`) is a
/// constant transcendental over `QQ` for a generic value of it, and a numerical
/// one is decided in a basis over `QQ` of the constants, by the theorems of
/// Baker, Lindemann--Weierstrass and Gelfond--Schneider ([`super::constants`];
/// `NotImplementedError` when no theorem decides it, such as for `pi` and `E`)
/// (`_structure_solve`).
pub(super) fn structure_solve(
    parts: &[RationalFunction],
    rhs: &RationalFunction,
    de: &DifferentialExtension,
) -> PolyResult<Option<Vec<Rat>>> {
    if rhs.is_zero() {
        return Ok(Some(vec![Rat::ZERO; parts.len()]));
    }
    let Some(s) = rational_constant_solutions(&[parts.to_vec()], std::slice::from_ref(rhs), parts.len(), de)? else {
        return Ok(None);
    };
    // (checked with the numerical constants in their normal form: log(4) ==
    // 2*log(2))
    let mut elements: Vec<RationalFunction> = parts.to_vec();
    elements.push(rhs.clone());
    let normal: Vec<RationalFunction> = normalize_constants(&elements, &de.T)?;
    let mut total: RationalFunction = zero();
    for (p, q) in normal[..parts.len()].iter().zip(&s.point) {
        total = total.add(&p.mul(&RationalFunction::from_fraction(q))?)?;
    }
    if !total.sub(&normal[parts.len()])?.is_zero() {
        // a RuntimeError in Python
        return Err(PolyError::Arithmetic(
            "The candidate solution of the structure system failed verification.".to_string(),
        ));
    }
    Ok(Some(s.point))
}

/// `a - b` with the numerical constants in their normal form (see
/// [`normalize_constants`]), so that a difference which is a constant is seen as
/// one (`_normal_difference`).
fn normal_difference(
    a: &RationalFunction,
    b: &RationalFunction,
    de: &DifferentialExtension,
) -> PolyResult<RationalFunction> {
    let normal: Vec<RationalFunction> = normalize_constants(&[a.clone(), b.clone()], &de.T)?;
    normal[0].sub(&normal[1])
}

fn df_over_f(fa: &TowerPoly, fd: &TowerPoly, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    let dfa: TowerPoly = fd
        .mul(&derivation(fa, de, false)?)?
        .sub(&fa.mul(&derivation(fd, de, false)?)?)?;
    dfa.as_element()?.div(&fd.mul(fa)?.as_element()?)
}

fn df(fa: &TowerPoly, fd: &TowerPoly, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    let dfa: TowerPoly = fd
        .mul(&derivation(fa, de, false)?)?
        .sub(&fa.mul(&derivation(fd, de, false)?)?)?;
    dfa.as_element()?.div(&fd.pow(2).as_element()?)
}

/// `e**j` as the powers of the square-free factors of the numerator and the
/// denominator of `e` (so that `sqrt(x**2)` is `x`) (`_powers_of_factors`).
fn powers_of_factors(e: &Basic, j: &Rat) -> PolyResult<Basic> {
    let jj: Basic = number(j);
    if denominator(j) == Int::ONE {
        // an integer power needs no factors (and no domain for I)
        return crate::core::power::pow(e, &jj);
    }
    let (n, d) = crate::core::expr::as_numer_denom(e)?;
    let mut parts: Vec<Basic> = Vec::new();
    for (f, sign) in [(n, 1i64), (d, -1i64)] {
        let (coeff, terms) = match crate::polys::polytools::sqf_list(&f, &[]) {
            // coefficients in QQ(I) (sqrt(-1) in the field): the irreducible
            // factors over it, square-free
            Err(PolyError::Polys(crate::error::PolysErrorKind::CoercionFailed, _)) => {
                super::logderivative::field_factors(&f)?
            }
            found => found?,
        };
        parts.push(crate::core::power::pow(
            &coeff,
            &crate::core::mul::mul(&[Basic::int(sign), jj.clone()])?,
        )?);
        for (b, k) in terms {
            parts.push(crate::core::power::pow(
                &b,
                &crate::core::mul::mul(&[Basic::int(sign), k, jj.clone()])?,
            )?);
        }
    }
    crate::core::mul::mul(&parts)
}

/// `Sum(i*j)` of the pairs.
fn combination(terms: &Terms) -> PolyResult<Basic> {
    let mut summands: Vec<Basic> = Vec::new();
    for (i, j) in terms {
        summands.push(crate::core::mul::mul(&[i.clone(), j.clone()])?);
    }
    crate::core::add::add(&summands)
}

fn cancel_expr(e: &Basic) -> PolyResult<Basic> {
    match RationalFunction::from_expr(e) {
        Ok(r) => r.as_expr(),
        Err(err) if caught_not_implemented(&err) => crate::polys::polytools::cancel(e, &[]),
        Err(err) => Err(err),
    }
}

/// `f` as `Du/u` for a product `u` of powers of the exponential and
/// logarithmic generators, up to a constant (`is_deriv_k`): `(ans, u, const)`.
///
/// The hypertangent and arc-tangent monomials never contribute when `sqrt(-1)`
/// is not in `K` (Corollary 9.3.2 (i)). When it is (in the tower or in `f`), the
/// complex theorem applies to the presentation of `K` in which `tan(a_i)` is
/// replaced by the hyperexponential `exp(2*I*a_i)` and `atan(a_i)` by the
/// logarithm `2*I*atan(a_i)`: their terms in `u` are `2*I*a_i` and `2*I*t_i`.
///
/// A monomial which is not labeled in `DE.exts` (a nonelementary one, such as
/// `erf(x)` or `Ei(x)` in a tower given by hand), or labeled `exp` or `log`
/// without its argument in `DE.extargs`, is an exponential or a logarithm when
/// the in-field algorithms of Section 5.12 find its argument, and does not
/// contribute when the integral of its (logarithmic) derivative is not
/// elementary; `NotImplementedError` otherwise (see [`unlabeled_generator`]). The
/// terms of a monomial whose argument was found refer to that argument
/// (determined up to a constant).
pub fn is_deriv_k(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(Terms, Basic, Basic)>> {
    let dff: RationalFunction = df_over_f(fa, fd, de)?;
    let gens: Vec<Generator> = log_generators(de, &structure_tower(de, &[fa, fd], true)?)?;
    let Some(u) = structure_solve(&parts_of(&gens, de)?, &dff, de)? else {
        return Ok(None);
    };
    let terms: Vec<Basic> = gens.iter().map(|g| g.additive(de)).collect::<PolyResult<_>>()?;
    let ans: Terms = terms.into_iter().zip(u.iter().map(number)).collect();
    let result: Basic = combination(&ans)?;
    let mut l: Vec<Basic> = Vec::new();
    for (g, j) in gens.iter().zip(&u) {
        l.push(powers_of_factors(&g.multiplicative(de)?, j)?);
    }
    let f: Basic = el(fa, fd)?.as_expr()?;
    let constant: Basic = cancel_expr(&crate::core::mul::mul(&[
        f,
        crate::core::power::pow(&crate::core::mul::mul(&l)?, &Basic::int(-1))?,
    ])?)?;
    Ok(Some((ans, result, constant)))
}

/// The generators of a structure equation and its rational coefficients.
type StructureSolution = (Vec<Generator>, Vec<Rat>);

/// The generators and the rational coefficients of the structure equation of
/// [`is_log_deriv_k_t_radical`], `None` when it has no solution
/// (`_radical_solution`).
fn radical_solution(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<StructureSolution>> {
    let dff: RationalFunction = df(fa, fd, de)?;
    // Our assumption here is that each monomial is recursively transcendental
    let gens: Vec<Generator> = log_generators(de, &structure_tower(de, &[fa, fd], true)?)?;
    let found: Option<Vec<Rat>> = structure_solve(&parts_of(&gens, de)?, &dff, de)?;
    Ok(found.map(|u| (gens, u)))
}

/// When `exp(f)` is algebraic over the tower through its hypertangent monomials
/// (`sqrt(-1)` in the field): the pairs `(i, m)` of the monomials `t_i ==
/// tan(a_i)` whose coefficient in the solution of the structure theorem of
/// [`is_log_deriv_k_t_radical`] has the denominator `m > 1`. `exp(2*I*a_i/m)` is a
/// rational function of `tan(a_i/m)`, and `tan(a_i)` one of `tan(a_i/m)` (the
/// multiple-angle formula), so the tower built with `tan(a_i/m)` in the place of
/// `tan(a_i)` does not need the radical. Empty when there is no such monomial (or
/// no solution): `exp(I*x)` over `QQ(I)(x, tan(x))` gives `[(1, 2)]`
/// (`exp_radical_tangents`).
pub fn exp_radical_tangents(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Vec<(usize, Int)>> {
    let Some((gens, u)) = radical_solution(fa, fd, de)? else {
        return Ok(Vec::new());
    };
    Ok(gens
        .iter()
        .zip(&u)
        .filter(|(g, r)| g.kind == Kind::Tan && denominator(r) > Int::ONE)
        .map(|(g, r)| (g.index, denominator(r)))
        .collect())
}

/// `f` as `Du/u` with `u` a radical of a product of the generators, up to
/// a constant (`is_log_deriv_k_t_radical`): `(ans, u, n, const)`.
///
/// With `sqrt(-1)` in `K` the hypertangent and arc-tangent monomials take part
/// as in [`is_deriv_k`]: their terms in `u` are `(1 + I*t_i)/(1 - I*t_i)` and
/// `(1 + I*a_i)/(1 - I*a_i)`. The monomials which are not labeled, or labeled
/// without their argument, are classified as in [`is_deriv_k`].
pub fn is_log_deriv_k_t_radical(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(Terms, Basic, i64, Basic)>> {
    let Some((gens, u)) = radical_solution(fa, fd, de)? else {
        // No constant solution
        return Ok(None);
    };
    let n: Int = common_denominator(&u);
    let un: Vec<Rat> = u.iter().map(|q| q * Rat::from(n.clone())).collect();
    let terms: Vec<Basic> = gens.iter().map(|g| g.multiplicative(de)).collect::<PolyResult<_>>()?;
    let ans: Terms = terms.into_iter().zip(un.iter().map(number)).collect();
    let mut factors: Vec<Basic> = Vec::new();
    for (i, j) in &ans {
        factors.push(crate::core::power::pow(i, j)?);
    }
    let result: Basic = crate::core::mul::mul(&factors)?;
    // exp(f) will be the same as result up to a multiplicative constant. We now
    // find the log of that constant.
    let mut total: RationalFunction = zero();
    for (g, j) in gens.iter().zip(&u) {
        total = total.add(&g.additive_element(de)?.mul(&RationalFunction::from_fraction(j))?)?;
    }
    let constant: RationalFunction = normal_difference(&el(fa, fd)?, &total, de)?;
    Ok(Some((ans, result, to_i64(&n)?, constant.as_expr()?)))
}

/// `f` as `D atan(u)`-like combination of the tangent and arc-tangent
/// generators (`is_deriv_k_atan`): `(ans, u)`.
///
/// The theorem requires `K` to be a real elementary extension of `C(x)` with
/// `sqrt(-1)` not in `K`. When `sqrt(-1)` is in `K` (in the tower or in `f`),
/// `Df/(f**2 + 1) == Dg/(2*I*g)` with `g == (1 + I*f)/(1 - I*f)`, so `atan(f) ==
/// u/(2*I) + c` where `Dg/g == Du` is decided by the complex structure theorem of
/// [`is_deriv_k`] (in which the exponentials and logarithms of the tower
/// contribute too); then the coefficients of `ans` are complex numbers.
pub fn is_deriv_k_atan(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(Terms, Basic)>> {
    let tower: StructureTower = structure_tower(de, &[fa, fd], false)?;
    if tower.has_i {
        // atan(f) == log(g)/(2*I) up to a constant, g == (1 + I*f)/(1 - I*f):
        // Dg/g == 2*I*Df/(f**2 + 1) == Sum(ri*parts_i) over the complex
        // generators; the hypertangent and arc-tangent ones give the terms a_i
        // and t_i with the coefficients ri (their parts are 2*I*Da_i and
        // 2*I*Dt_i), the others their additive terms with ri/(2*I)
        let ifa: TowerPoly = fa.mul_ground(&imaginary());
        let (ga, gd) = (fd.add(&ifa)?, fd.sub(&ifa)?);
        if ga.is_zero() || gd.is_zero() {
            return Err(PolyError::Value(format!(
                "atan({}) is not defined",
                el(fa, fd)?.as_expr()?
            )));
        }
        let gens: Vec<Generator> = log_generators(de, &tower)?;
        let Some(uc) = structure_solve(&parts_of(&gens, de)?, &df_over_f(&ga, &gd, de)?, de)? else {
            return Ok(None);
        };
        // 1/(2*I)
        let half: Basic = crate::core::mul::mul(&[super::risch::small_rational(-1, 2), Basic::imaginary_unit()])?;
        let mut ans: Terms = Vec::new();
        for (g, r) in gens.iter().zip(&uc) {
            match g.kind {
                Kind::Tan => ans.push((g.argument_expr(de)?, number(r))),
                Kind::Atan => ans.push((de.T[g.index].clone(), number(r))),
                // (the terms of the real version and, only when they
                // contribute, those of the exponentials and logarithms)
                _ if *r != Rat::ZERO => {
                    ans.push((g.additive(de)?, crate::core::mul::mul(&[half.clone(), number(r)])?));
                }
                _ => {}
            }
        }
        let total: Basic = combination(&ans)?;
        return Ok(Some((ans, total)));
    }
    // Compute Df/(f**2 + 1)
    let dfa: TowerPoly = fd
        .mul(&derivation(fa, de, false)?)?
        .sub(&fa.mul(&derivation(fd, de, false)?)?)?;
    let dff: RationalFunction = dfa.as_element()?.div(&fa.pow(2).add(&fd.pow(2))?.as_element()?)?;
    let (t_idx, a_idx) = (tower.tans, tower.atans);
    let mut parts: Vec<RationalFunction> = t_part(de, &t_idx)?;
    parts.extend(l_part(de, &a_idx)?);
    let Some(u) = structure_solve(&parts, &dff, de)? else {
        return Ok(None);
    };
    let mut terms: Vec<Basic> = t_idx
        .iter()
        .map(|i| term_expr(extarg(de, *i)))
        .collect::<PolyResult<_>>()?;
    terms.extend(a_idx.iter().map(|i| de.T[*i].clone()));
    let ans: Terms = terms.into_iter().zip(u.iter().map(number)).collect();
    let total: Basic = combination(&ans)?;
    Ok(Some((ans, total)))
}

/// The tangent analogue of [`is_log_deriv_k_t_radical`]
/// (`is_log_deriv_k_t_radical_tan`).
///
/// When `sqrt(-1)` is in `K` (in the tower or in `f`), `tan(f)` is algebraic
/// over `K` exactly when `exp(2*I*f)` is, i.e. when `2*I*Df` is the logarithmic
/// derivative of a `K`-radical, decided by the complex structure theorem of
/// [`is_log_deriv_k_t_radical`]: the hypertangent and arc-tangent monomials
/// then contribute as in the real case, and the exponentials and logarithms of
/// the tower may too (`tan(-I*x/2) == -I*tanh(x/2)` is in `QQ(I)(x, exp(x))`):
/// their terms in `ans` are `-I*a_i/2` for `exp(a_i)` and `-I*t_i/2` for a
/// logarithm `t_i` (the tangent of such a term is `-I*(u - 1)/(u + 1)` with `u ==
/// exp(a_i)` or the argument of `t_i`, see [`tangent_terms`]).
pub fn is_log_deriv_k_t_radical_tan(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(Terms, Basic, i64, Basic)>> {
    let Some((gens, u)) = tan_solution(fa, fd, de)? else {
        // No constant solution
        return Ok(None);
    };
    let n: Int = common_denominator(&u);
    let un: Vec<Rat> = u.iter().map(|q| q * Rat::from(n.clone())).collect();
    let terms: Vec<Basic> = gens.iter().map(|g| tan_term(g, de)).collect::<PolyResult<_>>()?;
    let ans: Terms = terms.into_iter().zip(un.iter().map(number)).collect();
    let result: Basic = combination(&ans)?;
    let mut result_el: RationalFunction = zero();
    for (g, j) in gens.iter().zip(&un) {
        result_el = result_el.add(&tan_term_element(g, de)?.mul(&RationalFunction::from_fraction(j))?)?;
    }
    let nb: RationalFunction = RationalFunction::from_int(&n);
    let constant: RationalFunction = normal_difference(&el(fa, fd)?, &result_el.div(&nb)?, de)?;
    Ok(Some((ans, result, to_i64(&n)?, constant.as_expr()?)))
}

/// `2*I` (`_TWO_I_EL`).
fn two_i() -> PolyResult<RationalFunction> {
    Generator::doubled(&one())
}

/// The term `theta` of the generator `g` in `f == Sum(ri*theta_i) + const`
/// ([`is_log_deriv_k_t_radical_tan`]): the argument of a tangent, an arc-tangent,
/// `-I*a/2` for an exponential `exp(a)` and `-I*t/2` for a logarithm `t`
/// (`_tan_term`).
fn tan_term(g: &Generator, de: &DifferentialExtension) -> PolyResult<Basic> {
    match g.kind {
        Kind::Tan => g.argument_expr(de),
        Kind::Atan => Ok(de.T[g.index].clone()),
        Kind::Exp | Kind::Log => crate::core::mul::mul(&[
            super::risch::small_rational(-1, 2),
            Basic::imaginary_unit(),
            g.additive(de)?,
        ]),
    }
}

/// `_tan_term_element`.
fn tan_term_element(g: &Generator, de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    g.additive_element(de)?.div(&two_i()?)
}

/// The generators and the rational coefficients `ri` with `f == Sum(ri*theta_i) +
/// const` ([`tan_term`]), `None` when there are none: the tangents and arc-tangents
/// of the tower with all their coefficients, the exponentials and logarithms
/// (`sqrt(-1)` in the field only) with the nonzero ones (`_tan_solution`).
fn tan_solution(fa: &TowerPoly, fd: &TowerPoly, de: &DifferentialExtension) -> PolyResult<Option<StructureSolution>> {
    let dff: RationalFunction = df(fa, fd, de)?;
    let tower: StructureTower = structure_tower(de, &[fa, fd], false)?;
    let two_i: RationalFunction = two_i()?;
    let (gens, found): (Vec<Generator>, Option<Vec<Rat>>) = if tower.has_i {
        // 2*I*Df == Sum(ri*parts_i) over the complex generators (their parts are
        // D(2*I*theta_i))
        let gens: Vec<Generator> = log_generators(de, &tower)?;
        let found: Option<Vec<Rat>> = structure_solve(&parts_of(&gens, de)?, &dff.mul(&two_i)?, de)?;
        (gens, found)
    } else {
        // the real version (Corollary 9.3.2 (iv)): the parts Dt_i/(t_i**2 + 1) of
        // the tangents and Dt_i of the arc-tangents
        let mut gens: Vec<Generator> = tower.tans.iter().map(|i| Generator::new(Kind::Tan, *i)).collect();
        gens.extend(tower.atans.iter().map(|i| Generator::new(Kind::Atan, *i)));
        let parts: Vec<RationalFunction> = gens
            .iter()
            .map(|g| g.part(de)?.div(&two_i))
            .collect::<PolyResult<_>>()?;
        let found: Option<Vec<Rat>> = structure_solve(&parts, &dff, de)?;
        (gens, found)
    };
    let Some(uc) = found else {
        return Ok(None);
    };
    let mut kept: Vec<(Generator, Rat)> = gens
        .into_iter()
        .zip(uc)
        .filter(|(g, r)| matches!(g.kind, Kind::Tan | Kind::Atan) || *r != Rat::ZERO)
        .collect();
    // the tangents first, then the arc-tangents, then the others
    kept.sort_by_key(|(g, _)| match g.kind {
        Kind::Tan => 0,
        Kind::Atan => 1,
        Kind::Exp => 2,
        Kind::Log => 3,
    });
    Ok(Some(kept.into_iter().unzip()))
}

/// `tan(f)` over the tower: `None` when it is a new monomial (Theorem 5.10.1 of
/// Bronstein's book), otherwise `(terms, c)` with rational `ri` and `f ==
/// Sum(ri*theta_i) + c`, `c` a constant, where the `(tan(theta_i), ri)` are the
/// terms: a hypertangent monomial `t_i == tan(a_i)` for `theta_i == a_i`, the
/// argument `a_i` of an arc-tangent monomial `t_i == atan(a_i)` for `theta_i ==
/// t_i`, and, when `sqrt(-1)` is in the field, `-I*(u - 1)/(u + 1)` for `theta_i ==
/// -I*log(u)/2` with `u` an exponential monomial or the argument of a logarithmic
/// one (`tan(-I*y/2) == -I*tanh(y/2)`). When all the `ri` are integers, `tan(f)` is
/// in the field (the addition and the multiple-angle formulas); otherwise it is
/// algebraic over it.
///
/// `NotImplementedError` when an exponential or a logarithm whose argument is not
/// given in `DE.extargs` takes part (`tangent_terms`).
pub fn tangent_terms(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<(Vec<(Basic, Rat)>, Basic)>> {
    let Some((gens, u)) = tan_solution(fa, fd, de)? else {
        return Ok(None);
    };
    let mut terms: Vec<(Basic, Rat)> = Vec::new();
    let mut theta: RationalFunction = zero();
    for (g, r) in gens.iter().zip(&u) {
        let value: Basic = match g.kind {
            Kind::Tan => de.T[g.index].clone(),
            Kind::Atan => g.argument_expr(de)?,
            Kind::Exp | Kind::Log => {
                if g.argument.is_some() {
                    return Err(PolyError::NotImplemented(format!(
                        "tan({}) through the monomial {}, whose argument is not given.",
                        el(fa, fd)?.as_expr()?,
                        de.T[g.index]
                    )));
                }
                let m: Basic = g.multiplicative(de)?;
                crate::core::mul::mul(&[
                    Basic::int(-1),
                    Basic::imaginary_unit(),
                    crate::core::add::add(&[m.clone(), Basic::int(-1)])?,
                    crate::core::power::pow(&crate::core::add::add(&[m, Basic::int(1)])?, &Basic::int(-1))?,
                ])?
            }
        };
        terms.push((value, r.clone()));
        theta = theta.add(&tan_term_element(g, de)?.mul(&RationalFunction::from_fraction(r))?)?;
    }
    let constant: Basic = normal_difference(&el(fa, fd)?, &theta, de)?.as_expr()?;
    Ok(Some((terms, constant)))
}

/// `(n, u)` with `n f = Du/u`, `u` in the field
/// (`is_log_deriv_k_t_radical_in_field`). The `n` returned is the least one. In
/// the hypertangent case the special polynomial is `t**2 + 1` when `sqrt(-1)` is
/// not in `k(t)`, and `t - I`, `t + I` when it is (in the tower or in `f`), where
/// the polynomial part `a + b*t` needs `b/eta` rational (`eta == Dt/(t**2 + 1)`)
/// and the parametric logarithmic derivative problem of `a` and `I*eta` over
/// `k`.
pub fn is_log_deriv_k_t_radical_in_field(
    fa: &TowerPoly,
    fd: &TowerPoly,
    de: &mut DifferentialExtension,
    case: Option<Case>,
) -> PolyResult<Option<(i64, RationalFunction)>> {
    let (fa, fd) = (in_t(fa, de)?, in_t(fd, de)?);
    let (fa, fd) = fa.cancel(&fd)?;
    let z: Basic = unique_dummy("z");
    let (h, b) = residue_reduce(&fa, &fd, de, Some(&z), true)?;
    if !b {
        return Ok(None);
    }
    let mut roots: Vec<(TowerPoly, Vec<RationalFunction>)> = Vec::new();
    for (i, _) in &h {
        roots.push((i.clone(), rational_roots(i)?));
    }
    if !roots.iter().all(|(i, j)| j.len() as i64 == i.degree(None)) {
        return Ok(None);
    }
    let mut residueterms: Vec<(TowerPoly, Rat)> = Vec::new();
    for (j, (_, residues)) in roots.iter().enumerate() {
        for i in residues {
            let Some(q) = i.as_fraction() else { return Ok(None) };
            residueterms.push((h[j].1.subs(&z, i)?, q));
        }
    }
    let pe: RationalFunction = el(&fa, &fd)?.sub(&residue_derivation_element(&h, de, &z)?)?;
    let Some(p) = TowerPoly::from_element(&pe, &de.t)? else {
        return Ok(None);
    };
    let t: Basic = de.t.clone();
    if p.degree(Some(&t)) >= 1.max(de.d.degree(Some(&t))) {
        return Ok(None);
    }
    let case: Case = case.unwrap_or(de.case);
    let (n, u): (i64, RationalFunction) = match case {
        Case::Exp => {
            let (wa, wd) = de.d.cancel(&monomial_t(&t))?;
            let found = below(de, |de| {
                let (pa, pd) = frac_in_pair(&p, &TowerPoly::one(&p.gen), &de.t, true)?;
                let (wa, wd) = frac_in_pair(&wa, &wd, &de.t, false)?;
                parametric_log_deriv(&pa, &pd, &wa, &wd, de)
            })?;
            let Some((n, e, u_found)) = found else { return Ok(None) };
            (n, u_found.mul(&RationalFunction::generator(&t).pow(e)?)?)
        }
        Case::Primitive => {
            let radical = below(de, |de| {
                let (pa, pd) = frac_in_pair(&p, &TowerPoly::one(&p.gen), &de.t, false)?;
                is_log_deriv_k_t_radical_in_field(&pa, &pd, de, None)
            })?;
            let Some(r) = radical else { return Ok(None) };
            r
        }
        Case::Base => {
            if fd.gcd(&fd.diff(None)?)?.degree(None) > 0 || fa.degree(None) >= fd.degree(None) {
                return Ok(None);
            }
            let mut n: Int = Int::ONE;
            for (_, q) in &residueterms {
                n = ilcm(&n, &denominator(q));
            }
            let mut u: RationalFunction = one();
            for (poly_, mult) in &residueterms {
                let k: i64 = to_i64(&numerator(&(mult * Rat::from(n.clone()))))?;
                u = u.mul(&poly_.as_element()?.pow(k)?)?;
            }
            return Ok(Some((to_i64(&n)?, u)));
        }
        Case::Tan if tower_has_i(de, &[&fa, &fd]) => {
            // sqrt(-1) in k: the special polynomials are t - I and t + I, with
            // D(t - I)/(t - I) == eta*(t + I) and D(t + I)/(t + I) == eta*(t - I)
            // (eta == Dt/(t**2 + 1) in k), so u == v*(t - I)**e1*(t + I)**e2 with
            // v in k* solves n*(a + b*t) == Du/u iff n*b == (e1 + e2)*eta and
            // n*a == Dv/v + (e1 - e2)*I*eta: b/eta == s1 in QQ, and the
            // parametric logarithmic derivative problem N*a == Dv/v + M*I*eta
            // over k gives (e1 - e2)/n == M/N (unique: I*eta is not the
            // logarithmic derivative of a k-radical, since (1 + I*t)/(1 - I*t)
            // is a hyperexponential monomial over k with that logarithmic
            // derivative times 2). The least n is a multiple of N making
            // e1 == n*(s1 + M/N)/2 and e2 == n*(s1 - M/N)/2 integers.
            let eta: RationalFunction = de.d.quo(&t2_1(&t))?.as_element()?;
            let (a, bb) = (p.nth(0), p.nth(1));
            let Some(s1) = bb.div(&eta)?.as_fraction() else {
                return Ok(None);
            };
            let (nv, mv, v0): (i64, i64, RationalFunction) = if a.is_zero() {
                (1, 0, one())
            } else {
                let found = below(de, |de| {
                    let (aa, ad) = frac_in(&a, &de.t, false)?;
                    let (ea, ed) = frac_in(&eta.mul(&imaginary())?, &de.t, false)?;
                    parametric_log_deriv(&aa, &ad, &ea, &ed, de)
                })?;
                let Some(found) = found else { return Ok(None) };
                found
            };
            let c2: Rat = Rat::from(Int::from(mv)) / Rat::from(Int::from(nv));
            let two: Rat = Rat::from(Int::from(2));
            let h1: Rat = (&s1 + &c2) / &two;
            let h2: Rat = (&s1 - &c2) / &two;
            let n: Int = ilcm(&ilcm(&Int::from(nv), &denominator(&h1)), &denominator(&h2));
            let exponent = |h: &Rat| -> PolyResult<i64> { to_i64(&numerator(&(h * Rat::from(n.clone())))) };
            let tf: RationalFunction = RationalFunction::generator(&t);
            let n64: i64 = to_i64(&n)?;
            let u: RationalFunction = v0
                .pow(n64 / nv)?
                .mul(&tf.sub(&imaginary())?.pow(exponent(&h1)?)?)?
                .mul(&tf.add(&imaginary())?.pow(exponent(&h2)?)?)?;
            (n64, u)
        }
        Case::Tan => {
            let eta: RationalFunction = de.d.quo(&t2_1(&t))?.as_element()?;
            let (a, bb) = (p.nth(0), p.nth(1));
            let Some(ratio) = bb.div(&eta.mul(&rf_int(2))?)?.as_fraction() else {
                return Ok(None);
            };
            let (na, v): (i64, RationalFunction) = if a.is_zero() {
                (1, one())
            } else {
                let radical = below(de, |de| {
                    let (aa, ad) = frac_in(&a, &de.t, false)?;
                    is_log_deriv_k_t_radical_in_field(&aa, &ad, de, None)
                })?;
                let Some(r) = radical else { return Ok(None) };
                r
            };
            let n: i64 = to_i64(&ilcm(&Int::from(na), &denominator(&ratio)))?;
            let tf: RationalFunction = RationalFunction::generator(&t);
            let power: i64 = to_i64(&numerator(&(ratio.clone() * Rat::from(Int::from(n)))))?;
            (n, v.pow(n / na)?.mul(&tf.pow(2)?.add(&one())?.pow(power)?)?)
        }
        other => {
            return Err(PolyError::Value(format!(
                "The {} case is not supported in this function.",
                other.name()
            )))
        }
    };
    let mut common: Int = Int::from(n);
    for (_, j) in &residueterms {
        common = ilcm(&common, &denominator(j));
    }
    let m: Int = &common / Int::from(n);
    if common != Int::from(n) * &m {
        return Err(PolyError::Value("Inexact division".to_string()));
    }
    let mut result: RationalFunction = u.pow(to_i64(&m)?)?;
    for (poly_, mult) in &residueterms {
        let k: i64 = to_i64(&numerator(&(mult * Rat::from(common.clone()))))?;
        result = result.mul(&poly_.as_element()?.pow(k)?)?;
    }
    Ok(Some((to_i64(&common)?, result)))
}
