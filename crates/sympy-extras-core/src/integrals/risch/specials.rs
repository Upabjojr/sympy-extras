//! Port of `sympy_extras/integrals/risch/specials.py`: special polynomials
//! of degree one and the Risch differential equation over monomials other
//! than the primitive, hyperexponential and hypertangent ones.
//!
//! A polynomial `p` in `k[t]` is *special* when it divides `Dp` (Definition
//! 3.4.2 of Bronstein's book); the special irreducible monic polynomials form
//! the set `Sirr`. The special part of the denominator of a solution of `a*Dq +
//! b*q == c` (Section 6.2) is a product of elements of `Sirr`, and its
//! exponents are bounded at each of them as for the hyperexponential
//! monomials: for `p == t - alpha` special and `lam == (Dp/p)(alpha)`, `p` not
//! dividing `a`, a solution `q` with `nu_p(q) == n < 0` has `n >= min(0,
//! nu_p(c) - min(0, nu_p(b)))` unless `nu_p(b) == 0` and `-b(alpha)/a(alpha) -
//! n*lam` is the logarithmic derivative of some `z` in `k*`. When no nonzero
//! multiple of `lam` is one (`p` of the first kind) at most one integer `n`
//! has this property, the answer of the parametric logarithmic derivative
//! problem (Section 7.3): [`cancellation_degree`], [`special_orders`],
//! [`special_denom_degree_one`] and [`prde_special_denom_degree_one`].
//!
//! *Linear monomials* (`Dt == eta*t + beta`, `beta != 0`, the case
//! `other_linear`): `Sirr` is empty or `{t - a0}` with `a0` the unique
//! solution in `k` of `Dy - eta*y == beta` ([`linear_special_point`]); with
//! `a0`, `s = t - a0` is a hyperexponential monomial generating the same
//! field and the hyperexponential theory applies verbatim at `p == s`.
//!
//! For the degree bound of a linear monomial ([`linear_bound_degree`]) the
//! coefficient of `t**n` in `Dq` is `D(q_n) + n*eta*q_n`. With `a0` the degree
//! of `Dq` is that of `q`. Without `a0` it may vanish (`t == log(x)/x` with `Dt
//! == -t/x + 1/x**2`), but then the coefficient of `t**(n - 1)` does not:
//! `deg(Dq) >= deg(q) - 1` for every linear monomial. Comparing the two
//! highest coefficients of `a*Dq + b*q == c` (`alpha == -lc(b)/lc(a)`) gives,
//! for a solution of degree `n` exceeding the bound below:
//!
//! * `deg(b) > deg(a)`: `n == deg(c) - deg(b)`;
//! * `deg(b) == deg(a)`: either `alpha - n*eta` is never a logarithmic
//!   derivative and `n == deg(c) - deg(a)`, or `n <= deg(c) - deg(a) + 1`, or
//!   both highest coefficients vanish, which happens only if `Dy - eta*y ==
//!   -gamma - n*beta` has a solution `y` in `k`, `gamma == (a_{da-1}*alpha +
//!   b_{da-1})/lc(a)`;
//! * `deg(b) == deg(a) - 1`: `n <= deg(c) - deg(a) + 1` unless `Dy - eta*y ==
//!   alpha - n*beta` has a solution in `k`;
//! * `deg(b) < deg(a) - 1`: `n <= deg(c) - deg(a) + 1`.
//!
//! The integer `n` of the last two equations is unique and is found with the
//! parametric Risch differential equation over `k`
//! ([`linear_cancellation_degree`]).

use std::cell::RefCell;
use std::fmt;

use super::cancellation::field_has_i;
use super::polymatrix::FieldMatrix;
use super::prde::{is_log_deriv_k_t_radical_in_field, param_risch_de, parametric_log_deriv, Fraction2};
use super::rde::{below, order_at, rational_roots, risch_de, Degree, OO};
use super::risch::{derivation, frac_in, in_t, is_non_elementary, Case, DifferentialExtension};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::Int;

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

fn not_implemented(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if !m.starts_with(NOT_PORTED_PREFIX))
}

/// A special polynomial `p == t - alpha` of degree one of the monomial `t` of
/// a tower: `Dp == (Dp/p)*p` with `Dp/p` in `k[t]`, and `lam ==
/// (Dp/p)(alpha)`, the coefficient of `n` in the leading coefficient of
/// `D(p**n*u)/p**n` at `p` (Section 6.2 of Bronstein's book)
/// (`SpecialPrime`).
#[derive(Clone, Debug)]
pub struct SpecialPrime {
    pub alpha: RationalFunction,
    pub p: TowerPoly,
    pub dp_over_p: TowerPoly,
    pub lam: RationalFunction,
}

impl SpecialPrime {
    /// `ValueError` if `t - alpha` is not special (`SpecialPrime.__init__`).
    pub fn new(alpha: &RationalFunction, de: &DifferentialExtension) -> PolyResult<SpecialPrime> {
        let p: TowerPoly = TowerPoly::from_list(&[RationalFunction::one(), alpha.neg()], &de.t);
        let (q, r) = derivation(&p, de, false)?.div(&p)?;
        if !r.is_zero() {
            return Err(PolyError::Value(format!(
                "t - ({}) is not a special polynomial of the monomial {}",
                alpha, de.t
            )));
        }
        Ok(SpecialPrime {
            alpha: alpha.clone(),
            lam: q.eval(alpha),
            p,
            dp_over_p: q,
        })
    }
}

impl fmt::Display for SpecialPrime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpecialPrime({})", self.p)
    }
}

/// Whether `I` appears in the polynomials or in the derivations of the tower
/// at or below the current level (`sqrt(-1)` is then in the field the
/// equation lives in) (`has_sqrt_minus_one`).
pub fn has_sqrt_minus_one(de: &DifferentialExtension, polys: &[&TowerPoly]) -> bool {
    field_has_i(de, polys)
}

/// The derivations of a tower up to a level and its generators (`TowerKey`).
type TowerKey = (Vec<TowerPoly>, Vec<Basic>);

/// The answers of a function of the tower, at most 256 (the polynomials have
/// no hash: a search by equality).
struct TowerCache<T>(Vec<(TowerKey, T)>);

impl<T: Clone> TowerCache<T> {
    fn get(&self, key: &TowerKey) -> Option<T> {
        self.0
            .iter()
            .find(|(k, _)| k.1 == key.1 && k.0 == key.0)
            .map(|(_, v)| v.clone())
    }

    fn insert(&mut self, key: TowerKey, value: T) {
        if self.0.len() > 256 {
            self.0.clear();
        }
        self.0.push((key, value));
    }
}

thread_local! {
    /// The tower -> `a0` or `None`, for [`linear_special_point`]
    /// (`_SPECIAL_POINTS`).
    static SPECIAL_POINTS: RefCell<TowerCache<Option<RationalFunction>>> = const { RefCell::new(TowerCache(Vec::new())) };
    /// The special primes found by [`riccati_special_primes`], by tower
    /// (`_RICCATI_PRIMES`).
    static RICCATI_PRIMES: RefCell<TowerCache<Vec<RationalFunction>>> = const { RefCell::new(TowerCache(Vec::new())) };
}

fn tower_key(de: &DifferentialExtension) -> TowerKey {
    let top: usize = (de.T.len() as i64 + de.level) as usize;
    (de.D[..=top].to_vec(), de.T[..=top].to_vec())
}

/// The solution in the field of the level below of `Dy + f*y == g`, `None`
/// when there is none.
fn solution_below(
    f: &RationalFunction,
    g: &RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<RationalFunction>> {
    below(de, |de| {
        let (fa, fd) = frac_in(f, &de.t, false)?;
        let (ga, gd) = frac_in(g, &de.t, false)?;
        match risch_de(&fa, &fd, &ga, &gd, de) {
            Ok((ya, yd)) => Ok(Some(ya.as_element()?.div(&yd.as_element()?)?)),
            Err(e) if is_non_elementary(&e) => Ok(None),
            Err(e) => Err(e),
        }
    })
}

/// For a linear monomial `Dt == eta*t + beta` (`beta != 0`), the unique `a0` in
/// `k` with `D(a0) == eta*a0 + beta`, which makes `t - a0` the only special
/// irreducible polynomial (a hyperexponential monomial), or `None` when there
/// is none (`Sirr` is empty); `a0` is the solution of a Risch differential
/// equation over `k` (`NotImplementedError` when that cannot be decided)
/// (`linear_special_point`).
pub fn linear_special_point(de: &mut DifferentialExtension) -> PolyResult<Option<RationalFunction>> {
    let d: TowerPoly = in_t(&de.d, de)?;
    if d.degree(None) != 1 || d.nth(0).is_zero() {
        return Err(PolyError::Value(format!(
            "linear_special_point() needs Dt == eta*t + beta with beta != 0, not {}",
            d
        )));
    }
    let key: TowerKey = tower_key(de);
    if let Some(known) = SPECIAL_POINTS.with(|c| c.borrow().get(&key)) {
        return Ok(known);
    }
    let a0: Option<RationalFunction> = solution_below(&d.nth(1).neg(), &d.nth(0), de)?;
    SPECIAL_POINTS.with(|c| c.borrow_mut().insert(key, a0.clone()));
    Ok(a0)
}

/// The special irreducible polynomials of the monomial `DE.t`, when they are
/// all of degree one and of the first kind: `[]` for a primitive monomial,
/// `[t]` for a hyperexponential one, `[t - I, t + I]` for a hypertangent
/// monomial when `sqrt(-1)` is in the field (in the tower or in `polys`, the
/// inputs of the caller), `[]` or `[t - a0]` for a linear one
/// ([`linear_special_point`]), those of a Riccati monomial with a special
/// polynomial of degree one ([`riccati_special_primes`]).
/// `NotImplementedError` for the other nonlinear monomials, whose special
/// polynomials are not known in general, and `ValueError` for a hypertangent
/// monomial without `sqrt(-1)`, whose special polynomial `t**2 + 1` is
/// irreducible (`degree_one_special_primes`).
pub fn degree_one_special_primes(
    de: &mut DifferentialExtension,
    polys: &[&TowerPoly],
) -> PolyResult<Vec<SpecialPrime>> {
    match de.case {
        Case::Base | Case::Primitive => Ok(Vec::new()),
        Case::Exp => Ok(vec![SpecialPrime::new(&RationalFunction::zero(), de)?]),
        Case::Tan => {
            if !has_sqrt_minus_one(de, polys) {
                return Err(PolyError::Value(
                    "t**2 + 1 is irreducible when sqrt(-1) is not in the field".to_string(),
                ));
            }
            let i: RationalFunction = RationalFunction::imaginary_unit();
            Ok(vec![SpecialPrime::new(&i, de)?, SpecialPrime::new(&i.neg(), de)?])
        }
        Case::OtherLinear => match linear_special_point(de)? {
            None => Ok(Vec::new()),
            Some(a0) => Ok(vec![SpecialPrime::new(&a0, de)?]),
        },
        Case::OtherNonlinear => riccati_special_primes(de),
    }
}

/// A solution `alpha1` in `k` of `D(alpha1) == Dt(alpha1)` for a Riccati
/// monomial (`deg(Dt) == 2`): a rational number which is a root of `Dt` for
/// every value of the parameters, or, over `k == C(x)`, a rational solution of
/// the Riccati equation found by Kovacic's algorithm (its case 1,
/// [`crate::solvers::kovacic::rational_riccati`]); every candidate is checked
/// in the tower. `None` when none is found, which proves nothing
/// (`_riccati_point`).
fn riccati_point(de: &DifferentialExtension) -> PolyResult<Option<RationalFunction>> {
    let d: TowerPoly = in_t(&de.d, de)?;
    for r in rational_roots(&d)? {
        if d.eval(&r).is_zero() {
            return Ok(Some(r));
        }
    }
    if de.T.len() as i64 + de.level != 1 {
        return Ok(None);
    }
    // k == C(x): y' == a*y**2 + b*y + c with y == (p/2 - omega)/a,
    // omega' + omega**2 == r, p == -(b + a'/a), r == p**2/4 + p'/2 - a*c
    let x: Basic = de.T[0].clone();
    let (a, b, c) = (d.nth(2), d.nth(1), d.nth(0));
    let p: RationalFunction = b.add(&a.diff(&x)?.div(&a)?)?.neg();
    let half_p: RationalFunction = p.div(&rf_int(2))?;
    let r: RationalFunction = half_p
        .mul(&half_p)?
        .add(&p.diff(&x)?.div(&rf_int(2))?)?
        .sub(&a.mul(&c)?)?;
    let found: Option<Vec<Basic>> = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::solvers::kovacic::rational_riccati(&r.as_expr()?, &x)
    })?;
    for omega in found.unwrap_or_default() {
        let candidate = RationalFunction::from_expr(&omega)
            .and_then(|omega| half_p.sub(&omega)?.div(&a))
            .and_then(|alpha| SpecialPrime::new(&alpha, de));
        match candidate {
            Ok(prime) => return Ok(Some(prime.alpha)),
            Err(PolyError::Value(_)) => continue,
            Err(e) if not_implemented(&e) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

/// The special irreducible polynomials of a Riccati monomial (`Dt == a*t**2 +
/// b*t + c`, `a != 0`) when one of degree one, `t - alpha1`, is found and they
/// are all of the first kind.
///
/// With `alpha1`, `s == 1/(t - alpha1)` is a linear monomial: `Ds ==
/// -(2*a*alpha1 + b)*s - a`, and `k(s) == k(t)`. So `Sirr` is `{t - alpha1}`
/// and, when `D(sigma0) == -(2*a*alpha1 + b)*sigma0 - a` has a solution
/// `sigma0` in `k`, `t - alpha1 - 1/sigma0`. With both, `(t - alpha2)/(t -
/// alpha1)` is a hyperexponential monomial and both are of the first kind;
/// with `t - alpha1` alone it is of the first kind when no nonzero multiple of
/// `lam == 2*a*alpha1 + b` is a logarithmic derivative in `k*`.
///
/// `NotImplementedError` for the other nonlinear monomials, when no special
/// polynomial of degree one is found (the special polynomials of higher
/// degree, which correspond to the algebraic solutions of the Riccati
/// equation, are not computed), and for a special polynomial of the second
/// kind (`riccati_special_primes`).
pub fn riccati_special_primes(de: &mut DifferentialExtension) -> PolyResult<Vec<SpecialPrime>> {
    let d: TowerPoly = in_t(&de.d, de)?;
    if d.degree(None) != 2 || de.case != Case::OtherNonlinear {
        return Err(PolyError::NotImplemented(format!(
            "The special polynomials of the nonlinear monomial {} with Dt == {} are not known.",
            de.t,
            d.as_expr()?
        )));
    }
    let key: TowerKey = tower_key(de);
    if let Some(known) = RICCATI_PRIMES.with(|c| c.borrow().get(&key)) {
        return known.iter().map(|alpha| SpecialPrime::new(alpha, de)).collect();
    }
    let Some(alpha1) = riccati_point(de)? else {
        return Err(PolyError::NotImplemented(format!(
            "The special polynomials of the Riccati monomial {} with Dt == {} are not known: no special polynomial of degree one was found.",
            de.t,
            d.as_expr()?
        )));
    };
    let (a, b) = (d.nth(2), d.nth(1));
    let first: SpecialPrime = SpecialPrime::new(&alpha1, de)?;
    // sigma0: D(sigma0) == eta*sigma0 + beta, eta == -(2*a*alpha1 + b), beta == -a
    let slope: RationalFunction = a.mul(&alpha1)?.mul(&rf_int(2))?.add(&b)?;
    let mut primes: Vec<SpecialPrime> = vec![first.clone()];
    if let Some(sigma0) = solution_below(&slope, &a.neg(), de)? {
        primes.push(SpecialPrime::new(&alpha1.add(&sigma0.invert()?)?, de)?);
    } else {
        let radical = below(de, |de| {
            let (la, ld) = frac_in(&first.lam, &de.t, false)?;
            is_log_deriv_k_t_radical_in_field(&la, &ld, de, None)
        })?;
        if let Some((n, _)) = radical {
            return Err(PolyError::NotImplemented(format!(
                "The special polynomial {} of {} is of the second kind ({}*({}) is a logarithmic derivative).",
                first.p.as_expr()?,
                de.t,
                n,
                first.lam
            )));
        }
    }
    primes.sort_by_cached_key(|q| q.p.to_string());
    let points: Vec<RationalFunction> = primes.iter().map(|q| q.alpha.clone()).collect();
    RICCATI_PRIMES.with(|c| c.borrow_mut().insert(key, points));
    Ok(primes)
}

/// The integer `n` such that `f - n*w` is the logarithmic derivative `Dz/z` of
/// an element `z` of `k*` (`k` the field below `DE.t`), or `None` when no
/// integer has this property, given that at most one has it (no nonzero
/// multiple of `w` is a logarithmic derivative in `k*`).
///
/// The parametric logarithmic derivative problem (Section 7.3 of Bronstein's
/// book) answers `(Q, m, v)` with `Q*f == m*w + Dv/v`; if `f == n*w + Dz/z` as
/// well, `(Q*n - m)*w` is the logarithmic derivative of `v/z**Q`, so `Q*n ==
/// m`: `m/Q` is the only candidate and there is none when `Q` does not divide
/// `m`. The candidate is returned even when `f - (m/Q)*w` is only the
/// logarithmic derivative of a radical: the callers use it as a bound, which
/// is then looser but sound. `NotImplementedError` when the problem cannot be
/// decided (`cancellation_degree`).
pub fn cancellation_degree(
    f: &RationalFunction,
    w: &RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<i64>> {
    let found = below(de, |de| {
        let (fa, fd) = frac_in(f, &de.t, false)?;
        let (wa, wd) = frac_in(w, &de.t, false)?;
        parametric_log_deriv(&fa, &fd, &wa, &wd, de)
    })?;
    Ok(match found {
        Some((q, m, _)) if q != 0 && m % q == 0 => Some(m / q),
        _ => None,
    })
}

/// `(n, nb, nc)` at the special prime `p == t - alpha` of the first kind, `p`
/// not dividing `a`: `nb == nu_p(b)`, `nc` the least `nu_p(ci)` of the right
/// hand sides and `n` a lower bound of `nu_p(q)` for every solution `q` in
/// `k<t>` of `a*Dq + b*q == Sum(ci*ci_coefficient)` (Section 6.2 of
/// Bronstein's book, at `p` instead of `t`) (`special_orders`).
pub fn special_orders(
    a: &TowerPoly,
    ba: &TowerPoly,
    bd: &TowerPoly,
    cs: &[Fraction2],
    prime: &SpecialPrime,
    de: &mut DifferentialExtension,
) -> PolyResult<(Degree, Degree, Degree)> {
    let t: Basic = de.t.clone();
    let p: &TowerPoly = &prime.p;
    let nb: Degree = order_at(ba, p, &t)? - order_at(bd, p, &t)?;
    let mut nc: Option<Degree> = None;
    for (ca, cd) in cs {
        let order: Degree = order_at(ca, p, &t)? - order_at(cd, p, &t)?;
        nc = Some(nc.map_or(order, |known| known.min(order)));
    }
    let nc: Degree = nc.unwrap_or(OO);
    let mut n: Degree = 0.min(nc - 0.min(nb));
    if nb == 0 {
        // possible cancellation of the leading coefficients at p
        let alpha: &RationalFunction = &prime.alpha;
        let f: RationalFunction = ba.eval(alpha).div(&bd.eval(alpha))?.neg().div(&a.eval(alpha))?;
        if let Some(m) = cancellation_degree(&f, &prime.lam, de)? {
            n = n.min(m);
        }
    }
    Ok((n, nb, nc))
}

/// The special part of the denominator (`RdeSpecialDenomExp` of Section 6.2 of
/// Bronstein's book) at the special primes of degree one `primes` (all the
/// special irreducible polynomials, of the first kind): given `a` in `k[t]`
/// prime to them and `b`, `c` in `k<t>`, `(A, B, C, h)` in `k[t]` such that for
/// any solution `q` in `k<t>` of `a*Dq + b*q == c`, `r == q*h` is in `k[t]` and
/// satisfies `A*Dr + B*r == C` (`special_denom_degree_one`).
pub fn special_denom_degree_one(
    a: &TowerPoly,
    ba: &TowerPoly,
    bd: &TowerPoly,
    ca: &TowerPoly,
    cd: &TowerPoly,
    primes: &[SpecialPrime],
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, TowerPoly, TowerPoly)> {
    let (a, ba, bd) = (in_t(a, de)?, in_t(ba, de)?, in_t(bd, de)?);
    let (ca, cd) = (in_t(ca, de)?, in_t(cd, de)?);
    let mut p_n: TowerPoly = TowerPoly::one(&de.t);
    let mut pn: TowerPoly = TowerPoly::one(&de.t);
    let mut dsum: TowerPoly = TowerPoly::zero(&de.t);
    let right: [Fraction2; 1] = [(ca.clone(), cd.clone())];
    for prime in primes {
        let (n, nb, nc) = special_orders(&a, &ba, &bd, &right, prime, de)?;
        let big_n: Degree = 0.max(-nb).max(n - nc);
        p_n = p_n.mul(&prime.p.pow(big_n as usize))?;
        pn = pn.mul(&prime.p.pow((-n) as usize))?;
        dsum = dsum.add(&prime.dp_over_p.mul_ground(&rf_int(n)))?;
    }
    // q == r/h: a*Dr + (b - a*Dh/h)*r == c*h with Dh/h == -Sum(n*Dp/p),
    // multiplied by p**N to clear the denominators of b and c*h
    let big_a: TowerPoly = a.mul(&p_n)?;
    let big_b: TowerPoly = ba.mul(&p_n)?.exquo(&bd)?.add(&a.mul(&dsum)?.mul(&p_n)?)?;
    let big_c: TowerPoly = ca.mul(&p_n)?.mul(&pn)?.exquo(&cd)?;
    Ok((big_a, big_b, big_c, pn))
}

/// The parametric version of [`special_denom_degree_one`]
/// (`ParamRdeSpecialDenomExp` of Section 7.1 of Bronstein's book): `(A, B, GG,
/// h)` such that for any solution `c1, ..., cm` in `Const(k)` and `q` in `k<t>`
/// of `a*Dq + b*q == Sum(ci*gi)`, `r == q*h` is in `k[t]` and satisfies `A*Dr +
/// B*r == Sum(ci*ggi)` (`prde_special_denom_degree_one`).
pub fn prde_special_denom_degree_one(
    a: &TowerPoly,
    ba: &TowerPoly,
    bd: &TowerPoly,
    g: &[Fraction2],
    primes: &[SpecialPrime],
    de: &mut DifferentialExtension,
) -> PolyResult<(TowerPoly, TowerPoly, Vec<Fraction2>, TowerPoly)> {
    let (a, ba, bd) = (in_t(a, de)?, in_t(ba, de)?, in_t(bd, de)?);
    let g: Vec<Fraction2> = g
        .iter()
        .map(|(ga, gd)| Ok((in_t(ga, de)?, in_t(gd, de)?)))
        .collect::<PolyResult<_>>()?;
    let mut p_n: TowerPoly = TowerPoly::one(&de.t);
    let mut pn: TowerPoly = TowerPoly::one(&de.t);
    let mut dsum: TowerPoly = TowerPoly::zero(&de.t);
    for prime in primes {
        let (n, nb, _) = special_orders(&a, &ba, &bd, &g, prime, de)?;
        p_n = p_n.mul(&prime.p.pow(0.max(-nb) as usize))?;
        pn = pn.mul(&prime.p.pow((-n) as usize))?;
        dsum = dsum.add(&prime.dp_over_p.mul_ground(&rf_int(n)))?;
    }
    let big_a: TowerPoly = a.mul(&p_n)?;
    let big_b: TowerPoly = ba.mul(&p_n)?.exquo(&bd)?.add(&a.mul(&dsum)?.mul(&p_n)?)?;
    let gg: Vec<Fraction2> = g
        .iter()
        .map(|(ga, gd)| ga.mul(&p_n)?.mul(&pn)?.cancel(gd))
        .collect::<PolyResult<_>>()?;
    Ok((big_a, big_b, gg, pn))
}

/// For a linear monomial `Dt == eta*t + beta` without special polynomial, the
/// integer `n` such that `Dy - eta*y == u + n*v` has a solution `y` in `k`, or
/// `None` when there is none, assuming `v` is `beta` up to a nonzero constant
/// factor (then at most one `n` has one: two would give a special
/// polynomial). Found by the parametric Risch differential equation over `k`
/// with the right hand sides `u` and `v`: the pairs `(c1, c2)` of constants for
/// which `Dy - eta*y == c1*u + c2*v` is solvable form a subspace, and `n ==
/// c2/c1` for its vectors with `c1 != 0`. A ratio which is not an integer (or
/// not a number: a parameter) gives `None` (`linear_cancellation_degree`).
pub fn linear_cancellation_degree(
    u: &RationalFunction,
    v: &RationalFunction,
    de: &mut DifferentialExtension,
) -> PolyResult<Option<i64>> {
    let eta: RationalFunction = in_t(&de.d, de)?.nth(1);
    let (_, a) = below(de, |de| {
        let (fa, fd) = frac_in(&eta.neg(), &de.t, false)?;
        let g: [Fraction2; 2] = [frac_in(u, &de.t, false)?, frac_in(v, &de.t, false)?];
        param_risch_de(&fa, &fd, &g, de)
    })?;
    let pairs: Vec<Vec<RationalFunction>> = a
        .nullspace()?
        .iter()
        .map(|w| vec![w.element(0).clone(), w.element(1).clone()])
        .collect();
    if pairs.is_empty() {
        return Ok(None);
    }
    let (r, pivots) = FieldMatrix::from_rows(&pairs, 2)?.rref()?;
    if pivots.len() > 1 {
        return Err(PolyError::NotImplemented(format!(
            "Dy - eta*y == u + n*v is solvable for every n: {} is not a monomial without special polynomials.",
            de.t
        )));
    }
    if pivots.first() != Some(&0) {
        // no solution, or only with c1 == 0
        return Ok(None);
    }
    // the row (1, c2/c1)
    Ok(r.entry(0, 1)?.as_int().and_then(|n| i64::try_from(&n).ok()))
}

/// A bound on the degree of the solutions `q` in `k[t]` of `a*Dq + b*q == c`
/// (or of the parametric problem, `dc` the largest degree of the right hand
/// sides) for a linear monomial `Dt == eta*t + beta`, `beta != 0` (the case
/// `other_linear`); `a != 0`. See the module documentation for the derivation:
/// `RdeBoundDegreeExp` of Section 6.3 of Bronstein's book in `s == t - a0`
/// when there is a special polynomial `t - a0`, otherwise bounds from the two
/// highest coefficients.
///
/// For `Dt == -t/x + 1/x**2`, `t*Dq + q == (x + 1/x)*t` has the solution `q ==
/// x*t`: `D(q_1) + eta*q_1` vanishes, and the bound `max(0, deg(c) - deg(a))`
/// of a hyperexponential monomial would miss it (`linear_bound_degree`).
pub fn linear_bound_degree(
    a: &TowerPoly,
    b: &TowerPoly,
    dc: i64,
    de: &mut DifferentialExtension,
) -> PolyResult<Degree> {
    let (a, b) = (in_t(a, de)?, in_t(b, de)?);
    let d: TowerPoly = in_t(&de.d, de)?;
    let (eta, beta) = (d.nth(1), d.nth(0));
    let (da, db) = (a.degree(None), b.degree(None));
    if linear_special_point(de)?.is_some() {
        // RdeBoundDegreeExp in s == t - a0, Ds == eta*s
        let mut n: i64 = 0.max(dc - db.max(da));
        if da == db {
            if let Some(m) = cancellation_degree(&b.LC().neg().div(&a.LC())?, &eta, de)? {
                n = n.max(m);
            }
        }
        return Ok(n);
    }
    if b.is_zero() || db < da - 1 {
        return Ok(0.max(dc - da + 1));
    }
    if db > da {
        return Ok(0.max(dc - db));
    }
    let alpha: RationalFunction = b.LC().neg().div(&a.LC())?;
    let n: i64 = 0.max(dc - da + 1);
    let m: Option<i64> = if db == da {
        let top = below(de, |de| {
            let (fa, fd) = frac_in(&alpha, &de.t, false)?;
            let (wa, wd) = frac_in(&eta, &de.t, false)?;
            parametric_log_deriv(&fa, &fd, &wa, &wd, de)
        });
        match top {
            // the highest coefficient lc(a)*(D(q_n) + n*eta*q_n) + lc(b)*q_n never vanishes
            Ok(None) => return Ok(0.max(dc - da)),
            Ok(Some(_)) => {}
            // undecided: the bound below holds whether the highest
            // coefficients cancel or not
            Err(e) if not_implemented(&e) => {}
            Err(e) => return Err(e),
        }
        let gamma: RationalFunction = a.nth(da - 1).mul(&alpha)?.add(&b.nth(da - 1))?.div(&a.LC())?;
        linear_cancellation_degree(&gamma.neg(), &beta.neg(), de)?
    } else {
        // db == da - 1
        linear_cancellation_degree(&alpha, &beta.neg(), de)?
    };
    Ok(match m {
        Some(m) => n.max(m),
        None => n,
    })
}
