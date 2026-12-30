//! Port of `sympy_extras/integrals/risch/riccati.py`: the algebraic solutions of
//! degree 1 and 2 of a Riccati equation over `QQ(x)`, decided exactly: the special
//! polynomials of a Riccati monomial over `QQ(x)` (Kovacic's cases 1 and 2,
//! complete).
//!
//! A Riccati monomial `t` over `k == QQ(x)` (`Dt == a*t**2 + b*t + c`, `a != 0`) has
//! the special irreducible polynomials whose roots are the solutions algebraic over
//! `k` of the Riccati equation `D(theta) == a*theta**2 + b*theta + c` (Definition
//! 3.4.2 of Bronstein's book: `p | Dp`). There are at most two such solutions over
//! the algebraic closure of `k` when `t` is a monomial with no new constant: four
//! solutions of a Riccati equation have a constant cross ratio, so three algebraic
//! ones and `t` would make `t` algebraic over `k` (the constants of an algebraic
//! extension of `k(t)` are algebraic over those of `k(t)`). The set of these
//! solutions is stable under the automorphisms of the algebraic closure of `k` over
//! `k`, so `Sirr` is one of:
//!
//! * empty;
//! * `{t - alpha1}` or `{t - alpha1, t - alpha2}` with `alpha_i` in `k`;
//! * `{p}` with `p` irreducible of degree 2 over `k`, whose roots are conjugate:
//!   either in `QQ(sqrt(d))(x)` for a rational `d` (a *constant extension*, where `p`
//!   splits into two special polynomials of degree one once `sqrt(d)` is adjoined to
//!   the constants), or of degree 2 over `Qbar(x)` (a *geometric* extension:
//!   Kovacic's case 2 proper).
//!
//! With `y == (p0/2 - omega)/a`, `p0 == -(b + a'/a)`, the Riccati equation becomes
//! `omega' + omega**2 == r` with `r == p0**2/4 + p0'/2 - a*c`
//! ([`super::specials::riccati_normal_form`]), an affine change of the unknown over
//! `k`. This module computes, exactly over `QQ`:
//!
//! 1. **Case 1**: all the solutions `omega` in `QQ(x)` (Kovacic 1986, Section 3.1).
//!    Every rational solution is `omega0 + P'/P` with `omega0 == Sum(s(c)*[sqrt(r)]_c
//!    + alpha_c^s(c)/(x - c)) + s(oo)*[sqrt(r)]_oo` built from the local data at the
//!    poles `c` of `r` and at infinity and `P` a polynomial solution of `P'' +
//!    2*omega0*P' + (omega0' + omega0**2 - r)*P == 0` of degree `d == alpha_oo -
//!    Sum(alpha_c)`. For `omega` in `QQ(x)` the residue at a pole `c` lies in `QQ(c)`
//!    and the choices of the signs are the same at conjugate poles (the residue is a
//!    polynomial in `c` over `QQ`), so the poles are taken together, one irreducible
//!    factor `h` of the denominator of `r` over `QQ` at a time: the residue is a
//!    residue class `rho` modulo `h` (`(1 +- sqrt(1 + 4*b(c)))/2`, the square root
//!    taken in `QQ(c)`), the polar part `Sum(rho(c)/(x - c))` is `(rho*h' mod h)/h` and
//!    `Sum(alpha_c)` is the trace of `rho`.
//! 2. **Case 2**: when case 1 gives nothing, all the `phi` in `QQ(x)` such that
//!    `exp(Integral(phi))` solves the symmetric square `Y''' - 4*r*Y' - 2*r'*Y == 0`
//!    (Kovacic 1986, Section 4.1): `phi == omega1 + omega2` for a pair of conjugate
//!    algebraic solutions, which are the roots of `omega**2 - phi*omega + (phi'/2 +
//!    phi**2/2 - r)`. `phi == theta + P'/P` with `theta == Sum(e_c/(2*(x - c)))` and
//!    `e_c` in Kovacic's sets `E_c` of integers, the same at conjugate poles (the
//!    residues of `phi` are rational), and `P` a polynomial solution of the third order
//!    equation of Kovacic's step 3. For a pair conjugate over a constant extension
//!    (`omega_i == A +- sqrt(d)*B`, `A`, `B` in `QQ(x)`) the residues of `phi == 2*A ==
//!    -B'/B` are integers too, and the same sets apply.
//!
//! Kovacic's case 3 (a finite primitive Galois group) cannot occur for a monomial:
//! every solution would be algebraic. When the polynomial solutions of a step form a
//! space of dimension 2 or more, every solution of the Riccati equation is algebraic
//! as well, and the tower is refused.
//!
//! `NotImplementedError` when the coefficients are not rational functions over `QQ`
//! (parameters, algebraic constants), at poles of order 4 or more which are not
//! rational, and when a square root in `QQ(c)` of a residue field of degree 3 or more
//! is needed (rare).
//!
//! References: J. J. Kovacic, An algorithm for solving second order linear
//! homogeneous differential equations, J. Symbolic Computation 2 (1986), 3-43:
//! Sections 3.1 (case 1) and 4.1 (case 2); M. Bronstein, *Symbolic Integration I:
//! Transcendental Functions*, 2nd edition, Springer, 2005: Section 3.4 (special
//! polynomials).

use std::cell::RefCell;
use std::fmt;

use super::polymatrix::FieldMatrix;
use super::ratsols::apply_operator;
use super::risch::{derivation, frac_in, in_t, pw, DifferentialExtension};
use super::specials::{is_base_level, riccati_normal_form, tower_key, TowerCache, TowerKey};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult};
use crate::numbers::{denom, isqrt, numer, rat_from_int, Int, Rat};
use crate::polys::domains::rationalfield::QQ;
use crate::polys::factortools::dup_qq_factor;

/// The special irreducible polynomials of a Riccati monomial: `points`, the `alpha`
/// of the special polynomials `t - alpha` of degree one (with the square root of a
/// rational number when two of them are conjugate over a constant extension), and
/// `quadratic`, a special polynomial of degree 2 irreducible over `Qbar(x)`, or `None`
/// (`RiccatiSpecials`).
#[derive(Clone, Debug)]
pub struct RiccatiSpecials {
    pub points: Vec<RationalFunction>,
    pub quadratic: Option<TowerPoly>,
}

impl fmt::Display for RiccatiSpecials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let points: Vec<String> = self.points.iter().map(|p| p.to_string()).collect();
        let quadratic: String = self
            .quadratic
            .as_ref()
            .map_or_else(|| "None".to_string(), |q| q.to_string());
        write!(
            f,
            "RiccatiSpecials(points=[{}], quadratic={})",
            points.join(", "),
            quadratic
        )
    }
}

fn refused(message: String) -> PolyError {
    PolyError::NotImplemented(format!("riccati: {}", message))
}

/// A `RuntimeError` of the Python.
fn inconsistent(message: String) -> PolyError {
    PolyError::Arithmetic(format!("riccati: {}", message))
}

fn rf_int(n: i64) -> RationalFunction {
    RationalFunction::from_int(&Int::from(n))
}

fn rat_int(n: i64) -> Rat {
    Rat::from(Int::from(n))
}

/// The value of a rational number which is an integer, `None` for another one.
fn whole(q: &Rat) -> PolyResult<Option<i64>> {
    if denom(q) != Int::ONE {
        return Ok(None);
    }
    i64::try_from(&numer(q))
        .map(Some)
        .map_err(|_| PolyError::Value(format!("the integer {} is too large", q)))
}

/// The next tuple of the indices below `sizes` in the order of `itertools.product`
/// (the last one first), `false` after the last tuple.
fn next_choice(indices: &mut [usize], sizes: &[usize]) -> bool {
    for (index, size) in indices.iter_mut().zip(sizes).rev() {
        *index += 1;
        if *index < *size {
            return true;
        }
        *index = 0;
    }
    false
}

// ---------------------------------------------------------------------
// polynomials over QQ

/// `_rational`.
fn rational(e: &RationalFunction) -> PolyResult<Rat> {
    e.as_fraction()
        .ok_or_else(|| refused(format!("the coefficient {} is not a rational number", e)))
}

/// `_dense`.
fn dense(p: &TowerPoly) -> PolyResult<Vec<Rat>> {
    p.all_coeffs().iter().map(rational).collect()
}

/// `_poly`.
fn poly(f: &[Rat], x: &Basic) -> TowerPoly {
    let list: Vec<RationalFunction> = f.iter().map(RationalFunction::from_fraction).collect();
    TowerPoly::from_list(&list, x)
}

/// The numerator and the monic denominator of `e` in lowest terms (`_fraction`).
fn fraction(e: &RationalFunction, x: &Basic) -> PolyResult<(TowerPoly, TowerPoly)> {
    let (num, den) = frac_in(e, x, true)?;
    let lc: RationalFunction = den.LC();
    Ok((num.quo_ground(&lc)?, den.quo_ground(&lc)?))
}

/// The monic irreducible factors over `QQ` with their multiplicities (`_factor`).
fn factor(p: &TowerPoly, x: &Basic) -> PolyResult<Vec<(TowerPoly, usize)>> {
    let (_, factors) = dup_qq_factor(&dense(p)?, &QQ)?;
    factors
        .iter()
        .filter(|(f, _)| f.len() > 1)
        .map(|(f, k)| Ok((poly(f, x).monic()?, *k)))
        .collect()
}

/// The nonnegative square root of a rational number, or `None` (`_rational_sqrt`).
fn rational_sqrt(q: &Rat) -> Option<Rat> {
    if *q < Rat::ZERO {
        return None;
    }
    let (n, d) = (numer(q), denom(q));
    let (rn, rd) = (isqrt(&n), isqrt(&d));
    if &rn * &rn == n && &rd * &rd == d {
        return Some(Rat::from(rn) / Rat::from(rd));
    }
    None
}

/// `sqrt(q)` for a rational number `q` as an element of the tower (`sqrt(n*d)/d`)
/// (`_sqrt_element`).
fn sqrt_element(q: &Rat) -> PolyResult<RationalFunction> {
    let n: Int = numer(q) * denom(q);
    let root: RationalFunction = match rational_sqrt(&rat_from_int(&n)) {
        Some(root) => RationalFunction::from_fraction(&root),
        None => RationalFunction::from_expr(&pw(&Basic::integer(n), &Basic::half())?)?,
    };
    root.div(&RationalFunction::from_int(&denom(q)))
}

/// `Sum(rho(c))` over the roots `c` of the monic `h` (`_trace`).
fn trace(rho: &TowerPoly, h: &TowerPoly) -> PolyResult<Rat> {
    let r: TowerPoly = rho.mul(&h.diff(None)?)?.rem(h)?;
    rational(&r.nth(h.degree(None) - 1))
}

/// A residue class `s` with `s**2 == beta` modulo the irreducible monic `h` (a square
/// root in `QQ(c)`, `c` a root of `h`), `None` when there is none;
/// `NotImplementedError` when it is not decided (a residue field of degree 3 or more)
/// (`_sqrt_mod`).
fn sqrt_mod(beta: &TowerPoly, h: &TowerPoly) -> PolyResult<Option<TowerPoly>> {
    let x: &Basic = &h.gen;
    let beta: TowerPoly = beta.rem(h)?;
    if beta.degree(None) <= 0 {
        let q: Rat = rational(&beta.nth(0))?;
        if let Some(root) = rational_sqrt(&q) {
            // (0 for q == 0)
            return Ok(Some(TowerPoly::ground(&RationalFunction::from_fraction(&root), x)?));
        }
        if h.degree(None) == 1 {
            return Ok(None);
        }
        if h.degree(None) == 2 {
            // QQ(c) == QQ(sqrt(disc)), sqrt(disc) == 2*c + h1 (h monic): sqrt(q) is in
            // QQ(c) iff q*disc is a rational square
            let (h1, h0) = (rational(&h.nth(1))?, rational(&h.nth(0))?);
            let disc: Rat = &h1 * &h1 - rat_int(4) * &h0;
            let Some(root) = rational_sqrt(&(&q * &disc)) else {
                return Ok(None);
            };
            let w: TowerPoly = TowerPoly::from_list(&[rf_int(2), RationalFunction::from_fraction(&h1)], x);
            return Ok(Some(
                w.invert(h)?.mul_ground(&RationalFunction::from_fraction(&root)).rem(h)?,
            ));
        }
        return Err(refused(format!(
            "a square root in a residue field of degree {}",
            h.degree(None)
        )));
    }
    // beta not rational: its norm (the resultant with the monic h, up to the sign) is
    // the square of the norm of a square root
    let q: Rat = rational(&h.resultant(&beta)?)?;
    if rational_sqrt(&q).is_none() && rational_sqrt(&-q).is_none() {
        return Ok(None);
    }
    Err(refused(
        "a square root of an irrational element of a residue field".to_string(),
    ))
}

// ---------------------------------------------------------------------
// power series over QQ

/// The first `n` coefficients of `num/den` (ascending lists, `den[0] != 0`)
/// (`_series`).
fn series(num: &[Rat], den: &[Rat], n: usize) -> Vec<Rat> {
    let mut result: Vec<Rat> = Vec::new();
    for k in 0..n {
        let mut value: Rat = num.get(k).cloned().unwrap_or(Rat::ZERO);
        for j in 1..=k.min(den.len() - 1) {
            value = value - &den[j] * &result[k - j];
        }
        result.push(value / &den[0]);
    }
    result
}

/// The square root of a power series with a rational square as its constant term (the
/// positive root), as many terms as `g`; `None` when the constant term is not a
/// rational square (`_series_sqrt`).
fn series_sqrt(g: &[Rat]) -> Option<Vec<Rat>> {
    let root: Rat = rational_sqrt(&g[0]).filter(|root| *root != Rat::ZERO)?;
    let twice: Rat = &root + &root;
    let mut s: Vec<Rat> = vec![root];
    for k in 1..g.len() {
        let mut value: Rat = g[k].clone();
        for j in 1..k {
            value = value - &s[j] * &s[k - j];
        }
        s.push(value / &twice);
    }
    Some(s)
}

/// The coefficients of `p(c + tau)` in increasing powers of `tau` (`_ascending_at`).
fn ascending_at(p: &TowerPoly, c: &Rat) -> PolyResult<Vec<Rat>> {
    let mut result: Vec<Rat> = Vec::new();
    // repeated synthetic division by (x - c)
    let mut current: Vec<Rat> = dense(p)?;
    while !current.is_empty() {
        let mut quotient: Vec<Rat> = Vec::new();
        let mut acc: Rat = Rat::ZERO;
        for a in &current {
            acc = acc * c + a;
            quotient.push(acc.clone());
        }
        result.extend(quotient.pop());
        current = quotient;
    }
    Ok(result)
}

// ---------------------------------------------------------------------
// the local data

/// An option at a pole orbit (`_Option`).
struct PoleOption {
    /// The polar part of higher order.
    polar: RationalFunction,
    /// The residue class modulo `h`.
    rho: TowerPoly,
    /// The trace of `rho`.
    trace: Rat,
}

/// `r*(x - c)**2` at the roots `c` of `h`, of multiplicity 2 in the denominator `den` of
/// `r == num/den`, as a residue class modulo `h`.
fn double_pole(h: &TowerPoly, num: &TowerPoly, den: &TowerPoly) -> PolyResult<TowerPoly> {
    let rest: TowerPoly = den.exquo(&h.pow(2))?;
    num.mul(&rest.mul(&h.diff(None)?.pow(2))?.invert(h)?)?.rem(h)
}

/// Kovacic's case 1 data at the roots of the irreducible `h` of multiplicity `m` in the
/// denominator of `r == num/den`, as options for an `omega` in `QQ(x)`; `None` when no
/// rational `omega` exists (an odd order 3 or more, or a square root outside `QQ(c)`)
/// (`_case1_options`).
fn case1_options(
    h: &TowerPoly,
    m: usize,
    num: &TowerPoly,
    den: &TowerPoly,
    x: &Basic,
) -> PolyResult<Option<Vec<PoleOption>>> {
    let one: TowerPoly = TowerPoly::one(x);
    if m == 1 {
        return Ok(Some(vec![PoleOption {
            polar: RationalFunction::zero(),
            rho: one,
            trace: rat_int(h.degree(None)),
        }]));
    }
    if m == 2 {
        let b: TowerPoly = double_pole(h, num, den)?;
        let Some(s) = sqrt_mod(&b.mul_ground(&rf_int(4)).add(&one)?, h)? else {
            return Ok(None);
        };
        let half: RationalFunction = rf_int(1).div(&rf_int(2))?;
        let signs: &[i64] = if s.is_zero() { &[1] } else { &[1, -1] };
        let mut options: Vec<PoleOption> = Vec::new();
        for sign in signs {
            let rho: TowerPoly = one.add(&s.mul_ground(&rf_int(*sign)))?.mul_ground(&half);
            options.push(PoleOption {
                polar: RationalFunction::zero(),
                trace: trace(&rho, h)?,
                rho,
            });
        }
        return Ok(Some(options));
    }
    if m % 2 == 1 {
        return Ok(None);
    }
    if h.degree(None) != 1 {
        return Err(refused(format!(
            "a pole of order {} at the roots of {}",
            m,
            h.as_expr()?
        )));
    }
    let nu: usize = m / 2;
    let c: Rat = -rational(&h.nth(0))?;
    let rest: TowerPoly = den.exquo(&h.pow(m))?;
    let g: Vec<Rat> = series(&ascending_at(num, &c)?, &ascending_at(&rest, &c)?, nu);
    let Some(sq) = series_sqrt(&g) else {
        return Ok(None);
    };
    let tau: RationalFunction = RationalFunction::generator(x).sub(&RationalFunction::from_fraction(&c))?;
    let mut polar: RationalFunction = RationalFunction::zero();
    for (k, s) in sq[..nu - 1].iter().enumerate() {
        polar = polar.add(&RationalFunction::from_fraction(s).div(&tau.pow((nu - k) as i64)?)?)?;
    }
    // b == 2*sq[0]*sq[nu - 1] is the coefficient of tau**(-nu - 1) in r -
    // [sqrt(r)]_c**2, a == sq[0]
    let ratio: Rat = rat_int(2) * &sq[nu - 1];
    let mut options: Vec<PoleOption> = Vec::new();
    for sign in [1, -1] {
        let alpha: Rat = (rat_int(sign) * &ratio + rat_int(nu as i64)) / rat_int(2);
        options.push(PoleOption {
            polar: polar.mul(&rf_int(sign))?,
            rho: TowerPoly::ground(&RationalFunction::from_fraction(&alpha), x)?,
            trace: alpha,
        });
    }
    Ok(Some(options))
}

/// Kovacic's case 1 data at infinity: `(s*[sqrt(r)]_oo, alpha_oo^s)` for the signs,
/// `None` when no rational `omega` exists (`_infinity_case1`).
fn infinity_case1(num: &TowerPoly, den: &TowerPoly, x: &Basic) -> PolyResult<Option<Vec<(RationalFunction, Rat)>>> {
    let zero = RationalFunction::zero;
    let o: i64 = den.degree(None) - num.degree(None);
    if o > 2 {
        return Ok(Some(vec![(zero(), Rat::ZERO), (zero(), Rat::ONE)]));
    }
    if o == 2 {
        let b: Rat = rational(&num.LC())? / rational(&den.LC())?;
        let Some(s) = rational_sqrt(&(Rat::ONE + rat_int(4) * b)) else {
            return Ok(None);
        };
        let mut found: Vec<(RationalFunction, Rat)> = vec![(zero(), (Rat::ONE + &s) / rat_int(2))];
        if s != Rat::ZERO {
            found.push((zero(), (Rat::ONE - &s) / rat_int(2)));
        }
        return Ok(Some(found));
    }
    if o.rem_euclid(2) == 1 {
        return Ok(None);
    }
    let nu: usize = (-o / 2) as usize;
    // r(1/tau) == tau**(-2*nu)*g(tau): the coefficients of num and den from the highest
    // degree are those of the series in tau
    let g: Vec<Rat> = series(&dense(num)?, &dense(den)?, nu + 2);
    let Some(sq) = series_sqrt(&g) else {
        return Ok(None);
    };
    let big_x: RationalFunction = RationalFunction::generator(x);
    let mut polar: RationalFunction = zero();
    for (k, s) in sq[..=nu].iter().enumerate() {
        polar = polar.add(&RationalFunction::from_fraction(s).mul(&big_x.pow((nu - k) as i64)?)?)?;
    }
    // b == 2*sq[0]*sq[nu + 1] is the coefficient of x**(nu - 1) in r - [sqrt(r)]_oo**2,
    // a == sq[0]
    let ratio: Rat = rat_int(2) * &sq[nu + 1];
    let mut found: Vec<(RationalFunction, Rat)> = Vec::new();
    for sign in [1, -1] {
        found.push((
            polar.mul(&rf_int(sign))?,
            (rat_int(sign) * &ratio - rat_int(nu as i64)) / rat_int(2),
        ));
    }
    Ok(Some(found))
}

/// A basis of the polynomial solutions of degree at most `d` of `Sum(ops[l]*P^(l)) ==
/// 0` (`_polynomial_solutions`).
fn polynomial_solutions(ops: &[RationalFunction], d: i64, x: &Basic) -> PolyResult<Vec<TowerPoly>> {
    let big_x: RationalFunction = RationalFunction::generator(x);
    let mut images: Vec<Option<(TowerPoly, TowerPoly)>> = Vec::new();
    let mut den: TowerPoly = TowerPoly::one(x);
    for j in 0..=d {
        crate::timeout::check()?;
        let e: RationalFunction = apply_operator(ops, &big_x.pow(j)?, x)?;
        images.push(if e.is_zero() { None } else { Some(fraction(&e, x)?) });
        if let Some(Some((_, b))) = images.last() {
            den = den.lcm(b)?;
        }
    }
    let polys: Vec<TowerPoly> = images
        .iter()
        .map(|image| match image {
            None => Ok(TowerPoly::zero(x)),
            Some((a, b)) => a.mul(&den.exquo(b)?),
        })
        .collect::<PolyResult<_>>()?;
    let top: i64 = polys
        .iter()
        .filter(|p| !p.is_zero())
        .map(|p| p.degree(None))
        .max()
        .unwrap_or(-1);
    let n: usize = polys.len();
    if top < 0 {
        return Ok((0..n)
            .map(|j| TowerPoly::monomial(x, j, &RationalFunction::one()))
            .collect());
    }
    let rows: Vec<Vec<RationalFunction>> = (0..=top).map(|k| polys.iter().map(|p| p.nth(k)).collect()).collect();
    let mut basis: Vec<TowerPoly> = Vec::new();
    for v in FieldMatrix::from_rows(&rows, n)?.nullspace()? {
        let descending: Vec<RationalFunction> = v.flat().iter().rev().cloned().collect();
        basis.push(TowerPoly::from_list(&descending, x));
    }
    Ok(basis)
}

/// `P'/P` (`_log_derivative`).
fn log_derivative(p: &TowerPoly) -> PolyResult<RationalFunction> {
    p.diff(None)?.as_element()?.div(&p.as_element()?)
}

/// `r == num/den` (`den` monic) and its factorization (`_Normal`).
struct Normal {
    r: RationalFunction,
    x: Basic,
    num: TowerPoly,
    den: TowerPoly,
    factors: Vec<(TowerPoly, usize)>,
}

impl Normal {
    fn new(r: &RationalFunction, x: &Basic) -> PolyResult<Normal> {
        let (num, den) = fraction(r, x)?;
        if [&num, &den]
            .iter()
            .any(|p| p.all_coeffs().iter().any(|c| c.as_fraction().is_none()))
        {
            return Err(refused(format!("{} is not in QQ(x)", r)));
        }
        let factors: Vec<(TowerPoly, usize)> = if den.degree(None) > 0 {
            factor(&den, x)?
        } else {
            Vec::new()
        };
        Ok(Normal {
            r: r.clone(),
            x: x.clone(),
            num,
            den,
            factors,
        })
    }
}

/// All the solutions `omega` in `QQ(x)` of `omega' + omega**2 == r` (`r` in `QQ(x)`,
/// nonzero): Kovacic's case 1 over `QQ` (module documentation). `NotImplementedError`
/// when the polynomial solutions of a step form a space of dimension 2 or more (then
/// every solution of the Riccati equation is algebraic) and in the undecided cases of
/// the module documentation. `r == x**2 - 1` has `-x` (`exp(-x**2/2)`), `r == x**2`
/// (Weber's equation) none, and `r == 2/x**2`, with the solutions `x**2` and `1/x` of
/// `z'' == r*z`, is refused: every `omega` is rational, no monomial has this Riccati
/// equation (`rational_riccati_solutions`).
pub fn rational_riccati_solutions(r: &RationalFunction, x: &Basic) -> PolyResult<Vec<RationalFunction>> {
    case1(&Normal::new(r, x)?)
}

/// `_case1`.
fn case1(normal: &Normal) -> PolyResult<Vec<RationalFunction>> {
    let (x, r) = (&normal.x, &normal.r);
    if r.is_zero() {
        return Err(refused(
            "omega' + omega**2 == 0 has the solutions 1/(x + c) for every c".to_string(),
        ));
    }
    let Some(at_infinity) = infinity_case1(&normal.num, &normal.den, x)? else {
        return Ok(Vec::new());
    };
    let mut orbits: Vec<(&TowerPoly, Vec<PoleOption>)> = Vec::new();
    for (h, m) in &normal.factors {
        let Some(options) = case1_options(h, *m, &normal.num, &normal.den, x)? else {
            return Ok(Vec::new());
        };
        orbits.push((h, options));
    }
    let sizes: Vec<usize> = orbits.iter().map(|(_, options)| options.len()).collect();
    let mut indices: Vec<usize> = vec![0; orbits.len()];
    let mut found: Vec<RationalFunction> = Vec::new();
    loop {
        crate::timeout::check()?;
        let choice: Vec<(&TowerPoly, &PoleOption)> = orbits
            .iter()
            .zip(&indices)
            .map(|((h, options), i)| (*h, &options[*i]))
            .collect();
        for (polar_oo, alpha_oo) in &at_infinity {
            let mut d: Rat = alpha_oo.clone();
            for (_, option) in &choice {
                d = d - &option.trace;
            }
            let Some(d) = whole(&d)?.filter(|d| *d >= 0) else {
                continue;
            };
            let mut omega0: RationalFunction = polar_oo.clone();
            for (h, option) in &choice {
                let residues: TowerPoly = option.rho.mul(&h.diff(None)?)?.rem(h)?;
                omega0 = omega0
                    .add(&option.polar)?
                    .add(&residues.as_element()?.div(&h.as_element()?)?)?;
            }
            let ops: [RationalFunction; 3] = [
                omega0.diff(x)?.add(&omega0.mul(&omega0)?)?.sub(r)?,
                omega0.mul(&rf_int(2))?,
                RationalFunction::one(),
            ];
            let basis: Vec<TowerPoly> = polynomial_solutions(&ops, d, x)?;
            if basis.len() > 1 {
                return Err(refused(format!(
                    "omega' + omega**2 == {} has infinitely many rational solutions: every solution is algebraic",
                    r
                )));
            }
            for p in &basis {
                let omega: RationalFunction = omega0.add(&log_derivative(p)?)?;
                if !omega.diff(x)?.add(&omega.mul(&omega)?)?.sub(r)?.is_zero() {
                    return Err(inconsistent(format!(
                        "Kovacic's step 3 gave a wrong solution {}",
                        omega
                    )));
                }
                if !found.contains(&omega) {
                    found.push(omega);
                }
            }
        }
        if !next_choice(&mut indices, &sizes) {
            return Ok(found);
        }
    }
}

/// Kovacic's set `E_c` of case 2 at the roots of `h` (the same at conjugate roots for a
/// `phi` in `QQ(x)`) (`_case2_set`).
fn case2_set(h: &TowerPoly, m: usize, num: &TowerPoly, den: &TowerPoly) -> PolyResult<Vec<i64>> {
    if m == 1 {
        return Ok(vec![4]);
    }
    if m > 2 {
        return Ok(vec![m as i64]);
    }
    let b: TowerPoly = double_pole(h, num, den)?;
    if b.degree(None) > 0 {
        // 2 +- 2*sqrt(1 + 4*b(c)) is never an integer for b(c) irrational
        return Ok(vec![2]);
    }
    integers_from(&rational(&b.nth(0))?)
}

/// `{2 + k*sqrt(1 + 4*b) : k == 0, +-2}` intersected with the integers
/// (`_integers_from`).
fn integers_from(b: &Rat) -> PolyResult<Vec<i64>> {
    let mut found: Vec<i64> = vec![2];
    if let Some(s) = rational_sqrt(&(Rat::ONE + rat_int(4) * b)) {
        for k in [2, -2] {
            if let Some(e) = whole(&(rat_int(2) + rat_int(k) * &s))? {
                if !found.contains(&e) {
                    found.push(e);
                }
            }
        }
    }
    Ok(found)
}

/// The `phi` in `QQ(x)` of Kovacic's case 2 for `z'' == r*z`: `exp(Integral(phi))` solves
/// `Y''' - 4*r*Y' - 2*r'*Y == 0` with `phi == theta + P'/P`, `theta` from Kovacic's sets
/// of integers (module documentation). The pairs of solutions of degree 2 of the Riccati
/// equation are among the roots of `omega**2 - phi*omega + (phi'/2 + phi**2/2 - r)`.
/// `NotImplementedError` when a polynomial step has a space of solutions of dimension 2
/// or more. `r == 1/(4*x) - 3/(16*x**2)` has `1/(2*x)` (`symmetric_square_solutions`).
pub fn symmetric_square_solutions(r: &RationalFunction, x: &Basic) -> PolyResult<Vec<RationalFunction>> {
    case2(&Normal::new(r, x)?)
}

/// `phi'' + 3*phi*phi' + phi**3 - 4*r*phi - 2*r'`: zero for a solution
/// `exp(Integral(phi))` of the symmetric square.
fn symmetric_square(
    phi: &RationalFunction,
    r: &RationalFunction,
    dr: &RationalFunction,
    x: &Basic,
) -> PolyResult<RationalFunction> {
    let dphi: RationalFunction = phi.diff(x)?;
    dphi.diff(x)?
        .add(&phi.mul(&dphi)?.mul(&rf_int(3))?)?
        .add(&phi.pow(3)?)?
        .sub(&r.mul(phi)?.mul(&rf_int(4))?)?
        .sub(&dr.mul(&rf_int(2))?)
}

/// `_case2`.
fn case2(normal: &Normal) -> PolyResult<Vec<RationalFunction>> {
    let (x, r) = (&normal.x, &normal.r);
    let o: i64 = normal.den.degree(None) - normal.num.degree(None);
    let at_infinity: Vec<i64> = if o > 2 {
        vec![0, 2, 4]
    } else if o == 2 {
        integers_from(&(rational(&normal.num.LC())? / rational(&normal.den.LC())?))?
    } else {
        vec![o]
    };
    let sets: Vec<Vec<i64>> = normal
        .factors
        .iter()
        .map(|(h, m)| case2_set(h, *m, &normal.num, &normal.den))
        .collect::<PolyResult<_>>()?;
    let sizes: Vec<usize> = sets.iter().map(Vec::len).collect();
    let mut found: Vec<RationalFunction> = Vec::new();
    let dr: RationalFunction = r.diff(x)?;
    for e_oo in at_infinity {
        let mut indices: Vec<usize> = vec![0; sets.len()];
        loop {
            crate::timeout::check()?;
            let family: Vec<(i64, &TowerPoly)> = sets
                .iter()
                .zip(&indices)
                .zip(&normal.factors)
                .map(|((set, i), (h, _))| (set[*i], h))
                .collect();
            let d2: i64 = e_oo - family.iter().map(|(e, h)| e * h.degree(None)).sum::<i64>();
            if d2 >= 0 && d2 % 2 == 0 {
                case2_step(&family, d2 / 2, r, &dr, x, &mut found)?;
            }
            if !next_choice(&mut indices, &sizes) {
                break;
            }
        }
    }
    Ok(found)
}

/// The solutions `phi` of [`case2`] of one family of the integers `e_c`, the polynomial
/// `P` of degree at most `d`, added to `found`.
fn case2_step(
    family: &[(i64, &TowerPoly)],
    d: i64,
    r: &RationalFunction,
    dr: &RationalFunction,
    x: &Basic,
    found: &mut Vec<RationalFunction>,
) -> PolyResult<()> {
    let mut theta: RationalFunction = RationalFunction::zero();
    for (e, h) in family {
        let half: RationalFunction = rf_int(*e).div(&rf_int(2))?;
        theta = theta.add(&half.mul(&log_derivative(h)?)?)?;
    }
    let dtheta: RationalFunction = theta.diff(x)?;
    let ops: [RationalFunction; 4] = [
        symmetric_square(&theta, r, dr, x)?,
        theta
            .mul(&theta)?
            .mul(&rf_int(3))?
            .add(&dtheta.mul(&rf_int(3))?)?
            .sub(&r.mul(&rf_int(4))?)?,
        theta.mul(&rf_int(3))?,
        RationalFunction::one(),
    ];
    let basis: Vec<TowerPoly> = polynomial_solutions(&ops, d, x)?;
    if basis.len() > 1 {
        return Err(refused(format!(
            "the symmetric square of z'' == {}*z has a space of hyperexponential solutions of dimension {}",
            r,
            basis.len()
        )));
    }
    for p in &basis {
        let phi: RationalFunction = theta.add(&log_derivative(p)?)?;
        if !symmetric_square(&phi, r, dr, x)?.is_zero() {
            return Err(inconsistent(format!("Kovacic's case 2 gave a wrong phi {}", phi)));
        }
        if !found.contains(&phi) {
            found.push(phi);
        }
    }
    Ok(())
}

/// `(q, g)` with `e == q*g**2`, `q` rational and `g` in `QQ(x)`, or `None` when `e` is
/// not of this form (`_square_up_to_constant`).
fn square_up_to_constant(e: &RationalFunction, x: &Basic) -> PolyResult<Option<(Rat, RationalFunction)>> {
    let (num, den) = fraction(e, x)?;
    let m: TowerPoly = num.mul(&den)?;
    let lc: Rat = rational(&m.LC())?;
    let mut g: TowerPoly = TowerPoly::one(x);
    for (f, k) in m.monic()?.sqf_list().1 {
        if f.degree(None) <= 0 {
            continue;
        }
        if k % 2 == 1 {
            return Ok(None);
        }
        g = g.mul(&f.pow(k / 2))?;
    }
    Ok(Some((lc, g.as_element()?.div(&den.as_element()?)?)))
}

thread_local! {
    /// The answers of [`riccati_specials`], by tower (`_CACHE`).
    static SPECIALS: RefCell<TowerCache<RiccatiSpecials>> = const { RefCell::new(TowerCache::empty()) };
}

/// The special irreducible polynomials of the Riccati monomial `DE.t` (`Dt == a*t**2 +
/// b*t + c`) over `k == QQ(x)` (the first monomial above `QQ(x)`), decided by Kovacic's
/// cases 1 and 2 (module documentation): the points `alpha` of the special polynomials `t
/// - alpha` (in `k`, or two of them conjugate over `QQ(sqrt(d))`, with `sqrt(d)`), and
/// the special polynomial of degree 2 whose roots are conjugate over `Qbar(x)`, if any.
/// `NotImplementedError` in the cases the module documentation lists. The special
/// polynomials of degree one are of the first kind when there are two of them (`(t -
/// alpha1)/(t - alpha2)` is then a hyperexponential monomial), and so is the quadratic
/// one (over the field of its roots its factors are two such points).
///
/// `Dt == t**2 - x**2` (Weber's equation) has no special polynomial, `Dt == t**2 +
/// 2/x**2` the points `(-1 +- sqrt(-7))/(2*x)`, and `Dt == t**2 + (3 - 4*x)/(16*x**2)` the
/// quadratic `t**2 + t/(2*x) + (1 - 4*x)/(16*x**2)` (`riccati_specials`).
pub fn riccati_specials(de: &DifferentialExtension) -> PolyResult<RiccatiSpecials> {
    let d: TowerPoly = in_t(&de.d, de)?;
    if d.degree(None) != 2 || !is_base_level(de) {
        return Err(PolyError::Value(format!(
            "riccati_specials() needs a Riccati monomial over QQ(x), not Dt == {}",
            d
        )));
    }
    let key: TowerKey = tower_key(de);
    if let Some(known) = SPECIALS.with(|c| c.borrow().get(&key)) {
        return Ok(known);
    }
    let x: Basic = de.T[0].clone();
    let (a, b) = (d.nth(2), d.nth(1));
    let p0: RationalFunction = b.add(&a.diff(&x)?.div(&a)?)?.neg();
    let normal: Normal = Normal::new(&riccati_normal_form(de)?, &x)?;
    let half_p0: RationalFunction = p0.div(&rf_int(2))?;
    let mut points: Vec<RationalFunction> = Vec::new();
    let mut quadratic: Option<TowerPoly> = None;
    let omegas: Vec<RationalFunction> = case1(&normal)?;
    if omegas.len() > 2 {
        return Err(refused(format!(
            "more than two rational solutions: Dt == {} does not define a monomial",
            d.as_expr()?
        )));
    }
    if !omegas.is_empty() {
        for omega in &omegas {
            points.push(half_p0.sub(omega)?.div(&a)?);
        }
    } else {
        let phis: Vec<RationalFunction> = case2(&normal)?;
        if phis.len() > 1 {
            return Err(refused(format!(
                "more than one pair of algebraic solutions: Dt == {} does not define a monomial",
                d.as_expr()?
            )));
        }
        if let Some(phi) = phis.first() {
            let r: &RationalFunction = &normal.r;
            let square: RationalFunction = phi.mul(phi)?;
            let delta: RationalFunction = r
                .mul(&rf_int(4))?
                .sub(&phi.diff(&x)?.mul(&rf_int(2))?)?
                .sub(&square)?;
            let missed = || inconsistent("case 2 gave a pair of rational solutions which case 1 missed".to_string());
            if delta.is_zero() {
                return Err(missed());
            }
            match square_up_to_constant(&delta, &x)? {
                Some((q, _)) if rational_sqrt(&q).is_some() => return Err(missed()),
                Some((q, g)) => {
                    let root: RationalFunction = sqrt_element(&q)?.mul(&g)?;
                    for sign in [-1, 1] {
                        let omega: RationalFunction = phi.add(&root.mul(&rf_int(sign))?)?.div(&rf_int(2))?;
                        points.push(half_p0.sub(&omega)?.div(&a)?);
                    }
                }
                None => {
                    let product: RationalFunction = phi.diff(&x)?.add(&square)?.div(&rf_int(2))?.sub(r)?;
                    let sum: RationalFunction = p0.sub(phi)?.div(&a)?;
                    let last: RationalFunction = half_p0
                        .mul(&half_p0)?
                        .sub(&half_p0.mul(phi)?)?
                        .add(&product)?
                        .div(&a.mul(&a)?)?;
                    quadratic = Some(TowerPoly::from_list(
                        &[RationalFunction::one(), sum.neg(), last],
                        &de.t,
                    ));
                }
            }
        }
    }
    let found: RiccatiSpecials = RiccatiSpecials { points, quadratic };
    check(&found, de)?;
    SPECIALS.with(|c| c.borrow_mut().insert(key, found.clone()));
    Ok(found)
}

/// Every polynomial found is special (`p | Dp`) (`_check`).
fn check(found: &RiccatiSpecials, de: &DifferentialExtension) -> PolyResult<()> {
    let mut polys: Vec<TowerPoly> = found
        .points
        .iter()
        .map(|alpha| TowerPoly::from_list(&[RationalFunction::one(), alpha.neg()], &de.t))
        .collect();
    polys.extend(found.quadratic.iter().cloned());
    for p in &polys {
        if !derivation(p, de, false)?.rem(p)?.is_zero() {
            return Err(inconsistent(format!("{} is not a special polynomial of {}", p, de.t)));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------
// the cancellation order at the special polynomial of degree 2

/// The constraint of one place on `m` (`_Constraint`).
#[derive(Clone, Debug, PartialEq)]
enum Constraint {
    /// Every `m` is allowed.
    Every,
    /// No `m` is.
    Never,
    /// The only rational value allowed.
    Only(Rat),
}

/// The order of `F` (in `QQ(x)`) at the roots of the irreducible `h` (in `x`), `None` for
/// `F == 0` (`_order`).
fn order(f: &RationalFunction, h: &TowerPoly, x: &Basic) -> PolyResult<Option<i64>> {
    if f.is_zero() {
        return Ok(None);
    }
    let multiplicity = |p: TowerPoly| -> PolyResult<i64> {
        let mut p: TowerPoly = p;
        let mut k: i64 = 0;
        loop {
            let (q, r) = p.div(h)?;
            if !r.is_zero() {
                return Ok(k);
            }
            p = q;
            k += 1;
        }
    };
    let (num, den) = fraction(f, x)?;
    Ok(Some(multiplicity(num)? - multiplicity(den)?))
}

/// The rational `m` with `ord_h(f1 - m*s1) >= bound` (`_local_constraint`).
fn local_constraint(
    f1: &RationalFunction,
    s1: &RationalFunction,
    h: &TowerPoly,
    bound: i64,
    x: &Basic,
) -> PolyResult<Constraint> {
    let enough = |o: Option<i64>| o.map_or(true, |o| o >= bound);
    if enough(order(f1, h, x)?) && enough(order(s1, h, x)?) {
        return Ok(Constraint::Every);
    }
    let (n1, d1) = fraction(f1, x)?;
    let (n2, d2) = fraction(s1, x)?;
    let mut e: i64 = bound;
    for d in [&d1, &d2] {
        e += order(&d.as_element()?, h, x)?.unwrap_or(0);
    }
    if e <= 0 {
        return Ok(Constraint::Every);
    }
    let modulus: TowerPoly = h.pow(e as usize);
    let u: TowerPoly = n1.mul(&d2)?.rem(&modulus)?;
    let v: TowerPoly = n2.mul(&d1)?.rem(&modulus)?;
    if v.is_zero() {
        return Ok(if u.is_zero() { Constraint::Every } else { Constraint::Never });
    }
    if u.is_zero() {
        return Ok(Constraint::Only(Rat::ZERO));
    }
    if u.degree(None) != v.degree(None) {
        return Ok(Constraint::Never);
    }
    let m: RationalFunction = u.LC().div(&v.LC())?;
    if !u.sub(&v.mul_ground(&m))?.is_zero() {
        return Ok(Constraint::Never);
    }
    Ok(Constraint::Only(rational(&m)?))
}

/// For the special polynomial `p` of degree 2 of a Riccati monomial over `QQ(x)` whose
/// roots `theta1`, `theta2` are of degree 2 over `Qbar(x)` ([`riccati_specials`]) and `f`
/// in `k[t]` read modulo `p`: the only integer `m` for which `f - m*s`, `s == (Dp/p) mod
/// p`, can be a logarithmic derivative in the residue field `K == k[t]/(p) == k(theta1)`,
/// or `None` when there is none (the order of cancellation at `p` in the Risch differential
/// equation, see [`super::specials::special_orders`]). `NotImplementedError` when the
/// necessary condition below does not determine it.
///
/// The conjugation `theta1 -> theta2` of `K` over `k` maps a logarithmic derivative `Dz/z`
/// to one, so the difference of the values at `theta1` and `theta2`, `(f1 - m*s1)*eps` (`f
/// == f0 + f1*t`, `s == s0 + s1*t` modulo `p`, `eps == theta1 - theta2`, `eps**2 ==
/// disc(p)`), is the logarithmic derivative of `z/z'` in `K`. On the curve of `K` a
/// logarithmic derivative `Dz/z == (dz/z)/dx` has the order `-e` at least at a place of
/// ramification `e` over a finite point and `e` at least over infinity; with `v(eps) ==
/// e*ord(disc(p))/2` this asks `ord(f1 - m*s1) >= -1 - ord(disc(p))/2` at every finite point
/// and `>= 1 - ord(disc(p))/2` at infinity: at a place where `f1` and `s1` do not both
/// satisfy it, it allows one value of `m` at most. A candidate is a bound only (the
/// condition is necessary), as in [`super::specials::cancellation_degree`]
/// (`quadratic_cancellation_order`).
pub fn quadratic_cancellation_order(
    f: &TowerPoly,
    p: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<Option<i64>> {
    let x: &Basic = &de.T[0];
    let p: TowerPoly = p.monic()?;
    let s: TowerPoly = derivation(&p, de, false)?.exquo(&p)?.rem(&p)?;
    let f: TowerPoly = f.rem(&p)?;
    let (f1, s1) = (f.nth(1), s.nth(1));
    let disc: RationalFunction = p
        .nth(1)
        .mul(&p.nth(1))?
        .sub(&p.nth(2).mul(&p.nth(0))?.mul(&rf_int(4))?)?;
    let mut parts: Vec<TowerPoly> = Vec::new();
    for e in [&f1, &s1, &disc] {
        let (num, den) = fraction(e, x)?;
        // NotImplementedError outside QQ(x)
        dense(&num)?;
        dense(&den)?;
        if !e.is_zero() {
            parts.push(num);
            parts.push(den);
        }
    }
    let mut constraints: Vec<Constraint> = Vec::new();
    let mut points: Vec<TowerPoly> = Vec::new();
    for part in parts.iter().filter(|part| part.degree(None) > 0) {
        for (h, _) in factor(part, x)? {
            if !points.contains(&h) {
                points.push(h);
            }
        }
    }
    for h in &points {
        let od: i64 = order(&disc, h, x)?.unwrap_or(0);
        // the ceiling of -1 - od/2
        constraints.push(local_constraint(&f1, &s1, h, -1 - od.div_euclid(2), x)?);
    }
    // infinity: x -> 1/x, the point 0
    let inverse: RationalFunction = RationalFunction::generator(x).invert()?;
    let origin: TowerPoly = TowerPoly::monomial(x, 1, &RationalFunction::one());
    let at_infinity: i64 = order(&disc.subs(x, &inverse)?, &origin, x)?.unwrap_or(0);
    constraints.push(local_constraint(
        &f1.subs(x, &inverse)?,
        &s1.subs(x, &inverse)?,
        &origin,
        1 - at_infinity.div_euclid(2),
        x,
    )?);
    let mut value: Option<Rat> = None;
    for c in constraints {
        match (c, &value) {
            (Constraint::Every, _) => {}
            (Constraint::Never, _) => return Ok(None),
            (Constraint::Only(m), None) => value = Some(m),
            (Constraint::Only(m), Some(known)) => {
                if m != *known {
                    return Ok(None);
                }
            }
        }
    }
    let Some(value) = value else {
        return Err(refused(format!(
            "the order of cancellation at the special polynomial {} is not determined",
            p.as_expr()?
        )));
    };
    whole(&value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(e: &str) -> Basic {
        crate::core::parsing::parse(e, true).unwrap()
    }

    fn element(e: &str) -> RationalFunction {
        RationalFunction::from_expr(&parse(e)).unwrap()
    }

    fn tower(dt: &str) -> DifferentialExtension {
        let (x, t) = (parse("x"), parse("t"));
        let derivations: Vec<TowerPoly> = vec![TowerPoly::one(&x), TowerPoly::from_expr(&parse(dt), &t).unwrap()];
        DifferentialExtension::manual(derivations, Vec::new(), Vec::new(), None, None, None)
    }

    // (hand computations: `integrals/risch/tests/test_round30_K1.py`)
    #[test]
    fn rational_solutions() {
        let x: Basic = parse("x");
        for (r, omegas) in [
            ("x**2 - 1", vec!["-x"]),
            ("x**2 + 1", vec!["x"]),
            ("x**4 + 2*x", vec!["x**2"]),
            ("1/(x**2 + 1)**2", vec!["x/(x**2 + 1)"]),
            ("x**2", vec![]),
            ("x", vec![]),
        ] {
            let expected: Vec<RationalFunction> = omegas.into_iter().map(element).collect();
            assert_eq!(rational_riccati_solutions(&element(r), &x).unwrap(), expected, "{}", r);
        }
        assert!(rational_riccati_solutions(&element("2/x**2"), &x).is_err());
        assert_eq!(
            symmetric_square_solutions(&element("1/(4*x) - 3/(16*x**2)"), &x).unwrap(),
            vec![element("1/(2*x)")]
        );
        assert_eq!(
            symmetric_square_solutions(&element("-2/x**2"), &x).unwrap(),
            vec![element("1/x")]
        );
    }

    #[test]
    fn special_polynomials() {
        let found = |dt: &str| riccati_specials(&tower(dt)).unwrap().to_string();
        assert_eq!(found("t**2 - x**2"), "RiccatiSpecials(points=[], quadratic=None)");
        assert_eq!(
            riccati_specials(&tower("t**2 + 2/x**2")).unwrap().points,
            vec![element("(-1 + sqrt(7)*I)/(2*x)"), element("(-1 - sqrt(7)*I)/(2*x)")]
        );
        let de: DifferentialExtension = tower("t**2 + (3 - 4*x)/(16*x**2)");
        let q: TowerPoly = riccati_specials(&de).unwrap().quadratic.unwrap();
        let expected: Basic = parse("t**2 + t/(2*x) + (1 - 4*x)/(16*x**2)");
        assert_eq!(q, TowerPoly::from_expr(&expected, &de.t).unwrap());
        let s: TowerPoly = derivation(&q, &de, false).unwrap().exquo(&q).unwrap();
        let order = |f: &TowerPoly| quadratic_cancellation_order(f, &q, &de).unwrap();
        assert_eq!(order(&s.mul_ground(&rf_int(3))), Some(3));
        assert_eq!(order(&TowerPoly::from_expr(&parse("x*t"), &de.t).unwrap()), None);
    }

    #[test]
    fn choices() {
        let mut indices: Vec<usize> = vec![0, 0];
        let mut seen: Vec<Vec<usize>> = vec![indices.clone()];
        while next_choice(&mut indices, &[2, 2]) {
            seen.push(indices.clone());
        }
        assert_eq!(seen, vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]);
        assert!(!next_choice(&mut [], &[]));
    }
}
