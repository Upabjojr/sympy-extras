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
//! *Nonlinear monomials.* The roots of a special irreducible polynomial are
//! algebraic solutions of `D(theta) == Dt(theta)`. For a Riccati monomial
//! (`deg(Dt) == 2`) there are at most two of them, so `Sirr` follows from one
//! solution in `k` ([`riccati_special_primes`]), and over `C(x)` it is empty
//! when Kovacic's necessary conditions exclude algebraic solutions of degree 1
//! and 2 ([`kovacic_excludes_degree_two`]); over `QQ(x)` the complete Kovacic
//! cases 1 and 2 of [`super::riccati`] decide it otherwise (two conjugate points
//! over `QQ(sqrt(d))`, or one polynomial of degree 2 irreducible over
//! `Qbar(x)`). For `Dt == eta*P(t)` with `P` of constant coefficients and `eta ==
//! Du`, `u` in `C(x)`, `Sirr` is the set of the irreducible factors of `P`
//! ([`constant_coefficient_specials`]); for other `Dt` of degree 3 or more over
//! `QQ(x)` it is empty when the residues and the degrees of the divisors of the
//! formal solutions at infinity prove that there is no algebraic solution
//! ([`no_algebraic_solution_orbits`], on the orbits of
//! [`super::algebraic_solutions`]: `Dt == t**3 + x`, `t**3 + x*t + 1`). A Riccati
//! monomial with coefficients in `C(x)` above a Liouvillian tower
//! ([`is_liouvillian_level`]) has the special polynomials of its Riccati equation
//! over `C(x)`, and one more over `k` at most when there is exactly one over `C(x)`
//! (Kovacic's theorem, see [`riccati_special_primes`]). The other nonlinear
//! monomials raise `NotImplementedError`.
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

use super::algebraic_solutions::branch_traces;
use super::cancellation::{field_has_i, special_points};
use super::polymatrix::FieldMatrix;
use super::prde::{is_log_deriv_k_t_radical_in_field, param_risch_de, parametric_log_deriv, Fraction2};
use super::rde::{below, order_at, rational_roots, risch_de, Degree, OO};
use super::riccati::{quadratic_cancellation_order, riccati_specials, RiccatiSpecials};
use super::risch::{
    derivation, frac_in, hermite_reduce, in_t, integer_lcm, is_non_elementary, pw, Case, DifferentialExtension,
};
use super::tower::{RationalFunction, TowerPoly};
use crate::core::basic::Basic;
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::{denom, numer, Int, Rat};
use crate::polys::domains::integerring::ZZ;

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
pub(super) type TowerKey = (Vec<TowerPoly>, Vec<Basic>);

/// The answers of a function of the tower, at most 256 (the polynomials have
/// no hash: a search by equality).
pub(super) struct TowerCache<T>(Vec<(TowerKey, T)>);

impl<T> TowerCache<T> {
    /// A cache with no answer.
    pub(super) const fn empty() -> TowerCache<T> {
        TowerCache(Vec::new())
    }
}

impl<T: Clone> TowerCache<T> {
    pub(super) fn get(&self, key: &TowerKey) -> Option<T> {
        self.0
            .iter()
            .find(|(k, _)| k.1 == key.1 && k.0 == key.0)
            .map(|(_, v)| v.clone())
    }

    pub(super) fn insert(&mut self, key: TowerKey, value: T) {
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
    /// The answers of [`constant_coefficient_specials`], by tower
    /// (`_CONSTANT_SPECIALS`).
    static CONSTANT_SPECIALS: RefCell<TowerCache<Option<ConstantSpecials>>> =
        const { RefCell::new(TowerCache(Vec::new())) };
    /// The answers of [`no_algebraic_solution_orbits`], by tower (`_ORBITS`).
    static ORBITS: RefCell<TowerCache<bool>> = const { RefCell::new(TowerCache(Vec::new())) };
}

/// The points of the special polynomials of degree one and the special
/// polynomials of higher degree.
type ConstantSpecials = (Vec<RationalFunction>, Vec<TowerPoly>);

/// The special polynomials of degree one and those of higher degree.
pub type PrimesAndOthers = (Vec<SpecialPrime>, Vec<TowerPoly>);

pub(super) fn tower_key(de: &DifferentialExtension) -> TowerKey {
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
/// ([`linear_special_point`]), those of a Riccati monomial
/// ([`riccati_special_primes`]), and for `Dt == eta*P(t)`, `P` with constant
/// coefficients and `eta` a derivative over `C(x)`, the factors of `P` of degree
/// one (and two, for rational coefficients: with their square roots)
/// ([`constant_coefficient_specials`]), `[]` for `deg(Dt) >= 3` when
/// [`no_algebraic_solution_orbits`] proves that `Sirr` is empty. `NotImplementedError` for
/// the other nonlinear monomials, whose special polynomials are not known in general, when
/// `P` has another irreducible factor (its roots are constants outside the
/// field: `t**3 - 2`, `t**2 - a`), and `ValueError` for a hypertangent monomial
/// without `sqrt(-1)`, whose special polynomial `t**2 + 1` is irreducible
/// (`degree_one_special_primes`).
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
        Case::OtherNonlinear => nonlinear_degree_one_primes(de),
    }
}

/// [`degree_one_special_primes`] for a nonlinear monomial.
fn nonlinear_degree_one_primes(de: &mut DifferentialExtension) -> PolyResult<Vec<SpecialPrime>> {
    let found: Option<PrimesAndOthers> = if in_t(&de.d, de)?.degree(None) == 2 {
        match riccati_special_primes(de) {
            // Dt == eta*P(t) with constant coefficients involving parameters
            // (t**2 - a**2, t**2 - a): the factors of P
            Err(e) if not_implemented(&e) => match constant_coefficient_specials(de)? {
                Some(found) => Some(found),
                None => return Err(e),
            },
            answer => return answer,
        }
    } else {
        let found: Option<PrimesAndOthers> = constant_coefficient_specials(de)?;
        if found.is_none() && no_algebraic_solution_orbits(de)? {
            // no algebraic solution of theta' == Dt(theta) at all, by the residues on
            // its curve (algebraic_solutions): Sirr is empty
            return Ok(Vec::new());
        }
        found
    };
    let Some((primes, others)) = found else {
        return Err(PolyError::NotImplemented(format!(
            "The special polynomials of the nonlinear monomial {} with Dt == {} are not known.",
            de.t,
            de.d.as_expr()?
        )));
    };
    if !others.is_empty() {
        let names: Vec<String> = others
            .iter()
            .map(|p| Ok(p.as_expr()?.to_string()))
            .collect::<PolyResult<_>>()?;
        let degrees: Vec<String> = others.iter().map(|p| p.degree(None).to_string()).collect();
        return Err(PolyError::NotImplemented(format!(
            "The special polynomials {} of the monomial {} are irreducible of degree {}: their roots are constants \
             outside the field.",
            names.join(", "),
            de.t,
            degrees.join(", ")
        )));
    }
    Ok(primes)
}

/// Whether `theta' == Dt(theta)` (`DE.t` a nonlinear monomial over `QQ(x)`,
/// `deg(Dt) >= 3`, polynomial coefficients, a rational leading one, `Dt(0) !=
/// 0`) is proved to have no solution algebraic over `Qbar(x)`, so that `Sirr` is
/// empty: no union of orbits of the formal solutions at infinity satisfies the two
/// conditions below. `false` means that nothing is proved.
///
/// Let `theta` be such a solution and `theta_1, ..., theta_m` its conjugates over
/// `QQ(x)`, all solutions. Their branches at infinity are distinct formal
/// solutions (`theta_j - theta_l` is a nonzero algebraic function), each formal
/// solution is determined by its leading term (the orbits of [`branch_traces`],
/// whose edge roots are simple), and the set of them is stable under the
/// conjugations of `Qbar`: a union `S` of whole orbits, each taken once. With
/// `T(S)` the sum of the traces (the coefficients `rho` of `x**-1` in
/// `d_delta*theta**(delta - 1)`) and `M(S)` the sum over the branches of the
/// exponents `mu` of their leading terms:
///
/// * the residue theorem for `d_delta*theta_j**(delta - 1)*dx` on each curve
///   gives `T(S) == -K`, `K` the sum of the orders of the poles of the `theta_j`
///   at finite points (all movable, residue `-k` at a pole of order `k`, see
///   [`super::algebraic_solutions`]): `T(S) <= 0` and `T(S)` is an integer;
/// * the degree of the divisor of each `theta_j` is 0: its zeros at finite points
///   number `Z >= 0`, its poles there `K`, and the order of `theta_j` at a place
///   over infinity of ramification `e` is `-e*mu`, so `Z - K - M(S) == 0`: `T(S) <=
///   M(S)`, an integer.
///
/// The first condition alone is that of
/// [`super::algebraic_solutions::no_algebraic_solutions`] (every orbit of positive
/// trace); the second excludes the orbits of trace 0 which vanish at infinity: `Dt
/// == t**3 + x*t + 1` has the orbits `theta == -1/x + ...` (trace 0, `mu == -1`) and
/// `theta == +-I*sqrt(x) + ...` (trace 1), and no union passes. `Dt == t**3 - x**3 +
/// 1`, with the solution `x`, has the orbit `theta == x + ...` of trace 0 and `mu ==
/// 1`, which passes (`no_algebraic_solution_orbits`).
pub fn no_algebraic_solution_orbits(de: &DifferentialExtension) -> PolyResult<bool> {
    let key: TowerKey = tower_key(de);
    if let Some(known) = ORBITS.with(|c| c.borrow().get(&key)) {
        return Ok(known);
    }
    let mut answer: bool = false;
    if let Some(traces) = branch_traces(de)?.filter(|traces| !traces.is_empty() && traces.len() <= 16) {
        let orbits: Vec<(Rat, Rat)> = traces
            .into_iter()
            .map(|(mu, q, trace)| (trace, mu * Rat::from(Int::from(q.len() - 1))))
            .collect();
        answer = true;
        for mask in 1u32..(1u32 << orbits.len()) {
            let mut total: Rat = Rat::ZERO;
            let mut exponents: Rat = Rat::ZERO;
            for (j, (trace, mu)) in orbits.iter().enumerate() {
                if (mask >> j) & 1 == 1 {
                    total += trace;
                    exponents += mu;
                }
            }
            if total <= Rat::ZERO && total <= exponents && denom(&total) == Int::ONE && denom(&exponents) == Int::ONE {
                answer = false;
                break;
            }
        }
    }
    ORBITS.with(|c| c.borrow_mut().insert(key, answer));
    Ok(answer)
}

/// Whether the field `k` below `DE.t` is `C(x)`: `DE.t` is the first monomial
/// above the base field (`Dx == 1`) (`is_base_level`).
pub fn is_base_level(de: &DifferentialExtension) -> bool {
    de.T.len() as i64 + de.level == 1 && de.cases.first() == Some(&Case::Base)
}

/// For a Riccati monomial `t` over `C(x)` (`Dt == a*t**2 + b*t + c`), the `r` of
/// the normal form `z'' == r*z` of the second order linear equation of the
/// Riccati equation `y' == a*y**2 + b*y + c`: `y == (p/2 - omega)/a` with `omega' +
/// omega**2 == r`, `p == -(b + a'/a)`, `r == p**2/4 + p'/2 - a*c`. The change
/// of the unknown is affine over `C(x)`: the algebraic solutions of both Riccati
/// equations have the same degrees over `C(x)` (`riccati_normal_form`).
pub fn riccati_normal_form(de: &DifferentialExtension) -> PolyResult<RationalFunction> {
    let d: TowerPoly = in_t(&de.d, de)?;
    if d.degree(None) != 2 || !is_base_level(de) {
        return Err(PolyError::Value(format!(
            "riccati_normal_form() needs a Riccati monomial over C(x), not Dt == {}",
            d
        )));
    }
    let x: &Basic = &de.T[0];
    let (a, b, c) = (d.nth(2), d.nth(1), d.nth(0));
    let p: RationalFunction = b.add(&a.diff(x)?.div(&a)?)?.neg();
    p.mul(&p)?
        .div(&rf_int(4))?
        .add(&p.diff(x)?.div(&rf_int(2))?)?
        .sub(&a.mul(&c)?)
}

/// Whether the necessary conditions of cases 1 and 2 of Kovacic's algorithm both
/// fail for `z'' == r*z` (`r` in `C(x)`): then the Riccati equation `omega' +
/// omega**2 == r` has no solution algebraic of degree 1 or 2 over `C(x)`.
///
/// Kovacic (1986, Section 2.1; the pole orders are those over the algebraic
/// closure of `C`, which a square-free decomposition over `C` gives): a solution
/// `omega` in `C(x)` (case 1) needs every pole of `r` to have order 1 or an even
/// order, and the order of `r` at infinity to be even or larger than 2; a
/// solution of degree 2 and none of degree 1 (case 2: the two conjugates span
/// lines which the Galois group permutes) needs a pole of order 2 or of an odd
/// order larger than 2. `r == 0` has the solutions `0` and `1/(x + c)`. The pole
/// orders are those of generic values of the parameters, as everywhere in the
/// Risch algorithm (`kovacic_excludes_degree_two`).
pub fn kovacic_excludes_degree_two(r: &RationalFunction, x: &Basic) -> PolyResult<bool> {
    if r.is_zero() {
        return Ok(false);
    }
    let (num, den) = frac_in(r, x, true)?;
    let orders: Vec<usize> = den
        .sqf_list()
        .1
        .iter()
        .filter(|(f, _)| f.degree(None) > 0)
        .map(|(_, m)| *m)
        .collect();
    let at_infinity: i64 = den.degree(None) - num.degree(None);
    let case1: bool =
        orders.iter().all(|m| *m == 1 || m % 2 == 0) && (at_infinity.rem_euclid(2) == 0 || at_infinity > 2);
    let case2: bool = orders.iter().any(|m| *m == 2 || (m % 2 == 1 && *m > 2));
    Ok(!case1 && !case2)
}

/// A copy of the extension at its base field `C(x)`.
fn at_the_base(de: &DifferentialExtension) -> PolyResult<DifferentialExtension> {
    let mut base: DifferentialExtension = de.clone();
    while base.T.len() as i64 + base.level > 0 {
        base.decrement_level()?;
    }
    Ok(base)
}

/// Whether `eta` in `C(x)` (the base field of `DE`, at its level 0) is the
/// derivative of an element of `C(x)`: its residues are all 0, the simple part of
/// its Hermite reduction is 0 (`_is_derivative_over_cx`).
fn is_derivative_over_cx(eta: &RationalFunction, de: &DifferentialExtension) -> PolyResult<bool> {
    let base: DifferentialExtension = at_the_base(de)?;
    let (ea, ed) = frac_in(eta, &base.T[0], true)?;
    let (_, (ha, _), _) = hermite_reduce(&ea, &ed, &base)?;
    Ok(ha.is_zero())
}

/// The special irreducible polynomials of a monomial `t` over `C(x)` with `Dt ==
/// eta*P(t)`, `eta` in `C(x)` the derivative of an element `u` of `C(x)`, and `P`
/// square-free with constant coefficients, of degree at least 2: the irreducible
/// factors of `P`, as `(primes, others)`, `primes` those of degree one (rational
/// roots, and for rational coefficients the roots of the quadratic factors with
/// their square roots, as [`super::cancellation::special_points`] gives them) and
/// `others` the irreducible factors of higher degree (and the quadratic ones with
/// parameters, such as `t**2 - a`). `None` when the hypotheses do not hold
/// (nothing is proved then).
///
/// Proof. A factor `p` of `P` is special: `Dp == p'*eta*P` (its coefficients are
/// constants). Conversely let `theta` be a root of a special irreducible
/// polynomial: `D(theta) == eta*P(theta)`. If `theta` were not a constant, then on
/// the curve `C(x, theta)` `dtheta/P(theta) == du`; at a place where `theta` takes
/// the value of a root `r` of `P` (`theta` is not constant, so it takes every
/// value) the residue of the left side is `e/P'(r) != 0` (`e` the order of `theta -
/// r` there, `P` square-free) and that of `du` is 0. So `theta` is a constant root
/// of `P`.
///
/// Every special polynomial of degree one is of the first kind: `lam ==
/// eta*P'(r)` and `m*eta*P'(r)` (`m != 0`) has no residue and is not 0, so it is
/// not the logarithmic derivative of an element of `C(r)(x)`, which has only simple
/// poles and no polynomial part (`constant_coefficient_specials`).
pub fn constant_coefficient_specials(de: &DifferentialExtension) -> PolyResult<Option<PrimesAndOthers>> {
    let d: TowerPoly = in_t(&de.d, de)?;
    if d.degree(None) < 2 || !is_base_level(de) {
        return Ok(None);
    }
    let key: TowerKey = tower_key(de);
    if let Some(known) = CONSTANT_SPECIALS.with(|c| c.borrow().get(&key)) {
        return Ok(match known {
            None => None,
            Some((points, others)) => Some((
                points
                    .iter()
                    .map(|alpha| SpecialPrime::new(alpha, de))
                    .collect::<PolyResult<_>>()?,
                others,
            )),
        });
    }
    let result: Option<PrimesAndOthers> = constant_coefficient_factors(&d, de)?;
    let known: Option<ConstantSpecials> = result
        .as_ref()
        .map(|(primes, others)| (primes.iter().map(|q| q.alpha.clone()).collect(), others.clone()));
    CONSTANT_SPECIALS.with(|c| c.borrow_mut().insert(key, known));
    Ok(result)
}

/// `_constant_coefficient_specials`.
fn constant_coefficient_factors(d: &TowerPoly, de: &DifferentialExtension) -> PolyResult<Option<PrimesAndOthers>> {
    let eta: RationalFunction = d.LC();
    let p: TowerPoly = d.monic()?;
    let x: [Basic; 1] = [de.T[0].clone()];
    if p.all_coeffs().iter().any(|c| c.has(&x)) {
        return Ok(None);
    }
    if p.gcd(&p.diff(None)?)?.degree(None) > 0 || !is_derivative_over_cx(&eta, de)? {
        return Ok(None);
    }
    let coefficients: Option<Vec<Rat>> = p.all_coeffs().iter().map(RationalFunction::as_fraction).collect();
    let Some(coefficients) = coefficients else {
        return Ok(Some(parametric_specials(&p, de)?));
    };
    let mut scale: Int = Int::ONE;
    for q in &coefficients {
        scale = integer_lcm(&scale, &denom(q));
    }
    let scale: Rat = Rat::from(scale);
    let dense: Vec<Int> = coefficients.iter().map(|q| numer(&(q * &scale))).collect();
    let (_, factors) = crate::polys::factortools::dup_zz_factor(&dense, &ZZ)?;
    let mut primes: Vec<SpecialPrime> = Vec::new();
    let mut others: Vec<TowerPoly> = Vec::new();
    for (f, _) in &factors {
        if let [f1, f0] = &f[..] {
            let root: Rat = -Rat::from(f0.clone()) / Rat::from(f1.clone());
            primes.push(SpecialPrime::new(&RationalFunction::from_fraction(&root), de)?);
        } else if let [f2, f1, f0] = &f[..] {
            // the roots, with the square root of the discriminant (in the field
            // or not, as for the Riccati monomials)
            let discriminant: Int = f1 * f1 - Int::from(4) * f2 * f0;
            let root: RationalFunction =
                RationalFunction::from_expr(&pw(&Basic::integer(discriminant), &Basic::half())?)?;
            for sign in [-1, 1] {
                let alpha: RationalFunction = RationalFunction::from_int(&-f1.clone())
                    .add(&root.mul(&rf_int(sign))?)?
                    .div(&RationalFunction::from_int(&(Int::from(2) * f2)))?;
                primes.push(SpecialPrime::new(&alpha, de)?);
            }
        } else {
            // irreducible over QQ of degree 3 or more (a factor of degree 4 or more
            // may split over algebraic constants of the field, which makes no
            // difference: the caller refuses them all)
            let list: Vec<RationalFunction> = f.iter().map(RationalFunction::from_int).collect();
            others.push(TowerPoly::from_list(&list, &de.t).monic()?);
        }
    }
    Ok(Some((primes, others)))
}

/// The irreducible factors of `P` (monic, square-free, with constant
/// coefficients that involve parameters) over the field of the parameters: those
/// of degree one as special primes, the others (a quadratic `t**2 - a` too: its
/// roots are not in the field) as they are (`_parametric_specials`).
fn parametric_specials(p: &TowerPoly, de: &DifferentialExtension) -> PolyResult<PrimesAndOthers> {
    let t: Basic = de.t.clone();
    let mut primes: Vec<SpecialPrime> = Vec::new();
    let mut others: Vec<TowerPoly> = Vec::new();
    for (f, _) in crate::polys::polytools::factor_list(&p.as_expr()?, std::slice::from_ref(&t))?.1 {
        let factor: TowerPoly = TowerPoly::from_expr(&f, &t)?;
        if factor.degree(None) == 1 {
            primes.push(SpecialPrime::new(&factor.monic()?.nth(0).neg(), de)?);
        } else if factor.degree(None) > 1 {
            others.push(factor.monic()?);
        }
    }
    Ok((primes, others))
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
    if let Some((theta, _)) = special_points(de, &[])?.into_iter().next() {
        // a root of a quadratic factor of the constant part of Dt (with its square
        // root, in the field or not)
        return Ok(Some(theta));
    }
    if !is_base_level(de) {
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

/// Whether the monomial `DE.T[index]` is proved Liouvillian over the field below it:
/// primitive (`Dt` in `k`: an integral), hyperexponential (`Dt/t` in `k`: the
/// exponential of an integral), hypertangent (`tan` of an integral, over
/// `k(sqrt(-1))` the quotient of two exponentials), linear (`Dt == eta*t + beta`: `t
/// == u*Integral(beta/u)`, `u == exp(Integral(eta))`), or a Riccati monomial with a
/// special polynomial `t - alpha` of degree one (`1/(t - alpha)` is a linear monomial
/// over `k`, see [`riccati_special_primes`]). The other monomials (`Dt == t**2 + x`,
/// Airy's, with no special polynomial, and `deg(Dt) >= 3`) are not
/// (`is_liouvillian_level`).
pub fn is_liouvillian_level(de: &DifferentialExtension, index: usize) -> PolyResult<bool> {
    match de.cases[index] {
        Case::Base | Case::Primitive | Case::Exp | Case::Tan | Case::OtherLinear => return Ok(true),
        Case::OtherNonlinear => {}
    }
    if de.D[index].degree(None) != 2 {
        return Ok(false);
    }
    // (the Python moves the level of the tower and restores it)
    let mut at_level: DifferentialExtension = de.clone();
    while at_level.T.len() as i64 + at_level.level > index as i64 {
        at_level.decrement_level()?;
    }
    match riccati_special_primes(&mut at_level) {
        Ok(primes) => Ok(!primes.is_empty()),
        Err(e) if not_implemented(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// For a Riccati monomial `t` above `C(x)` whose derivative has its coefficients in
/// `C(x)`, and a field `k` Liouvillian over `C(x)` (each monomial of
/// [`is_liouvillian_level`]), the tower `C(x)(t)` with the same derivative, over
/// which the special polynomials are decided; `None` otherwise.
///
/// Over such a `k` the Riccati equation `theta' == Dt(theta)` has the same algebraic
/// solutions as over `C(x)` when it has none there or two, and those in `k` given one
/// rational solution: an algebraic solution `theta` over `k` is Liouvillian over
/// `C(x)`, and so is `z == exp(Integral(omega))` for `omega == p/2 - a*theta` (the
/// change of unknown of [`riccati_normal_form`]), a solution of `z'' == r*z` over
/// `C(x)`. By Kovacic's theorem (Kovacic 1986, Section 1; Singer 1981 for the
/// structure of Liouvillian solutions) such a solution has a logarithmic derivative
/// algebraic over `C(x)` of degree 1, 2, 4, 6 or 12, and degrees 4, 6 and 12 (all the
/// solutions algebraic, infinitely many) do not occur for a monomial, whose Riccati
/// equation has at most two algebraic solutions over `k` (three would give `k(t)` a
/// new constant, their cross ratio with `t`). So when Kovacic's cases 1 and 2 give
/// nothing over `C(x)`, `Sirr` over `k` is empty; when they give two solutions, they
/// are all of them; when one, `alpha1` in `C(x)`, the other (in `k`, or there would be
/// three with its conjugates) solves the linear equation of `1/(t - alpha1)` over `k`
/// (`_riccati_base`).
fn riccati_base(de: &DifferentialExtension) -> PolyResult<Option<DifferentialExtension>> {
    let top: i64 = de.T.len() as i64 + de.level;
    if top < 2 || de.cases[0] != Case::Base {
        return Ok(None);
    }
    let top: usize = top as usize;
    let d: TowerPoly = in_t(&de.d, de)?;
    let upper: &[Basic] = &de.T[1..top];
    if (0..=d.degree(None)).any(|i| d.nth(i).has(upper)) {
        return Ok(None);
    }
    for i in 1..top {
        if !is_liouvillian_level(de, i)? {
            return Ok(None);
        }
    }
    let derivations: Vec<TowerPoly> = vec![de.D[0].clone(), d];
    Ok(Some(DifferentialExtension::manual(
        derivations,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
    )))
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
/// Without a special polynomial of degree one: the roots of the special
/// irreducible polynomials are the solutions algebraic over `k` of the Riccati
/// equation `D(theta) == Dt(theta)`, and there are at most two of them (three
/// would have a constant cross ratio with `t`, a constant of `k(t)` algebraic
/// over `k` only if `t` is), so `Sirr` is empty or one polynomial of degree 2.
/// Over `k == C(x)`, when the necessary conditions of Kovacic's cases 1 and 2
/// fail for the normal form ([`kovacic_excludes_degree_two`]), there is no
/// solution of degree 1 or 2 and `Sirr` is empty: `Dt == t**2 + x` (Airy), `t**2 +
/// 1/x`. Otherwise, over `k == QQ(x)`, the complete Kovacic cases 1 and 2
/// ([`riccati_specials`]) decide `Sirr`: empty (`Dt == t**2 - x**2`), or two points
/// conjugate over `QQ(sqrt(d))` (`Dt == t**2 + 2/x**2`: `sqrt(-7)`), both of the
/// first kind. Above `C(x)`, when `Dt` has its coefficients in `C(x)` and `k` is
/// Liouvillian over `C(x)` (`riccati_base`): the same decision over `C(x)`, whose
/// answer holds over `k` (no solution, or two), or whose one rational solution is
/// `alpha1` above (`Dt == t**2 + x` over `QQ(x, exp(x))`: empty).
///
/// `NotImplementedError` for the other nonlinear monomials, when no special
/// polynomial of degree one is found above `C(x)` and the coefficients or the tower
/// are not of that kind, when the special polynomial is of
/// degree 2 with roots of degree 2 over `Qbar(x)` (it is not of degree one: the
/// callers which handle it use [`riccati_specials`]), when [`super::riccati`]
/// refuses (parameters, algebraic constants), and for a special polynomial of the
/// second kind (`riccati_special_primes`).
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
    let mut point: Option<RationalFunction> = riccati_point(de)?;
    let mut base: Option<DifferentialExtension> = None;
    if point.is_none() {
        // over C(x), or over a Liouvillian tower when Dt has its coefficients in
        // C(x): the Riccati equation decided over C(x)
        if is_base_level(de) {
            base = Some(de.clone());
        } else {
            let Some(below) = riccati_base(de)? else {
                return Err(PolyError::NotImplemented(format!(
                    "The special polynomials of the Riccati monomial {} with Dt == {} are not known: no special polynomial of degree one was found.",
                    de.t,
                    d.as_expr()?
                )));
            };
            point = riccati_point(&below)?;
            base = Some(below);
        }
    }
    let alpha1: RationalFunction = if let Some(alpha1) = point {
        alpha1
    } else {
        let Some(base) = base else {
            // a RuntimeError in Python (not reached)
            return Err(PolyError::Arithmetic(
                "riccati_special_primes(): no point and no decision".to_string(),
            ));
        };
        if kovacic_excludes_degree_two(&riccati_normal_form(&base)?, &de.T[0])? {
            // no algebraic solution of degree 1 or 2: Sirr is empty (a special
            // polynomial's roots are algebraic solutions of the Riccati equation,
            // and at most two of them exist, see the documentation)
            RICCATI_PRIMES.with(|c| c.borrow_mut().insert(key, Vec::new()));
            return Ok(Vec::new());
        }
        // Kovacic's cases 1 and 2, complete over QQ (riccati): every special
        // polynomial, or NotImplementedError
        let mut found: RiccatiSpecials = riccati_specials(&base)?;
        if let Some(quadratic) = &found.quadratic {
            return Err(PolyError::NotImplemented(format!(
                "The special polynomial {} of the Riccati monomial {} has degree 2 and roots of degree 2 over Qbar(x) (riccati.riccati_specials).",
                quadratic.as_expr()?,
                de.t
            )));
        }
        if found.points.len() != 1 {
            // none, or two (of the first kind: (t - alpha1)/(t - alpha2) is a
            // hyperexponential monomial over k(alpha1, alpha2))
            let mut pair: Vec<SpecialPrime> = found
                .points
                .iter()
                .map(|alpha| SpecialPrime::new(alpha, de))
                .collect::<PolyResult<_>>()?;
            pair.sort_by_cached_key(|q| q.p.to_string());
            let points: Vec<RationalFunction> = pair.iter().map(|q| q.alpha.clone()).collect();
            RICCATI_PRIMES.with(|c| c.borrow_mut().insert(key, points));
            return Ok(pair);
        }
        found.points.swap_remove(0)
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

/// All the special irreducible polynomials of `DE.t`, all of the first kind: those
/// of degree one ([`degree_one_special_primes`]) and, for `Dt == eta*P(t)` with
/// constant coefficients over `C(x)`, the factors of `P` whose roots are not in the
/// field ([`constant_coefficient_specials`]), or the special polynomial of degree 2 of
/// a Riccati monomial over `QQ(x)` whose roots are of degree 2 over `Qbar(x)`
/// ([`riccati_specials`]; its order of cancellation in [`special_orders`] is
/// [`quadratic_cancellation_order`]). `NotImplementedError` when they are not known
/// (`special_primes_and_others`).
pub fn special_primes_and_others(de: &mut DifferentialExtension, polys: &[&TowerPoly]) -> PolyResult<PrimesAndOthers> {
    match degree_one_special_primes(de, polys) {
        Ok(primes) => Ok((primes, Vec::new())),
        Err(e) if not_implemented(&e) => {
            let found: Option<PrimesAndOthers> = if de.case == Case::OtherNonlinear {
                constant_coefficient_specials(de)?
            } else {
                None
            };
            if found.is_none()
                && de.case == Case::OtherNonlinear
                && is_base_level(de)
                && in_t(&de.d, de)?.degree(None) == 2
            {
                // a Riccati monomial over QQ(x) whose special polynomial has roots of
                // degree 2 over Qbar(x) (riccati_specials)
                if let Some(quadratic) = riccati_specials(de)?.quadratic {
                    return Ok((Vec::new(), vec![quadratic]));
                }
            }
            found.ok_or(e)
        }
        Err(e) => Err(e),
    }
}

/// For a special irreducible `p` of degree 2 or more with constant coefficients, a
/// factor of `P` in `Dt == eta*P(t)` over `C(x)` (`eta == Du`, `u` in `C(x)`), and
/// `f` in `k[t]` read modulo `p` (an element of the residue field `K ==
/// C(x)[t]/(p) == C(theta)(x)`, `theta` a constant root of `p`): the only integer
/// `m` for which `f - m*s` can be a logarithmic derivative in `K*`, `s == (Dp/p) mod
/// p`, or `None` when there is none.
///
/// `D` acts on `K` coefficientwise (`Dt` is 0 modulo `p`). A logarithmic derivative
/// in `K*` is, at each embedding `theta -> theta_i` into `Cbar(x)`, one in
/// `Cbar(x)`, which has no part left by the simple part of Hermite's reduction (its
/// integral is a sum of logarithms). The components `f_j` (`f ==
/// Sum(f_j*theta**j)`) and `s_j == eta*kappa_j` (`kappa_j` constants) give, by the
/// invertibility of Vandermonde's matrix of the `theta_i`, `f_j - h_j ==
/// m*eta*kappa_j` for every `j`, `h_j` the simple part of `f_j`; this determines `m`
/// (`s != 0`). It is a necessary condition only: the candidate is used as a bound,
/// which is then looser but sound, as in [`cancellation_degree`]
/// (`other_cancellation_order`).
pub fn other_cancellation_order(f: &TowerPoly, p: &TowerPoly, de: &DifferentialExtension) -> PolyResult<Option<i64>> {
    let s: TowerPoly = derivation(p, de, false)?.exquo(p)?.rem(p)?;
    let f: TowerPoly = f.rem(p)?;
    let base: DifferentialExtension = at_the_base(de)?;
    let x: Basic = base.T[0].clone();
    let mut candidate: Option<RationalFunction> = None;
    for j in 0..p.degree(None) {
        let fj: RationalFunction = f.nth(j);
        let (fa, fd) = frac_in(&fj, &x, true)?;
        let (_, (ha, hd), _) = hermite_reduce(&fa, &fd, &base)?;
        let rest: RationalFunction = fj.sub(&ha.as_element()?.div(&hd.as_element()?)?)?;
        let sj: RationalFunction = s.nth(j);
        if sj.is_zero() {
            if !rest.is_zero() {
                return Ok(None);
            }
            continue;
        }
        let m: RationalFunction = rest.div(&sj)?;
        if m.has(std::slice::from_ref(&x)) {
            return Ok(None);
        }
        match &candidate {
            None => candidate = Some(m),
            Some(known) if *known != m => return Ok(None),
            Some(_) => {}
        }
    }
    Ok(candidate.and_then(|m| m.as_int()).and_then(|m| i64::try_from(&m).ok()))
}

/// [`special_orders`] at a special irreducible `p` of degree 2 or more with
/// constant coefficients ([`other_cancellation_order`]), or at the quadratic special
/// polynomial of a Riccati monomial ([`quadratic_cancellation_order`])
/// (`_other_orders`).
fn other_orders(
    a: &TowerPoly,
    ba: &TowerPoly,
    bd: &TowerPoly,
    cs: &[Fraction2],
    p: &TowerPoly,
    de: &DifferentialExtension,
) -> PolyResult<(Degree, Degree, Degree)> {
    let t: Basic = de.t.clone();
    let nb: Degree = order_at(ba, p, &t)? - order_at(bd, p, &t)?;
    let mut nc: Option<Degree> = None;
    for (ca, cd) in cs {
        let order: Degree = order_at(ca, p, &t)? - order_at(cd, p, &t)?;
        nc = Some(nc.map_or(order, |known| known.min(order)));
    }
    let nc: Degree = nc.unwrap_or(OO);
    let mut n: Degree = 0.min(nc - 0.min(nb));
    if nb == 0 {
        // f == -b/a modulo p, through the inverse of bd*a modulo p
        let f: TowerPoly = ba.mul(&bd.mul(a)?.invert(p)?)?.neg().rem(p)?;
        let order: Option<i64> = if p.all_coeffs().iter().any(|c| c.has(&de.T[..1])) {
            // the special polynomial of degree 2 of a Riccati monomial, its roots of
            // degree 2 over Qbar(x) (riccati)
            quadratic_cancellation_order(&f, p, de)?
        } else {
            other_cancellation_order(&f, p, de)?
        };
        if let Some(m) = order {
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
/// satisfies `A*Dr + B*r == C`. `others` are special irreducible polynomials of
/// higher degree with constant coefficients ([`special_primes_and_others`]),
/// treated the same way with [`other_cancellation_order`]
/// (`special_denom_degree_one`).
#[allow(clippy::too_many_arguments)]
pub fn special_denom_degree_one(
    a: &TowerPoly,
    ba: &TowerPoly,
    bd: &TowerPoly,
    ca: &TowerPoly,
    cd: &TowerPoly,
    primes: &[SpecialPrime],
    de: &mut DifferentialExtension,
    others: &[TowerPoly],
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
    for other in others {
        let (n, nb, nc) = other_orders(&a, &ba, &bd, &right, other, de)?;
        let big_n: Degree = 0.max(-nb).max(n - nc);
        p_n = p_n.mul(&other.pow(big_n as usize))?;
        pn = pn.mul(&other.pow((-n) as usize))?;
        dsum = dsum.add(&derivation(other, de, false)?.exquo(other)?.mul_ground(&rf_int(n)))?;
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
    others: &[TowerPoly],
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
    for other in others {
        let (n, nb, _) = other_orders(&a, &ba, &bd, &g, other, de)?;
        p_n = p_n.mul(&other.pow(0.max(-nb) as usize))?;
        pn = pn.mul(&other.pow((-n) as usize))?;
        dsum = dsum.add(&derivation(other, de, false)?.exquo(other)?.mul_ground(&rf_int(n)))?;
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
