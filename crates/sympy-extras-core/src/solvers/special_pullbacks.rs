//! Port of `sympy_extras/solvers/special_pullbacks.py`: second order linear
//! equations solved by Bessel functions of the square root of a rational
//! function and by Whittaker functions of a rational function (pullbacks of
//! Bessel's and Whittaker's equations).
//!
//! The normal form `z'' = r(x) z` of `y'' + p y' + q y = 0` is the same for all
//! the equations related by an exponential product. A change of variable `t =
//! phi(x)` turns `Z'' = R(t) Z` into `w'' = [phi'^2 R(phi) - {phi, x}/2] w`:
//! with `phi = sqrt(f)` in Bessel's equation and `phi = f` in Whittaker's
//!
//! ```text
//! r_B = (nu^2 - 1) f'^2/(4 f^2) - f'^2/(4 f) - {f, x}/2,
//! r_W = f'^2/4 - kappa f'^2/f + (mu^2 - 1/4) f'^2/f^2 - {f, x}/2.
//! ```
//!
//! **Finding** `f` (Debeerst, van Hoeij and Koepf for Bessel; van Hoeij and
//! Yuan for Whittaker): the poles of `f` are the irregular singular points of
//! `r`, and its polar parts there come from the Puiseux expansion of `sqrt(-r)`
//! (`sqrt(r)`), up to one unknown constant at a pole of even order (Bessel),
//! with `kappa` from the coefficient of `t^-1` (Whittaker). The other singular
//! points are zeros of `f` (exponent difference `k nu`, `2 k mu`) or critical
//! points (exponent difference `e`): the candidate values of `nu^2` (`4 mu^2`)
//! are finitely many, and for each of them and each choice of the kinds the
//! conditions on `f` are linear in the unknowns; the unknowns left (where zeros
//! are invisible: Airy's equation, `nu = 1/3`) are solved from the polynomial
//! equations of `r = r_B` (`r_W`) by `solve_system`. Every candidate is checked
//! by the exact identity: no answer is returned without it.
//!
//! **Gauge transformations** (Bessel): `z = sqrt(R) (A w + B w')`, `R, A, B`
//! rational, `w` a solution of the normal form of a pullback. The candidates
//! `(f, nu)` come from what the transformation keeps (the exponential parts,
//! the exponent differences modulo the integers) and the map from the rational
//! solutions of an operator of order four ([`projective_gauge`]), with an exact
//! check; only for rational numbers as coefficients. The scope and the choices
//! are those of the docstring of the Python module.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_integer_class};
use crate::core::mul::{div, neg};
use crate::error::{PolyError, PolyResult};
use crate::numbers::{numer, rat, rat_floor, Int, Rat};
use crate::polys::euclidtools::dup_qq_gcd;
use crate::solvers::kovacic::{failure, normal_form, replaced};
use crate::solvers::linear_ode::{factor_list, logarithmic_part, normal, sum, UPoly};
use crate::solvers::special::{sqrt_parameter, tidy, whittaker_second, without_constant};

type R = PolyResult<Basic>;

/// The most choices of the kinds of the regular singular points tried
/// (`_MAX_ASSIGNMENTS`).
const MAX_ASSIGNMENTS: usize = 400;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn mul(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
/// `a*b*c*...` multiplied from the left, as the Python operators do.
fn times(factors: &[Basic]) -> R {
    let mut result: Basic = factors.first().cloned().unwrap_or_else(Basic::one);
    for f in factors.iter().skip(1) {
        result = mul(&result, f)?;
    }
    Ok(result)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn powi(a: &Basic, k: i64) -> R {
    pow(a, &int(k))
}
fn sqrt(e: &Basic) -> R {
    pow(e, &Basic::half())
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn half_of(e: &Basic) -> R {
    div(e, &int(2))
}
fn number(p: i64, q: i64) -> Basic {
    Basic::from_rational(rat(p, q))
}
fn numer_denom(e: &Basic) -> PolyResult<(Basic, Basic)> {
    crate::core::expr::as_numer_denom(e)
}
fn minus_sign(e: &Basic) -> bool {
    crate::core::printing::could_extract_minus_sign(e)
}
fn dummy(name: &str) -> Basic {
    crate::core::symbol::Dummy::new(name, &[]).0
}
fn symbol_name(s: &Basic) -> String {
    match s.head() {
        Head::Symbol(d) | Head::Dummy(d, _) => d.name.clone(),
        _ => s.to_string(),
    }
}
/// What `except (*_FAILURES, ArithmeticError)` takes.
fn caught(e: &PolyError) -> bool {
    failure(e) || matches!(e, PolyError::Arithmetic(_))
}
/// `f()`, `None` where Python's `except (*_FAILURES, ArithmeticError)` takes
/// over.
fn guarded<T>(f: impl FnOnce() -> PolyResult<T>) -> PolyResult<Option<T>> {
    match f() {
        Ok(v) => Ok(Some(v)),
        Err(e) if caught(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The tuples of `itertools.product(range(n_1), range(n_2), ...)`.
struct Cartesian {
    sizes: Vec<usize>,
    next: Option<Vec<usize>>,
}

impl Cartesian {
    fn new(sizes: Vec<usize>) -> Cartesian {
        let next: Option<Vec<usize>> = if sizes.contains(&0) {
            None
        } else {
            Some(vec![0; sizes.len()])
        };
        Cartesian { sizes, next }
    }
}

impl Iterator for Cartesian {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        let current: Vec<usize> = self.next.take()?;
        let mut following: Vec<usize> = current.clone();
        for i in (0..following.len()).rev() {
            following[i] += 1;
            if following[i] < self.sizes[i] {
                self.next = Some(following);
                break;
            }
            following[i] = 0;
        }
        Some(current)
    }
}

// ---------------------------------------------------------------------------
// polynomials with normalised coefficients

fn normalised(terms: &BTreeMap<i64, Basic>, x: &Basic) -> PolyResult<UPoly> {
    let mut found: BTreeMap<i64, Basic> = BTreeMap::new();
    for (k, c) in terms {
        found.insert(*k, normal(c)?);
    }
    Ok(UPoly::new(found, x))
}

fn unit(x: &Basic) -> UPoly {
    UPoly::new(BTreeMap::from([(0, Basic::one())]), x)
}

/// The polynomial of `e` in `x` with its coefficients normalised;
/// `ValueError` when it is no polynomial (`_upoly`).
fn upoly(e: &Basic, x: &Basic) -> PolyResult<UPoly> {
    normalised(&UPoly::of(e, x)?.terms, x)
}

/// (`_times`).
fn poly_times(a: &UPoly, b: &UPoly) -> PolyResult<UPoly> {
    let mut product: BTreeMap<i64, Basic> = BTreeMap::new();
    for (i, u) in &a.terms {
        for (j, v) in &b.terms {
            let present: Basic = product.get(&(i + j)).cloned().unwrap_or_else(Basic::zero);
            product.insert(i + j, add(&[present, mul(u, v)?])?);
        }
    }
    normalised(&product, &a.x)
}

/// (`_power`).
fn poly_power(a: &UPoly, k: i64) -> PolyResult<UPoly> {
    let mut result: UPoly = unit(&a.x);
    for _ in 0..k {
        result = poly_times(&result, a)?;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// places of the projective line over the field of the coefficients

/// The roots of a monic irreducible polynomial `q` of `K[x]` (`K` the field of
/// the coefficients), or infinity (`q` is `None`). The elements of the residue
/// field `K[theta]/(q)` are expressions polynomial in `theta` of degree below
/// that of `q`, those of `K` themselves at infinity and when `q` is linear
/// (`theta` its root) (`_Place`).
#[derive(Clone, Debug)]
struct Place {
    q: Option<UPoly>,
    x: Basic,
    theta: Basic,
    degree: i64,
    root: Option<Basic>,
    modulus: Option<UPoly>,
}

impl Place {
    fn new(q: Option<UPoly>, x: &Basic) -> PolyResult<Place> {
        let theta: Basic = dummy("theta");
        let degree: i64 = q.as_ref().map_or(1, UPoly::degree);
        let root: Option<Basic> = match &q {
            Some(q) if q.degree() == 1 => Some(normal(&div(&neg(&q.coeff(0))?, &q.coeff(1))?)?),
            _ => None,
        };
        let modulus: Option<UPoly> = q
            .as_ref()
            .filter(|q| q.degree() > 1)
            .map(|q| UPoly::new(q.terms.clone(), &theta));
        Ok(Place {
            q,
            x: x.clone(),
            theta,
            degree,
            root,
            modulus,
        })
    }

    fn at_infinity(&self) -> bool {
        self.q.is_none()
    }

    fn reduce(&self, e: &Basic) -> R {
        match &self.modulus {
            None => normal(e),
            Some(modulus) => upoly(&expand(e)?, &self.theta)?.rem(modulus)?.as_expr(),
        }
    }

    fn mul(&self, a: &Basic, b: &Basic) -> R {
        self.reduce(&mul(a, b)?)
    }

    fn is_zero(&self, a: &Basic) -> PolyResult<bool> {
        Ok(self.reduce(a)? == Basic::zero())
    }

    /// `1/a` in the residue field, `None` for `0`.
    fn inverse(&self, a: &Basic) -> PolyResult<Option<Basic>> {
        let a: Basic = self.reduce(a)?;
        if a == Basic::zero() {
            return Ok(None);
        }
        let Some(modulus) = &self.modulus else {
            return Ok(Some(normal(&div(&Basic::one(), &a)?)?));
        };
        // the extended Euclidean algorithm: s*a = g modulo q
        let (mut r0, mut r1) = (modulus.clone(), upoly(&a, &self.theta)?);
        let (mut s0, mut s1) = (UPoly::new(BTreeMap::new(), &self.theta), unit(&self.theta));
        while !r1.is_zero() {
            let (quotient, remainder) = r0.div(&r1)?;
            r0 = std::mem::replace(&mut r1, remainder);
            let s2: UPoly = s0.sub_poly(&poly_times(&quotient, &s1)?)?;
            s0 = std::mem::replace(&mut s1, s2);
        }
        if r0.degree() != 0 {
            return Ok(None);
        }
        Ok(Some(self.reduce(&div(&s0.as_expr()?, &r0.lc())?)?))
    }

    /// `p(theta)`.
    fn value(&self, p: &UPoly) -> R {
        match &self.root {
            Some(root) => normal(&replaced(&p.as_expr()?, &[(self.x.clone(), root.clone())])?),
            None => self.reduce(&replaced(&p.as_expr()?, &[(self.x.clone(), self.theta.clone())])?),
        }
    }

    /// The coefficients of `p(theta + t)` from `t**0`.
    fn taylor(&self, p: &UPoly, count: i64) -> PolyResult<Vec<Basic>> {
        let mut found: Vec<Basic> = Vec::new();
        let mut derivative: UPoly = p.clone();
        let mut factorial: Int = Int::ONE;
        for k in 0..count {
            if k > 0 {
                factorial *= Int::from(k);
                derivative = derivative.diff()?;
            }
            let value: Basic = self.value(&derivative)?;
            found.push(self.reduce(&div(&value, &Basic::integer(factorial.clone()))?)?);
        }
        Ok(found)
    }

    /// An element of the residue field as a polynomial in `x`.
    fn as_function(&self, e: &Basic) -> R {
        if self.modulus.is_some() {
            replaced(e, &[(self.theta.clone(), self.x.clone())])
        } else {
            Ok(e.clone())
        }
    }

    /// `sum a_e t**e` over the exponents `e < 0`, `t` the local parameter
    /// (`x - theta`, or `1/x` at infinity), summed over the conjugate points:
    /// `sum_theta a(theta)/(x - theta)**j` is the `(j - 1)`-th derivative of
    /// `R/q` times `(-1)**(j - 1)/(j - 1)!`, `R = a q' mod q` (Lagrange).
    fn polar_sum(&self, coefficients: &BTreeMap<i64, Basic>) -> R {
        let x: &Basic = &self.x;
        let mut terms: Vec<Basic> = Vec::new();
        for (e, a) in coefficients {
            if *e >= 0 || *a == Basic::zero() {
                continue;
            }
            let j: i64 = -e;
            let term: Basic = match (&self.q, &self.root) {
                (None, _) => mul(a, &powi(x, j)?)?,
                (Some(_), Some(root)) => div(a, &powi(&sub(x, root)?, j)?)?,
                (Some(q), None) => {
                    let numerator: Basic = expand(&mul(&self.as_function(a)?, &q.diff()?.as_expr()?)?)?;
                    let mut partial: Basic = div(&upoly(&numerator, x)?.rem(q)?.as_expr()?, &q.as_expr()?)?;
                    if j > 1 {
                        partial = crate::core::function::diff(&partial, &[(x.clone(), (j - 1) as u64)])?;
                        partial = div(&mul(&partial, &powi(&int(-1), j - 1)?)?, &factorial(j - 1))?;
                    }
                    partial
                }
            };
            terms.push(term);
        }
        sum(&terms)
    }
}

fn factorial(n: i64) -> Basic {
    Basic::integer((2..=n).fold(Int::ONE, |f, k| f * Int::from(k)))
}

/// The valuation and the first `count` coefficients of `num/den` times
/// `t**shift` at the place, `t` its local parameter (`_laurent`).
fn laurent(num: &UPoly, den: &UPoly, place: &Place, shift: i64, count: i64) -> PolyResult<Option<(i64, Vec<Basic>)>> {
    if num.is_zero() {
        return Ok(None);
    }
    let (a, b, valuation): (Vec<Basic>, Vec<Basic>, i64) = if place.at_infinity() {
        (num.all_coeffs(), den.all_coeffs(), den.degree() - num.degree())
    } else {
        let a: Vec<Basic> = place.taylor(num, num.degree() + 1)?;
        let b: Vec<Basic> = place.taylor(den, den.degree() + 1)?;
        let first = |v: &[Basic]| v.iter().position(|c| *c != Basic::zero());
        let (Some(va), Some(vb)) = (first(&a), first(&b)) else {
            return Ok(None);
        };
        (a[va..].to_vec(), b[vb..].to_vec(), va as i64 - vb as i64)
    };
    let Some(inverse) = place.inverse(&b[0])? else {
        return Ok(None);
    };
    let mut found: Vec<Basic> = Vec::new();
    for k in 0..count.max(0) as usize {
        let mut value: Basic = a.get(k).cloned().unwrap_or_else(Basic::zero);
        for i in 1..=k.min(b.len() - 1) {
            value = sub(&value, &place.mul(&b[i], &found[k - i])?)?;
        }
        found.push(place.mul(&value, &inverse)?);
    }
    Ok(Some((valuation + shift, found)))
}

/// The coefficients of `(1 + u)**(1/2)`, `u = sum u_j t**j` with `u_0 = 0`
/// (`_sqrt_series`).
fn sqrt_series(u: &[Basic], place: &Place) -> PolyResult<Vec<Basic>> {
    let mut sigma: Vec<Basic> = vec![Basic::one()];
    for j in 1..u.len() {
        let mut value: Basic = u[j].clone();
        for i in 1..j {
            value = sub(&value, &place.mul(&sigma[i], &sigma[j - i])?)?;
        }
        sigma.push(place.reduce(&half_of(&value)?)?);
    }
    Ok(sigma)
}

/// `sqrt_series` of `(rho_0 + rho_1 t + ...)/rho_0`, `inverse = 1/rho_0`, up
/// to `t**(length - 1)`.
fn sqrt_of_expansion(rho: &[Basic], inverse: &Basic, length: usize, place: &Place) -> PolyResult<Vec<Basic>> {
    let mut u: Vec<Basic> = vec![Basic::zero()];
    for value in rho.iter().take(length).skip(1) {
        u.push(place.mul(value, inverse)?);
    }
    sqrt_series(&u, place)
}

// ---------------------------------------------------------------------------
// the singular points of the normal form

/// A singular point of `r`: its place, the order of the pole of `r` there (in
/// the local parameter, the normal form transformed at infinity), and for a
/// regular one the coefficient `A` of `t**-2` (in `K`, `None` when it is not
/// the same at the conjugate points) and the residue of a simple pole (in the
/// residue field) (`_Singular`).
#[derive(Clone, Debug)]
struct Singular {
    place: Place,
    order: i64,
    a: Option<Basic>,
    residue: Option<Basic>,
}

impl Singular {
    /// Whether the point is irregular (a pole of order at least 3).
    fn is_irregular(&self) -> bool {
        self.order >= 3
    }
}

/// The normal form `r = num/den` and its singular points (`_Invariant`).
#[derive(Clone, Debug)]
struct Invariant {
    r: Basic,
    x: Basic,
    num: UPoly,
    den: UPoly,
    irregular: Vec<Singular>,
    regular: Vec<Singular>,
    valid: bool,
}

impl Invariant {
    fn new(r: &Basic, x: &Basic) -> PolyResult<Invariant> {
        let r: Basic = normal(r)?;
        let (num, den) = numer_denom(&r)?;
        let mut found = Invariant {
            r,
            x: x.clone(),
            num: upoly(&num, x)?,
            den: upoly(&den, x)?,
            irregular: Vec::new(),
            regular: Vec::new(),
            valid: true,
        };
        if found.num.is_zero() {
            found.valid = false;
            return Ok(found);
        }
        for (factor, multiplicity) in factor_list(&found.den.as_expr()?, x)? {
            let q: UPoly = match upoly(&factor, x) {
                Ok(q) => q,
                Err(PolyError::Value(_)) => {
                    found.valid = false;
                    return Ok(found);
                }
                Err(e) => return Err(e),
            };
            if q.degree() < 1 {
                continue;
            }
            found.finite(q.monic()?, multiplicity)?;
        }
        let order: i64 = found.den.degree() - found.num.degree(); // r ~ x**-order
        let place: Place = Place::new(None, x)?;
        let ratio: Basic = normal(&div(&found.num.lc(), &found.den.lc())?)?;
        if order <= 1 {
            found.irregular.push(Singular {
                place,
                order: 4 - order,
                a: None,
                residue: None,
            });
        } else if order == 2 {
            found.regular.push(Singular {
                place,
                order: 2,
                a: Some(ratio),
                residue: None,
            });
        } else if order == 3 {
            found.regular.push(Singular {
                place,
                order: 1,
                a: Some(Basic::zero()),
                residue: Some(ratio),
            });
        }
        Ok(found)
    }

    /// (`_finite`).
    fn finite(&mut self, q: UPoly, multiplicity: i64) -> PolyResult<()> {
        let place: Place = Place::new(Some(q.clone()), &self.x)?;
        if multiplicity >= 3 {
            self.irregular.push(Singular {
                place,
                order: multiplicity,
                a: None,
                residue: None,
            });
            return Ok(());
        }
        let (cofactor, remainder) = self.den.div(&poly_power(&q, multiplicity)?)?;
        if !remainder.is_zero() {
            self.valid = false;
            return Ok(());
        }
        let derivative: Basic = place.value(&q.diff()?)?;
        let factor: Basic = if multiplicity == 1 {
            derivative
        } else {
            place.mul(&derivative, &derivative)?
        };
        let scale: Basic = place.mul(&place.value(&cofactor)?, &factor)?;
        let Some(inverse) = place.inverse(&scale)? else {
            self.valid = false;
            return Ok(());
        };
        let value: Basic = place.mul(&place.value(&self.num)?, &inverse)?;
        self.regular.push(if multiplicity == 2 {
            Singular {
                a: Some(value).filter(|v| !v.has(&place.theta)),
                place,
                order: 2,
                residue: None,
            }
        } else {
            Singular {
                place,
                order: 1,
                a: Some(Basic::zero()),
                residue: Some(value),
            }
        });
        Ok(())
    }

    /// The first `count` coefficients of `r` at an irregular point, from
    /// `t**-order` (`r(1/t)/t**4` at infinity).
    fn expansion(&self, singular: &Singular, count: i64) -> PolyResult<Option<Vec<Basic>>> {
        let place: &Place = &singular.place;
        let shift: i64 = if place.at_infinity() { -4 } else { 0 };
        Ok(laurent(&self.num, &self.den, place, shift, count)?
            .filter(|(valuation, _)| *valuation == -singular.order)
            .map(|(_, coefficients)| coefficients))
    }
}

// ---------------------------------------------------------------------------
// the function f: polar parts, unknowns and conditions

/// `f = num/den`, `num` linear in the unknowns (`_Ansatz`).
struct Ansatz {
    f: Basic,
    den: UPoly,
    num: UPoly,
    unknowns: Vec<Basic>,
    x: Basic,
}

impl Ansatz {
    fn new(f: Basic, den: UPoly, unknowns: Vec<Basic>, x: &Basic) -> PolyResult<Ansatz> {
        let num: UPoly = upoly(&normal(&mul(&f, &den.as_expr()?)?)?, x)?;
        Ok(Ansatz {
            f,
            den,
            num,
            unknowns,
            x: x.clone(),
        })
    }
}

/// The general element of the residue field of `place` with new unknowns of
/// the name `name`, which are added to `unknowns`.
fn unknown_element(place: &Place, name: &str, unknowns: &mut Vec<Basic>) -> R {
    let new: Vec<Basic> = (0..place.degree).map(|_| dummy(name)).collect();
    unknowns.extend(new.iter().cloned());
    if place.modulus.is_none() {
        return Ok(new[0].clone());
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (i, u) in new.iter().enumerate() {
        terms.push(mul(u, &powi(&place.theta, i as i64)?)?);
    }
    add(&terms)
}

/// The coefficients of a polar part, by exponent.
type Polar = BTreeMap<i64, Basic>;

/// The polar part of `f` at an irregular point of `r_B`: the coefficients of
/// `t**e`, and for an even order `m` those of the unknown constant term of
/// `sqrt(f)/sqrt(c)` (`c` the leading coefficient of `-r`); `None` when
/// `sqrt(-r)` has a `t**-1` term (`_bessel_polar`).
fn bessel_polar(invariant: &Invariant, singular: &Singular) -> PolyResult<Option<(Polar, Polar)>> {
    let place: &Place = &singular.place;
    let m: i64 = singular.order - 2;
    let Some(found) = invariant.expansion(singular, m)? else {
        return Ok(None);
    };
    let rho: Vec<Basic> = found
        .iter()
        .map(|v| place.reduce(&neg(v)?))
        .collect::<PolyResult<_>>()?;
    let c: Basic = rho[0].clone();
    let Some(inverse) = place.inverse(&c)? else {
        return Ok(None);
    };
    let sigma: Vec<Basic> = sqrt_of_expansion(&rho, &inverse, m as usize, place)?;
    if m % 2 == 0 && !place.is_zero(&sigma[(m / 2) as usize])? {
        return Ok(None);
    }
    // sqrt(f)/sqrt(c) = sum a_j t**(j - m/2) + (unknown) + O(t**(m/2))
    let mut a: BTreeMap<i64, Basic> = BTreeMap::new();
    for j in 0..m {
        if 2 * j != m {
            let doubled: Basic = mul(&int(2), &sigma[j as usize])?;
            a.insert(j, place.reduce(&div(&doubled, &int(2 * j - m))?)?);
        }
    }
    let mut polar: Polar = BTreeMap::new();
    for s in 0..m {
        let mut total: Vec<Basic> = Vec::new();
        for i in 0..=s {
            if let (Some(u), Some(v)) = (a.get(&i), a.get(&(s - i))) {
                total.push(place.mul(u, v)?);
            }
        }
        let value: Basic = if total.is_empty() {
            Basic::zero()
        } else {
            place.mul(&c, &add(&total)?)?
        };
        polar.insert(s - m, value);
    }
    let mut unknown: Polar = BTreeMap::new();
    if m % 2 == 0 {
        for j in 0..m / 2 {
            unknown.insert(j - m / 2, place.mul(&mul(&int(2), &c)?, &a[&j])?);
        }
    }
    Ok(Some((polar, unknown)))
}

/// `f` with the polar parts of `r_B` at the irregular points
/// (`_bessel_ansatz`).
fn bessel_ansatz(invariant: &Invariant) -> PolyResult<Option<Ansatz>> {
    let x: &Basic = &invariant.x;
    if invariant.irregular.is_empty() {
        return Ok(None);
    }
    let mut parts: Vec<Basic> = Vec::new();
    let mut unknowns: Vec<Basic> = Vec::new();
    let mut den: UPoly = unit(x);
    for singular in &invariant.irregular {
        let place: &Place = &singular.place;
        let Some((polar, unknown)) = bessel_polar(invariant, singular)? else {
            return Ok(None);
        };
        parts.push(place.polar_sum(&polar)?);
        if !unknown.is_empty() {
            let h: Basic = unknown_element(place, "h", &mut unknowns)?;
            let mut scaled: Polar = BTreeMap::new();
            for (e, v) in &unknown {
                scaled.insert(*e, place.mul(&h, v)?);
            }
            parts.push(place.polar_sum(&scaled)?);
        }
        if let Some(q) = &place.q {
            den = poly_times(&den, &poly_power(q, singular.order - 2)?)?;
        }
    }
    let c0: Basic = dummy("c0");
    unknowns.push(c0.clone());
    parts.push(c0);
    Ok(Some(Ansatz::new(add(&parts)?, den, unknowns, x)?))
}

/// The polar part of `f` at an irregular point of `r_W` (one sign of the
/// square root) and `kappa` (`_whittaker_polar`).
fn whittaker_polar(invariant: &Invariant, singular: &Singular) -> PolyResult<Option<(Polar, Basic)>> {
    let place: &Place = &singular.place;
    let n: i64 = singular.order;
    if n % 2 != 0 || n < 4 || place.modulus.is_some() {
        return Ok(None);
    }
    let m: i64 = (n - 2) / 2;
    let Some(found) = invariant.expansion(singular, m + 1)? else {
        return Ok(None);
    };
    let w: Basic = sqrt_parameter(&found[0])?;
    let Some(inverse) = place.inverse(&found[0])? else {
        return Ok(None);
    };
    let sigma: Vec<Basic> = sqrt_of_expansion(&found, &inverse, m as usize + 1, place)?;
    let mut polar: Polar = BTreeMap::new();
    for j in 0..m {
        let numerator: Basic = times(&[int(2), w.clone(), sigma[j as usize].clone()])?;
        polar.insert(j - m, normal(&div(&numerator, &int(j - m))?)?);
    }
    let kappa: Basic = normal(&div(&mul(&w, &sigma[m as usize])?, &int(m))?)?;
    Ok(Some((polar, kappa)))
}

// ---------------------------------------------------------------------------
// linear conditions

/// (`_coefficient_equations`).
fn coefficient_equations(p: &UPoly) -> Vec<Basic> {
    p.terms.values().filter(|c| **c != Basic::zero()).cloned().collect()
}

/// `f` vanishes to the order `k` at the point (`_zero_conditions`).
fn zero_conditions(ansatz: &Ansatz, singular: &Singular, k: i64) -> PolyResult<Vec<Basic>> {
    match &singular.place.q {
        None => {
            let bound: i64 = ansatz.den.degree() - k;
            Ok(ansatz
                .num
                .terms
                .iter()
                .filter(|(e, _)| **e > bound)
                .map(|(_, c)| c.clone())
                .collect())
        }
        Some(q) => Ok(coefficient_equations(&ansatz.num.rem(&poly_power(q, k)?)?)),
    }
}

/// The numerator `N' D - N D'` of `f'` (`_derivative_numerator`).
fn derivative_numerator(ansatz: &Ansatz) -> PolyResult<UPoly> {
    let (n, d) = (&ansatz.num, &ansatz.den);
    let first: Basic = mul(&n.diff()?.as_expr()?, &d.as_expr()?)?;
    let second: Basic = mul(&n.as_expr()?, &d.diff()?.as_expr()?)?;
    upoly(&expand(&sub(&first, &second)?)?, &ansatz.x)
}

/// `f - f(s)` vanishes to the order `e` at the point
/// (`_critical_conditions`).
fn critical_conditions(ansatz: &Ansatz, singular: &Singular, e: i64) -> PolyResult<Vec<Basic>> {
    let d: &UPoly = &ansatz.den;
    match &singular.place.q {
        None => {
            let top: i64 = d.degree();
            let shifted: UPoly = d.scaled(&ansatz.num.coeff(top))?;
            let difference: UPoly = ansatz.num.scaled(&d.lc())?.sub_poly(&shifted)?;
            Ok(difference
                .terms
                .iter()
                .filter(|(j, _)| **j > top - e)
                .map(|(_, c)| c.clone())
                .collect())
        }
        Some(q) => Ok(coefficient_equations(
            &derivative_numerator(ansatz)?.rem(&poly_power(q, e - 1)?)?,
        )),
    }
}

/// `f'` is `slope` at a simple zero of `f` (`slope` in the residue field; at
/// infinity the derivative in `t = 1/x`) (`_slope_conditions`).
fn slope_conditions(ansatz: &Ansatz, singular: &Singular, slope: &Basic) -> PolyResult<Vec<Basic>> {
    let place: &Place = &singular.place;
    let d: &UPoly = &ansatz.den;
    let Some(q) = &place.q else {
        let at: Basic = ansatz.num.coeff(d.degree() - 1);
        return Ok(vec![normal(&sub(&at, &mul(slope, &d.lc())?)?)?]);
    };
    // f' = N'/D modulo q where q divides N
    let wanted: Basic = mul(&place.as_function(slope)?, &d.as_expr()?)?;
    let target: UPoly = upoly(&expand(&sub(&ansatz.num.diff()?.as_expr()?, &wanted)?)?, &ansatz.x)?;
    Ok(coefficient_equations(&target.rem(q)?))
}

/// A solution of linear equations in the unknowns, the pivots written with the
/// free unknowns; `None` when there is none (`_linear_solution`).
fn linear_solution(equations: &[Basic], unknowns: &[Basic]) -> PolyResult<Option<Vec<(Basic, Basic)>>> {
    let zero: Vec<(Basic, Basic)> = unknowns.iter().map(|u| (u.clone(), Basic::zero())).collect();
    let mut rows: Vec<Vec<Basic>> = Vec::new();
    for equation in equations {
        let e: Basic = expand(equation)?;
        if e == Basic::zero() {
            continue;
        }
        let constant: Basic = normal(&replaced(&e, &zero)?)?;
        let mut row: Vec<Basic> = Vec::new();
        for u in unknowns {
            row.push(normal(&diff(&e, u)?)?);
        }
        row.push(constant);
        for v in &row {
            let symbols: BTreeSet<Basic> = v.free_symbols();
            if unknowns.iter().any(|u| symbols.contains(u)) {
                return Ok(None);
            }
        }
        rows.push(row);
    }
    let mut pivots: Vec<usize> = Vec::new();
    let mut rank: usize = 0;
    for column in 0..unknowns.len() {
        let Some(found) = (rank..rows.len()).find(|i| rows[*i][column] != Basic::zero()) else {
            continue;
        };
        rows.swap(rank, found);
        let lead: Basic = rows[rank][column].clone();
        let pivot: Vec<Basic> = rows[rank]
            .iter()
            .map(|v| normal(&div(v, &lead)?))
            .collect::<PolyResult<_>>()?;
        for (i, row) in rows.iter_mut().enumerate() {
            if i != rank && row[column] != Basic::zero() {
                let factor: Basic = row[column].clone();
                for (a, b) in row.iter_mut().zip(&pivot) {
                    *a = normal(&sub(a, &mul(&factor, b)?)?)?;
                }
            }
        }
        rows[rank] = pivot;
        pivots.push(column);
        rank += 1;
    }
    let last: usize = unknowns.len();
    if rows[rank..].iter().any(|row| row[last] != Basic::zero()) {
        return Ok(None);
    }
    let mut solution: Vec<(Basic, Basic)> = Vec::new();
    for (row, column) in rows.iter().zip(&pivots) {
        let mut value: Basic = neg(&row[last])?;
        for (j, u) in unknowns.iter().enumerate() {
            if !pivots.contains(&j) && row[j] != Basic::zero() {
                value = sub(&value, &mul(&row[j], u)?)?;
            }
        }
        solution.push((unknowns[*column].clone(), normal(&value)?));
    }
    Ok(Some(solution))
}

// ---------------------------------------------------------------------------
// the search

/// The kind of a regular singular point: a zero of `f` of order `k` or a
/// critical point of order `e` (`_Kind`).
#[derive(Clone, Debug)]
struct Kind {
    /// the index of the point among the regular singular points
    index: usize,
    zero: bool,
    order: i64,
}

/// `k > 0` with `k**2 = value` (`_positive_integer_root`).
fn positive_integer_root(value: &Basic) -> Option<i64> {
    if !is_integer_class(value) {
        return None;
    }
    let n: Int = numer(value.as_rational()?);
    if n <= Int::ZERO {
        return None;
    }
    let root: Int = crate::numbers::isqrt(&n);
    if &root * &root != n {
        return None;
    }
    i64::try_from(&root).ok()
}

/// The candidate values of `lambda**2` (`nu**2`, `4 mu**2`) with the kinds of
/// the regular singular points: a zero of order `k` has the exponent
/// difference `k lambda`, a critical point of order `e` the difference `e`;
/// the zeros not seen are of the order `k` with `k lambda = 1`
/// (`_assignments`).
fn assignments(regular: &[Singular], total: i64) -> PolyResult<Vec<(Basic, Vec<Kind>)>> {
    let mut deltas: Vec<Basic> = Vec::new();
    for s in regular {
        let Some(a) = &s.a else {
            return Ok(Vec::new());
        };
        deltas.push(normal(&add(&[int(1), mul(&int(4), a)?])?)?);
    }
    let mut candidates: Vec<Basic> = Vec::new();
    let consider = |value: &Basic, candidates: &mut Vec<Basic>| -> PolyResult<()> {
        let value: Basic = normal(value)?;
        for v in candidates.iter() {
            if normal(&sub(&value, v)?)? == Basic::zero() {
                return Ok(());
            }
        }
        candidates.push(value);
        Ok(())
    };
    for (s, d) in regular.iter().zip(&deltas) {
        if s.order == 1 {
            consider(&Basic::one(), &mut candidates)?;
            continue;
        }
        for k in 1..=total / s.place.degree {
            consider(&div(d, &int(k * k))?, &mut candidates)?;
        }
    }
    for k in 2..=total {
        consider(&number(1, k * k), &mut candidates)?;
    }
    let mut found: Vec<(Basic, Vec<Kind>)> = Vec::new();
    'candidates: for lam2 in &candidates {
        let mut options: Vec<Vec<Kind>> = Vec::new();
        for (index, (s, d)) in regular.iter().zip(&deltas).enumerate() {
            let mut kinds: Vec<Kind> = Vec::new();
            let zero = |order: i64| Kind {
                index,
                zero: true,
                order,
            };
            let degree: i64 = s.place.degree;
            if s.order == 1 {
                if normal(&sub(lam2, &int(1))?)? == Basic::zero() {
                    kinds.push(zero(1));
                }
            } else {
                if *lam2 == Basic::zero() {
                    if *d == Basic::zero() {
                        kinds.extend((1..=total / degree).map(zero));
                    }
                } else if let Some(k) = positive_integer_root(&normal(&div(d, lam2)?)?) {
                    if k.saturating_mul(degree) <= total {
                        kinds.push(zero(k));
                    }
                }
                if let Some(e) = positive_integer_root(d).filter(|e| *e >= 2) {
                    kinds.push(Kind {
                        index,
                        zero: false,
                        order: e,
                    });
                }
            }
            if kinds.is_empty() {
                continue 'candidates;
            }
            options.push(kinds);
        }
        let inverse_order: Option<i64> = if *lam2 == Basic::zero() {
            None
        } else {
            positive_integer_root(&normal(&div(&int(1), lam2)?)?).filter(|root| *root >= 2)
        };
        for choice in Cartesian::new(options.iter().map(Vec::len).collect()) {
            let kinds: Vec<Kind> = choice.iter().zip(&options).map(|(i, o)| o[*i].clone()).collect();
            let visible: i64 = kinds
                .iter()
                .filter(|kind| kind.zero)
                .map(|kind| kind.order * regular[kind.index].place.degree)
                .sum();
            if visible > total {
                continue;
            }
            let left: i64 = total - visible;
            if left != 0 && inverse_order.map_or(true, |k| left % k != 0) {
                continue;
            }
            found.push((lam2.clone(), kinds));
            if found.len() >= MAX_ASSIGNMENTS {
                return Ok(found);
            }
        }
    }
    Ok(found)
}

/// The linear conditions of the kinds; `slope` is the factor of the residue
/// giving `f'` at a simple pole of `r` (`-4` for Bessel, `-1/kappa` for
/// Whittaker) (`_conditions`).
fn conditions(ansatz: &Ansatz, regular: &[Singular], kinds: &[Kind], slope: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut equations: Vec<Basic> = Vec::new();
    for kind in kinds {
        let s: &Singular = &regular[kind.index];
        if kind.zero {
            equations.extend(zero_conditions(ansatz, s, kind.order)?);
            if s.order == 1 {
                let Some(residue) = &s.residue else {
                    return Ok(None);
                };
                equations.extend(slope_conditions(ansatz, s, &s.place.reduce(&mul(slope, residue)?)?)?);
            }
        } else {
            equations.extend(critical_conditions(ansatz, s, kind.order)?);
        }
    }
    Ok(Some(equations))
}

/// `f'**2` and `(2 f' f''' - 3 f''**2)/(4 f'**2) = {f, x}/2`
/// (`_schwarzian_terms`).
fn schwarzian_terms(f: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    let f1: Basic = diff(f, x)?;
    let f2: Basic = diff(&f1, x)?;
    let f3: Basic = diff(&f2, x)?;
    let square: Basic = powi(&f1, 2)?;
    let numerator: Basic = sub(&times(&[int(2), f1, f3])?, &mul(&int(3), &powi(&f2, 2)?)?)?;
    let half: Basic = div(&numerator, &mul(&int(4), &square)?)?;
    Ok((square, half))
}

/// The normal form of the equation of `J_nu(sqrt(f))`: `(nu**2 - 1) f'**2/(4
/// f**2) - f'**2/(4 f) - {f, x}/2` (`bessel_invariant`).
pub fn bessel_invariant(f: &Basic, nu2: &Basic, x: &Basic) -> R {
    let (square, schwarzian) = schwarzian_terms(f, x)?;
    let first: Basic = div(&mul(&sub(nu2, &int(1))?, &square)?, &mul(&int(4), &powi(f, 2)?)?)?;
    let second: Basic = div(&square, &mul(&int(4), f)?)?;
    normal(&sub(&sub(&first, &second)?, &schwarzian)?)
}

/// The normal form of the equation of `M_{kappa, mu}(f)`: `f'**2/4 - kappa
/// f'**2/f + (mu**2 - 1/4) f'**2/f**2 - {f, x}/2` (`whittaker_invariant`).
pub fn whittaker_invariant(f: &Basic, kappa: &Basic, mu2: &Basic, x: &Basic) -> R {
    let (square, schwarzian) = schwarzian_terms(f, x)?;
    let second: Basic = div(&mul(kappa, &square)?, f)?;
    let third: Basic = div(&mul(&sub(mu2, &number(1, 4))?, &square)?, &powi(f, 2)?)?;
    let total: Basic = add(&[sub(&div(&square, &int(4))?, &second)?, third])?;
    normal(&sub(&total, &schwarzian)?)
}

/// `f` to the difference between its invariant and `r` (`_Residual`).
type Residual<'a> = &'a dyn Fn(&Basic) -> R;

/// The functions `f` of the ansatz meeting the linear equations and whose
/// invariant is `r` (the unknowns left solved from the coefficients of the
/// numerator of `residual(f)`) (`_completed`).
fn completed(ansatz: &Ansatz, equations: &[Basic], residual: Residual<'_>, x: &Basic) -> PolyResult<Vec<Basic>> {
    let Some(solution) = linear_solution(equations, &ansatz.unknowns)? else {
        return Ok(Vec::new());
    };
    let f: Basic = if solution.is_empty() {
        ansatz.f.clone()
    } else {
        normal(&replaced(&ansatz.f, &solution)?)?
    };
    let symbols: BTreeSet<Basic> = f.free_symbols();
    let mut free: Vec<Basic> = ansatz
        .unknowns
        .iter()
        .filter(|u| symbols.contains(u))
        .cloned()
        .collect();
    free.sort_by_key(symbol_name);
    if free.is_empty() {
        return Ok(vec![f]);
    }
    let system: Option<Vec<Basic>> = guarded(|| {
        let numerator: Basic = numer_denom(&normal(&residual(&f)?)?)?.0;
        Ok(coefficient_equations(&upoly(&numerator, x)?))
    })?;
    let Some(system) = system else {
        return Ok(Vec::new());
    };
    if system.is_empty() {
        return Ok(vec![f]);
    }
    let solved = crate::timeout::attempt_within(crate::settings::settings().timeout, || {
        crate::solvers::solvers::solve_system(&system, &free)
    })?
    .flatten();
    let mut candidates: Vec<Basic> = Vec::new();
    for values in solved.unwrap_or_default() {
        // a family (the zeros of f unseen and free): one member, the
        // unknowns left free taken 0
        let unset: Vec<(Basic, Basic)> = free
            .iter()
            .filter(|u| !values.iter().any(|(v, _)| v == *u))
            .map(|u| (u.clone(), Basic::zero()))
            .collect();
        let mut rule: Vec<(Basic, Basic)> = unset.clone();
        for (u, v) in &values {
            let value: Basic = if unset.is_empty() {
                v.clone()
            } else {
                replaced(v, &unset)?
            };
            rule.push((u.clone(), value));
        }
        candidates.push(normal(&replaced(&f, &rule)?)?);
    }
    Ok(candidates)
}

/// Whether the invariant of `f` is exactly `r` (`_checked`).
fn checked(f: &Basic, residual: Residual<'_>) -> PolyResult<bool> {
    Ok(guarded(|| normal(&residual(f)?))? == Some(Basic::zero()))
}

/// A rational `f` and `nu**2` such that the normal form of the equation is
/// that of `J_nu(sqrt(f))` (`BesselPullback`).
#[derive(Clone, Debug, PartialEq)]
pub struct BesselPullback {
    pub f: Basic,
    pub nu2: Basic,
}

/// A rational `f`, `kappa` and `mu**2` such that the normal form of the
/// equation is that of `M_{kappa, mu}(f)` (`WhittakerPullback`).
#[derive(Clone, Debug, PartialEq)]
pub struct WhittakerPullback {
    pub f: Basic,
    pub kappa: Basic,
    pub mu2: Basic,
}

/// A rational `f` and `nu**2` with `r` the normal form of the equation of
/// `J_nu(sqrt(f))` (see the module), or `None` (`bessel_pullback`).
pub fn bessel_pullback(r: &Basic, x: &Basic) -> PolyResult<Option<BesselPullback>> {
    let invariant: Invariant = Invariant::new(r, x)?;
    if !invariant.valid {
        return Ok(None);
    }
    let Some(ansatz) = bessel_ansatz(&invariant)? else {
        return Ok(None);
    };
    let total: i64 = invariant.irregular.iter().map(|s| (s.order - 2) * s.place.degree).sum();
    for (nu2, kinds) in assignments(&invariant.regular, total)? {
        let Some(equations) = conditions(&ansatz, &invariant.regular, &kinds, &int(-4))? else {
            continue;
        };
        let residual = |f: &Basic| sub(&bessel_invariant(f, &nu2, x)?, &invariant.r);
        for f in completed(&ansatz, &equations, &residual, x)? {
            if f.has(x) && checked(&f, &residual)? {
                return Ok(Some(BesselPullback { f, nu2 }));
            }
        }
    }
    Ok(None)
}

/// A rational `f`, `kappa` and `mu**2` with `r` the normal form of the equation
/// of `M_{kappa, mu}(f)` (see the module), or `None`; `kappa = 0` is left to
/// [`bessel_pullback`] (`whittaker_pullback`).
pub fn whittaker_pullback(r: &Basic, x: &Basic) -> PolyResult<Option<WhittakerPullback>> {
    let invariant: Invariant = Invariant::new(r, x)?;
    if !invariant.valid || invariant.irregular.is_empty() {
        return Ok(None);
    }
    let mut polars: Vec<(Polar, Basic, &Place)> = Vec::new();
    for singular in &invariant.irregular {
        let Some((polar, kappa)) = whittaker_polar(&invariant, singular)? else {
            return Ok(None);
        };
        polars.push((polar, kappa, &singular.place));
    }
    let total: i64 = invariant
        .irregular
        .iter()
        .map(|s| (s.order - 2) / 2 * s.place.degree)
        .sum();
    let mut den: UPoly = unit(x);
    for singular in &invariant.irregular {
        if let Some(q) = &singular.place.q {
            den = poly_times(&den, &poly_power(q, (singular.order - 2) / 2)?)?;
        }
    }
    let c0: Basic = dummy("c0");
    let mut sizes: Vec<usize> = vec![2; polars.len()];
    sizes[0] = 1;
    'signs: for choice in Cartesian::new(sizes) {
        let signs: Vec<Basic> = choice.iter().map(|i| int(if *i == 0 { 1 } else { -1 })).collect();
        let kappa: Basic = normal(&mul(&signs[0], &polars[0].1)?)?;
        for (sign, (_, k, _)) in signs.iter().zip(&polars) {
            if normal(&sub(&mul(sign, k)?, &kappa)?)? != Basic::zero() {
                continue 'signs;
            }
        }
        if kappa == Basic::zero() {
            continue;
        }
        let mut parts: Vec<Basic> = Vec::new();
        for (sign, (polar, _, place)) in signs.iter().zip(&polars) {
            let mut signed: Polar = BTreeMap::new();
            for (e, v) in polar {
                signed.insert(*e, mul(sign, v)?);
            }
            parts.push(place.polar_sum(&signed)?);
        }
        parts.push(c0.clone());
        let ansatz: Ansatz = Ansatz::new(add(&parts)?, den.clone(), vec![c0.clone()], x)?;
        let slope: Basic = normal(&div(&int(-1), &kappa)?)?;
        for (lam2, kinds) in assignments(&invariant.regular, total)? {
            let Some(equations) = conditions(&ansatz, &invariant.regular, &kinds, &slope)? else {
                continue;
            };
            let mu2: Basic = normal(&div(&lam2, &int(4))?)?;
            let residual = |f: &Basic| sub(&whittaker_invariant(f, &kappa, &mu2, x)?, &invariant.r);
            for f in completed(&ansatz, &equations, &residual, x)? {
                if !f.has(x) || !checked(&f, &residual)? {
                    continue;
                }
                if negative(&f, x)? {
                    // M_{kappa, mu}(f) and M_{-kappa, mu}(-f) are proportional (DLMF 13.14.10)
                    return Ok(Some(WhittakerPullback {
                        f: normal(&neg(&f)?)?,
                        kappa: neg(&kappa)?,
                        mu2,
                    }));
                }
                return Ok(Some(WhittakerPullback { f, kappa, mu2 }));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// gauge transformations

/// Whether the solutions of `z'' = r z` have a logarithm at a regular singular
/// point with the integer exponent difference `delta >= 0` (Frobenius: the
/// recurrence of the smaller exponent `(1 - delta)/2` is obstructed at the
/// step `delta`); `None` when the expansion fails (`_logarithmic`).
fn logarithmic(invariant: &Invariant, singular: &Singular, delta: i64) -> PolyResult<Option<bool>> {
    if singular.order == 1 || delta == 0 {
        return Ok(Some(true));
    }
    let place: &Place = &singular.place;
    let shift: i64 = if place.at_infinity() { -4 } else { 0 };
    let Some((-2, r)) = laurent(&invariant.num, &invariant.den, place, shift, delta + 1)? else {
        return Ok(None);
    };
    let rho: Rat = rat(1 - delta, 2);
    let mut c: Vec<Basic> = vec![Basic::one()];
    for k in 1..=delta as usize {
        let mut terms: Vec<Basic> = Vec::new();
        for i in 1..=k {
            terms.push(place.mul(&r[i], &c[k - i])?);
        }
        let rhs: Basic = normal(&add(&terms)?)?;
        if k as i64 == delta {
            return Ok(Some(!place.is_zero(&rhs)?));
        }
        let at: Rat = &rho + Rat::from(k as i64);
        let indicial: Basic = Basic::from_rational(&at * (&at - Rat::ONE));
        let Some(inverse) = place.inverse(&sub(&indicial, &r[0])?)? else {
            return Ok(None);
        };
        c.push(place.mul(&rhs, &inverse)?);
    }
    Ok(None)
}

/// (`_integer`).
fn integer(e: &Basic) -> PolyResult<bool> {
    Ok(is_integer_class(&normal(e)?))
}

/// (`_exponent_difference`).
fn exponent_difference(singular: &Singular) -> PolyResult<Option<Basic>> {
    match &singular.a {
        None => Ok(None),
        Some(a) => Ok(Some(sqrt_parameter(&normal(&add(&[int(1), mul(&int(4), a)?])?)?)?)),
    }
}

/// The absolute value of an integer node, `None` when it does not fit in a
/// machine integer.
fn small_magnitude(d: &Basic) -> Option<i64> {
    i64::try_from(&numer(d.as_rational()?)).ok()?.checked_abs()
}

/// Candidates `(f, nu)` for an equation gauge equivalent to the pullback of
/// Bessel's equation by `sqrt(f)`, from what a gauge transformation keeps: the
/// exponential parts at the irregular points (the terms of `sqrt(-r)` below
/// `t**-1`: the coefficients of `f` below `t**(-m/2)`, the others unknown) and
/// the exponent differences modulo the integers at the zeros of `f` (the
/// regular singular points of a non-integer exponent difference, or of a
/// logarithm: then `nu` is an integer); the unknowns from the zeros, which
/// must account for all the poles of `f` (`_bessel_gauge_candidates`).
fn bessel_gauge_candidates(invariant: &Invariant) -> PolyResult<Vec<(Basic, Basic)>> {
    let x: &Basic = &invariant.x;
    let nothing: Vec<(Basic, Basic)> = Vec::new();
    let mut parts: Vec<Basic> = Vec::new();
    let mut unknowns: Vec<Basic> = Vec::new();
    let mut den: UPoly = unit(x);
    let mut total: i64 = 0;
    for singular in &invariant.irregular {
        let place: &Place = &singular.place;
        let m: i64 = singular.order - 2;
        total += m * place.degree;
        let top: i64 = (m + 1) / 2;
        let Some(found) = invariant.expansion(singular, top)? else {
            return Ok(nothing);
        };
        let rho: Vec<Basic> = found
            .iter()
            .map(|v| place.reduce(&neg(v)?))
            .collect::<PolyResult<_>>()?;
        let c: Basic = rho[0].clone();
        let Some(inverse) = place.inverse(&c)? else {
            return Ok(nothing);
        };
        let sigma: Vec<Basic> = sqrt_of_expansion(&rho, &inverse, top as usize, place)?;
        let mut a: Vec<Basic> = Vec::new();
        for (j, value) in sigma.iter().enumerate() {
            a.push(place.reduce(&div(&mul(&int(2), value)?, &int(2 * j as i64 - m))?)?);
        }
        let mut known: Polar = BTreeMap::new();
        for s in 0..top as usize {
            let mut products: Vec<Basic> = Vec::new();
            for i in 0..=s {
                products.push(place.mul(&a[i], &a[s - i])?);
            }
            known.insert(s as i64 - m, place.mul(&c, &add(&products)?)?);
        }
        parts.push(place.polar_sum(&known)?);
        for e in -(m / 2)..0 {
            let coefficient: Basic = unknown_element(place, "u", &mut unknowns)?;
            parts.push(place.polar_sum(&BTreeMap::from([(e, coefficient)]))?);
        }
        if let Some(q) = &place.q {
            den = poly_times(&den, &poly_power(q, m)?)?;
        }
    }
    if parts.is_empty() {
        return Ok(nothing);
    }
    let c0: Basic = dummy("c0");
    unknowns.push(c0.clone());
    parts.push(c0);
    let ansatz: Ansatz = Ansatz::new(add(&parts)?, den, unknowns, x)?;
    let mut zeros: Vec<(&Singular, Basic)> = Vec::new();
    for singular in &invariant.regular {
        let Some(delta) = exponent_difference(singular)? else {
            return Ok(nothing);
        };
        if singular.order == 1 {
            zeros.push((singular, Basic::one()));
            continue;
        }
        let d: Basic = normal(&delta)?;
        if is_integer_class(&d) {
            // (Python's recurrence of a difference beyond the machine integers does not end)
            let Some(size) = small_magnitude(&d) else {
                return Ok(nothing);
            };
            match logarithmic(invariant, singular, size)? {
                None => return Ok(nothing),
                Some(false) => continue, // an apparent singularity
                Some(true) => {}
            }
        }
        zeros.push((singular, d));
    }
    if zeros.is_empty() {
        return Ok(nothing);
    }
    let mut candidates: Vec<(Basic, Basic)> = Vec::new();
    let sizes: Vec<usize> = zeros.iter().map(|(s, _)| (total / s.place.degree) as usize).collect();
    let integral: bool = zeros.iter().any(|(_, d)| is_integer_class(d));
    for choice in Cartesian::new(sizes) {
        crate::timeout::check()?;
        let orders: Vec<i64> = choice.iter().map(|i| *i as i64 + 1).collect();
        if orders
            .iter()
            .zip(&zeros)
            .map(|(k, (s, _))| k * s.place.degree)
            .sum::<i64>()
            != total
        {
            continue;
        }
        let mut nus: Vec<Basic> = Vec::new();
        if integral {
            nus.push(Basic::zero());
        } else {
            for j in 0..orders[0] {
                nus.push(normal(&div(&add(&[zeros[0].1.clone(), int(j)])?, &int(orders[0]))?)?);
            }
        }
        'orders: for nu in nus {
            for (k, (_, d)) in orders.iter().zip(&zeros) {
                let scaled: Basic = mul(&int(*k), &nu)?;
                if !integer(&sub(&scaled, d)?)? && !integer(&add(&[scaled, d.clone()])?)? {
                    continue 'orders;
                }
            }
            let mut equations: Vec<Basic> = Vec::new();
            for (k, (point, _)) in orders.iter().zip(&zeros) {
                equations.extend(zero_conditions(&ansatz, point, *k)?);
            }
            let Some(solution) = linear_solution(&equations, &ansatz.unknowns)? else {
                continue;
            };
            let f: Basic = normal(&replaced(&ansatz.f, &solution)?)?;
            let symbols: BTreeSet<Basic> = f.free_symbols();
            if ansatz.unknowns.iter().any(|u| symbols.contains(u)) || !f.has(x) {
                continue;
            }
            candidates.push((f, nu));
        }
    }
    Ok(candidates)
}

/// The square of the coefficient of `t**-1` in `sqrt(r)` at an irregular point
/// of even order (the exponents of the formal solutions are it plus
/// `order/4`) (`_local_square_residue`).
fn local_square_residue(invariant: &Invariant, singular: &Singular) -> PolyResult<Option<Basic>> {
    let place: &Place = &singular.place;
    let half: i64 = singular.order / 2;
    let Some(found) = invariant.expansion(singular, half)? else {
        return Ok(None);
    };
    let Some(inverse) = place.inverse(&found[0])? else {
        return Ok(None);
    };
    let sigma: Vec<Basic> = sqrt_of_expansion(&found, &inverse, half as usize, place)?;
    let last: &Basic = &sigma[sigma.len() - 1];
    let value: Basic = place.mul(&found[0], &place.mul(last, last)?)?;
    Ok(Some(value).filter(|v| !v.has(&place.theta)))
}

/// The local exponents at a place of `z'' = r z` and `w'' = s w`: the exponent
/// differences at a regular (or ordinary) point, or the order `n` and the
/// absolute values of the coefficients of `t**-1` in `sqrt(r)` and `sqrt(s)` at
/// an irregular point (the formal solutions are `exp(+-Q) t**(+-c + n/4)`)
/// (`_LocalPair`).
#[derive(Clone, Debug)]
struct LocalPair {
    irregular: bool,
    order: i64,
    first: Basic,
    second: Basic,
}

impl LocalPair {
    fn odd_irregular(&self) -> bool {
        self.irregular && self.order % 2 != 0
    }

    /// The exponents of the products `z_i w_j` (those whose exponential parts
    /// cancel at an irregular point; a lower bound of them at a point of odd
    /// order, where they are in `t**(1/2)`).
    fn sums(&self) -> PolyResult<Vec<Basic>> {
        let half: Basic = number(self.order, 2);
        if self.odd_irregular() {
            return Ok(vec![half]);
        }
        let mut found: Vec<Basic> = Vec::new();
        for a in [1, -1] {
            for b in [1, -1] {
                let (u, v) = (mul(&int(a), &self.first)?, mul(&int(b), &self.second)?);
                found.push(normal(&if self.irregular {
                    add(&[half.clone(), u, v])?
                } else {
                    add(&[int(1), half_of(&add(&[u, v])?)?])?
                })?);
            }
        }
        Ok(found)
    }

    /// The shifts `e` in `{0, 1/2}` with an integer exponent of `B = (z_i
    /// w_j)/sqrt(R)`, `R` of order `2 e` here.
    fn shifts(&self) -> PolyResult<Vec<Basic>> {
        let both: [Basic; 2] = [Basic::zero(), Basic::half()];
        if self.odd_irregular() {
            return Ok(both.to_vec());
        }
        let sums: Vec<Basic> = self.sums()?;
        let mut found: Vec<Basic> = Vec::new();
        for e in both {
            for v in &sums {
                if integer(&sub(v, &e)?)? {
                    found.push(e);
                    break;
                }
            }
        }
        Ok(found)
    }

    /// A lower bound of the order of `B` for the order `shift` of `1/sqrt(R)`
    /// (the integer exponents; at an irregular point of odd order, the floor
    /// of the exponent of the products); `None` when no exponent of `B` can be
    /// an integer. An exponent with a parameter is not an integer (parameters
    /// are generic).
    fn bound(&self, shift: &Basic) -> PolyResult<Option<i64>> {
        let mut values: Vec<Int> = Vec::new();
        for v in self.sums()? {
            let w: Basic = normal(&add(&[v, shift.clone()])?)?;
            if let Some(w) = w.as_rational() {
                if self.odd_irregular() || w.is_int() {
                    values.push(rat_floor(w));
                }
            }
        }
        match values.into_iter().min() {
            None => Ok(None),
            Some(least) => i64::try_from(&least)
                .map(Some)
                .map_err(|_| crate::error::overflow(format!("the exponent {} is too large", least))),
        }
    }
}

/// (`_local_pair`).
fn local_pair(
    r_invariant: &Invariant,
    at_r: Option<&Singular>,
    s_invariant: &Invariant,
    at_s: Option<&Singular>,
) -> PolyResult<Option<LocalPair>> {
    let irregular = |s: Option<&Singular>| s.is_some_and(Singular::is_irregular);
    if irregular(at_r) || irregular(at_s) {
        let (Some(at_r), Some(at_s)) = (at_r, at_s) else {
            return Ok(None);
        };
        if !at_r.is_irregular() || !at_s.is_irregular() || at_r.order != at_s.order {
            return Ok(None);
        }
        let pair = |first: Basic, second: Basic| LocalPair {
            irregular: true,
            order: at_r.order,
            first,
            second,
        };
        if at_r.order % 2 != 0 {
            return Ok(Some(pair(Basic::zero(), Basic::zero())));
        }
        let square_r = local_square_residue(r_invariant, at_r)?;
        let square_s = local_square_residue(s_invariant, at_s)?;
        let (Some(square_r), Some(square_s)) = (square_r, square_s) else {
            return Ok(None);
        };
        return Ok(Some(pair(sqrt_parameter(&square_r)?, sqrt_parameter(&square_s)?)));
    }
    let delta = |point: Option<&Singular>| match point {
        None => Ok(Some(Basic::one())),
        Some(point) => exponent_difference(point),
    };
    let (Some(first), Some(second)) = (delta(at_r)?, delta(at_s)?) else {
        return Ok(None);
    };
    Ok(Some(LocalPair {
        irregular: false,
        order: 2,
        first,
        second,
    }))
}

/// The local exponents at the finite places, and at infinity.
type LocalPairs = (Vec<(UPoly, LocalPair)>, LocalPair);

/// The local exponents at the finite singular places of `r` or `s` and at
/// infinity; `None` when they cannot be equivalent (an irregular point of one
/// only, or of different orders) (`_local_pairs`).
fn local_pairs(r_invariant: &Invariant, s_invariant: &Invariant) -> PolyResult<Option<LocalPairs>> {
    /// A place, keyed by its polynomial, with the singular points of `r` and
    /// of `s` there.
    type Entry<'a> = (Basic, UPoly, [Option<&'a Singular>; 2]);
    let mut places: Vec<Entry<'_>> = Vec::new();
    let mut at_infinity: [Option<&Singular>; 2] = [None, None];
    for (which, invariant) in [r_invariant, s_invariant].into_iter().enumerate() {
        for singular in invariant.irregular.iter().chain(&invariant.regular) {
            let Some(q) = &singular.place.q else {
                at_infinity[which] = Some(singular);
                continue;
            };
            let key: Basic = q.as_expr()?;
            match places.iter_mut().find(|(k, _, _)| *k == key) {
                Some((_, _, points)) => points[which] = Some(singular),
                None => {
                    let mut points: [Option<&Singular>; 2] = [None, None];
                    points[which] = Some(singular);
                    places.push((key, q.clone(), points));
                }
            }
        }
    }
    let mut found: Vec<(UPoly, LocalPair)> = Vec::new();
    for (_, q, points) in places {
        let Some(pair) = local_pair(r_invariant, points[0], s_invariant, points[1])? else {
            return Ok(None);
        };
        if pair.shifts()?.is_empty() {
            return Ok(None);
        }
        found.push((q, pair));
    }
    Ok(local_pair(r_invariant, at_infinity[0], s_invariant, at_infinity[1])?.map(|infinity| (found, infinity)))
}

/// `z = sqrt(R) (A w + B w')` with `R, A, B` rational: a solution of `z'' = r
/// z` for each solution `w` of `w'' = s w` (`Gauge`).
#[derive(Clone, Debug, PartialEq)]
pub struct Gauge {
    pub r: Basic,
    pub a: Basic,
    pub b: Basic,
}

/// (`_binomial`).
fn binomial(n: usize, k: usize) -> Rat {
    let mut value: i64 = 1;
    for i in 0..k {
        value = value * (n - i) as i64 / (i + 1) as i64;
    }
    Rat::from(value)
}

// exact rational arithmetic at sample points (the coefficients rational numbers)

/// The coefficients of a polynomial or of a truncated series, from the
/// constant term (`_Poly`, `_Series`).
type Coefficients = Vec<Rat>;

/// The coefficients of `p` from the constant term, as fractions
/// (`_fractions`).
fn fractions(p: &UPoly) -> Option<Coefficients> {
    (0..=p.degree()).map(|k| p.coeff(k).as_rational().cloned()).collect()
}

/// The first coefficients of `p(x0 + t)` (`_shifted`).
fn shifted(p: &[Rat], x0: &Rat, length: usize) -> Coefficients {
    let mut coefficients: Coefficients = p.to_vec();
    let mut found: Coefficients = Vec::new();
    for _ in 0..length {
        // one synthetic division by (x - x0): the remainder is the next coefficient
        let mut remainder: Rat = Rat::ZERO;
        let mut quotient: Coefficients = Vec::new();
        for c in coefficients.iter().rev() {
            remainder = &remainder * x0 + c;
            quotient.push(remainder.clone());
        }
        found.push(quotient.pop().unwrap_or(Rat::ZERO));
        quotient.reverse();
        coefficients = quotient;
    }
    found
}

/// (`_series_product`).
fn series_product(a: &[Rat], b: &[Rat], length: usize) -> Coefficients {
    (0..length)
        .map(|k| {
            let mut total: Rat = Rat::ZERO;
            for i in 0..=k {
                if let (Some(u), Some(v)) = (a.get(i), b.get(k - i)) {
                    total += u * v;
                }
            }
            total
        })
        .collect()
}

/// (`_series_quotient`).
fn series_quotient(a: &[Rat], b: &[Rat], length: usize) -> Option<Coefficients> {
    if b.first().map_or(true, Rat::is_zero) {
        return None;
    }
    let mut found: Coefficients = Vec::new();
    for k in 0..length {
        let mut value: Rat = a.get(k).cloned().unwrap_or(Rat::ZERO);
        for i in 1..=k.min(b.len() - 1) {
            value -= &b[i] * &found[k - i];
        }
        found.push(value / &b[0]);
    }
    Some(found)
}

/// The derivative of a polynomial or a series (`_series_derivative`, and
/// `_poly_diff`, whose trimming [`trim`] does).
fn series_derivative(a: &[Rat]) -> Coefficients {
    a.iter()
        .enumerate()
        .skip(1)
        .map(|(k, c)| Rat::from(k as i64) * c)
        .collect()
}

/// (`_trim`).
fn trim(mut p: Coefficients) -> Coefficients {
    while p.last().is_some_and(Rat::is_zero) {
        p.pop();
    }
    p
}

/// (`_poly_add`).
fn poly_add(a: &[Rat], b: &[Rat]) -> Coefficients {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut found: Coefficients = long.to_vec();
    for (u, v) in found.iter_mut().zip(short) {
        *u += v;
    }
    trim(found)
}

/// (`_poly_scale`).
fn poly_scale(a: &[Rat], c: &Rat) -> Coefficients {
    trim(a.iter().map(|v| c * v).collect())
}

/// (`_poly_mul`).
fn poly_mul(a: &[Rat], b: &[Rat]) -> Coefficients {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut found: Coefficients = vec![Rat::ZERO; a.len() + b.len() - 1];
    for (i, u) in a.iter().enumerate() {
        if !u.is_zero() {
            for (j, v) in b.iter().enumerate() {
                found[i + j] += u * v;
            }
        }
    }
    trim(found)
}

/// The quotient of a division (`_poly_divmod`, whose remainder is not used).
fn poly_quotient(a: &[Rat], b: &[Rat]) -> Coefficients {
    if a.len() < b.len() {
        return Vec::new();
    }
    let mut remainder: Coefficients = a.to_vec();
    let mut quotient: Coefficients = vec![Rat::ZERO; a.len() - b.len() + 1];
    let lead: &Rat = &b[b.len() - 1];
    for k in (0..quotient.len()).rev() {
        let c: Rat = &remainder[k + b.len() - 1] / lead;
        if !c.is_zero() {
            for (i, v) in b.iter().enumerate() {
                remainder[k + i] -= &c * v;
            }
        }
        quotient[k] = c;
    }
    trim(quotient)
}

/// The monic gcd (modular, through the integers) (`_poly_gcd`).
fn poly_gcd(a: &[Rat], b: &[Rat]) -> Coefficients {
    if a.len() <= 1 || b.len() <= 1 {
        return if a.is_empty() && b.is_empty() {
            Vec::new()
        } else {
            vec![Rat::ONE]
        };
    }
    let high_first = |p: &[Rat]| -> Coefficients { p.iter().rev().cloned().collect() };
    let mut found: Coefficients = dup_qq_gcd(&high_first(a), &high_first(b));
    found.reverse();
    found
}

/// A rational function with rational coefficients (lists of fractions from the
/// constant term, the denominator monic and prime to the numerator): exact
/// arithmetic and Taylor expansions at rational points (`_RationalFunction`).
#[derive(Clone, Debug, PartialEq)]
struct RationalFunction {
    num: Coefficients,
    den: Coefficients,
}

impl RationalFunction {
    /// `num/den`, the denominator nonzero.
    fn new(num: Coefficients, den: Coefficients) -> RationalFunction {
        let (mut num, mut den) = (trim(num), trim(den));
        if num.is_empty() {
            den = vec![Rat::ONE];
        } else {
            let g: Coefficients = poly_gcd(&num, &den);
            if g.len() > 1 {
                num = poly_quotient(&num, &g);
                den = poly_quotient(&den, &g);
            }
        }
        let inverse: Rat = Rat::ONE / den.last().expect("a nonzero denominator");
        RationalFunction {
            num: poly_scale(&num, &inverse),
            den: poly_scale(&den, &inverse),
        }
    }

    fn of(e: &Basic, x: &Basic) -> PolyResult<Option<RationalFunction>> {
        let (num, den) = numer_denom(&normal(e)?)?;
        let both = (|| Ok((fractions(&upoly(&num, x)?), fractions(&upoly(&den, x)?))))();
        match both {
            Ok((Some(a), Some(b))) if !trim(b.clone()).is_empty() => Ok(Some(RationalFunction::new(a, b))),
            Ok(_) | Err(PolyError::Value(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn constant(c: Rat) -> RationalFunction {
        RationalFunction::new(vec![c], vec![Rat::ONE])
    }

    fn plus(&self, other: &RationalFunction) -> RationalFunction {
        if self.den == other.den {
            return RationalFunction::new(poly_add(&self.num, &other.num), self.den.clone());
        }
        RationalFunction::new(
            poly_add(&poly_mul(&self.num, &other.den), &poly_mul(&other.num, &self.den)),
            poly_mul(&self.den, &other.den),
        )
    }

    fn minus(&self, other: &RationalFunction) -> RationalFunction {
        self.plus(&other.scaled(-1))
    }

    fn times(&self, other: &RationalFunction) -> RationalFunction {
        RationalFunction::new(poly_mul(&self.num, &other.num), poly_mul(&self.den, &other.den))
    }

    fn scaled(&self, c: i64) -> RationalFunction {
        self.scaled_by(&Rat::from(c))
    }

    fn scaled_by(&self, c: &Rat) -> RationalFunction {
        RationalFunction::new(poly_scale(&self.num, c), self.den.clone())
    }

    /// The inverse of a nonzero function.
    fn inverse(&self) -> PolyResult<RationalFunction> {
        if self.is_zero() {
            return Err(crate::error::zero_division("the inverse of zero"));
        }
        Ok(RationalFunction::new(self.den.clone(), self.num.clone()))
    }

    fn diff(&self) -> RationalFunction {
        let first: Coefficients = poly_mul(&trim(series_derivative(&self.num)), &self.den);
        let second: Coefficients = poly_mul(&self.num, &trim(series_derivative(&self.den)));
        RationalFunction::new(
            poly_add(&first, &poly_scale(&second, &Rat::from(-1))),
            poly_mul(&self.den, &self.den),
        )
    }

    fn is_zero(&self) -> bool {
        self.num.is_empty()
    }

    fn as_expr(&self, x: &Basic) -> R {
        let expression = |p: &[Rat]| -> R {
            let mut terms: Vec<Basic> = Vec::new();
            for (k, c) in p.iter().enumerate() {
                terms.push(mul(&Basic::from_rational(c.clone()), &powi(x, k as i64)?)?);
            }
            sum(&terms)
        };
        normal(&div(&expression(&self.num)?, &expression(&self.den)?)?)
    }

    fn taylor(&self, x0: &Rat, length: usize) -> Option<Coefficients> {
        series_quotient(&shifted(&self.num, x0, length), &shifted(&self.den, x0, length), length)
    }
}

/// `(A, B)` of the map with `B` (with `A` from it), when it is one, in exact
/// rational arithmetic: the two equations of the map hold and the determinant
/// is nonzero (`_rational_gauge`).
fn rational_gauge(
    r: &RationalFunction,
    s: &RationalFunction,
    big_r: &RationalFunction,
    b: &RationalFunction,
) -> PolyResult<Option<(RationalFunction, RationalFunction)>> {
    let d: RationalFunction = s.minus(r);
    if d.is_zero() {
        return Ok(None);
    }
    let half: Rat = rat(1, 2);
    let sigma: RationalFunction = r.plus(s);
    let rho: RationalFunction = big_r.diff().times(&big_r.inverse()?.scaled_by(&half));
    let mut y: Vec<RationalFunction> = vec![RationalFunction::constant(Rat::ONE)];
    for k in 0..3 {
        let next: RationalFunction = y[k].diff().plus(&rho.times(&y[k]));
        y.push(next);
    }
    let b1: RationalFunction = b.diff();
    let b2: RationalFunction = b1.diff();
    let b3: RationalFunction = b2.diff();
    // (sqrt(R) B)'/sqrt(R)
    let slope: RationalFunction = b1.plus(&y[1].times(b));
    let t: RationalFunction = b3
        .plus(&y[1].times(&b2.scaled(3)))
        .plus(&y[2].times(&b1.scaled(3)))
        .plus(&y[3].times(b))
        .minus(&sigma.times(&slope).scaled(2))
        .minus(&sigma.diff().times(b));
    let a: RationalFunction = slope
        .scaled_by(&rat(-1, 2))
        .plus(&t.times(&d.inverse()?.scaled_by(&half)));
    let a1: RationalFunction = a.diff();
    let bs: RationalFunction = b.times(s);
    let first: RationalFunction = a1
        .plus(&rho.times(&a))
        .scaled(2)
        .plus(&bs)
        .plus(&b2)
        .plus(&rho.times(&b1.scaled(2)))
        .plus(&y[2].times(b))
        .minus(&r.times(b));
    if !first.is_zero() {
        return Ok(None);
    }
    // the coefficient of w' in z'/sqrt(R)
    let along: RationalFunction = a.plus(&b1).plus(&rho.times(b));
    let second: RationalFunction = a1
        .diff()
        .plus(&rho.times(&a1.scaled(2)))
        .plus(&y[2].times(&a))
        .plus(&b1.times(s))
        .plus(&b.times(&s.diff()))
        .plus(&rho.times(&bs))
        .plus(&along.times(s))
        .minus(&r.times(&a));
    if !second.is_zero() {
        return Ok(None);
    }
    let determinant: RationalFunction = a.times(&along).minus(&b.times(&a1.plus(&rho.times(&a)).plus(&bs)));
    if determinant.is_zero() {
        return Ok(None);
    }
    Ok(Some((a, b.clone())))
}

/// (`_sample_points`).
fn sample_points(count: usize, avoid: &[&RationalFunction]) -> Vec<Rat> {
    let mut points: Vec<Rat> = Vec::new();
    let mut k: i64 = 0;
    while points.len() < count {
        k += 1;
        let x0: Rat = if k % 2 != 0 {
            rat(k, 7) - rat(3, 2)
        } else {
            rat(-k, 11) + rat(2, 3)
        };
        if avoid.iter().all(|f| !shifted(&f.den, &x0, 1)[0].is_zero()) {
            points.push(x0);
        }
    }
    points
}

/// The polynomials `P` of degree at most `degree` (coefficient lists) with `B =
/// P/Q` a solution of the operator of order four divided by `sqrt(R)`, on
/// rational coefficients, from its values at enough rational points computed
/// exactly (the candidates are checked exactly afterwards); `None` when a
/// coefficient is not rational (`_rational_gauge_numerators`).
fn rational_gauge_numerators(
    rf: &RationalFunction,
    sf: &RationalFunction,
    big_r: &Basic,
    q: &Basic,
    degree: i64,
    x: &Basic,
) -> PolyResult<Option<Vec<Coefficients>>> {
    let rho: Basic = div(&diff(big_r, x)?, &mul(&int(2), big_r)?)?;
    let rhof = RationalFunction::of(&rho, x)?;
    let qf = RationalFunction::of(&div(&Basic::one(), q)?, x)?;
    let (Some(rhof), Some(qf)) = (rhof, qf) else {
        return Ok(None);
    };
    let two = Rat::from(2);
    let three = Rat::from(3);
    let unknowns: usize = degree as usize + 1;
    let mut rows: Vec<Coefficients> = Vec::new();
    for x0 in sample_points(2 * unknowns + 12, &[rf, sf, &rhof, &qf]) {
        crate::timeout::check()?;
        let expansions = (
            rf.taylor(&x0, 4),
            sf.taylor(&x0, 4),
            rhof.taylor(&x0, 5),
            qf.taylor(&x0, 6),
        );
        let (Some(tr), Some(ts), Some(trho), Some(tq)) = expansions else {
            return Ok(None);
        };
        // values of sigma, sigma', sigma''
        let sigma: [Rat; 3] = [&tr[0] + &ts[0], &tr[1] + &ts[1], &two * (&tr[2] + &ts[2])];
        // values of d, d'
        let d: [Rat; 2] = [&ts[0] - &tr[0], &ts[1] - &tr[1]];
        // Y_k = g^(k)/g as series: Y_0 = 1, Y_(k+1) = Y_k' + rho Y_k
        let mut series: Coefficients = vec![Rat::ZERO; 6];
        series[0] = Rat::ONE;
        let mut power: Coefficients = series.clone(); // x**j at x0 + t
        let mut y: Vec<Rat> = vec![Rat::ONE];
        for _ in 0..4 {
            let mut next: Coefficients = series_product(&trho, &series, 6);
            for (u, v) in next.iter_mut().zip(series_derivative(&series)) {
                *u += v;
            }
            y.push(next[0].clone());
            series = next;
        }
        let mut row: Coefficients = Vec::new();
        for _ in 0..unknowns {
            let mut b: Coefficients = series_product(&power, &tq, 6);
            let mut factorial: Rat = Rat::ONE;
            for (k, value) in b.iter_mut().enumerate().skip(1) {
                factorial *= Rat::from(k as i64);
                *value *= &factorial;
            }
            let beta: Vec<Rat> = (0..5)
                .map(|k| {
                    let mut total: Rat = Rat::ZERO;
                    for l in 0..=k {
                        total += binomial(k, l) * &y[l] * &b[k - l];
                    }
                    total
                })
                .collect();
            let fourth: Rat =
                &beta[4] - &two * &sigma[0] * &beta[2] - &three * &sigma[1] * &beta[1] - &sigma[2] * &beta[0];
            let third: Rat = &beta[3] - &two * &sigma[0] * &beta[1] - &sigma[1] * &beta[0];
            row.push(&d[0] * fourth - &d[1] * third + &d[0] * &d[0] * &d[0] * &beta[0]);
            power = series_product(&power, &[x0.clone(), Rat::ONE], 6);
        }
        rows.push(row);
    }
    Ok(Some(fraction_nullspace(rows, unknowns)?))
}

/// (`_fraction_nullspace`).
fn fraction_nullspace(mut rows: Vec<Coefficients>, columns: usize) -> PolyResult<Vec<Coefficients>> {
    let mut pivots: Vec<usize> = Vec::new();
    let mut rank: usize = 0;
    for column in 0..columns {
        crate::timeout::check()?;
        let Some(found) = (rank..rows.len()).find(|i| !rows[*i][column].is_zero()) else {
            continue;
        };
        rows.swap(rank, found);
        let lead: Rat = rows[rank][column].clone();
        let pivot: Coefficients = rows[rank].iter().map(|v| v / &lead).collect();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != rank && !row[column].is_zero() {
                let factor: Rat = row[column].clone();
                for (a, b) in row.iter_mut().zip(&pivot) {
                    *a -= &factor * b;
                }
            }
        }
        rows[rank] = pivot;
        pivots.push(column);
        rank += 1;
    }
    let mut basis: Vec<Coefficients> = Vec::new();
    for free in (0..columns).filter(|c| !pivots.contains(c)) {
        let mut vector: Coefficients = vec![Rat::ZERO; columns];
        vector[free] = Rat::ONE;
        for (row, column) in rows.iter().zip(&pivots) {
            vector[*column] = Rat::ZERO - &row[free];
        }
        basis.push(vector);
    }
    Ok(basis)
}

/// A map `w -> sqrt(R) (A w + B w')` from the solutions of `w'' = s w` onto
/// those of `z'' = r z` (`R, A, B` rational), or `None`.
///
/// `B_1 = sqrt(R) B` is a combination of the products `z_i w_j` of the
/// solutions: it solves the operator of order four `d (T B_1)' - d' T B_1 + d^3
/// B_1 = 0`, `T B = B''' - 2 sigma B' - sigma' B`, `d = s - r`, `sigma = r + s`
/// (from `2 A' + B s + B'' = r B` and `A'' + (B s)' + (A + B') s = r A` for `z =
/// A w + B w'`), and `A_1 = -B_1'/2 + T B_1/(2 d)`. The exponents of `B_1` at a
/// point are the sums of those of the two equations (of the formal solutions
/// with opposite exponential parts at an irregular point): they decide where
/// `R` has a factor (where they are integers plus a half; both are tried where
/// both are possible) and bound the orders of `B`, its denominator `Q` and the
/// degree of its numerator `P`, which comes from the exact values of the
/// operator at enough rational points (a linear system over the rationals;
/// every solution is then checked exactly, in rational arithmetic, with its
/// determinant `A (A + B') - B (A' + B s)` (times `R`) nonzero).
///
/// Only for `r` and `s` with rational numbers for coefficients: `None` with
/// parameters or algebraic numbers (the general algorithm,
/// `linear_ode::rational_solutions` of the operator, takes minutes there)
/// (`projective_gauge`).
pub fn projective_gauge(r: &Basic, s: &Basic, x: &Basic) -> PolyResult<Option<Gauge>> {
    if normal(&sub(s, r)?)? == Basic::zero() {
        return Ok(Some(Gauge {
            r: Basic::one(),
            a: Basic::one(),
            b: Basic::zero(),
        }));
    }
    let (r_invariant, s_invariant) = (Invariant::new(r, x)?, Invariant::new(s, x)?);
    if !r_invariant.valid || !s_invariant.valid {
        return Ok(None);
    }
    let Some((finite, infinity)) = local_pairs(&r_invariant, &s_invariant)? else {
        return Ok(None);
    };
    let (Some(rf), Some(sf)) = (RationalFunction::of(r, x)?, RationalFunction::of(s, x)?) else {
        return Ok(None);
    };
    let shifts: Vec<Vec<Basic>> = finite
        .iter()
        .map(|(_, pair)| pair.shifts())
        .collect::<PolyResult<_>>()?;
    'combinations: for choice in Cartesian::new(shifts.iter().map(Vec::len).collect()) {
        let mut factors: Vec<Basic> = Vec::new();
        let mut degree_r: i64 = 0;
        let mut lower_bounds: Vec<i64> = Vec::new();
        for ((q, pair), (i, options)) in finite.iter().zip(choice.iter().zip(&shifts)) {
            let e: &Basic = &options[*i];
            if *e != Basic::zero() {
                factors.push(q.as_expr()?);
                degree_r += q.degree();
            }
            match pair.bound(&neg(e)?)? {
                Some(lower) => lower_bounds.push(lower),
                None => continue 'combinations,
            }
        }
        let big_r: Basic = crate::core::mul::mul(&factors)?;
        let Some(at_infinity) = infinity.bound(&number(degree_r, 2))? else {
            continue;
        };
        let mut big_q: Basic = Basic::one();
        for ((q, _), lower) in finite.iter().zip(&lower_bounds) {
            if *lower < 0 {
                big_q = mul(&big_q, &powi(&q.as_expr()?, -lower)?)?;
            }
        }
        let big_q: Basic = expand(&big_q)?;
        let degree: i64 = upoly(&big_q, x)?.degree() - (at_infinity - 2);
        if degree < 0 {
            continue;
        }
        let numerators = rational_gauge_numerators(&rf, &sf, &big_r, &big_q, degree, x)?;
        let functions = (RationalFunction::of(&big_r, x)?, RationalFunction::of(&big_q, x)?);
        let (Some(numerators), (Some(big_rf), Some(big_qf))) = (numerators, functions) else {
            continue;
        };
        for vector in numerators {
            crate::timeout::check()?;
            let b: RationalFunction = RationalFunction::new(vector, big_qf.num.clone());
            if let Some((a, b)) = rational_gauge(&rf, &sf, &big_rf, &b)? {
                return Ok(Some(Gauge {
                    r: big_r,
                    a: a.as_expr(x)?,
                    b: b.as_expr(x)?,
                }));
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// the solutions

/// `exp(Integral(h))` up to a constant for a rational `h`: the logarithms of
/// the antiderivative as powers (those of the irreducible factors of the
/// denominator with a numeric residue first, without their `RootSum`)
/// (`_exp_integral`).
fn exp_integral(h: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let (first, h) = logarithmic_part(&normal(h)?, x)?;
    if h == Basic::zero() {
        return Ok(Some(first));
    }
    let Some(integral) = crate::integrals::indefinite::closed_antiderivative(&h, x, false, false, None)? else {
        return Ok(None);
    };
    let mut powers: Vec<Basic> = vec![first];
    let mut rest: Vec<Basic> = Vec::new();
    let expanded: Basic = expand(&integral)?;
    let terms: &[Basic] = if expanded.is_add() {
        expanded.args()
    } else {
        std::slice::from_ref(&expanded)
    };
    for term in terms {
        let (coefficient, factor) = crate::core::expr::as_independent(term, x, false)?;
        if factor.is_function(Function::Log) {
            powers.push(pow(&factor.args()[0], &coefficient)?);
        } else if term.has(x) {
            rest.push(term.clone());
        }
    }
    let value: Basic = crate::core::mul::mul(&powers)?;
    if rest.is_empty() {
        return Ok(Some(value));
    }
    Ok(Some(mul(&value, &exp(&add(&rest)?)?)?))
}

/// A square root of the rational `g`: of its numerator and denominator,
/// `E*sqrt(S)` with `E**2*S` the part, `E` the product of the squarefree
/// factors to half their multiplicities (`x**(3/2)` rather than
/// `sqrt(x**3)`, a rational function when `g` is a square, `2*sqrt(a*x)` for
/// `4*a*x`) (`_square_root`).
fn square_root(g: &Basic, x: &Basic) -> R {
    let g: Basic = normal(g)?;
    let (num, den) = numer_denom(&g)?;
    let mut roots: Vec<Basic> = Vec::new();
    for part in [num, den] {
        let (constant, factors) = match crate::polys::polytools::sqf_list(&part, std::slice::from_ref(x)) {
            Ok(found) => found,
            Err(e) if failure(&e) => return sqrt(&g),
            Err(e) => return Err(e),
        };
        let mut outside: Basic = Basic::one();
        let mut inside: Basic = constant;
        for (factor, multiplicity) in &factors {
            let Some(m) = multiplicity
                .as_rational()
                .filter(|m| m.is_int())
                .and_then(|m| i64::try_from(&numer(m)).ok())
            else {
                return sqrt(&g);
            };
            outside = mul(&outside, &powi(factor, m.div_euclid(2))?)?;
            if m % 2 != 0 {
                inside = mul(&inside, factor)?;
            }
        }
        let root: Basic = if inside.has(x) {
            sqrt(&inside)?
        } else {
            sqrt_parameter(&inside)?
        };
        roots.push(mul(&outside, &root)?);
    }
    div(&roots[0], &roots[1])
}

/// Whether the leading coefficient of `f` at infinity is negative (or has a
/// minus sign to extract) (`_negative`).
fn negative(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let (num, den) = numer_denom(&normal(f)?)?;
    let leading = (|| normal(&div(&upoly(&num, x)?.lc(), &upoly(&den, x)?.lc())?))();
    let lc: Basic = match leading {
        Ok(lc) => lc,
        Err(PolyError::Value(_)) => return Ok(minus_sign(f)),
        Err(e) => return Err(e),
    };
    if is(&lc, Predicate::negative) == Some(true) {
        return Ok(true);
    }
    Ok(is(&lc, Predicate::positive) != Some(true) && minus_sign(&lc))
}

/// (`_hyper`).
fn hyper(ap: &[Basic], bq: &[Basic], z: &Basic) -> R {
    if ap.contains(&Basic::zero()) {
        return Ok(Basic::one());
    }
    crate::functions::special::hyper::hyper(ap, bq, z)
}

/// (`_finished`).
fn finished(e: &Basic, x: &Basic) -> R {
    without_constant(&tidy(e)?, x)
}

/// The two solutions `exp(Integral(h)) J_nu(sqrt(f))` (see the module) of `y''
/// + p y' + q y = 0` whose normal form is that of the pullback
/// (`bessel_solutions_of`).
pub fn bessel_solutions_of(found: &BesselPullback, p: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    use crate::functions::special::bessel::{besseli, besselj, besselk, bessely};
    let f: &Basic = &found.f;
    let lam: Basic = logarithmic_slope(f, x)?;
    let Some(prefactor) = exp_integral(&add(&[half_of(&neg(p)?)?, lam])?, x)? else {
        return Ok(None);
    };
    let nu: Basic = sqrt_parameter(&found.nu2)?;
    let pair: [Basic; 2] = if negative(f, x)? {
        let t: Basic = square_root(&neg(f)?, x)?;
        [besseli(&nu, &t)?, besselk(&nu, &t)?]
    } else {
        let t: Basic = square_root(f, x)?;
        let second: Basic = if is(&nu, Predicate::integer) == Some(false) {
            besselj(&neg(&nu)?, &t)?
        } else {
            bessely(&nu, &t)?
        };
        [besselj(&nu, &t)?, second]
    };
    let mut solutions: Vec<Basic> = Vec::new();
    for s in &pair {
        solutions.push(finished(&mul(&prefactor, s)?, x)?);
    }
    Ok(Some(solutions))
}

/// `(f'/f - f''/f')/2`, the logarithmic derivative of `sqrt(f/f')`.
fn logarithmic_slope(f: &Basic, x: &Basic) -> R {
    let f1: Basic = diff(f, x)?;
    half_of(&sub(&div(&f1, f)?, &div(&diff(&f1, x)?, &f1)?)?)
}

/// `(R, E)` with `e = R*E`, `R` the product of the factors of `e` rational in
/// `x` (normalised together with other rational functions, which `cancel` does
/// not do across powers of `x` with fractional exponents) (`_rational_part`).
fn rational_part(e: &Basic, x: &Basic) -> PolyResult<(Basic, Basic)> {
    use crate::core::expr::{polynomial_like, PolynomialKind};
    let mut rational: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    let factors: &[Basic] = if e.is_mul() { e.args() } else { std::slice::from_ref(e) };
    for factor in factors {
        if polynomial_like(factor, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true) {
            rational.push(factor.clone());
        } else {
            rest.push(factor.clone());
        }
    }
    Ok((crate::core::mul::mul(&rational)?, crate::core::mul::mul(&rest)?))
}

/// `exp(-Integral(p)/2) sqrt(R) (A w + B w')` for the normal form solutions `w =
/// sqrt(f/f') Z_nu(sqrt(f))`: `Z_nu' = Z_(nu - 1) - nu/t Z_nu` (`J`, `Y`, `I`;
/// `-K_(nu - 1) - nu/t K_nu`) gives `E (P Z_nu(t) +- Q t Z_(nu - 1)(t))`, `P = A
/// + B (lambda - nu f'/(2 f))`, `Q = B f'/(2 f)`, `lambda = (f'/f - f''/f')/2`
/// (`_bessel_gauge_solutions`).
fn bessel_gauge_solutions(
    f: &Basic,
    nu: &Basic,
    gauge: &Gauge,
    p: &Basic,
    x: &Basic,
) -> PolyResult<Option<Vec<Basic>>> {
    use crate::functions::special::bessel::{besseli, besselj, besselk, bessely};
    let lam: Basic = logarithmic_slope(f, x)?;
    let slope: Basic = div(&diff(f, x)?, &mul(&int(2), f)?)?;
    let half_r: Basic = div(&diff(&gauge.r, x)?, &mul(&int(2), &gauge.r)?)?;
    let Some(prefactor) = exp_integral(&add(&[half_of(&neg(p)?)?, half_r, lam.clone()])?, x)? else {
        return Ok(None);
    };
    let along: Basic = mul(&gauge.b, &sub(&lam, &mul(nu, &slope)?)?)?;
    let big_p: Basic = normal(&add(&[gauge.a.clone(), along])?)?;
    let big_q: Basic = normal(&mul(&gauge.b, &slope)?)?;
    let lower: Basic = sub(nu, &int(1))?;
    let (t, pairs): (Basic, [(Basic, Basic); 2]) = if negative(f, x)? {
        let t: Basic = square_root(&neg(f)?, x)?;
        let pairs = [
            (besseli(nu, &t)?, besseli(&lower, &t)?),
            (besselk(nu, &t)?, neg(&besselk(&lower, &t)?)?),
        ];
        (t, pairs)
    } else {
        let t: Basic = square_root(f, x)?;
        let pairs = [
            (besselj(nu, &t)?, besselj(&lower, &t)?),
            (bessely(nu, &t)?, bessely(&lower, &t)?),
        ];
        (t, pairs)
    };
    let (rational, rest) = rational_part(&prefactor, x)?;
    let (rational_t, rest_t) = rational_part(&t, x)?;
    let mut found: Vec<Basic> = Vec::new();
    for (first, second) in &pairs {
        let one: Basic = mul(&normal(&mul(&rational, &big_p)?)?, first)?;
        let coefficient: Basic = normal(&times(&[rational.clone(), big_q.clone(), rational_t.clone()])?)?;
        let other: Basic = times(&[coefficient, rest_t.clone(), second.clone()])?;
        let terms: Basic = mul(&rest, &add(&[one, other])?)?;
        let factored = guarded(|| crate::core::exprtools::factor_terms(&terms, false, false, false, true))?;
        found.push(without_constant(&factored.unwrap_or(terms), x)?);
    }
    Ok(Some(found))
}

/// The two solutions `exp(Integral(h)) M_{kappa, +-mu}(f)` (`W` for the second
/// where `2 mu` is an integer; see the module) of `y'' + p y' + q y = 0` whose
/// normal form is that of the pullback (`whittaker_solutions_of`).
pub fn whittaker_solutions_of(found: &WhittakerPullback, p: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let (mut f, mut kappa) = (found.f.clone(), found.kappa.clone());
    if negative(&f, x)? {
        // M_{kappa, mu}(f) and M_{-kappa, mu}(-f) are proportional (DLMF 13.14.10)
        f = normal(&neg(&f)?)?;
        kappa = neg(&kappa)?;
    }
    let f1: Basic = diff(&f, x)?;
    let base: Basic = sub(&half_of(&neg(p)?)?, &div(&diff(&f1, x)?, &mul(&int(2), &f1)?)?)?;
    let half: Basic = Basic::half();
    let mu: Basic = sqrt_parameter(&found.mu2)?;
    let kummer = |mu: &Basic| -> PolyResult<Option<Basic>> {
        let power: Basic = div(&mul(&add(&[mu.clone(), half.clone()])?, &f1)?, &f)?;
        let h: Basic = add(&[sub(&base, &half_of(&f1)?)?, power])?;
        let Some(prefactor) = exp_integral(&h, x)? else {
            return Ok(None);
        };
        let upper: Basic = add(&[sub(mu, &kappa)?, half.clone()])?;
        let lower: Basic = add(&[int(1), mul(&int(2), mu)?])?;
        Ok(Some(finished(&mul(&prefactor, &hyper(&[upper], &[lower], &f)?)?, x)?))
    };
    let Some(first) = kummer(&mu)? else {
        return Ok(None);
    };
    let second: Option<Basic> = if is(&mul(&int(2), &mu)?, Predicate::integer) != Some(true) {
        kummer(&neg(&mu)?)?
    } else {
        match exp_integral(&base, x)? {
            None => None,
            Some(prefactor) => Some(finished(&mul(&prefactor, &whittaker_second(&kappa, &mu, &f)?)?, x)?),
        }
    };
    Ok(second.map(|second| vec![first, second]))
}

/// Two independent solutions of `a y'' + b y' + c y = 0` (`a, b, c` rational in
/// `x`) in Bessel functions of the square root of a rational function or in
/// Whittaker functions of a rational function, or `None` when the normal form
/// of the equation is that of no such pullback (see the module for the method
/// and its scope).
///
/// Choices (`docs/conventions.md`, *Bessel and Whittaker functions of a
/// rational argument*): the modified functions `besseli`, `besselk` of
/// `sqrt(-f)` where `f` has a negative leading sign; `besselj` of `-nu` as the
/// second solution where `nu` is known not to be an integer, `bessely`
/// otherwise; `M_{kappa, -mu}` as the second Whittaker solution unless `2 mu` is
/// a known integer (generic in a symbolic `mu`, as `special`); after a gauge
/// transformation, the two solutions with `Z_nu` and `Z_(nu - 1)`, `Z` either
/// `besselj` and `bessely` or `besseli` and `besselk` (an integer order may come
/// out as `0` and `1`, `J_2'` written with `J_0` and `J_1`)
/// (`pullback_solutions`).
pub fn pullback_solutions(a: &Basic, b: &Basic, c: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let form = guarded(|| {
        let p: Basic = normal(&div(b, a)?)?;
        let q: Basic = normal(&div(c, a)?)?;
        let r: Basic = normal_form(&p, &q, x)?;
        Ok((p, r))
    })?;
    let Some((p, r)) = form else {
        return Ok(None);
    };
    if let Some(bessel) = bessel_pullback(&r, x)? {
        return bessel_solutions_of(&bessel, &p, x);
    }
    if let Some(whittaker) = whittaker_pullback(&r, x)? {
        return whittaker_solutions_of(&whittaker, &p, x);
    }
    Ok(crate::timeout::attempt_within(crate::settings::settings().timeout, || gauge_solutions(&r, &p, x))?.flatten())
}

/// The solutions through a gauge transformation of a pullback of Bessel's
/// equation (`_gauge_solutions`).
fn gauge_solutions(r: &Basic, p: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    if RationalFunction::of(r, x)?.is_none() {
        return Ok(None);
    }
    let invariant: Invariant = Invariant::new(r, x)?;
    if !invariant.valid {
        return Ok(None);
    }
    for (f, nu) in bessel_gauge_candidates(&invariant)? {
        let s: Basic = bessel_invariant(&f, &normal(&powi(&nu, 2)?)?, x)?;
        if let Some(gauge) = projective_gauge(r, &s, x)? {
            return bessel_gauge_solutions(&f, &nu, &gauge, p, x);
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn low(values: &[i64]) -> Coefficients {
        values.iter().map(|v| Rat::from(*v)).collect()
    }

    #[test]
    fn cartesian_products() {
        let found: Vec<Vec<usize>> = Cartesian::new(vec![2, 1, 2]).collect();
        assert_eq!(found, vec![vec![0, 0, 0], vec![0, 0, 1], vec![1, 0, 0], vec![1, 0, 1]]);
        assert_eq!(
            Cartesian::new(Vec::new()).collect::<Vec<_>>(),
            vec![Vec::<usize>::new()]
        );
        assert_eq!(Cartesian::new(vec![2, 0]).count(), 0);
    }

    #[test]
    fn rational_functions() {
        // (x**2 - 1)/(2*x + 2) = (x - 1)/2, its value and slope at 3
        let f = RationalFunction::new(low(&[-1, 0, 1]), low(&[2, 2]));
        assert_eq!(f.num, vec![rat(-1, 2), rat(1, 2)]);
        assert_eq!(f.den, low(&[1]));
        assert_eq!(f.taylor(&Rat::from(3), 3), Some(vec![Rat::ONE, rat(1, 2), Rat::ZERO]));
        assert_eq!(f.diff(), RationalFunction::constant(rat(1, 2)));
        assert!(f.minus(&f).is_zero());
        assert_eq!(f.times(&f.inverse().unwrap()), RationalFunction::constant(Rat::ONE));
        assert_eq!(shifted(&low(&[1, 2, 1]), &Rat::from(1), 4), low(&[4, 4, 1, 0]));
    }

    #[test]
    fn nullspace_of_fractions() {
        let rows = vec![low(&[1, 2, 3]), low(&[2, 4, 6])];
        assert_eq!(
            fraction_nullspace(rows, 3).unwrap(),
            vec![low(&[-2, 1, 0]), low(&[-3, 0, 1])]
        );
    }

    /// Airy's equation, Bessel's equation of an argument with a gauge
    /// transformation, Whittaker's of `x + 1/x`: the values of the Python
    /// doctests.
    #[test]
    fn pullbacks_of_the_reference() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let airy = bessel_pullback(&x, &x).unwrap().unwrap();
        assert_eq!(
            (airy.f.to_string(), airy.nu2.to_string()),
            ("-4*x**3/9".into(), "1/9".into())
        );
        let f: Basic = add(&[x.clone(), powi(&x, -1).unwrap()]).unwrap();
        let r: Basic = whittaker_invariant(&f, &int(2), &number(1, 9), &x).unwrap();
        let found = whittaker_pullback(&r, &x).unwrap().unwrap();
        assert_eq!(found.f.to_string(), "(x**2 + 1)/x");
        assert_eq!((found.kappa, found.mu2), (int(2), number(1, 9)));
        // J_1 and J_0
        let at = |c: Basic| add(&[int(-1), mul(&c, &powi(&x, -2).unwrap()).unwrap()]).unwrap();
        let gauge = projective_gauge(&at(number(3, 4)), &at(number(-1, 4)), &x)
            .unwrap()
            .unwrap();
        assert_eq!(gauge.r, Basic::one());
        assert_eq!(gauge.a.to_string(), "-1/(2*x)");
        assert_eq!(gauge.b, Basic::one());
    }

    /// The doctests of `pullback_solutions`: a rational argument, an integral
    /// with a parameter, a gauge transformation, Airy's equation.
    #[test]
    fn solutions_of_the_reference() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let parsed = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let cases: [([&str; 3], &str); 4] = [
            (
                [
                    "x*(x**2 + 1)**2",
                    "(x**2 - 1)*(x**2 + 1)",
                    "4*x**3*((x**2 + 1)**2 - n**2)",
                ],
                "besselj(n, x**2 + 1); bessely(n, x**2 + 1)",
            ),
            (
                ["x", "2", "-1"],
                "besseli(1, 2*sqrt(x))/sqrt(x); besselk(1, 2*sqrt(x))/sqrt(x)",
            ),
            (
                ["x**2*(x**2 - 1/9)", "x*(x**2 - 1/3)", "(x**2 - 1/9)**2 - x**2 - 1/9"],
                "3*besselj(-2/3, x) - besselj(1/3, x)/x; 3*bessely(-2/3, x) - bessely(1/3, x)/x",
            ),
            (
                ["1", "0", "-x"],
                "sqrt(x)*besseli(1/3, 2*x**(3/2)/3); sqrt(x)*besselk(1/3, 2*x**(3/2)/3)",
            ),
        ];
        for ([a, b, c], expected) in cases {
            let found = pullback_solutions(&parsed(a), &parsed(b), &parsed(c), &x)
                .unwrap()
                .unwrap();
            let texts: Vec<String> = found.iter().map(|s| s.to_string()).collect();
            assert_eq!(texts.join("; "), expected);
        }
    }

    // TEMPORARY-BEGIN
    #[test]
    fn temporary_cases() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let parsed = |text: &str| crate::core::parsing::parse(text, true).unwrap();
        let cases = std::fs::read_to_string("../../target/cases.txt").unwrap();
        let mut bad = 0;
        for line in cases.lines() {
            let f: Vec<&str> = line.split('|').collect();
            let (a, b, c) = (parsed(f[2]), parsed(f[3]), parsed(f[4]));
            let started = std::time::Instant::now();
            let found = if f[0] == "P" {
                pullback_solutions(&a, &b, &c, &x)
            } else {
                let degree: usize = f[1].parse().unwrap();
                crate::solvers::hypergeometric_pullbacks::hypergeometric_pullback_solutions(
                    &a, &b, &c, &x, degree, None,
                )
            };
            let shown = match found {
                Ok(None) => "NONE".to_string(),
                Ok(Some(v)) => v.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("; "),
                Err(e) => format!("ERROR {:?}", e),
            };
            let same = shown == f[5];
            println!(
                "{} {:.2}s {}",
                same,
                started.elapsed().as_secs_f64(),
                &line[..line.len().min(90)]
            );
            if !same {
                bad += 1;
                println!("   python {}\n   rust   {}", f[5], shown);
            }
        }
        assert_eq!(bad, 0);
    }
    // TEMPORARY-END
}
