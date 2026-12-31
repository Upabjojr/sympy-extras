//! Port of `sympy_extras/integrals/risch/algebraic_exponential.py`.
//!
//! Exponentials and tangents over an algebraic base: the Risch algorithm in
//! the towers `E(\theta_1, \ldots, \theta_r)` of exponentials (and of one
//! tangent) of algebraic functions over the function field `E = C(x, y)` of
//! an algebraic curve, `y` a primitive element of the radicals of the
//! integrand: `x e^{\sqrt{x^3 + 1}}`, `e^{\sqrt x}/\sqrt{x^3 + 1}`,
//! `e^{x^{1/3} + \sqrt x}`, `\sin(\sqrt{x^3 + 1})`, `\tan(\sqrt{x^3 + 1})`.
//!
//! **The exponential case.** Let the integrand be
//!
//!
//! ```text
//! f = a_0 + \sum_{V} a_V e^{V},
//! ```
//!
//! a finite sum over pairwise distinct exponents `V \in E` which are not
//! constant (products of the exponentials of the integrand, their arguments
//! algebraic functions written in the radicals of `E`), with coefficients
//! `a_V, a_0 \in E`. A nonconstant `V \in E` gives a monomial `e^V` over
//! `E`: if `n\,DV = Dv/v` for an integer `n \ne 0` and `v \in E`, the
//! differential `n\,dV` would have simple poles only, while `dV` has a pole
//! of order two or more at every pole of `V` (an exact differential has no
//! residue) and `V` has a pole somewhere; so `e^V` is transcendental over
//! `E` and adds no constant (\[Bronstein\] Theorem 5.1.2; \[Risch\]). The same
//! holds for every `\mathbb{Z}`-combination of exponents which is not
//! constant, so the exponentials generate a tower `E(e^{w_1}, \ldots,
//! e^{w_r})` of hyperexponential monomials (`w` a basis of the module of the
//! exponents modulo the constants), in which `f` is a Laurent polynomial. By
//! Liouville's theorem and the structure of the integrals of Laurent
//! polynomials in a hyperexponential monomial (\[Bronstein\] section 5.9, the
//! theorem behind `IntegrateHyperexponentialPolynomial`, applied from the
//! top of the tower down), **`\int f` is elementary if and only if every
//! Risch differential equation**
//!
//!
//! ```text
//! D b_V + (D V)\, b_V = a_V
//! ```
//!
//! **has a solution `b_V \in E`, and `\int a_0` is elementary over `E`**;
//! then `\int f = \sum_V b_V e^V + \int a_0`. Exponents which differ by a
//! nonzero constant `c` (a rational number here) are kept apart: their
//! coefficients are multiplied by `e^c`, and the numbers `e^c` for distinct
//! rational `c` are linearly independent over the algebraic numbers
//! (Lindemann–Weierstrass), so the equation of the component splits into
//! one equation per exponent, with coefficients in `E`. The solution `b_V`
//! is unique: the homogeneous equation has the solutions `c e^{-V}`, none
//! algebraic.
//!
//! **The Risch differential equation on the curve.** Let `v = V` and `\nu_P`
//! the order at a place `P` of `E` (ramification index `e_P`). Written with
//! differentials the equation is `db + b\,dv = a\,dx`, and `dv` has order
//! `\ge 0` at the places where `v` is regular and `\le -2` at its poles. At a
//! finite place where `v` is regular, a pole of order `m` of `b` gives
//! `\nu_P(db) = -m - 1 < \nu_P(b\,dv)`, so that `\nu_P(b) \ge \min(0,
//! \nu_P(a) + e_P)`; at a pole of `v`, `\nu_P(b\,dv) < \nu_P(db)`, so that
//! `\nu_P(b) = \nu_P(a) + \nu_P(dx) - \nu_P(dv) \ge \nu_P(a) + e_P + 1`.
//! Hence `Q b` is integral for `Q = \gcd(d_a, d_a')`, `d_a` the denominator
//! of `a` in an integral basis. Above `x = \infty`, `\nu_P(dx) = -e_P - 1`
//! and the same comparison gives `\nu_P(b) \ge \min(0, \nu_P(a) - e_P)`:
//! the pole order of `b` at infinity (in units of the degree in `x`) is at
//! most `M = \max(0, k_a + 1)`, `k_a` that of `a`. In an integral basis `w`
//! normal at infinity with pole orders `k_i`
//! (`sympy_extras.polys.functionfields.FunctionField.normal_basis`),
//! every solution is therefore
//!
//!
//! ```text
//! b = \frac{1}{Q} \sum_i B_i w_i, \qquad \deg B_i \le M + \deg Q - k_i,
//! ```
//!
//! and the equation is a linear system over the constants for the
//! coefficients of the polynomials `B_i` (no cancellation case: `dv` never
//! has a simple pole). No solution of the system proves that `\int f` is not
//! elementary. This is the Risch differential equation on an algebraic curve
//! of \[Risch\] and \[Davenport\] in the special case where the coefficient is
//! an exact differential, for which the bounds are explicit.
//!
//! **The tangent case.** For `\theta = \tan V`, `V \in E` nonconstant
//! (`D\theta = DV (1 + \theta^2)`; a monomial over `E` by the same argument
//! with `2\sqrt{-1}\,n\,dV = dv/v`, \[Bronstein\] Theorem 5.10.1), a
//! polynomial `p = \sum_{i \le m} a_i \theta^i` with `a_i \in E` is reduced
//! by the polynomial reduction of \[Bronstein\] section 5.4 (`\deg_\theta
//! D\theta = 2`: the term `a_m \theta^{m-1}/((m - 1) DV)` removes the leading
//! term, no differential equation) to `r_1 \theta + r_0`; by the theorem
//! behind `IntegrateHypertangentPolynomial` (\[Bronstein\] section 5.10)
//! the integral is elementary only if `c = r_1/(2 DV)` is a constant, and
//! then `\int p = q + c \log(1 + \theta^2) + \int r_0`, `r_0 \in E`.
//! A proper part `N/(1 + \theta^2)^m` (the only special polynomial is `1 +
//! \theta^2`: `\cos^2 V = 1/(1 + \tan^2 V)`) is reduced as in
//! `IntegrateHypertangentReduced` (\[Bronstein\] section 5.10): the
//! coefficient `\alpha = N(\sqrt{-1})/(2\sqrt{-1})^j` of `(\theta -
//! \sqrt{-1})^{-j}` can only come from `D(c\,(\theta - \sqrt{-1})^{-j})`,
//! whose coefficient is `Dc - 2\sqrt{-1}\,j\,DV c` (the logarithm of `\theta \mp
//! \sqrt{-1}` has no pole there), so the integral is elementary only if each
//! equation `Dc - 2\sqrt{-1}\,j\,(DV) c = \alpha` has a solution in
//! `E(\sqrt{-1})`, `j = m, \ldots, 1`; the solution and its conjugate
//! remove the poles at both roots. **Other denominators** in `\theta`
//! (`\cot V = 1/\theta`, `1/(1 + \tan V)`) are normal (coprime to their
//! derivative and to `1 + \theta^2`): the partial fractions against the
//! special part, then the Hermite reduction of \[Bronstein\] section 5.3
//! (Mack's linear version) in `E[\theta]`, leave a simple part `a/d`, `d`
//! squarefree; by the residue criterion (Rothstein, Trager; \[Bronstein\]
//! Theorem 5.6.1, `ResidueReduce`) its integral is elementary only if the
//! roots of `R(z) = \operatorname{res}_\theta(d, a - z\,Dd) \in E[z]` are
//! constants, and then it is `\sum_{R(\alpha) = 0} \alpha \log \gcd(d, a -
//! \alpha Dd)` plus the integral of a polynomial of degree one, which goes
//! to the polynomial part. `R` is interpolated from its values at `z = 0,
//! \ldots, \deg d` (resultants over the field `E` by the Euclidean
//! algorithm); roots which are constant but not rational are not written
//! (`None`).
//!
//! **A tangent with exponentials.** For real exponents `W`, `e^W` is a
//! monomial over `E(\theta)`, `\theta = \tan V` (`W - 2\sqrt{-1}\,rV`
//! is not constant), so that the theorem above holds over `E(\theta)`: each
//! `Db + W'b = a_W` needs a solution `b \in E(\theta)`. For `a_W` a
//! polynomial in `\theta` the solutions are polynomials of degree `\deg
//! a_W - 1` (or in `E` when `a_W \in E`; none when `\deg a_W = 1`): the
//! coefficient of `\theta^k` of `Db + W'b` is `b_k' + W'b_k + (k + 1) V'
//! b_{k+1} + (k - 1) V' b_{k-1}`, which gives `b_n, \ldots, b_1` without
//! solving anything, one condition, and one Risch differential equation on
//! the curve for `b_0` (\[Bronstein\] section 6.5, the polynomial case over a
//! hypertangent monomial). The coefficient without exponential is a rational
//! function of `\theta`, integrated as above.
//!
//! **Logarithms in the coefficients.** Logarithms `t_i = \log u_i` of
//! rational functions `u_i` whose orders at the irreducible factors are
//! linearly independent are independent primitive monomials over `E`
//! (Kolchin–Ostrowski, with traces down to `\mathbb{Q}(x)`), and `e^W` stays
//! a monomial over `E(t_1, \ldots, t_k)`; for coefficients `a_W` polynomial
//! in the `t_i` the solutions of `Db + W'b = a_W` are polynomials of total
//! degree at most that of `a_W`, each coefficient `b_\beta` (from the top
//! degree down) the solution of a Risch differential equation on the curve
//! with the right-hand side `a_\beta - \sum_i (\beta_i + 1) Dt_i
//! b_{\beta + e_i}`. The coefficient without exponential, a polynomial in
//! logarithms over the curve, goes to `risch.risch_integrate_separate`.
//!
//! **Parameters.** With symbolic parameters `a, b, \ldots` the field of
//! constants is `C = \mathbb{Q}(a, b, \ldots)` (the curve of
//! `sympy_extras.integrals.curves_parametric.ParametricIntegrand`),
//! and the theorem holds over it (a solution with constants algebraic over
//! `C` gives one over `C`: the equations are linear over `C`). The answers
//! are for generic values of the parameters, as in the Risch algorithm and
//! on the curves with parameters: the elementary part is an antiderivative
//! where it is defined, and a verdict *not elementary* holds for all values
//! but those where a polynomial in the parameters vanishes
//! (`e^{a\sqrt{x^3 + 1}}` is `1` at `a = 0`). Real exponentials only
//! (`exp`, `sinh`, `cosh`), without tangents or logarithms.
//!
//! **Sines and cosines** of algebraic functions are written through
//! `e^{\pm \sqrt{-1}\, V}`, with the constants `\mathbb{Q}(\sqrt{-1})`; for a
//! real integrand the coefficients of conjugate exponents are conjugate and
//! the answer is written back with `\cos` and `\sin`.
//!
//! **Radicals hidden in transcendental functions.** `e^{q L(u)}` for a
//! rational `q`, `u` algebraic and `L` one of `\operatorname{atanh}`,
//! `\operatorname{acoth}` is an algebraic function (`e^{2 L(u)}` is `(1 +
//! u)/(1 - u)`, `(u + 1)/(u - 1)`), which the differential extension of
//! `risch` refuses ("Cannot integrate over algebraic extensions").
//! With one `L(u)`, `u` rational, the integrand is a rational function of `x`
//! and of `w = e^{2 L(u)/n}`, a root of `y^n = R`, `R = e^{2 L(u)}`: it is
//! integrated with the principal root `R^{1/n}` in the place of `w`, and when
//! `y^n - R` is irreducible over `\overline{\mathbb{Q}}(x)` the two are
//! conjugate, so that the answer (rational in `x` and the root, with
//! logarithms and arc tangents) holds with `w`, written back in its place
//! (`\int e^{\operatorname{atanh}(x)/2} dx` is written with
//! `e^{\operatorname{atanh}(x)/2}`). Otherwise `e^{q L(u)}` is the product
//! `(1 + v)^{q/2} (1 - v)^{-q/2}` of principal powers (`v = u`, or `1/u` for
//! `acoth`), the same function at every point. `\tan(k \arctan(u)/2)`,
//! `k` odd, is a rational function of `\tan(\arctan(u)/2) = u/(1 + \sqrt{1 +
//! u^2})` and `e^{\sqrt{-1}\,k \arctan u} = ((1 + \sqrt{-1}\,u)/\sqrt{1 +
//! u^2})^k`, both off the cuts of the arc tangent.
//!
//! **The component `a_0`** (and the remainders `r_0`) is a purely algebraic
//! integrand, which `risch.risch_integrate_separate` integrates (the
//! changes of variable of `algebraic`, Trager's algorithm of
//! `sympy_extras.integrals.curves` and `sympy_extras.integrals.trager`).
//!
//! The answers are exact: `b_V` is checked to solve its equation in `E`, and
//! an element of `E` written in the radicals of the integrand is the same
//! function, the radicals being principal roots on which the derivation of
//! `E` acts as the derivative does. A `NonElementaryIntegral` in the
//! result holds the components proved not elementary (the theorem above).
//! What is not done (`None`, the caller then raises
//! `NotImplementedError`): constants other than rational numbers (and
//! `\sqrt{-1}` from the trigonometric functions), parameters with sines,
//! cosines, tangents or logarithms, exponentials
//! inside radicals or of transcendental functions, logarithms of algebraic
//! functions which are not rational, or dependent, or in the denominators,
//! denominators which are not monomials in the exponentials, residues of the
//! tangent which are constant but not rational, a tangent together with
//! sines and cosines, with another tangent, or with exponentials whose
//! coefficients have denominators in it, and several constant exponents of
//! which two or more are not elementary.
//!
//! # References
//!
//! - \[Bronstein\] M. Bronstein, *Symbolic Integration I: Transcendental
//!   Functions*, 2nd edition, Springer, 2005, sections 5.1 (Liouville's
//!   theorem, monomials), 5.4 (polynomial reduction), 5.9
//!   (hyperexponential case) and 5.10 (hypertangent case).
//! - \[Risch\] R. H. Risch, *The problem of integration in finite terms*,
//!   Trans. AMS 139 (1969), 167–189; *The solution of the problem of
//!   integration in finite terms*, Bull. AMS 76 (1970), 605–608.
//! - \[Davenport\] J. H. Davenport, *The Risch differential equation
//!   problem*, SIAM J. Comput. 15 (1986), 903–918; *On the Integration of
//!   Algebraic Functions*, LNCS 102, Springer, 1981.

#![allow(clippy::type_complexity, clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use super::mixed_exponential::{integrate_exponential_of_radical, integrate_mixed_radicals};
use super::risch::{
    add, atoms, exp, expand_trig, int, is_fn, is_non_elementary, is_rational_function, log, mul,
    non_elementary_integral, pw, risch_integrate_separate, small_rational, tan, unique_dummy, unsupported_constant,
    xrep,
};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{
    as_coeff_mul, as_numer_denom, factors_of, is_integer_class, polynomial_like, terms_of, PolynomialKind,
};
use crate::core::function::expand_default as expand;
use crate::core::sorting::sort_key;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::hyperbolic::{cosh, sinh};
use crate::functions::elementary::trigonometric::{cos, cot, sin};
use crate::integrals::curves::{normal_basis, AlgebraicIntegrand, Fraction, KPoly};
use crate::integrals::curves_parametric::{Constant, ConstantField, ParametricIntegrand};
use crate::numbers::{denom, div_floor, div_mod_floor, gcd, lcm, numer, rat, Int, Rat};
use crate::polys::densebasic::dup_degree;
use crate::polys::domains::algebraicfield::AlgebraicField;
use crate::polys::domains::domain::Domain;
use crate::polys::domains::fractionfield::FracElement;
use crate::polys::domains::QQ;
use crate::polys::factortools::dup_qq_factor;
use crate::polys::functionfields::{Element as FieldElement, FunctionField};
use crate::polys::polytools::{cancel, factor_list, sqf_list};
use crate::polys::puiseux::{rationals, Number};
use crate::simplify::radsimp::fraction;

type R = PolyResult<Basic>;
/// An elementary part and a part proved not elementary (or 0).
type Integral = (Basic, Basic);
/// An element of a function field over a number field.
type Element = FieldElement<AlgebraicField>;
/// A function field over a number field.
type NumberCurve = FunctionField<AlgebraicField>;
/// An element of a function field over the rational functions of the parameters.
type ConstantElement = FieldElement<ConstantField>;

/// Where [`integrate_algebraic_exponential`] is called from (`Stage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    First,
    Last,
    Any,
}

/// The field `Q(sqrt(-1))` of the constants of the trigonometric integrands
/// (`GAUSSIAN_RATIONALS`).
pub fn gaussian_rationals() -> PolyResult<AlgebraicField> {
    AlgebraicField::new(vec![Rat::ONE, Rat::ZERO, Rat::ONE], Basic::imaginary_unit())
}

/// Whether Python's `except (ValueError, ZeroDivisionError)` catches the error.
fn is_field_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Value(_) | PolyError::ZeroDivision(_)) && !is_non_elementary(e)
}

fn small(n: &Int) -> PolyResult<i64> {
    i64::try_from(n).map_err(|_| PolyError::NotImplemented(format!("the exponent {} is too large", n)))
}

/// The integer exponent of a power.
fn integer_exponent(e: &Basic) -> Option<Int> {
    if e.is_pow() && is_integer_class(&e.args()[1]) {
        return e.args()[1].as_rational().map(numer);
    }
    None
}

// The Risch differential equation on the curve

/// `_degree`.
fn degree<T>(p: &[T]) -> i64 {
    dup_degree(p) as i64
}

/// The coefficient of `x^k` of the dense polynomial `p` (`_coefficient`).
fn coefficient<K: Domain>(p: &[K::Elem], k: i64, field: &K) -> K::Elem {
    let n: i64 = p.len() as i64 - 1;
    if (0..=n).contains(&k) {
        p[(n - k) as usize].clone()
    } else {
        field.zero()
    }
}

/// The solution `b` in `E` of `b' + g b = a`, where `g = v'` for a nonconstant `v` in
/// `E`, or `None` when there is none (then `a e^v` has no elementary integral)
/// (`solve_rde_on_curve`).
///
/// `basis` is an integral basis of `E` normal at infinity with the pole orders `orders`
/// there; the solutions lie in the space of the bounds of the module documentation,
/// where the equation is a linear system over the constants (a number field, or a field
/// of rational functions of parameters). `NotImplementedError` when the solution of the
/// system does not solve the equation (an internal inconsistency).
pub fn solve_rde_on_curve<K: Domain>(
    e: &FunctionField<K>,
    basis: &[FieldElement<K>],
    orders: &[i64],
    g: &FieldElement<K>,
    a: &FieldElement<K>,
) -> PolyResult<Option<FieldElement<K>>> {
    if e.is_zero(a) {
        return Ok(Some(e.zero()));
    }
    let (k_field, r, kx) = (&e.k, &e.r, &e.kx);
    let coordinates: Vec<FracElement<K::Elem>> = e.coordinates(a, basis)?;
    let mut d_a: Vec<K::Elem> = r.one();
    for c in &coordinates {
        if !c.numer.is_empty() {
            d_a = r.lcm(&d_a, &c.denom);
        }
    }
    // the poles of Q b are bounded by those of a less one: Q = gcd(d_a, d_a')
    let q: Vec<K::Elem> = r.gcd(&d_a, &r.diff(&d_a));
    let degree_q: i64 = degree(&q);
    // the pole order of a at infinity by the normality of the basis
    let mut highest: Option<i64> = None;
    for (c, k) in coordinates.iter().zip(orders) {
        if !c.numer.is_empty() {
            let order: i64 = degree(&r.exquo(&r.mul(&c.numer, &d_a), &c.denom)?) + k;
            highest = Some(highest.map_or(order, |h| h.max(order)));
        }
    }
    let Some(highest) = highest else {
        return Err(PolyError::Value("max() arg is an empty sequence".to_string()));
    };
    let k_a: i64 = highest - degree(&d_a);
    let m: i64 = (k_a + 1).max(0);
    // the columns: x^j w_i / Q, j <= M + deg Q - k_i
    let mut columns: Vec<(usize, u64)> = Vec::new();
    for (i, k) in orders.iter().enumerate() {
        for j in 0..(m + degree_q - k + 1).max(0) {
            columns.push((i, j as u64));
        }
    }
    if columns.is_empty() {
        return Ok(None);
    }
    let q2: Vec<K::Elem> = r.mul(&q, &q);
    let dq: Vec<K::Elem> = r.diff(&q);
    // L(w_i)/Q = (w_i' + g w_i)/Q and w_i, by their coordinates in the powers of Y
    let used: BTreeSet<usize> = columns.iter().map(|(i, _)| *i).collect();
    let mut us: BTreeMap<usize, Vec<FracElement<K::Elem>>> = BTreeMap::new();
    let inverse_q: FracElement<K::Elem> = kx.new_element(r.one(), q.clone())?;
    for i in &used {
        let w: &FieldElement<K> = &basis[*i];
        let image: FieldElement<K> = e.add(&e.derivative(w)?, &e.mul(g, w));
        us.insert(*i, e.scaled(&image, &inverse_q).coefficients);
    }
    let x_poly: Vec<K::Elem> = vec![k_field.one(), k_field.zero()];
    let mut rows: Vec<Vec<K::Elem>> = Vec::new();
    for (l, a_l) in a.coefficients.iter().enumerate() {
        crate::timeout::check()?;
        // the common denominator of the coordinate l of every column and of a
        let mut common: Vec<K::Elem> = r.one();
        for i in &used {
            let (u, w) = (&us[i][l], &basis[*i].coefficients[l]);
            if !u.numer.is_empty() {
                common = r.lcm(&common, &u.denom);
            }
            if !w.numer.is_empty() {
                common = r.lcm(&common, &r.mul(&w.denom, &q2));
            }
        }
        if !a_l.numer.is_empty() {
            common = r.lcm(&common, &a_l.denom);
        }
        let mut numerators: Vec<Vec<K::Elem>> = Vec::new();
        for (i, j) in &columns {
            let (u, w) = (&us[i][l], &basis[*i].coefficients[l]);
            let mut total: Vec<K::Elem> = r.zero();
            let power: Vec<K::Elem> = r.pow(&x_poly, *j);
            if !u.numer.is_empty() {
                let scale: Vec<K::Elem> = r.exquo(&common, &u.denom)?;
                total = r.add(&total, &r.mul(&power, &r.mul(&u.numer, &scale)));
            }
            if !w.numer.is_empty() {
                // D(x^j/Q) = (j x^(j-1) Q - x^j Q')/Q^2
                let mut derivative: Vec<K::Elem> = r.mul(&power, &r.neg(&dq));
                if *j > 0 {
                    let lower: Vec<K::Elem> = r.mul(&r.pow(&x_poly, j - 1), &r.from_int(*j as i64));
                    derivative = r.add(&derivative, &r.mul(&lower, &q));
                }
                let scale: Vec<K::Elem> = r.exquo(&common, &r.mul(&w.denom, &q2))?;
                total = r.add(&total, &r.mul(&derivative, &r.mul(&w.numer, &scale)));
            }
            numerators.push(total);
        }
        let mut rhs: Vec<K::Elem> = r.zero();
        if !a_l.numer.is_empty() {
            rhs = r.mul(&a_l.numer, &r.exquo(&common, &a_l.denom)?);
        }
        let top: i64 = numerators.iter().map(|p| degree(p)).fold(degree(&rhs), i64::max);
        for k in 0..=top {
            let mut row: Vec<K::Elem> = numerators.iter().map(|p| coefficient(p, k, k_field)).collect();
            row.push(k_field.neg(&coefficient(&rhs, k, k_field)));
            if row.iter().any(|c| !k_field.is_zero(c)) {
                rows.push(row);
            }
        }
    }
    let size: usize = columns.len();
    let kernel: Vec<Vec<K::Elem>> = k_field.nullspace(&rows, size + 1)?;
    let Some(vector) = kernel.iter().find(|v| !k_field.is_zero(&v[size])) else {
        return Ok(None);
    };
    let scale: K::Elem = k_field.invert(&vector[size])?;
    let mut b: FieldElement<K> = e.zero();
    for ((i, j), c) in columns.iter().zip(vector) {
        let value: K::Elem = k_field.mul(c, &scale);
        if !k_field.is_zero(&value) {
            let factor: FracElement<K::Elem> = kx.new_element(r.mul(&vec![value], &r.pow(&x_poly, *j)), q.clone())?;
            b = e.add(&b, &e.scaled(&basis[*i], &factor));
        }
    }
    if !e.is_zero(&e.sub(&e.add(&e.derivative(&b)?, &e.mul(g, &b)), a)) {
        return Err(PolyError::NotImplemented(
            "the solution of the linear system does not solve the differential equation".to_string(),
        ));
    }
    Ok(Some(b))
}

// The function field of the radicals

/// `expr` with every power `base**(p/r)` replaced by `symbol**(p*q/r)` (the generator
/// `symbol` standing for `base**(1/q)`) (`_rewrite_radical`).
fn rewrite_radical(expr: &Basic, base: &Basic, symbol: &Basic, q: u32) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(expr, &|n| n.is_pow() && n.args()[0] == *base) {
        if let Some(r) = node.args()[1].as_rational() {
            let exponent: Int = div_floor(&(numer(r) * Int::from(q)), &denom(r));
            rule.push((node.clone(), pw(symbol, &Basic::integer(exponent))?));
        }
    }
    if rule.is_empty() {
        return Ok(expr.clone());
    }
    xrep(expr, &rule)
}

/// The function field `E` of the radicals of the integrand over the constants `K` (the
/// rationals, or `Q(sqrt(-1))` when `gaussian`), with an integral basis normal at
/// infinity: the expressions in `x` and the radicals (free of `sqrt(-1)`) as elements,
/// the elements as expressions in the same radicals. `ValueError` when the radicals have
/// no such field (dependent radicals, other constants) (`_Field`).
struct CurveField {
    integrand: Rc<AlgebraicIntegrand>,
    gaussian: bool,
    e: NumberCurve,
    orders: Vec<i64>,
    basis: Vec<Element>,
}

impl CurveField {
    fn new(radicals: &Basic, x: &Basic, gaussian: bool) -> PolyResult<CurveField> {
        let integrand: AlgebraicIntegrand = AlgebraicIntegrand::new(radicals, x)?;
        let plain: &NumberCurve = &integrand.field;
        let constants: AlgebraicField = if gaussian { gaussian_rationals()? } else { rationals() };
        let e: NumberCurve = FunctionField::new(&plain.curve, &plain.x, &plain.y, constants)?;
        // the basis computed over the plain rationals and lifted (the rationals
        // are elements of every number field as they are)
        let (basis, orders) = normal_basis(plain)?;
        Ok(CurveField {
            integrand: Rc::new(integrand),
            gaussian,
            e,
            orders,
            basis,
        })
    }

    /// The same curve over the constants `Q(sqrt(-1))` (`over`). The elements of the
    /// field over the rationals are elements of the new one as they are (`embed`).
    fn over_gaussian(&self) -> PolyResult<CurveField> {
        let plain: &NumberCurve = &self.integrand.field;
        Ok(CurveField {
            integrand: Rc::clone(&self.integrand),
            gaussian: true,
            e: FunctionField::new(&plain.curve, &plain.x, &plain.y, gaussian_rationals()?)?,
            orders: self.orders.clone(),
            basis: self.basis.clone(),
        })
    }

    /// The element of an expression rational in `x` and the radicals (`element`).
    fn element(&self, expr: &Basic) -> PolyResult<Element> {
        let mut rewritten: Basic = expr.clone();
        for g in &self.integrand.generators {
            rewritten = rewrite_radical(&rewritten, &g.base, &g.symbol, g.q)?;
        }
        Ok(self.e.element_of(self.integrand.to_field(&rewritten)?.coefficients))
    }

    /// `constant`.
    fn constant(&self, c: Number) -> Element {
        let ring: KPoly = if self.e.k.is_zero(&c) { Vec::new() } else { vec![c] };
        self.e.element_of(vec![self.e.kx.from_ring(&ring)])
    }

    /// The element `sqrt(-1)` of the Gaussian case.
    fn i_unit(&self) -> Element {
        self.constant(vec![Rat::ONE, Rat::ZERO])
    }

    /// The rational number `q` as an element of the field (`_rational_element`).
    fn rational_element(&self, q: &Rat) -> Element {
        self.constant(if q.is_zero() { Vec::new() } else { vec![q.clone()] })
    }

    /// `e` times the integer `n`.
    fn times_integer(&self, e: &Element, n: &Int) -> Element {
        self.e.scaled(e, &self.e.kx.from_integer(n))
    }

    /// The element written in the radicals of the integrand (`expr`).
    fn expr(&self, e: &Element) -> R {
        let kx = &self.e.kx;
        let unit: Fraction = kx.from_ring(&self.e.unit);
        let mut coordinates: Vec<Fraction> = Vec::new();
        let mut scale: Fraction = kx.one();
        for c in &e.coefficients {
            coordinates.push(kx.mul(c, &scale));
            scale = kx.mul(&scale, &unit);
        }
        let theta: Basic = if self.gaussian {
            Basic::imaginary_unit()
        } else {
            Basic::zero()
        };
        self.integrand.radicals_expr(&coordinates, &self.e.k, &theta)
    }

    fn is_constant(&self, e: &Element) -> PolyResult<bool> {
        Ok(self.e.is_zero(&self.e.derivative(e)?))
    }

    /// The value of a constant element (`constant_value`).
    fn constant_value(&self, e: &Element) -> Number {
        e.coefficients[0]
            .numer
            .first()
            .cloned()
            .unwrap_or_else(|| self.e.k.zero())
    }

    /// The expression of a real element (`None` when it is not real) (`_real_expr`).
    fn real_expr(&self, e: &Element) -> PolyResult<Option<Basic>> {
        if !self.gaussian {
            return Ok(Some(self.expr(e)?));
        }
        let (re, im) = self.real_imaginary(e);
        if self.e.is_zero(&im) {
            return Ok(Some(self.expr(&re)?));
        }
        Ok(None)
    }

    /// The real and imaginary parts of an element over `Q(sqrt(-1))`
    /// (`_real_imaginary`).
    fn real_imaginary(&self, e: &Element) -> (Element, Element) {
        let kx = &self.e.kx;
        let conjugated: Element = conjugate(e);
        let half: Fraction = kx.from_ring(&[vec![rat(1, 2)]]);
        let minus_half_i: Fraction = kx.from_ring(&[vec![rat(-1, 2), Rat::ZERO]]);
        (
            self.e.scaled(&self.e.add(e, &conjugated), &half),
            self.e.scaled(&self.e.sub(e, &conjugated), &minus_half_i),
        )
    }
}

/// The complex conjugate of an element `a sqrt(-1) + b` of `Q(sqrt(-1))`
/// (`_conjugate_number`).
fn conjugate_number(c: &Number) -> Number {
    match c.as_slice() {
        [a, b] => vec![-a.clone(), b.clone()],
        _ => c.clone(),
    }
}

/// The complex conjugate of an element over `Q(sqrt(-1))` (of a curve over the
/// rationals) (`_conjugate`).
fn conjugate(e: &Element) -> Element {
    Element {
        coefficients: e
            .coefficients
            .iter()
            .map(|c| FracElement {
                numer: c.numer.iter().map(conjugate_number).collect(),
                denom: c.denom.iter().map(conjugate_number).collect(),
            })
            .collect(),
    }
}

// The integrand as a Laurent polynomial in exponentials

/// The exponential `e^{a + sqrt(-1) b}` a symbol of the expanded integrand stands for
/// (`b` zero for a real exponential), with `atom` the function as the result writes it;
/// `hyperbolic` when the integrand has it through `sinh` and `cosh` only (the result is
/// then written with them) (`_Exponential`).
struct Exponential {
    symbol: Basic,
    real: Basic,
    imaginary: Basic,
    atom: Basic,
    hyperbolic: bool,
}

/// The coefficient of one product of powers of the exponentials, by its real and
/// imaginary parts (expressions in `x` and the radicals) (`_Group`).
struct Group {
    vector: Vec<i64>,
    real: Basic,
    imaginary: Basic,
}

/// A Laurent polynomial in the symbols of the exponentials: the coefficient of each
/// vector of exponents, in the order of appearance.
type Laurent = Vec<(Vec<i64>, Basic)>;

/// `p[key] + c` in place.
fn accumulate(p: &mut Laurent, key: Vec<i64>, c: &Basic) -> PolyResult<()> {
    match p.iter_mut().find(|(k, _)| *k == key) {
        Some(entry) => entry.1 = add(&[entry.1.clone(), c.clone()])?,
        None => p.push((key, c.clone())),
    }
    Ok(())
}

/// `_times`.
fn times(a: &Laurent, b: &Laurent) -> PolyResult<Laurent> {
    let mut product: Laurent = Vec::new();
    for (u, c) in a {
        for (v, d) in b {
            let key: Vec<i64> = u.iter().zip(v).map(|(i, j)| i + j).collect();
            accumulate(&mut product, key, &mul(&[c.clone(), d.clone()])?)?;
        }
    }
    Ok(product)
}

/// `e` as a Laurent polynomial in the `symbols` with coefficients free of them, without
/// expanding the coefficients (`None` when it is not one: a symbol in a denominator
/// which is not a monomial, or under a function or a radical) (`_laurent`).
fn laurent(e: &Basic, symbols: &[Basic]) -> PolyResult<Option<Laurent>> {
    let zero: Vec<i64> = vec![0; symbols.len()];
    if !symbols.iter().any(|s| e.has(s)) {
        return Ok(Some(vec![(zero, e.clone())]));
    }
    if let Some(i) = symbols.iter().position(|s| s == e) {
        let mut unit: Vec<i64> = zero;
        unit[i] = 1;
        return Ok(Some(vec![(unit, Basic::one())]));
    }
    if e.is_add() {
        let mut total: Laurent = Vec::new();
        for a in e.args() {
            let Some(part) = laurent(a, symbols)? else {
                return Ok(None);
            };
            for (key, c) in part {
                accumulate(&mut total, key, &c)?;
            }
        }
        return Ok(Some(total));
    }
    if e.is_mul() {
        let mut product: Laurent = vec![(zero, Basic::one())];
        for a in e.args() {
            let Some(part) = laurent(a, symbols)? else {
                return Ok(None);
            };
            product = times(&product, &part)?;
        }
        return Ok(Some(product));
    }
    if let Some(k) = integer_exponent(e) {
        let Some(base) = laurent(&e.args()[0], symbols)? else {
            return Ok(None);
        };
        let k: i64 = small(&k)?;
        if k < 0 {
            let [(vector, c)] = base.as_slice() else {
                return Ok(None);
            };
            return Ok(Some(vec![(vector.iter().map(|i| k * i).collect(), pw(c, &int(k))?)]));
        }
        let mut result: Laurent = vec![(zero, Basic::one())];
        for _ in 0..k {
            crate::timeout::check()?;
            result = times(&result, &base)?;
        }
        return Ok(Some(result));
    }
    Ok(None)
}

/// `(a, b)` with `e == a + I*b`, `a` and `b` free of `I` (`None` when `I` is not a factor
/// of the terms of the expansion) (`_complex_parts`).
fn complex_parts(e: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let i: Basic = Basic::imaginary_unit();
    let mut real: Vec<Basic> = Vec::new();
    let mut imaginary: Vec<Basic> = Vec::new();
    for term in terms_of(&expand(e)?) {
        let (units, rest): (Vec<Basic>, Vec<Basic>) = factors_of(&term).into_iter().partition(|a| *a == i);
        if rest.iter().any(|a| a.has(&i)) || units.len() > 1 {
            return Ok(None);
        }
        let part: Basic = mul(&rest)?;
        if units.is_empty() {
            real.push(part);
        } else {
            imaginary.push(part);
        }
    }
    Ok(Some((add(&real)?, add(&imaginary)?)))
}

/// The roots `g**(p/q)` (`q > 1`, `g` depending on `x`) of `f` (`_radicals_of`).
fn radicals_of(f: &Basic, x: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = atoms(f, &|node| {
        node.is_pow()
            && node.args()[1].as_rational().is_some()
            && !is_integer_class(&node.args()[1])
            && node.args()[0].has(x)
    });
    found.sort_by_cached_key(sort_key);
    found
}

/// The exponentials of an expansion.
const EXPONENTIAL: [Function; 5] = [
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Sinh,
    Function::Cosh,
];
/// `_TRANSCENDENTAL`.
const TRANSCENDENTAL: [Function; 6] = [
    Function::Exp,
    Function::Sin,
    Function::Cos,
    Function::Sinh,
    Function::Cosh,
    Function::Tan,
];

/// Whether `e` is an algebraic function of `x` with rational constants (radicals of
/// rational functions, nested) (`_is_algebraic`).
fn is_algebraic(e: &Basic, x: &Basic) -> bool {
    atoms(e, &|a| is_fn(a, &TRANSCENDENTAL)).is_empty()
        && polynomial_like(e, std::slice::from_ref(x), PolynomialKind::Algebraic) == Some(true)
        && !e.has(&Basic::imaginary_unit())
}

/// The integrand as `sum_k c_k prod_j T_j^{k_j}`, the `T_j` the exponentials (real and
/// imaginary) of algebraic arguments (`_Expansion`).
struct Expansion {
    exponentials: Vec<Exponential>,
    groups: Vec<Group>,
}

/// The symbol of the exponential of `real + I*imaginary`, a new one when it is not in
/// the list (`symbol_of` in `_expansion`).
fn symbol_of(
    exponentials: &mut Vec<Exponential>,
    real: &Basic,
    imaginary: &Basic,
    hyperbolic: bool,
) -> PolyResult<Basic> {
    if let Some(e) = exponentials
        .iter_mut()
        .find(|e| e.real == *real && e.imaginary == *imaginary)
    {
        if !hyperbolic {
            e.hyperbolic = false;
        }
        return Ok(e.symbol.clone());
    }
    let symbol: Basic = unique_dummy("E");
    let argument: Basic = add(&[real.clone(), mul(&[Basic::imaginary_unit(), imaginary.clone()])?])?;
    exponentials.push(Exponential {
        symbol: symbol.clone(),
        real: real.clone(),
        imaginary: imaginary.clone(),
        atom: exp(&argument)?,
        hyperbolic,
    });
    Ok(symbol)
}

/// The exponentials of `f` (`exp`, and `sin`, `cos`, `sinh`, `cosh` through them) and the
/// coefficients of the products of their powers, or `None` when `f` is not a Laurent
/// polynomial in them with algebraic coefficients (`_expansion`).
fn expansion(f: &Basic, x: &Basic) -> PolyResult<Option<Expansion>> {
    let is_e = |a: &Basic| matches!(a.head(), Head::Exp1);
    let mut nodes: Vec<Basic> = atoms(f, &|a| is_fn(a, &EXPONENTIAL) && a.has(x));
    nodes.sort_by_cached_key(sort_key);
    if nodes.is_empty() {
        return Ok(None);
    }
    // the exponentials of constants (exp(sqrt(x) + 1) is expanded to
    // E*exp(sqrt(x)) on the way): exponents of their own, so that the
    // numbers exp(c) do not enter the field of the coefficients
    let mut constants: Vec<Basic> = atoms(f, &|a| (is_fn(a, &[Function::Exp]) || is_e(a)) && !a.has(x));
    constants.sort_by_cached_key(sort_key);
    nodes.extend(constants);
    let mut exponentials: Vec<Exponential> = Vec::new();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let i: Basic = Basic::imaginary_unit();
    for node in &nodes {
        let argument: Basic = if is_e(node) {
            Basic::one()
        } else {
            node.args()[0].clone()
        };
        let Some((a, b)) = complex_parts(&argument)? else {
            return Ok(None);
        };
        if !(is_algebraic(&a, x) && is_algebraic(&b, x)) {
            return Ok(None);
        }
        if is_e(node) || is_fn(node, &[Function::Exp]) {
            rule.push((node.clone(), symbol_of(&mut exponentials, &a, &b, false)?));
            continue;
        }
        if b != Basic::zero() {
            return Ok(None);
        }
        let is_hyperbolic: bool = is_fn(node, &[Function::Sinh, Function::Cosh]);
        let symbol: Basic = if is_hyperbolic {
            symbol_of(&mut exponentials, &a, &Basic::zero(), true)?
        } else {
            symbol_of(&mut exponentials, &Basic::zero(), &a, false)?
        };
        let inverse: Basic = pw(&symbol, &int(-1))?;
        let odd: bool = is_fn(node, &[Function::Sinh, Function::Sin]);
        let inner: Basic = if odd {
            add(&[symbol, mul(&[int(-1), inverse])?])?
        } else {
            add(&[symbol, inverse])?
        };
        let image: Basic = if is_fn(node, &[Function::Sin]) {
            mul(&[small_rational(-1, 2), i.clone(), inner])?
        } else {
            mul(&[small_rational(1, 2), inner])?
        };
        rule.push((node.clone(), image));
    }
    let g: Basic = xrep(f, &rule)?;
    let symbols: Vec<Basic> = exponentials.iter().map(|e| e.symbol.clone()).collect();
    // the radicals must not contain the exponentials
    let hidden: Vec<Basic> = atoms(&g, &|p| {
        p.is_pow() && !is_integer_class(&p.args()[1]) && symbols.iter().any(|s| p.has(s))
    });
    if !hidden.is_empty() {
        return Ok(None);
    }
    let Some(found) = laurent(&g, &symbols)? else {
        return Ok(None);
    };
    let mut groups: Vec<Group> = Vec::new();
    for (vector, c) in found {
        let Some((real, imaginary)) = complex_parts(&c)? else {
            return Ok(None);
        };
        if !(is_algebraic(&real, x) && is_algebraic(&imaginary, x)) {
            return Ok(None);
        }
        if real != Basic::zero() || imaginary != Basic::zero() {
            groups.push(Group {
                vector,
                real,
                imaginary,
            });
        }
    }
    Ok(Some(Expansion { exponentials, groups }))
}

/// The exponentials with a nonzero exponent in `vector`, with these exponents.
fn used_exponentials<'a>(vector: &[i64], exponentials: &'a [Exponential]) -> Vec<(i64, &'a Exponential)> {
    vector
        .iter()
        .copied()
        .zip(exponentials)
        .filter(|(k, _)| *k != 0)
        .collect()
}

/// The factors `e^{k W}` of the product of the exponentials.
fn atom_powers(used: &[(i64, &Exponential)]) -> PolyResult<Vec<Basic>> {
    used.iter().map(|(k, e)| pw(&e.atom, &int(*k))).collect()
}

/// The sum of the real exponents.
fn real_argument(used: &[(i64, &Exponential)]) -> R {
    let terms: Vec<Basic> = used
        .iter()
        .map(|(k, e)| mul(&[int(*k), e.real.clone()]))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

/// `even cosh(argument) + odd sinh(argument)`.
fn hyperbolic_sum(even: Basic, odd: Basic, argument: &Basic) -> R {
    add(&[mul(&[even, cosh(argument)?])?, mul(&[odd, sinh(argument)?])?])
}

// The integration

/// `(A, N)` with `A` elementary and `N` a proved nonelementary integral or zero, for the
/// algebraic function `e` (by [`risch_integrate_separate`]: the changes of variable and
/// Trager's algorithm); `None` when it is not decided (`_integrate_algebraic_part`,
/// whose exception is `_Undecided`).
fn integrate_algebraic_part(e: &Basic, x: &Basic) -> PolyResult<Option<Integral>> {
    if *e == Basic::zero() {
        return Ok(Some((Basic::zero(), Basic::zero())));
    }
    let (a, n) = match risch_integrate_separate(e, x, None, "log", None, "piecewise") {
        Ok(found) => found,
        Err(error) if unsupported_constant(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    if matches!(n.head(), Head::NonElementaryIntegral) {
        return Ok(Some((a, n.args()[0].clone())));
    }
    Ok(Some((a, Basic::zero())))
}

/// The integral with the terms `elementary` and the proved nonelementary terms `rest`
/// found so far, and the components with a constant exponent `pieces`: `kappa*alpha`,
/// `kappa` an exponential of a constant and the integral of `alpha` by `integrate`
/// (`(A, N)`, `N` the integrand left or zero; `None` when it is not decided). `None` when
/// a piece is not decided and nothing is proved not elementary (the end of the
/// integrators of the Python module).
fn with_components(
    f: &Basic,
    x: &Basic,
    mut elementary: Vec<Basic>,
    mut rest: Vec<Basic>,
    pieces: Vec<(Basic, Basic)>,
    integrate: &dyn Fn(&Basic) -> PolyResult<Option<Integral>>,
) -> PolyResult<Option<Integral>> {
    let zero: Basic = Basic::zero();
    let mut integrals: Vec<Integral> = Vec::new();
    let mut undecided: bool = false;
    for (kappa, alpha) in &pieces {
        let Some((a, n)) = integrate(alpha)? else {
            undecided = true;
            break;
        };
        integrals.push((mul(&[kappa.clone(), a])?, mul(&[kappa.clone(), n])?));
    }
    if !undecided && integrals.iter().filter(|(_, n)| *n != zero).count() > 1 {
        // several pieces not elementary with transcendental constants kappa
        undecided = true;
    }
    if undecided {
        if rest.is_empty() {
            return Ok(None);
        }
        for (kappa, alpha) in pieces {
            rest.push(mul(&[kappa, alpha])?);
        }
    } else {
        for (a, n) in integrals {
            elementary.push(a);
            if n != zero {
                rest.push(n);
            }
        }
    }
    let answer: Basic = add(&elementary)?;
    if rest.is_empty() {
        return Ok(Some((answer, zero)));
    }
    if answer == zero {
        return Ok(Some((zero, non_elementary_integral(f, x)?)));
    }
    Ok(Some((answer, non_elementary_integral(&add(&rest)?, x)?)))
}

/// The real and imaginary parts of a constant (`_scalar_expr`).
fn scalar_expr(c: &Number, gaussian: bool) -> (Basic, Basic) {
    let number = |q: &Rat| Basic::from_rational(q.clone());
    match c.as_slice() {
        [a, b] if gaussian => (number(b), number(a)),
        [] => (Basic::zero(), Basic::zero()),
        [.., last] => (number(last), Basic::zero()),
    }
}

/// The terms of the integrand with one exponent `v` in `E` (`_Class`).
struct Class {
    v: Element,
    vector: Vec<i64>,
    a: Element,
}

/// The data needed to write the terms of the classes.
struct Writer<'a> {
    field: &'a CurveField,
    exponentials: &'a [Exponential],
    classes: &'a [Class],
    /// Whether the integrand is free of `I`.
    real: bool,
}

impl Writer<'_> {
    /// The class of the conjugate exponent (`conjugate_class`).
    fn conjugate_class(&self, c: usize, pool: &[usize]) -> Option<usize> {
        let target: Element = conjugate(&self.classes[c].v);
        pool.iter().copied().find(|d| self.classes[*d].v == target)
    }

    /// `exp` of the real part of the exponent (as the integrand writes the exponentials)
    /// and the imaginary part (`real_atoms`).
    fn real_atoms(&self, vector: &[i64]) -> PolyResult<(Basic, Basic)> {
        let mut factors: Vec<Basic> = Vec::new();
        let mut angle: Vec<Basic> = Vec::new();
        for (k, e) in vector.iter().zip(self.exponentials) {
            if *k == 0 {
                continue;
            }
            if e.real != Basic::zero() {
                factors.push(pw(&exp(&e.real)?, &int(*k))?);
            }
            if e.imaginary != Basic::zero() {
                angle.push(mul(&[int(*k), e.imaginary.clone()])?);
            }
        }
        Ok((mul(&factors)?, add(&angle)?))
    }

    /// `b e^V + b' e^-V` as `(b + b') cosh V + (b - b') sinh V`, when every exponential
    /// of the class comes from hyperbolic functions and the class of `-V` is there, with
    /// the index of that class.
    fn hyperbolic_term(
        &self,
        c: usize,
        pool: &[usize],
        done: &BTreeSet<usize>,
        coefficient_of: &BTreeMap<usize, Element>,
    ) -> PolyResult<Option<(usize, Basic)>> {
        let e = &self.field.e;
        let class: &Class = &self.classes[c];
        let used: Vec<(i64, &Exponential)> = class
            .vector
            .iter()
            .copied()
            .zip(self.exponentials)
            .filter(|(k, _)| *k != 0)
            .collect();
        if !self.real || used.is_empty() || !used.iter().all(|(_, e)| e.hyperbolic) {
            return Ok(None);
        }
        let opposite: Element = e.neg(&class.v);
        let Some(partner) = pool
            .iter()
            .copied()
            .find(|d| !done.contains(d) && self.classes[*d].v == opposite)
        else {
            return Ok(None);
        };
        let (own, other) = (&coefficient_of[&c], &coefficient_of[&partner]);
        let even: Option<Basic> = self.field.real_expr(&e.add(own, other))?;
        let odd: Option<Basic> = self.field.real_expr(&e.sub(own, other))?;
        let (Some(even), Some(odd)) = (even, odd) else {
            return Ok(None);
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (k, e) in used {
            terms.push(mul(&[int(k), e.real.clone()])?);
        }
        let argument: Basic = add(&terms)?;
        let term: Basic = add(&[mul(&[even, cosh(&argument)?])?, mul(&[odd, sinh(&argument)?])?])?;
        Ok(Some((partner, term)))
    }

    /// The terms `coefficient*exp(V)` of the classes, in the real form for a real
    /// integrand (`None` when the coefficients of conjugate exponents are not conjugate)
    /// (`written`).
    fn written(&self, pool: &[usize], coefficient_of: &BTreeMap<usize, Element>) -> PolyResult<Option<Vec<Basic>>> {
        let field: &CurveField = self.field;
        let mut terms: Vec<Basic> = Vec::new();
        let mut done: BTreeSet<usize> = BTreeSet::new();
        for c in pool.iter().copied() {
            if !done.insert(c) {
                continue;
            }
            let class: &Class = &self.classes[c];
            let coefficient: &Element = &coefficient_of[&c];
            if let Some((partner, term)) = self.hyperbolic_term(c, pool, &done, coefficient_of)? {
                done.insert(partner);
                terms.push(term);
                continue;
            }
            if !self.real || !field.gaussian {
                let mut factors: Vec<Basic> = vec![field.expr(coefficient)?];
                for (k, e) in class.vector.iter().zip(self.exponentials) {
                    if *k != 0 {
                        factors.push(pw(&e.atom, &int(*k))?);
                    }
                }
                terms.push(mul(&factors)?);
                continue;
            }
            let Some(d) = self.conjugate_class(c, pool) else {
                return Ok(None);
            };
            let (growth, angle) = self.real_atoms(&class.vector)?;
            let (re, im) = field.real_imaginary(coefficient);
            if d == c {
                if !field.e.is_zero(&im) {
                    return Ok(None);
                }
                terms.push(mul(&[field.expr(&re)?, growth])?);
                continue;
            }
            done.insert(d);
            if coefficient_of[&d] != conjugate(coefficient) {
                return Ok(None);
            }
            let wave: Basic = add(&[
                mul(&[field.expr(&re)?, cos(&angle)?])?,
                mul(&[int(-1), field.expr(&im)?, sin(&angle)?])?,
            ])?;
            terms.push(mul(&[int(2), growth, wave])?);
        }
        Ok(Some(terms))
    }
}

/// The field of the radicals and the classes of the terms by their exponents (the
/// guarded part of `_integrate_exponentials`).
fn classes_of(
    radicals: &[Basic],
    x: &Basic,
    expansion: &Expansion,
    complex: bool,
) -> PolyResult<(CurveField, Vec<Class>)> {
    let field: CurveField = CurveField::new(&add(radicals)?, x, complex)?;
    let e = &field.e;
    let i_unit: Element = if complex { field.i_unit() } else { e.zero() };
    let element = |real: &Basic, imaginary: &Basic| -> PolyResult<Element> {
        let v: Element = field.element(real)?;
        if *imaginary == Basic::zero() {
            return Ok(v);
        }
        Ok(e.add(&v, &e.mul(&i_unit, &field.element(imaginary)?)))
    };
    let mut exponents: Vec<Element> = Vec::new();
    for exponential in &expansion.exponentials {
        exponents.push(element(&exponential.real, &exponential.imaginary)?);
    }
    let mut classes: Vec<Class> = Vec::new();
    for group in &expansion.groups {
        crate::timeout::check()?;
        let mut v: Element = e.zero();
        for (k, w) in group.vector.iter().zip(&exponents) {
            if *k != 0 {
                v = e.add(&v, &field.times_integer(w, &Int::from(*k)));
            }
        }
        let a: Element = element(&group.real, &group.imaginary)?;
        match classes.iter_mut().find(|c| c.v == v) {
            Some(c) => c.a = e.add(&c.a, &a),
            None => classes.push(Class {
                v,
                vector: group.vector.clone(),
                a,
            }),
        }
    }
    Ok((field, classes))
}

/// `_integrate_exponentials`.
fn integrate_exponentials(f: &Basic, x: &Basic, expansion: &Expansion) -> PolyResult<Option<Integral>> {
    let zero: Basic = Basic::zero();
    let complex: bool = expansion.exponentials.iter().any(|e| e.imaginary != zero)
        || expansion.groups.iter().any(|g| g.imaginary != zero);
    let radicals: Vec<Basic> = radicals_of(f, x);
    if radicals.is_empty() {
        return Ok(None);
    }
    let (field, mut classes) = match classes_of(&radicals, x, expansion, complex) {
        Ok(found) => found,
        // radicals without a field over the rationals (dependent,
        // irrational constants), or not rational in them
        Err(e) if is_field_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let e = &field.e;
    classes.retain(|c| !e.is_zero(&c.a));
    let mut constant_classes: Vec<usize> = Vec::new();
    let mut moving: Vec<usize> = Vec::new();
    for (i, c) in classes.iter().enumerate() {
        if field.is_constant(&c.v)? {
            constant_classes.push(i);
        } else {
            moving.push(i);
        }
    }
    if moving.is_empty() {
        return Ok(None);
    }
    let mut failed: Vec<usize> = Vec::new();
    let mut solved: Vec<usize> = Vec::new();
    let mut b_of: BTreeMap<usize, Element> = BTreeMap::new();
    for i in moving {
        let c: &Class = &classes[i];
        match solve_rde_on_curve(e, &field.basis, &field.orders, &e.derivative(&c.v)?, &c.a)? {
            None => failed.push(i),
            Some(b) => {
                solved.push(i);
                b_of.insert(i, b);
            }
        }
    }
    let real: bool = !f.has(&Basic::imaginary_unit());
    let writer: Writer = Writer {
        field: &field,
        exponentials: &expansion.exponentials,
        classes: &classes,
        real,
    };
    let a_of: BTreeMap<usize, Element> = classes.iter().enumerate().map(|(i, c)| (i, c.a.clone())).collect();
    let Some(mut elementary) = writer.written(&solved, &b_of)? else {
        return Ok(None);
    };
    let Some(mut rest) = writer.written(&failed, &a_of)? else {
        return Ok(None);
    };
    // the component without exponential: pieces kappa*alpha, kappa constant
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    let mut done: BTreeSet<usize> = BTreeSet::new();
    for i in constant_classes.iter().copied() {
        if !done.insert(i) {
            continue;
        }
        let c: &Class = &classes[i];
        let (re_c, im_c) = scalar_expr(&field.constant_value(&c.v), field.gaussian);
        if !real || !field.gaussian {
            let exponent: Basic = add(&[re_c, mul(&[Basic::imaginary_unit(), im_c])?])?;
            pieces.push((exp(&exponent)?, field.expr(&c.a)?));
            continue;
        }
        let (re, im) = field.real_imaginary(&c.a);
        if im_c == zero {
            if !e.is_zero(&im) {
                return Ok(None);
            }
            pieces.push((exp(&re_c)?, field.expr(&re)?));
            continue;
        }
        let Some(d) = writer.conjugate_class(i, &constant_classes) else {
            return Ok(None);
        };
        if classes[d].a != conjugate(&c.a) {
            return Ok(None);
        }
        done.insert(d);
        pieces.push((mul(&[int(2), exp(&re_c)?, cos(&im_c)?])?, field.expr(&re)?));
        pieces.push((mul(&[int(-2), exp(&re_c)?, sin(&im_c)?])?, field.expr(&im)?));
    }
    pieces.retain(|(_, alpha)| *alpha != zero);
    let mut integrals: Vec<Integral> = Vec::new();
    let mut undecided: bool = false;
    for (kappa, alpha) in &pieces {
        let Some((a, n)) = integrate_algebraic_part(alpha, x)? else {
            undecided = true;
            break;
        };
        integrals.push((mul(&[kappa.clone(), a])?, mul(&[kappa.clone(), n])?));
    }
    if !undecided && integrals.iter().filter(|(_, n)| *n != zero).count() > 1 {
        // several pieces not elementary, with transcendental constants
        // kappa: that their combination is not elementary is not proved
        // (with one such piece it is: the others are elementary, and
        // kappa is not zero)
        undecided = true;
    }
    if undecided {
        if failed.is_empty() {
            return Ok(None);
        }
        // the component of a failed exponent is not elementary whatever the
        // algebraic component is: the whole of it is left
        for (kappa, alpha) in pieces {
            rest.push(mul(&[kappa, alpha])?);
        }
    } else {
        for (a, n) in integrals {
            elementary.push(a);
            if n != zero {
                rest.push(n);
            }
        }
    }
    let answer: Basic = add(&elementary)?;
    if answer == zero {
        return Ok(Some((zero, non_elementary_integral(f, x)?)));
    }
    if rest.is_empty() {
        return Ok(Some((answer, zero)));
    }
    Ok(Some((answer, non_elementary_integral(&add(&rest)?, x)?)))
}

/// A polynomial in the tangent with coefficients in the field, by degree (without zero
/// coefficients).
type TanPoly = BTreeMap<i64, Element>;

/// The degree of a polynomial in the tangent, `None` for zero.
fn top_degree(p: &TanPoly) -> Option<i64> {
    p.keys().next_back().copied()
}

/// `_cleaned`.
fn cleaned(mut p: TanPoly, e: &NumberCurve) -> TanPoly {
    p.retain(|_, c| !e.is_zero(c));
    p
}

/// `p + q`, or `p - q` when `subtract` (`_poly_add`).
fn poly_add(p: &TanPoly, q: &TanPoly, subtract: bool, e: &NumberCurve) -> TanPoly {
    let mut result: TanPoly = p.clone();
    for (k, c) in q {
        let term: Element = if subtract { e.neg(c) } else { c.clone() };
        let sum: Element = match result.get(k) {
            Some(old) => e.add(old, &term),
            None => term,
        };
        result.insert(*k, sum);
    }
    cleaned(result, e)
}

/// `c t^shift p` (`_poly_scaled`).
fn poly_scaled(p: &TanPoly, c: &Element, shift: i64, e: &NumberCurve) -> TanPoly {
    cleaned(p.iter().map(|(k, a)| (k + shift, e.mul(c, a))).collect(), e)
}

/// `D sum_k p_k t^k` for `Dt = V' (1 + t^2)` (`_poly_derivative`).
fn poly_derivative(p: &TanPoly, dv: &Element, e: &NumberCurve) -> PolyResult<TanPoly> {
    let mut result: TanPoly = TanPoly::new();
    for (k, c) in p {
        result = poly_add(&result, &TanPoly::from([(*k, e.derivative(c)?)]), false, e);
        if *k != 0 {
            let term: Element = e.mul(c, &e.scaled(dv, &e.kx.from_int(*k)));
            let both: TanPoly = TanPoly::from([(k - 1, term.clone()), (k + 1, term)]);
            result = poly_add(&result, &both, false, e);
        }
    }
    Ok(result)
}

/// The binomial coefficients `C(m, 0), ..., C(m, m)`.
fn binomials(m: i64) -> Vec<Int> {
    let mut row: Vec<Int> = Vec::new();
    let mut binomial: Int = Int::ONE;
    for j in 0..=m {
        row.push(binomial.clone());
        binomial = binomial * Int::from(m - j) / Int::from(j + 1);
    }
    row
}

/// Quotient and remainder of `p` by `(1 + t^2)^m` (`_poly_divmod`).
fn poly_divmod(p: &TanPoly, m: i64, e: &NumberCurve) -> PolyResult<(TanPoly, TanPoly)> {
    let divisor: Vec<Int> = binomials(m);
    let mut quotient: TanPoly = TanPoly::new();
    let mut rest: TanPoly = p.clone();
    while let Some(top) = top_degree(&rest).filter(|top| *top >= 2 * m) {
        crate::timeout::check()?;
        let c: Element = rest[&top].clone();
        let step: TanPoly = divisor
            .iter()
            .zip(0i64..)
            .map(|(b, j)| (top - 2 * m + 2 * j, e.scaled(&c, &e.kx.from_integer(b))))
            .collect();
        quotient.insert(top - 2 * m, c);
        rest = poly_add(&rest, &step, true, e);
    }
    Ok((quotient, rest))
}

/// `_poly_expr`.
fn poly_expr(p: &TanPoly, field: &CurveField, t: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in p {
        terms.push(mul(&[field.expr(c)?, pw(t, &int(*k))?])?);
    }
    add(&terms)
}

/// Whether the element is real (`_real_polynomial`, used for a polynomial of degree 0).
fn is_real(field: &CurveField, c: &Element) -> bool {
    !field.gaussian || field.e.is_zero(&field.real_imaginary(c).1)
}

/// `_poly_product`.
fn poly_product(p: &TanPoly, q: &TanPoly, e: &NumberCurve) -> TanPoly {
    let mut result: TanPoly = TanPoly::new();
    for (i, a) in p {
        for (j, b) in q {
            result = poly_add(&result, &TanPoly::from([(i + j, e.mul(a, b))]), false, e);
        }
    }
    result
}

/// `(1 + t^2)^k` (`_special_power`).
fn special_power(k: i64, e: &NumberCurve) -> TanPoly {
    binomials(k)
        .iter()
        .zip(0i64..)
        .map(|(b, j)| (2 * j, e.scaled(&e.one(), &e.kx.from_integer(b))))
        .collect()
}

/// `N/(1 + t^2)^m`: the numerator and `m`.
type TanFraction = (TanPoly, i64);

/// `_normalized`.
fn normalized(r: TanFraction, e: &NumberCurve) -> PolyResult<TanFraction> {
    let (mut numerator, mut m) = r;
    while m != 0 && !numerator.is_empty() {
        let (quotient, remainder) = poly_divmod(&numerator, 1, e)?;
        if !remainder.is_empty() {
            break;
        }
        numerator = quotient;
        m -= 1;
    }
    Ok((numerator, m))
}

/// `_fraction_sum`.
fn fraction_sum(r: &TanFraction, s: &TanFraction, e: &NumberCurve) -> PolyResult<TanFraction> {
    let m: i64 = r.1.max(s.1);
    let left: TanPoly = poly_product(&r.0, &special_power(m - r.1, e), e);
    let right: TanPoly = poly_product(&s.0, &special_power(m - s.1, e), e);
    normalized((poly_add(&left, &right, false, e), m), e)
}

/// `_fraction_product`.
fn fraction_product(r: &TanFraction, s: &TanFraction, e: &NumberCurve) -> PolyResult<TanFraction> {
    normalized((poly_product(&r.0, &s.0, e), r.1 + s.1), e)
}

/// The inverse when the numerator is `c (1 + t^2)^j` (`None` otherwise: a denominator
/// which is not special) (`_fraction_inverse`).
fn fraction_inverse(r: &TanFraction, e: &NumberCurve) -> PolyResult<Option<TanFraction>> {
    let (numerator, m) = r;
    let Some(top) = top_degree(numerator).filter(|top| top % 2 == 0) else {
        return Ok(None);
    };
    let j: i64 = top / 2;
    let (quotient, remainder) = poly_divmod(numerator, j, e)?;
    let Some(c) = quotient.get(&0).filter(|_| quotient.len() == 1 && remainder.is_empty()) else {
        return Ok(None);
    };
    let inverse: Element = e.invert(c)?;
    if *m >= j {
        return Ok(Some((poly_scaled(&special_power(m - j, e), &inverse, 0, e), 0)));
    }
    Ok(Some((TanPoly::from([(0, inverse)]), j - m)))
}

/// `e` as `N/(1 + theta^2)^m`, `N` a polynomial in `theta` over the field, built along
/// the expression (no common denominator of the whole expression is formed); `None` when
/// `e` is not of this form (`_tan_fraction`).
fn tan_fraction(
    e: &Basic,
    theta: &Basic,
    x: &Basic,
    field: &CurveField,
    memo: &mut HashMap<Basic, Option<TanFraction>>,
) -> PolyResult<Option<TanFraction>> {
    if let Some(known) = memo.get(e) {
        return Ok(known.clone());
    }
    crate::timeout::check()?;
    let curve: &NumberCurve = &field.e;
    let mut result: Option<TanFraction> = None;
    if !e.has(theta) {
        if is_algebraic(e, x) {
            result = match field.element(e) {
                Ok(c) => Some((cleaned(TanPoly::from([(0, c)]), curve), 0)),
                Err(error) if is_field_error(&error) => None,
                Err(error) => return Err(error),
            };
        }
    } else if e == theta {
        result = Some((TanPoly::from([(1, curve.one())]), 0));
    } else if e.is_add() || e.is_mul() {
        let mut parts: Vec<Option<TanFraction>> = Vec::new();
        for a in e.args() {
            parts.push(tan_fraction(a, theta, x, field, memo)?);
        }
        let found: Option<Vec<TanFraction>> = parts.into_iter().collect();
        if let Some(found) = found {
            let mut total: TanFraction = found[0].clone();
            for r in &found[1..] {
                total = if e.is_add() {
                    fraction_sum(&total, r, curve)?
                } else {
                    fraction_product(&total, r, curve)?
                };
            }
            result = Some(total);
        }
    } else if let Some(n) = integer_exponent(e) {
        let mut base: Option<TanFraction> = tan_fraction(&e.args()[0], theta, x, field, memo)?;
        let n: i64 = small(&n)?;
        if n < 0 {
            if let Some(b) = &base {
                base = fraction_inverse(b, curve)?;
            }
        }
        if let Some(b) = &base {
            let mut power: TanFraction = (TanPoly::from([(0, curve.one())]), 0);
            for _ in 0..n.unsigned_abs() {
                crate::timeout::check()?;
                power = fraction_product(&power, b, curve)?;
            }
            result = Some(power);
        }
    }
    memo.insert(e.clone(), result.clone());
    Ok(result)
}

// Normal denominators in the tangent: polynomials in t over E

/// `_pdeg`.
fn pdeg(p: &TanPoly) -> i64 {
    top_degree(p).unwrap_or(-1)
}

/// Quotient and remainder of `p` by `q` (`q` not zero) (`_pdivmod`).
fn pdivmod(p: &TanPoly, q: &TanPoly, e: &NumberCurve) -> PolyResult<(TanPoly, TanPoly)> {
    let Some((n, leading)) = q.iter().next_back() else {
        return Err(PolyError::ZeroDivision("division by the zero polynomial".to_string()));
    };
    let inverse: Element = e.invert(leading)?;
    let mut quotient: TanPoly = TanPoly::new();
    let mut rest: TanPoly = p.clone();
    while let Some(k) = top_degree(&rest).filter(|k| k >= n) {
        crate::timeout::check()?;
        let c: Element = e.mul(&rest[&k], &inverse);
        rest = poly_add(&rest, &poly_scaled(q, &c, k - n, e), true, e);
        quotient.insert(k - n, c);
    }
    Ok((quotient, rest))
}

/// The exact quotient; `ArithmeticError` when it is not exact (`_pquo`).
fn pquo(p: &TanPoly, q: &TanPoly, e: &NumberCurve) -> PolyResult<TanPoly> {
    let (quotient, rest) = pdivmod(p, q, e)?;
    if !rest.is_empty() {
        return Err(PolyError::Arithmetic(
            "inexact division of polynomials in the tangent".to_string(),
        ));
    }
    Ok(quotient)
}

/// `_pmonic`.
fn pmonic(p: &TanPoly, e: &NumberCurve) -> PolyResult<TanPoly> {
    Ok(match p.values().next_back() {
        Some(leading) => poly_scaled(p, &e.invert(leading)?, 0, e),
        None => TanPoly::new(),
    })
}

/// The monic gcd (Euclid's algorithm over the field `E`) (`_pgcd`).
fn pgcd(p: &TanPoly, q: &TanPoly, e: &NumberCurve) -> PolyResult<TanPoly> {
    let (mut p, mut q) = (pmonic(p, e)?, pmonic(q, e)?);
    while !q.is_empty() {
        // monic remainders: the coefficients stay reduced fractions
        let rest: TanPoly = pmonic(&pdivmod(&p, &q, e)?.1, e)?;
        p = std::mem::replace(&mut q, rest);
    }
    Ok(p)
}

/// `(s, t, g)` with `s a + t b = g`, the monic gcd (`_pgcdex`).
fn pgcdex(a: &TanPoly, b: &TanPoly, e: &NumberCurve) -> PolyResult<(TanPoly, TanPoly, TanPoly)> {
    let one = || TanPoly::from([(0, e.one())]);
    let (mut r0, mut r1) = (a.clone(), b.clone());
    let (mut s0, mut s1) = (one(), TanPoly::new());
    let (mut t0, mut t1) = (TanPoly::new(), one());
    while !r1.is_empty() {
        let (quotient, rest) = pdivmod(&r0, &r1, e)?;
        r0 = std::mem::replace(&mut r1, rest);
        let s2: TanPoly = poly_add(&s0, &poly_product(&quotient, &s1, e), true, e);
        s0 = std::mem::replace(&mut s1, s2);
        let t2: TanPoly = poly_add(&t0, &poly_product(&quotient, &t1, e), true, e);
        t0 = std::mem::replace(&mut t1, t2);
    }
    let Some(leading) = r0.values().next_back() else {
        return Err(PolyError::Value("max() arg is an empty sequence".to_string()));
    };
    let inverse: Element = e.invert(leading)?;
    Ok((
        poly_scaled(&s0, &inverse, 0, e),
        poly_scaled(&t0, &inverse, 0, e),
        poly_scaled(&r0, &inverse, 0, e),
    ))
}

/// `(s, t)` with `s a + t b = c` and `deg s < deg b`, for `c` in the ideal of `a` and `b`
/// (Bronstein, section 1.3) (`_pdiophantine`).
fn pdiophantine(a: &TanPoly, b: &TanPoly, c: &TanPoly, e: &NumberCurve) -> PolyResult<(TanPoly, TanPoly)> {
    let (s, _, g) = pgcdex(a, b, e)?;
    let mut s: TanPoly = poly_product(&s, &pquo(c, &g, e)?, e);
    if !s.is_empty() && pdeg(&s) >= pdeg(b) {
        s = pdivmod(&s, b, e)?.1;
    }
    let t: TanPoly = pquo(&poly_add(c, &poly_product(&s, a, e), true, e), b, e)?;
    Ok((s, t))
}

/// The resultant over the field `E` (by the Euclidean algorithm: `res(a, b) = (-1)^{deg a
/// deg b} lc(b)^{deg a - deg r} res(b, r)`, `r = a mod b`) (`_presultant`).
fn presultant(a: &TanPoly, b: &TanPoly, e: &NumberCurve) -> PolyResult<Element> {
    if a.is_empty() || b.is_empty() {
        return Ok(e.zero());
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    let mut result: Element = e.one();
    loop {
        crate::timeout::check()?;
        let (da, db) = (pdeg(&a), pdeg(&b));
        if db == 0 {
            return Ok(e.mul(&result, &e.power(&b[&0], da as u64)));
        }
        let r: TanPoly = pdivmod(&a, &b, e)?.1;
        if r.is_empty() {
            return Ok(e.zero());
        }
        result = e.mul(&result, &e.power(&b[&db], (da - pdeg(&r)) as u64));
        if da * db % 2 != 0 {
            result = e.neg(&result);
        }
        a = std::mem::replace(&mut b, r);
    }
}

/// `(ga, gd, q, r, ds)` with `a/d = D(ga/gd) + q + r/ds`.
struct HermiteReduction {
    ga: TanPoly,
    gd: TanPoly,
    q: TanPoly,
    r: TanPoly,
    ds: TanPoly,
}

/// `(ga, gd, q, r, ds)` with `a/d = D(ga/gd) + q + r/ds`, `ds` squarefree, `deg r < deg
/// ds`, for `d` monic and normal (coprime to `1 + t^2`): Mack's linear version of
/// `HermiteReduce` (Bronstein, section 5.3; `risch.hermite_reduce`), over `E[t]`
/// (`_hermite_reduce`).
fn hermite_reduce(a: &TanPoly, d: &TanPoly, dv: &Element, e: &NumberCurve) -> PolyResult<HermiteReduction> {
    let mut a: TanPoly = a.clone();
    let mut ga: TanPoly = TanPoly::new();
    let mut gd: TanPoly = TanPoly::from([(0, e.one())]);
    let mut dm: TanPoly = pgcd(d, &poly_derivative(d, dv, e)?, e)?;
    let ds: TanPoly = pquo(d, &dm, e)?;
    while pdeg(&dm) > 0 {
        crate::timeout::check()?;
        let ddm: TanPoly = poly_derivative(&dm, dv, e)?;
        let dm2: TanPoly = pgcd(&dm, &ddm, e)?;
        let dms: TanPoly = pquo(&dm, &dm2, e)?;
        let ds_ddm_dm: TanPoly = pquo(&poly_product(&ds, &ddm, e), &dm, e)?;
        let (b, c) = pdiophantine(&poly_scaled(&ds_ddm_dm, &e.neg(&e.one()), 0, e), &dms, &a, e)?;
        let correction: TanPoly = poly_product(&poly_derivative(&b, dv, e)?, &pquo(&ds, &dms, e)?, e);
        a = poly_add(&c, &correction, true, e);
        ga = poly_add(&poly_product(&ga, &dm, e), &poly_product(&b, &gd, e), false, e);
        gd = poly_product(&gd, &dm, e);
        let common: TanPoly = pgcd(&ga, &gd, e)?;
        if pdeg(&common) > 0 {
            ga = pquo(&ga, &common, e)?;
            gd = pquo(&gd, &common, e)?;
        }
        dm = dm2;
    }
    let (q, r) = pdivmod(&a, &ds, e)?;
    Ok(HermiteReduction { ga, gd, q, r, ds })
}

/// The value of a constant element of the constants `K` (`None` when the element is not
/// one: not constant, or a constant of the curve outside `K`) (`_constant_number`).
fn constant_number(field: &CurveField, e: &Element) -> PolyResult<Option<Number>> {
    if !field.is_constant(e)? || e.coefficients[1..].iter().any(|c| !c.numer.is_empty()) {
        return Ok(None);
    }
    let c: &Fraction = &e.coefficients[0];
    Ok(match (c.numer.as_slice(), c.denom.as_slice()) {
        ([], _) => Some(field.e.k.zero()),
        ([n], [d]) => Some(field.e.k.quo(n, d)?),
        _ => None,
    })
}

/// The result of the residue criterion on a simple `a/d` (`_Residues`).
enum Residues {
    /// The logarithmic part `sum_alpha alpha log S_alpha` and the polynomial `p = a/d -
    /// sum_alpha alpha D S_alpha/S_alpha`.
    Elementary {
        logs: Vec<(Rat, TanPoly)>,
        polynomial: TanPoly,
    },
    /// A proof that the integral of `a/d` is not elementary.
    NotElementary,
}

/// The residue criterion of Rothstein and Trager for `a/d`, `d` monic, squarefree and
/// normal, `deg a < deg d` (Bronstein, Theorem 5.6.1 and `ResidueReduce`): `R(z) = res_t(d,
/// a - z Dd)` (of degree `deg d` in `z`, interpolated from its values at `z = 0, ..., deg
/// d`) has constant roots when the integral of `a/d` is elementary; then each root `alpha`
/// contributes `alpha log gcd(d, a - alpha Dd)`. `None` when the roots are constant but not
/// all rational (their logarithmic part is not written here) (`_residue_criterion`).
fn residue_criterion(a: &TanPoly, d: &TanPoly, dv: &Element, field: &CurveField) -> PolyResult<Option<Residues>> {
    let e: &NumberCurve = &field.e;
    let kx = &e.kx;
    let n: usize = pdeg(d).max(0) as usize;
    let dd: TanPoly = poly_derivative(d, dv, e)?;
    // a - z Dd
    let at = |z: &Rat| poly_add(a, &poly_scaled(&dd, &field.rational_element(z), 0, e), true, e);
    // Newton's divided differences at the nodes 0, ..., n, then the
    // coefficients in z
    let mut differences: Vec<Element> = Vec::new();
    for k in 0..=n {
        differences.push(presultant(d, &at(&Rat::from(Int::from(k))), e)?);
    }
    for level in 1..=n {
        let inverse: Fraction = kx.from_ring(&[vec![rat(1, level as i64)]]);
        for k in (level..=n).rev() {
            differences[k] = e.scaled(&e.sub(&differences[k], &differences[k - 1]), &inverse);
        }
    }
    let mut coefficients: Vec<Element> = vec![differences[n].clone()];
    for j in (0..n).rev() {
        // coefficients times (z - j), plus the difference j
        let mut shifted: Vec<Element> = vec![e.zero()];
        shifted.extend(coefficients.iter().cloned());
        for (i, c) in coefficients.iter().enumerate() {
            shifted[i] = e.sub(&shifted[i], &e.scaled(c, &kx.from_int(j as i64)));
        }
        shifted[0] = e.add(&shifted[0], &differences[j]);
        coefficients = shifted;
    }
    while coefficients.last().is_some_and(|c| e.is_zero(c)) {
        coefficients.pop();
    }
    let Some(leading) = coefficients.last() else {
        return Err(PolyError::Arithmetic(
            "a zero resultant for a squarefree normal denominator".to_string(),
        ));
    };
    let leading: Element = e.invert(leading)?;
    let mut rational: Vec<Rat> = Vec::new();
    for c in coefficients.iter().rev() {
        let monic: Element = e.mul(c, &leading);
        let Some(value) = constant_number(field, &monic)? else {
            if !field.is_constant(&monic)? {
                return Ok(Some(Residues::NotElementary));
            }
            return Ok(None);
        };
        let (re, im) = scalar_expr(&value, field.gaussian);
        if im != Basic::zero() {
            return Ok(None);
        }
        let Some(q) = re.as_rational() else {
            return Ok(None);
        };
        rational.push(q.clone());
    }
    let mut logs: Vec<(Rat, TanPoly)> = Vec::new();
    for (factor, _multiplicity) in dup_qq_factor(&rational, &QQ)?.1 {
        let [slope, constant] = factor.as_slice() else {
            return Ok(None);
        };
        let alpha: Rat = -constant.clone() / slope;
        let s: TanPoly = pgcd(d, &at(&alpha), e)?;
        if !alpha.is_zero() && pdeg(&s) > 0 {
            logs.push((alpha, s));
        }
    }
    // a/d minus the derivatives of the logarithms: a polynomial
    let mut numerator: TanPoly = a.clone();
    for (alpha, s) in &logs {
        let derivative: TanPoly = poly_scaled(&poly_derivative(s, dv, e)?, &field.rational_element(alpha), 0, e);
        numerator = poly_add(&numerator, &poly_product(&derivative, &pquo(d, s, e)?, e), true, e);
    }
    let (polynomial, rest) = pdivmod(&numerator, d, e)?;
    if !rest.is_empty() {
        return Err(PolyError::Arithmetic(
            "the residues did not remove the simple part".to_string(),
        ));
    }
    Ok(Some(Residues::Elementary { logs, polynomial }))
}

/// A quotient of polynomials in the tangent: the numerator and the denominator.
type TanQuotient = (TanPoly, TanPoly);

/// `e` as a quotient of polynomials in `theta` over the field (`None` when it is not a
/// rational function of `theta` with algebraic coefficients) (`_tan_rational`).
fn tan_rational(
    e: &Basic,
    theta: &Basic,
    x: &Basic,
    field: &CurveField,
    memo: &mut HashMap<Basic, Option<TanQuotient>>,
) -> PolyResult<Option<TanQuotient>> {
    if let Some(known) = memo.get(e) {
        return Ok(known.clone());
    }
    crate::timeout::check()?;
    let curve: &NumberCurve = &field.e;
    let one: TanPoly = TanPoly::from([(0, curve.one())]);
    let mut result: Option<TanQuotient> = None;
    if !e.has(theta) {
        if is_algebraic(e, x) {
            result = match field.element(e) {
                Ok(c) => Some((cleaned(TanPoly::from([(0, c)]), curve), one)),
                Err(error) if is_field_error(&error) => None,
                Err(error) => return Err(error),
            };
        }
    } else if e == theta {
        result = Some((TanPoly::from([(1, curve.one())]), one));
    } else if e.is_add() || e.is_mul() {
        let mut parts: Vec<Option<TanQuotient>> = Vec::new();
        for a in e.args() {
            parts.push(tan_rational(a, theta, x, field, memo)?);
        }
        let found: Option<Vec<TanQuotient>> = parts.into_iter().collect();
        if let Some(found) = found {
            let (mut numerator, mut denominator): TanQuotient = found[0].clone();
            for (p, q) in &found[1..] {
                if e.is_mul() {
                    numerator = poly_product(&numerator, p, curve);
                    denominator = poly_product(&denominator, q, curve);
                } else if denominator == *q {
                    numerator = poly_add(&numerator, p, false, curve);
                } else {
                    let (left, right) = (poly_product(&numerator, q, curve), poly_product(p, &denominator, curve));
                    numerator = poly_add(&left, &right, false, curve);
                    denominator = poly_product(&denominator, q, curve);
                }
            }
            result = Some((numerator, denominator));
        }
    } else if let Some(n) = integer_exponent(e) {
        let base: Option<TanQuotient> = tan_rational(&e.args()[0], theta, x, field, memo)?;
        let n: i64 = small(&n)?;
        if let Some((p, q)) = base.filter(|base| n >= 0 || !base.0.is_empty()) {
            let (p, q) = if n >= 0 { (p, q) } else { (q, p) };
            let (mut numerator, mut denominator) = (one.clone(), one);
            for _ in 0..n.unsigned_abs() {
                crate::timeout::check()?;
                numerator = poly_product(&numerator, &p, curve);
                denominator = poly_product(&denominator, &q, curve);
            }
            result = Some((numerator, denominator));
        }
    }
    memo.insert(e.clone(), result.clone());
    Ok(result)
}

/// The integral of the normal part of a rational function of the tangent (`_NormalPart`).
enum NormalPart {
    /// The elementary terms (the Hermite part and the logarithms) and the rest `N/(1 +
    /// t^2)^m`.
    Elementary { terms: Vec<Basic>, rest: TanFraction },
    /// The proof that the integral is not elementary: the elementary terms and the part
    /// left.
    NotElementary { terms: Vec<Basic>, rest: Basic },
}

/// The normal part of `numerator/denominator`, a rational function of `t = tan(V)` over `E`
/// (`node` the tangent as the answer writes it): the partial fractions against the special
/// part `(1 + t^2)^m`, the Hermite reduction and the residue criterion (Bronstein, sections
/// 5.3, 5.6 and `IntegrateHypertangent` of 5.10); the polynomial and the special parts are
/// left. `None` when the residues are not rational (`_integrate_normal_part`).
fn integrate_normal_part(
    numerator: TanPoly,
    denominator: TanPoly,
    field: &CurveField,
    dv: &Element,
    node: &Basic,
) -> PolyResult<Option<NormalPart>> {
    let e: &NumberCurve = &field.e;
    let (mut numerator, mut denominator) = (numerator, denominator);
    let common: TanPoly = pgcd(&numerator, &denominator, e)?;
    if pdeg(&common) > 0 {
        numerator = pquo(&numerator, &common, e)?;
        denominator = pquo(&denominator, &common, e)?;
    }
    let Some(leading) = denominator.values().next_back() else {
        return Err(PolyError::ZeroDivision("a zero denominator".to_string()));
    };
    let inverse: Element = e.invert(leading)?;
    numerator = poly_scaled(&numerator, &inverse, 0, e);
    denominator = poly_scaled(&denominator, &inverse, 0, e);
    let special: TanPoly = TanPoly::from([(0, e.one()), (2, e.one())]);
    let mut m: i64 = 0;
    while pdeg(&denominator) >= 2 {
        let (quotient, remainder) = pdivmod(&denominator, &special, e)?;
        if !remainder.is_empty() {
            break;
        }
        denominator = quotient;
        m += 1;
    }
    let big_s: TanPoly = special_power(m, e);
    if pdeg(&denominator) <= 0 {
        return Ok(Some(NormalPart::Elementary {
            terms: Vec::new(),
            rest: (numerator, m),
        }));
    }
    let (mut polynomial, remainder) = pdivmod(&numerator, &poly_product(&denominator, &big_s, e), e)?;
    // remainder/(denominator S) = A/S + B/denominator
    let (s, t, _) = pgcdex(&denominator, &big_s, e)?;
    let a: TanPoly = pdivmod(&poly_product(&remainder, &s, e), &big_s, e)?.1;
    let b: TanPoly = pdivmod(&poly_product(&remainder, &t, e), &denominator, e)?.1;
    let mut terms: Vec<Basic> = Vec::new();
    let reduction: HermiteReduction = hermite_reduce(&b, &denominator, dv, e)?;
    let quotient_expr = |p: &TanPoly, q: &TanPoly| -> R {
        mul(&[poly_expr(p, field, node)?, pw(&poly_expr(q, field, node)?, &int(-1))?])
    };
    if !reduction.ga.is_empty() {
        terms.push(quotient_expr(&reduction.ga, &reduction.gd)?);
    }
    polynomial = poly_add(&polynomial, &reduction.q, false, e);
    if !reduction.r.is_empty() {
        let Some(residues) = residue_criterion(&reduction.r, &reduction.ds, dv, field)? else {
            return Ok(None);
        };
        match residues {
            Residues::NotElementary => {
                let special_expr: Basic = add(&[pw(node, &int(2))?, Basic::one()])?;
                let rest: Basic = add(&[
                    quotient_expr(&reduction.r, &reduction.ds)?,
                    poly_expr(&polynomial, field, node)?,
                    mul(&[poly_expr(&a, field, node)?, pw(&special_expr, &int(-m))?])?,
                ])?;
                return Ok(Some(NormalPart::NotElementary { terms, rest }));
            }
            Residues::Elementary {
                logs,
                polynomial: remaining,
            } => {
                for (alpha, factor) in logs {
                    let logarithm: Basic = log(&poly_expr(&factor, field, node)?)?;
                    terms.push(mul(&[Basic::from_rational(alpha), logarithm])?);
                }
                polynomial = poly_add(&polynomial, &remaining, false, e);
            }
        }
    }
    let rest: TanPoly = poly_add(&poly_product(&polynomial, &big_s, e), &a, false, e);
    Ok(Some(NormalPart::Elementary { terms, rest: (rest, m) }))
}

/// Whether Python's `except (ArithmeticError, ZeroDivisionError)` catches the error.
fn is_arithmetic_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Arithmetic(_) | PolyError::ZeroDivision(_))
}

/// The integral of a rational function of `node = tan(w)`, `w` algebraic: the normal part
/// by [`integrate_normal_part`], the polynomial part by the polynomial
/// reduction and the criterion of `IntegrateHypertangentPolynomial`, the proper part by
/// the Risch differential equations at `t = +-sqrt(-1)` of
/// `IntegrateHypertangentReduced` (Bronstein, section 5.10) (`_integrate_tangent`).
fn integrate_tangent(f: &Basic, x: &Basic, node: &Basic) -> PolyResult<Option<Integral>> {
    let zero: Basic = Basic::zero();
    let w: &Basic = &node.args()[0];
    if !is_algebraic(w, x) || f.has(&Basic::imaginary_unit()) {
        return Ok(None);
    }
    let theta: Basic = unique_dummy("tan");
    let g: Basic = xrep(f, &[(node.clone(), theta.clone()), (cot(w)?, pw(&theta, &int(-1))?)])?;
    let radicals: Vec<Basic> = radicals_of(f, x);
    if radicals.is_empty() {
        return Ok(None);
    }
    // (the constants Q(sqrt(-1)) of the special polynomial 1 + tan**2 below,
    // for its part only: the arithmetic over the rationals is faster)
    let prepared = || -> PolyResult<(CurveField, Element, Option<TanFraction>, Option<TanQuotient>)> {
        let field: CurveField = CurveField::new(&add(&radicals)?, x, false)?;
        let v: Element = field.element(w)?;
        let fraction: Option<TanFraction> = tan_fraction(&g, &theta, x, &field, &mut HashMap::new())?;
        let general: Option<TanQuotient> = match &fraction {
            Some(_) => None,
            None => tan_rational(&g, &theta, x, &field, &mut HashMap::new())?,
        };
        Ok((field, v, fraction, general))
    };
    let (mut field, v, fraction, general) = match prepared() {
        Ok(found) => found,
        Err(e) if is_field_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut dv: Element = field.e.derivative(&v)?;
    if field.e.is_zero(&dv) {
        return Ok(None);
    }
    let mut elementary: Vec<Basic> = Vec::new();
    let (top, m): TanFraction = match fraction {
        Some(fraction) => fraction,
        None => {
            // other denominators: the Hermite reduction and the residue
            // criterion on the normal part
            let Some((numerator, denominator)) = general.filter(|(_, denominator)| !denominator.is_empty()) else {
                return Ok(None);
            };
            match integrate_normal_part(numerator, denominator, &field, &dv, node) {
                Err(e) if is_arithmetic_error(&e) => return Ok(None),
                Err(e) => return Err(e),
                Ok(None) => return Ok(None),
                Ok(Some(NormalPart::NotElementary { terms, rest })) => {
                    let answer: Basic = add(&terms)?;
                    if answer == zero {
                        return Ok(Some((zero, non_elementary_integral(f, x)?)));
                    }
                    return Ok(Some((answer, non_elementary_integral(&rest, x)?)));
                }
                Ok(Some(NormalPart::Elementary { terms, rest })) => {
                    elementary.extend(terms);
                    rest
                }
            }
        }
    };
    if m != 0 {
        field = field.over_gaussian()?;
        dv = field.e.derivative(&v)?;
    }
    let e: &NumberCurve = &field.e;
    let kx = &e.kx;
    let (mut p, a) = poly_divmod(&top, m, e)?;
    let mut q: TanPoly = TanPoly::new();
    // the polynomial reduction (Bronstein, section 5.4): D(c t^(k-1)) has
    // the leading term (k - 1) c V' t^k
    while let Some(k) = top_degree(&p).filter(|k| *k >= 2) {
        crate::timeout::check()?;
        let c: Element = e.mul(&p[&k], &e.invert(&e.scaled(&dv, &kx.from_int(k - 1)))?);
        let step: TanPoly = TanPoly::from([(k - 1, c)]);
        q = poly_add(&q, &step, false, e);
        p = poly_add(&p, &poly_derivative(&step, &dv, e)?, true, e);
    }
    let r1: Element = p.get(&1).cloned().unwrap_or_else(|| e.zero());
    let r0: Element = p.get(&0).cloned().unwrap_or_else(|| e.zero());
    elementary.push(poly_expr(&q, &field, node)?);
    let mut rest: Vec<Basic> = Vec::new();
    let special_expr: Basic = add(&[pw(node, &int(2))?, Basic::one()])?;
    // IntegrateHypertangentPolynomial (Bronstein, section 5.10): elementary
    // only if r1/(2 V') is a constant
    let ratio: Element = e.mul(&r1, &e.invert(&e.scaled(&dv, &kx.from_int(2)))?);
    if field.is_constant(&ratio)? {
        if !e.is_zero(&r1) {
            elementary.push(mul(&[field.expr(&ratio)?, log(&special_expr)?])?);
        }
    } else {
        rest.push(mul(&[field.expr(&r1)?, node.clone()])?);
    }
    // the proper part N/(1 + t^2)^j, j = m, ..., 1: the coefficient alpha =
    // N(i)/(2i)^j of (t - i)^-j is that of D(c/(t - i)^j), c' - 2 i j V' c,
    // and the conjugate at t + i; the integral is elementary only if each
    // of these equations has a solution in E(i) (the logarithms of t -+ i
    // have no pole there)
    let mut leftover: Element = r0;
    let mut numerator_j: TanPoly = a;
    let mut j: i64 = m;
    while j >= 1 && !numerator_j.is_empty() {
        crate::timeout::check()?;
        let mut alpha_real: Element = e.zero();
        let mut alpha_imaginary: Element = e.zero();
        for (k, n_k) in &numerator_j {
            let term: Element = if (k / 2) % 2 == 0 { n_k.clone() } else { e.neg(n_k) };
            if k % 2 == 0 {
                alpha_real = e.add(&alpha_real, &term);
            } else {
                alpha_imaginary = e.add(&alpha_imaginary, &term);
            }
        }
        let i_unit: Element = field.i_unit();
        // 1/(2i)^j = (-i/2)^j
        let scale: Element = e.power(&field.constant(vec![rat(-1, 2), Rat::ZERO]), j as u64);
        let alpha: Element = e.mul(&e.add(&alpha_real, &e.mul(&i_unit, &alpha_imaginary)), &scale);
        let g_j: Element = e.scaled(&e.mul(&i_unit, &dv), &kx.from_int(-2 * j));
        let Some(solution) = solve_rde_on_curve(e, &field.basis, &field.orders, &g_j, &alpha)? else {
            break;
        };
        let (c_real, c_imaginary) = field.real_imaginary(&solution);
        // Q = c (t + i)^j + conj = 2 Re(c (t + i)^j)
        let cycle: [Element; 4] = [c_real.clone(), e.neg(&c_imaginary), e.neg(&c_real), c_imaginary];
        let mut big_q: TanPoly = TanPoly::new();
        for (binomial, k) in binomials(j).iter().zip(0i64..) {
            // the term binomial(j, k) t^(j - k) Re(c i^k)
            let part: Element = field.times_integer(&cycle[(k % 4) as usize], &(Int::from(2) * binomial));
            big_q = poly_add(&big_q, &TanPoly::from([(j - k, part)]), false, e);
        }
        elementary.push(mul(&[poly_expr(&big_q, &field, node)?, pw(&special_expr, &int(-j))?])?);
        let derivative: TanPoly = poly_add(
            &poly_derivative(&big_q, &dv, e)?,
            &poly_scaled(&big_q, &e.scaled(&dv, &kx.from_int(2 * j)), 1, e),
            true,
            e,
        );
        let (reduced, remainder) = poly_divmod(&poly_add(&numerator_j, &derivative, true, e), 1, e)?;
        if !remainder.is_empty() {
            return Err(PolyError::NotImplemented(
                "the part at t = i was not removed".to_string(),
            ));
        }
        if j == 1 {
            if let Some(c) = reduced.get(&0) {
                leftover = e.add(&leftover, c);
            }
            numerator_j = TanPoly::new();
        } else {
            numerator_j = reduced;
        }
        j -= 1;
    }
    if !numerator_j.is_empty() {
        rest.push(mul(&[
            poly_expr(&numerator_j, &field, node)?,
            pw(&special_expr, &int(-j))?,
        ])?);
    }
    if !is_real(&field, &leftover) {
        return Ok(None);
    }
    if !rest.is_empty() {
        // a component which is not elementary: the integral is not, whatever
        // the algebraic component is
        rest.push(field.expr(&leftover)?);
        let answer: Basic = add(&elementary)?;
        if answer == zero {
            return Ok(Some((zero, non_elementary_integral(f, x)?)));
        }
        return Ok(Some((answer, non_elementary_integral(&add(&rest)?, x)?)));
    }
    let Some((a, n)) = integrate_algebraic_part(&field.expr(&leftover)?, x)? else {
        return Ok(None);
    };
    elementary.push(a);
    let answer: Basic = add(&elementary)?;
    if n == zero {
        return Ok(Some((answer, zero)));
    }
    if answer == zero {
        return Ok(Some((zero, non_elementary_integral(f, x)?)));
    }
    Ok(Some((answer, non_elementary_integral(&n, x)?)))
}

// A tangent together with exponentials

/// The solution `b` in `E[theta]` of `Db + W' b = a`, `theta = tan(V)` (`D theta = V' (1 +
/// theta^2)`), `W` real and nonconstant, or `None` when there is none (then the integral of
/// `a e^W` is not elementary) (`_solve_tangent_rde`).
///
/// The solutions are polynomials in `theta`: a normal factor of the denominator of `b` would
/// remain in that of `Db + W'b` with a higher multiplicity, and a power `(theta -+
/// sqrt(-1))^{-j}` has the coefficient `c' + (W' -+ 2 sqrt(-1) j V') c` there, zero only for
/// `c = 0` (`W -+ 2 sqrt(-1) j V` is not constant). The coefficient of `theta^k` of `Db +
/// W'b` is `b_k' + W' b_k + (k + 1) V' b_{k+1} + (k - 1) V' b_{k-1}`, so that `deg b = deg a -
/// 1` when `deg a >= 1` (the leading coefficient `n V' b_n` of degree `n + 1`; `deg a = 1` has
/// no solution) and `b` in `E` when `deg a = 0`: the coefficients `b_n, ..., b_1` follow from
/// those of `theta^{n+1}, ..., theta^2`, the one of `theta` is a condition, and `b_0` solves
/// the Risch differential equation `b_0' + W' b_0 = a_0 - V' b_1` on the curve (unique:
/// `e^{-W}` is not algebraic). This is the polynomial case of the Risch differential equation
/// over a hypertangent monomial (Bronstein, section 6.5, `deg D theta = 2`).
fn solve_tangent_rde(a: &TanPoly, dw: &Element, dv: &Element, field: &CurveField) -> PolyResult<Option<TanPoly>> {
    let e: &NumberCurve = &field.e;
    let multiple = |k: i64| e.scaled(dv, &e.kx.from_int(k));
    let at = |p: &TanPoly, k: i64| p.get(&k).cloned().unwrap_or_else(|| e.zero());
    let Some(top) = top_degree(a) else {
        return Ok(Some(TanPoly::new()));
    };
    let mut b: TanPoly = TanPoly::new();
    if top == 1 {
        return Ok(None);
    }
    if top >= 2 {
        let n: i64 = top - 1;
        b.insert(n, e.mul(&a[&top], &e.invert(&multiple(n))?));
        for k in (2..=n).rev() {
            crate::timeout::check()?;
            let b_k: Element = at(&b, k);
            let mut value: Element = e.sub(&at(a, k), &e.derivative(&b_k)?);
            value = e.sub(&value, &e.mul(dw, &b_k));
            value = e.sub(&value, &e.mul(&at(&b, k + 1), &multiple(k + 1)));
            b.insert(k - 1, e.mul(&value, &e.invert(&multiple(k - 1))?));
        }
        let b_1: Element = at(&b, 1);
        let mut condition: Element = e.add(&e.derivative(&b_1)?, &e.mul(dw, &b_1));
        condition = e.add(&condition, &e.mul(&at(&b, 2), &multiple(2)));
        if !e.is_zero(&e.sub(&condition, &at(a, 1))) {
            return Ok(None);
        }
    }
    let rhs: Element = e.sub(&at(a, 0), &e.mul(dv, &at(&b, 1)));
    let Some(b_0) = solve_rde_on_curve(e, &field.basis, &field.orders, dw, &rhs)? else {
        return Ok(None);
    };
    b.insert(0, b_0);
    Ok(Some(cleaned(b, e)))
}

/// The exponent `sum_k k W` of a product of powers of the exponentials.
fn exponent_of<K: Domain>(vector: &[i64], exponents: &[FieldElement<K>], e: &FunctionField<K>) -> FieldElement<K> {
    let mut w: FieldElement<K> = e.zero();
    for (k, u) in vector.iter().zip(exponents) {
        if *k != 0 {
            w = e.add(&w, &e.scaled(u, &e.kx.from_int(*k)));
        }
    }
    w
}

/// The coefficients of the exponents of an integrand with a tangent: polynomials in the
/// tangent for the moving ones, expressions for the constant ones.
struct TangentClasses {
    field: CurveField,
    v: Element,
    moving: Vec<(Vec<i64>, Element, TanPoly)>,
    constant: Vec<(Element, Basic)>,
}

/// The guarded part of `_integrate_exponentials_tangent`.
fn tangent_classes(
    radicals: &[Basic],
    x: &Basic,
    w: &Basic,
    theta: &Basic,
    expansion: &Expansion,
) -> PolyResult<Option<TangentClasses>> {
    let field: CurveField = CurveField::new(&add(radicals)?, x, false)?;
    let e: &NumberCurve = &field.e;
    let v: Element = field.element(w)?;
    let mut exponents: Vec<Element> = Vec::new();
    for exponential in &expansion.exponentials {
        exponents.push(field.element(&exponential.real)?);
    }
    let mut moving: Vec<(Vec<i64>, Element, TanPoly)> = Vec::new();
    let mut constant: Vec<(Element, Basic)> = Vec::new();
    let mut memo: HashMap<Basic, Option<TanQuotient>> = HashMap::new();
    for group in &expansion.groups {
        crate::timeout::check()?;
        let exponent: Element = exponent_of(&group.vector, &exponents, e);
        if field.is_constant(&exponent)? {
            match constant.iter_mut().find(|(u, _)| *u == exponent) {
                Some(entry) => entry.1 = add(&[entry.1.clone(), group.real.clone()])?,
                None => constant.push((exponent, group.real.clone())),
            }
            continue;
        }
        let Some((numerator, denominator)) = tan_rational(&group.real, theta, x, &field, &mut memo)? else {
            return Ok(None);
        };
        let Some(c) = denominator.get(&0).filter(|_| pdeg(&denominator) == 0) else {
            return Ok(None);
        };
        let a: TanPoly = poly_scaled(&numerator, &e.invert(c)?, 0, e);
        moving.push((group.vector.clone(), exponent, a));
    }
    Ok(Some(TangentClasses {
        field,
        v,
        moving,
        constant,
    }))
}

/// The integral of `f`, a Laurent polynomial in real exponentials `e^W` of algebraic
/// functions (`exp`, `sinh`, `cosh`) whose coefficients are polynomials in `node = tan(V)`,
/// `V` algebraic (the coefficient without exponential a rational function of it)
/// (`_integrate_exponentials_tangent`).
///
/// `e^W` is a monomial over `E(tan V)` (`W` real: `W - 2 sqrt(-1) r V` is not constant), so
/// that by the theorem of the module documentation over `E(theta)` the integral is elementary
/// exactly when each equation `Db + W' b = a_W` has a solution in `E(theta)`
/// ([`solve_tangent_rde`]) and the coefficient without exponential has an elementary integral
/// ([`integrate_tangent`]). `None` when `f` is not of this form or the integral is not
/// decided.
fn integrate_exponentials_tangent(f: &Basic, x: &Basic, node: &Basic) -> PolyResult<Option<Integral>> {
    let zero: Basic = Basic::zero();
    let w: &Basic = &node.args()[0];
    if f.has(&Basic::imaginary_unit()) || !is_algebraic(w, x) {
        return Ok(None);
    }
    let radicals: Vec<Basic> = radicals_of(f, x);
    if radicals.is_empty() {
        return Ok(None);
    }
    let theta: Basic = unique_dummy("tan");
    let g: Basic = xrep(f, &[(node.clone(), theta.clone()), (cot(w)?, pw(&theta, &int(-1))?)])?;
    let Some(expansion) = expansion(&g, x)? else {
        return Ok(None);
    };
    if has_imaginary_parts(&expansion) {
        // sines and cosines with the tangent: exp(I*U) may be algebraic
        // over E(tan V) (U = 2*k*V); not handled
        return Ok(None);
    }
    let classes: TangentClasses = match tangent_classes(&radicals, x, w, &theta, &expansion) {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(e) if is_field_error(&e) || is_arithmetic_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let field: &CurveField = &classes.field;
    let e: &NumberCurve = &field.e;
    if classes.moving.is_empty() {
        return Ok(None);
    }
    let dv: Element = e.derivative(&classes.v)?;
    if e.is_zero(&dv) {
        return Ok(None);
    }
    let atoms_of = |vector: &[i64]| -> R { mul(&atom_powers(&used_exponentials(vector, &expansion.exponentials))?) };
    let mut elementary: Vec<Basic> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    let mut solved: Vec<(&Vec<i64>, TanPoly)> = Vec::new();
    for (vector, exponent, a) in &classes.moving {
        if a.is_empty() {
            continue;
        }
        match solve_tangent_rde(a, &e.derivative(exponent)?, &dv, field)? {
            None => rest.push(mul(&[poly_expr(a, field, node)?, atoms_of(vector)?])?),
            Some(b) => solved.push((vector, b)),
        }
    }
    let mut done: BTreeSet<usize> = BTreeSet::new();
    for (i, (vector, b)) in solved.iter().enumerate() {
        if !done.insert(i) {
            continue;
        }
        let opposite: Vec<i64> = vector.iter().map(|k| -k).collect();
        let used: Vec<(i64, &Exponential)> = used_exponentials(vector, &expansion.exponentials);
        if used.iter().all(|(_, e)| e.hyperbolic) {
            if let Some(j) = (0..solved.len()).find(|j| !done.contains(j) && *solved[*j].0 == opposite) {
                // b e^W + o e^-W = (b + o) cosh W + (b - o) sinh W, as the
                // integrand has them
                done.insert(j);
                let other: &TanPoly = &solved[j].1;
                let even: Basic = poly_expr(&poly_add(b, other, false, e), field, node)?;
                let odd: Basic = poly_expr(&poly_add(b, other, true, e), field, node)?;
                elementary.push(hyperbolic_sum(even, odd, &real_argument(&used)?)?);
                continue;
            }
        }
        elementary.push(mul(&[poly_expr(b, field, node)?, atoms_of(vector)?])?);
    }
    // the components with a constant exponent: kappa*alpha, kappa = exp(c)
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for (exponent, coefficient) in &classes.constant {
        let Some(value) = constant_number(field, exponent)? else {
            return Ok(None);
        };
        let (c, _) = scalar_expr(&value, field.gaussian);
        let alpha: Basic = xrep(coefficient, &[(theta.clone(), node.clone())])?;
        if alpha != zero {
            pieces.push((exp(&c)?, alpha));
        }
    }
    with_components(f, x, elementary, rest, pieces, &|alpha| {
        if !alpha.has(node) {
            return integrate_algebraic_part(alpha, x);
        }
        Ok(integrate_tangent(alpha, x, node)?.map(|(a, n)| {
            let left: Basic = if matches!(n.head(), Head::NonElementaryIntegral) {
                n.args()[0].clone()
            } else {
                n
            };
            (a, left)
        }))
    })
}

/// Whether an exponent or a coefficient of the expansion has an imaginary part.
fn has_imaginary_parts(expansion: &Expansion) -> bool {
    let zero: Basic = Basic::zero();
    expansion.exponentials.iter().any(|e| e.imaginary != zero) || expansion.groups.iter().any(|g| g.imaginary != zero)
}

// Logarithms in the coefficients of the exponentials

/// A polynomial in the logarithms over the field, by the vectors of the exponents of its
/// monomials (`LogPoly`).
type LogPoly = BTreeMap<Vec<i64>, Element>;

/// A term `b e^W` of the integrand or of the answer: `(vector, W, b)`.
type LogTerm = (Vec<i64>, Element, LogPoly);

/// Whether the logarithms of the rational functions `arguments` of `x` are algebraically
/// independent over the curve `E`: their derivatives `u_i'/u_i` have no combination `sum c_i
/// u_i'/u_i = w'` with `w` in `E` (Kolchin–Ostrowski), and taking traces `w` may be taken in
/// `Q(x)`, where a logarithmic derivative has simple poles with the residues `sum_i c_i ord_p
/// u_i` and `w'` none: they are independent exactly when the vectors of the orders of the
/// `u_i` at the irreducible factors over `Q` are linearly independent (conjugate places have
/// the same orders) (`_independent_logarithms`).
fn independent_logarithms(arguments: &[Basic], x: &Basic) -> PolyResult<bool> {
    let mut factors: Vec<Basic> = Vec::new();
    let mut rows: Vec<BTreeMap<usize, Rat>> = Vec::new();
    for u in arguments {
        let (numerator, denominator) = as_numer_denom(&cancel(u, &[])?)?;
        let mut row: BTreeMap<usize, Rat> = BTreeMap::new();
        for (part, sign) in [(numerator, Rat::ONE), (denominator, -Rat::ONE)] {
            if !part.has(x) {
                continue;
            }
            for (p, k) in factor_list(&part, std::slice::from_ref(x))?.1 {
                let Some(k) = k.as_rational().filter(|_| p.has(x) && is_integer_class(&k)) else {
                    continue;
                };
                let opposite: Basic = mul(&[int(-1), p.clone()])?;
                let index: usize = match factors.iter().position(|q| *q == p) {
                    Some(index) => index,
                    None => match factors.iter().position(|q| *q == opposite) {
                        Some(index) => index,
                        None => {
                            factors.push(p);
                            factors.len() - 1
                        }
                    },
                };
                *row.entry(index).or_insert(Rat::ZERO) += &sign * k;
            }
        }
        rows.push(row);
    }
    // the rank of the rows by Gaussian elimination
    let mut pivots: Vec<(usize, BTreeMap<usize, Rat>)> = Vec::new();
    for mut row in rows {
        row.retain(|_, c| !c.is_zero());
        for (column, pivot) in &pivots {
            let Some(value) = row.get(column) else { continue };
            let scale: Rat = value / &pivot[column];
            for (j, c) in pivot {
                *row.entry(*j).or_insert(Rat::ZERO) -= &scale * c;
            }
            row.retain(|_, c| !c.is_zero());
        }
        let Some(column) = row.keys().next().copied() else {
            return Ok(false);
        };
        pivots.push((column, row));
    }
    Ok(true)
}

/// The vectors of `length` nonnegative integers of sum `total`, the first entries highest
/// first (`indices` in `_solve_logarithmic_rde`).
fn indices(total: i64, length: usize) -> Vec<Vec<i64>> {
    if length == 1 {
        return vec![vec![total]];
    }
    let mut found: Vec<Vec<i64>> = Vec::new();
    for i in (0..=total).rev() {
        for rest in indices(total - i, length - 1) {
            let mut vector: Vec<i64> = vec![i];
            vector.extend(rest);
            found.push(vector);
        }
    }
    found
}

/// The solution `b` in `E[t_1, ..., t_k]` of `Db + W' b = a`, `t_i` independent logarithms over
/// `E` (`D t_i` in `E`) and `W` in `E` nonconstant, or `None` when there is none (then the
/// integral of `a e^W` is not elementary) (`_solve_logarithmic_rde`).
///
/// The solutions are polynomials (a factor of the denominator of `b` remains in that of `Db +
/// W'b`, with a higher multiplicity: the primitive monomials have no special polynomials), of
/// total degree at most that of `a`: the coefficient of `t^beta` of `Db + W'b` is `b_beta' +
/// W' b_beta + sum_i (beta_i + 1) Dt_i b_{beta + e_i}`, so that from the top degree down each
/// `b_beta` solves a Risch differential equation on the curve (with a unique solution: `e^{-W}`
/// is not algebraic).
fn solve_logarithmic_rde(a: &LogPoly, dw: &Element, dt: &[Element], field: &CurveField) -> PolyResult<Option<LogPoly>> {
    let e: &NumberCurve = &field.e;
    let degree: i64 = a.keys().map(|beta| beta.iter().sum::<i64>()).max().unwrap_or(-1);
    let mut b: LogPoly = LogPoly::new();
    for total in (0..=degree).rev() {
        for beta in indices(total, dt.len()) {
            crate::timeout::check()?;
            let mut rhs: Element = a.get(&beta).cloned().unwrap_or_else(|| e.zero());
            for (i, dt_i) in dt.iter().enumerate() {
                let mut above: Vec<i64> = beta.clone();
                above[i] += 1;
                if let Some(c) = b.get(&above) {
                    rhs = e.sub(&rhs, &e.scaled(&e.mul(dt_i, c), &e.kx.from_int(above[i])));
                }
            }
            if e.is_zero(&rhs) {
                continue;
            }
            let Some(solution) = solve_rde_on_curve(e, &field.basis, &field.orders, dw, &rhs)? else {
                return Ok(None);
            };
            b.insert(beta, solution);
        }
    }
    Ok(Some(b))
}

/// The data of an integrand with logarithms on the curve of its radicals: the derivatives of
/// the logarithms, the terms with a moving exponent and those with a constant one.
struct LogClasses {
    field: CurveField,
    dt: Vec<Element>,
    moving: Vec<LogTerm>,
    constant: Vec<(Element, Basic)>,
}

/// `p[key] + c` in place.
fn accumulate_log(p: &mut LogPoly, key: Vec<i64>, c: Element, e: &NumberCurve) {
    let sum: Element = match p.get(&key) {
        Some(old) => e.add(old, &c),
        None => c,
    };
    p.insert(key, sum);
}

/// `e` as a polynomial in the logarithms over the field (`log_polynomial` in
/// `_integrate_exponentials_logarithms`).
fn log_polynomial(e: &Basic, symbols: &[Basic], field: &CurveField) -> PolyResult<Option<LogPoly>> {
    let Some(found) = laurent(e, symbols)? else {
        return Ok(None);
    };
    if found.iter().any(|(key, _)| key.iter().any(|k| *k < 0)) {
        return Ok(None);
    }
    let mut result: LogPoly = LogPoly::new();
    for (key, c) in found {
        if c != Basic::zero() {
            result.insert(key, field.element(&c)?);
        }
    }
    Ok(Some(result))
}

/// The guarded part of `_integrate_exponentials_logarithms`.
fn logarithm_classes(
    radicals: &[Basic],
    x: &Basic,
    arguments: &[Basic],
    symbols: &[Basic],
    expansion: &Expansion,
) -> PolyResult<Option<LogClasses>> {
    let zero: Basic = Basic::zero();
    let complex: bool = has_imaginary_parts(expansion);
    let field: CurveField = CurveField::new(&add(radicals)?, x, complex)?;
    let e: &NumberCurve = &field.e;
    let i_unit: Element = if complex { field.i_unit() } else { e.zero() };
    let mut dt: Vec<Element> = Vec::new();
    for u in arguments {
        let u: Element = field.element(u)?;
        dt.push(e.mul(&e.derivative(&u)?, &e.invert(&u)?));
    }
    let mut exponents: Vec<Element> = Vec::new();
    for exponential in &expansion.exponentials {
        let mut w: Element = field.element(&exponential.real)?;
        if exponential.imaginary != zero {
            w = e.add(&w, &e.mul(&i_unit, &field.element(&exponential.imaginary)?));
        }
        exponents.push(w);
    }
    let mut moving: Vec<LogTerm> = Vec::new();
    let mut constant: Vec<(Element, Basic)> = Vec::new();
    for group in &expansion.groups {
        crate::timeout::check()?;
        let w: Element = exponent_of(&group.vector, &exponents, e);
        if field.is_constant(&w)? {
            let coefficient: Basic = add(&[
                group.real.clone(),
                mul(&[Basic::imaginary_unit(), group.imaginary.clone()])?,
            ])?;
            match constant.iter_mut().find(|(u, _)| *u == w) {
                Some(entry) => entry.1 = add(&[entry.1.clone(), coefficient])?,
                None => constant.push((w, coefficient)),
            }
            continue;
        }
        let Some(mut a) = log_polynomial(&group.real, symbols, &field)? else {
            return Ok(None);
        };
        if group.imaginary != zero {
            let Some(imaginary) = log_polynomial(&group.imaginary, symbols, &field)? else {
                return Ok(None);
            };
            for (key, c) in imaginary {
                accumulate_log(&mut a, key, e.mul(&i_unit, &c), e);
            }
        }
        match moving.iter_mut().find(|(_, u, _)| *u == w) {
            Some((_, _, sum)) => {
                for (key, c) in a {
                    accumulate_log(sum, key, c, e);
                }
            }
            None => moving.push((group.vector.clone(), w, a)),
        }
    }
    Ok(Some(LogClasses {
        field,
        dt,
        moving,
        constant,
    }))
}

/// The integral of `f`, a Laurent polynomial in exponentials `e^W` of algebraic functions
/// (`exp`, `sin`, `cos`, `sinh`, `cosh`) whose coefficients are polynomials in logarithms `log
/// u_i` of rational functions `u_i` of `x`, with coefficients on the curve of the radicals
/// (`_integrate_exponentials_logarithms`).
///
/// The logarithms are independent monomials over `E` when the orders of the `u_i` are
/// ([`independent_logarithms`]), and `e^W`, `W` in `E` not constant, is a monomial over `E(t_1,
/// ..., t_k)` (a relation `n W' = u'/u` would need `u` in `E` up to a constant, the primitive
/// monomials having no special polynomials, and `n dW` has no simple pole); so by the theorem
/// of the module documentation the integral is elementary exactly when each equation `Db + W'b
/// = a_W` has a solution ([`solve_logarithmic_rde`]) and the coefficient without exponential
/// has an elementary integral (by [`risch_integrate_separate`]). `None` when `f` is not of
/// this form or the integral is not decided.
fn integrate_exponentials_logarithms(f: &Basic, x: &Basic) -> PolyResult<Option<Integral>> {
    let mut nodes: Vec<Basic> = atoms(f, &|a| is_fn(a, &[Function::Log]) && a.has(x));
    nodes.sort_by_cached_key(sort_key);
    if nodes.is_empty() {
        return Ok(None);
    }
    let arguments: Vec<Basic> = nodes.iter().map(|node| node.args()[0].clone()).collect();
    if !arguments
        .iter()
        .all(|u| is_rational_function(u, std::slice::from_ref(x)))
        || !independent_logarithms(&arguments, x)?
    {
        return Ok(None);
    }
    let radicals: Vec<Basic> = radicals_of(f, x);
    if radicals.is_empty() {
        return Ok(None);
    }
    let symbols: Vec<Basic> = nodes.iter().map(|_| unique_dummy("log")).collect();
    let rule: Vec<(Basic, Basic)> = nodes.iter().cloned().zip(symbols.iter().cloned()).collect();
    let Some(expansion) = expansion(&xrep(f, &rule)?, x)? else {
        return Ok(None);
    };
    let classes: LogClasses = match logarithm_classes(&radicals, x, &arguments, &symbols, &expansion) {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(e) if is_field_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let LogClasses {
        field,
        dt,
        moving,
        constant,
    } = classes;
    let e: &NumberCurve = &field.e;
    if moving.is_empty() {
        return Ok(None);
    }
    let restore: Vec<(Basic, Basic)> = symbols.iter().cloned().zip(nodes.iter().cloned()).collect();
    let log_expr = |p: &LogPoly| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for (key, c) in p.iter().filter(|(_, c)| !e.is_zero(c)) {
            let mut factors: Vec<Basic> = vec![field.expr(c)?];
            for (k, node) in key.iter().zip(&nodes).filter(|(k, _)| **k != 0) {
                factors.push(pw(node, &int(*k))?);
            }
            terms.push(mul(&factors)?);
        }
        add(&terms)
    };
    let mut solved: Vec<LogTerm> = Vec::new();
    let mut failed: Vec<LogTerm> = Vec::new();
    for (vector, w, mut a) in moving {
        a.retain(|_, c| !e.is_zero(c));
        if a.is_empty() {
            continue;
        }
        match solve_logarithmic_rde(&a, &e.derivative(&w)?, &dt, &field)? {
            None => failed.push((vector, w, a)),
            Some(solution) => solved.push((vector, w, solution)),
        }
    }
    let real: bool = !f.has(&Basic::imaginary_unit());
    let exponentials: &[Exponential] = &expansion.exponentials;
    let Some(elementary) = written_exponential_terms(&solved, exponentials, &field, real, &log_expr)? else {
        return Ok(None);
    };
    let Some(rest) = written_exponential_terms(&failed, exponentials, &field, real, &log_expr)? else {
        return Ok(None);
    };
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for (w, coefficient) in &constant {
        let Some(value) = constant_number(&field, w)? else {
            return Ok(None);
        };
        let (re_c, im_c) = scalar_expr(&value, field.gaussian);
        let alpha: Basic = xrep(coefficient, &restore)?;
        if alpha != Basic::zero() {
            let exponent: Basic = add(&[re_c, mul(&[Basic::imaginary_unit(), im_c])?])?;
            pieces.push((exp(&exponent)?, alpha));
        }
    }
    with_components(f, x, elementary, rest, pieces, &|alpha| {
        integrate_algebraic_part(alpha, x)
    })
}

/// `p + q`, or `p - q` when `subtract`, the zero coefficients kept.
fn log_sum(p: &LogPoly, q: &LogPoly, subtract: bool, e: &NumberCurve) -> LogPoly {
    let mut result: LogPoly = p.clone();
    for (key, c) in q {
        let term: Element = if subtract { e.neg(c) } else { c.clone() };
        accumulate_log(&mut result, key.clone(), term, e);
    }
    result
}

/// The terms `b e^W` of the classes `(vector, W, b)`, for a real integrand in the real form: `b
/// e^W` plus its conjugate as `2 e^{Re W} (Re b cos Im W - Im b sin Im W)`, and the pairs of
/// opposite exponents of `sinh`, `cosh` with them (`None` when the coefficients of conjugate
/// exponents are not conjugate) (`_written_exponential_terms`).
fn written_exponential_terms(
    pool: &[LogTerm],
    exponentials: &[Exponential],
    field: &CurveField,
    real: bool,
    coefficient_expr: &dyn Fn(&LogPoly) -> R,
) -> PolyResult<Option<Vec<Basic>>> {
    let e: &NumberCurve = &field.e;
    let zero: Basic = Basic::zero();
    let mut terms: Vec<Basic> = Vec::new();
    let mut done: BTreeSet<usize> = BTreeSet::new();
    let mapped = |p: &LogPoly, image: &dyn Fn(&Element) -> Element| -> LogPoly {
        p.iter().map(|(key, c)| (key.clone(), image(c))).collect()
    };
    let is_zero = |p: &LogPoly| p.values().all(|c| e.is_zero(c));
    for (i, (vector, w, b)) in pool.iter().enumerate() {
        if !done.insert(i) {
            continue;
        }
        let used: Vec<(i64, &Exponential)> = used_exponentials(vector, exponentials);
        if real && !used.is_empty() && used.iter().all(|(_, e)| e.hyperbolic) {
            let opposite: Element = e.neg(w);
            if let Some(partner) = (0..pool.len()).find(|j| !done.contains(j) && pool[*j].1 == opposite) {
                done.insert(partner);
                let other: &LogPoly = &pool[partner].2;
                let even: Basic = coefficient_expr(&log_sum(b, other, false, e))?;
                let odd: Basic = coefficient_expr(&log_sum(b, other, true, e))?;
                terms.push(hyperbolic_sum(even, odd, &real_argument(&used)?)?);
                continue;
            }
        }
        if !real || !field.gaussian {
            let mut factors: Vec<Basic> = vec![coefficient_expr(b)?];
            factors.extend(atom_powers(&used)?);
            terms.push(mul(&factors)?);
            continue;
        }
        let mut growth: Vec<Basic> = Vec::new();
        let mut angle: Vec<Basic> = Vec::new();
        for (k, exponential) in &used {
            if exponential.real != zero {
                growth.push(pw(&exp(&exponential.real)?, &int(*k))?);
            }
            if exponential.imaginary != zero {
                angle.push(mul(&[int(*k), exponential.imaginary.clone()])?);
            }
        }
        let (growth, angle) = (mul(&growth)?, add(&angle)?);
        let real_part: LogPoly = mapped(b, &|c| field.real_imaginary(c).0);
        let imaginary_part: LogPoly = mapped(b, &|c| field.real_imaginary(c).1);
        let target: Element = conjugate(w);
        if target == *w {
            if !is_zero(&imaginary_part) {
                return Ok(None);
            }
            terms.push(mul(&[coefficient_expr(&real_part)?, growth])?);
            continue;
        }
        let Some(partner) = (0..pool.len()).find(|j| !done.contains(j) && pool[*j].1 == target) else {
            return Ok(None);
        };
        if !is_zero(&log_sum(&pool[partner].2, &mapped(b, &conjugate), true, e)) {
            return Ok(None);
        }
        done.insert(partner);
        let wave: Basic = add(&[
            mul(&[coefficient_expr(&real_part)?, cos(&angle)?])?,
            mul(&[int(-1), coefficient_expr(&imaginary_part)?, sin(&angle)?])?,
        ])?;
        terms.push(mul(&[int(2), growth, wave])?);
    }
    Ok(Some(terms))
}

// Parameters

/// The function field `E` of the radicals of the integrand over `C = Q(parameters)`, with an
/// integral basis normal at infinity ([`ParametricIntegrand`] gives the curve of a primitive
/// element over `C`); `ValueError` when the radicals have none (dependent radicals, other
/// constants) (`_ParametricField`).
struct ParametricField {
    integrand: ParametricIntegrand,
    basis: Vec<ConstantElement>,
    orders: Vec<i64>,
}

impl ParametricField {
    fn new(radicals: &[Basic], parameters: &[Basic], x: &Basic) -> PolyResult<ParametricField> {
        // the parameters joined to the radicals (as rational terms) so that
        // all of them are constants of the field
        let mut terms: Vec<Basic> = radicals.to_vec();
        for p in parameters {
            terms.push(mul(&[p.clone(), x.clone()])?);
        }
        let integrand: ParametricIntegrand = ParametricIntegrand::new(&add(&terms)?, x)?;
        let basis: Vec<ConstantElement> = integrand.field.normal_basis()?;
        let orders: Vec<i64> = integrand.field.pole_orders_at_infinity(&basis)?;
        Ok(ParametricField {
            integrand,
            basis,
            orders,
        })
    }

    fn e(&self) -> &FunctionField<ConstantField> {
        &self.integrand.field
    }

    /// The element of an expression rational in `x`, the radicals and the parameters
    /// (`element`).
    fn element(&self, expr: &Basic) -> PolyResult<ConstantElement> {
        let mut rewritten: Basic = expr.clone();
        for g in &self.integrand.generators {
            rewritten = rewrite_radical(&rewritten, &g.base, &g.symbol, g.q)?;
        }
        self.integrand.to_field(&rewritten)
    }

    /// The element written in the radicals of the integrand (`expr`).
    fn expr(&self, e: &ConstantElement) -> R {
        let kx = &self.e().kx;
        let unit: FracElement<Constant> = kx.from_ring(&self.e().unit);
        let mut coordinates: Vec<FracElement<Constant>> = Vec::new();
        let mut scale: FracElement<Constant> = kx.one();
        for c in &e.coefficients {
            coordinates.push(kx.mul(c, &scale));
            scale = kx.mul(&scale, &unit);
        }
        self.integrand.radicals_expr(&coordinates)
    }

    fn is_constant(&self, e: &ConstantElement) -> PolyResult<bool> {
        Ok(self.e().is_zero(&self.e().derivative(e)?))
    }

    /// The value of a constant element, an expression in the parameters (`constant_expr`).
    fn constant_expr(&self, e: &ConstantElement) -> R {
        let Some((n, d)) = e.coefficients.first().and_then(|c| c.numer.last().zip(c.denom.last())) else {
            return Ok(Basic::zero());
        };
        self.integrand.constant_expr(&self.integrand.c.quo(n, d)?)
    }
}

/// A term `a e^W` with parameters: `(vector, W, a)`.
type ParametricTerm = (Vec<i64>, ConstantElement, ConstantElement);

/// The guarded part of `_integrate_parametric_exponentials`: the field, the terms with a moving
/// exponent and those with a constant one `(W, a)`.
fn parametric_classes(
    radicals: &[Basic],
    parameters: &[Basic],
    x: &Basic,
    expansion: &Expansion,
) -> PolyResult<(
    ParametricField,
    Vec<ParametricTerm>,
    Vec<(ConstantElement, ConstantElement)>,
)> {
    let field: ParametricField = ParametricField::new(radicals, parameters, x)?;
    let e: &FunctionField<ConstantField> = field.e();
    let mut exponents: Vec<ConstantElement> = Vec::new();
    for exponential in &expansion.exponentials {
        exponents.push(field.element(&exponential.real)?);
    }
    let mut moving: Vec<ParametricTerm> = Vec::new();
    let mut constant: Vec<(ConstantElement, ConstantElement)> = Vec::new();
    for group in &expansion.groups {
        crate::timeout::check()?;
        let w: ConstantElement = exponent_of(&group.vector, &exponents, e);
        let a: ConstantElement = field.element(&group.real)?;
        if field.is_constant(&w)? {
            match constant.iter_mut().find(|(u, _)| *u == w) {
                Some(entry) => entry.1 = e.add(&entry.1, &a),
                None => constant.push((w, a)),
            }
            continue;
        }
        match moving.iter_mut().find(|(_, u, _)| *u == w) {
            Some(entry) => entry.2 = e.add(&entry.2, &a),
            None => moving.push((group.vector.clone(), w, a)),
        }
    }
    Ok((field, moving, constant))
}

/// The terms `b e^W`, and `b e^W + c e^-W` as `(b + c) cosh W + (b - c) sinh W` when the
/// integrand has the exponentials through `sinh` and `cosh` only (`written` in
/// `_integrate_parametric_exponentials`).
fn written_parametric_terms(
    pool: &[ParametricTerm],
    exponentials: &[Exponential],
    field: &ParametricField,
) -> PolyResult<Vec<Basic>> {
    let e: &FunctionField<ConstantField> = field.e();
    let mut terms: Vec<Basic> = Vec::new();
    let mut done: BTreeSet<usize> = BTreeSet::new();
    for (i, (vector, w, b)) in pool.iter().enumerate() {
        if !done.insert(i) {
            continue;
        }
        let used: Vec<(i64, &Exponential)> = used_exponentials(vector, exponentials);
        if !used.is_empty() && used.iter().all(|(_, e)| e.hyperbolic) {
            let opposite: ConstantElement = e.neg(w);
            if let Some(partner) = (0..pool.len()).find(|j| !done.contains(j) && pool[*j].1 == opposite) {
                done.insert(partner);
                let other: &ConstantElement = &pool[partner].2;
                let even: Basic = field.expr(&e.add(b, other))?;
                let odd: Basic = field.expr(&e.sub(b, other))?;
                terms.push(hyperbolic_sum(even, odd, &real_argument(&used)?)?);
                continue;
            }
        }
        let mut factors: Vec<Basic> = vec![field.expr(b)?];
        factors.extend(atom_powers(&used)?);
        terms.push(mul(&factors)?);
    }
    Ok(terms)
}

/// The integral of `f`, a Laurent polynomial in real exponentials `e^W` (`exp`, `sinh`, `cosh`)
/// of algebraic functions over `C = Q(parameters)` with coefficients in the function field `E`
/// of the radicals over `C`: the theorem of the module documentation over the constants `C`
/// (Liouville's theorem holds over any field of constants of characteristic zero; a solution of
/// `Db + W'b = a` with constants algebraic over `C` gives one in `E`, the equation being a
/// linear system over `C`), with the Risch differential equations solved on the curve over `C`
/// ([`solve_rde_on_curve`]) (`_integrate_parametric_exponentials`).
///
/// **Generic parameters**, as for the Risch algorithm and the curves with parameters
/// (`docs/conventions.md`): the computation divides by rational functions of the parameters, so
/// the elementary part is an antiderivative where it is defined and a verdict *not elementary*
/// holds for all values of the parameters but those where a polynomial in them vanishes
/// (`e^{a sqrt(x^3 + 1)}` at `a = 0`). `None` when `f` is not of this form or the integral is not
/// decided.
fn integrate_parametric_exponentials(f: &Basic, x: &Basic, parameters: &[Basic]) -> PolyResult<Option<Integral>> {
    let radicals: Vec<Basic> = radicals_of(f, x);
    if radicals.is_empty() || f.has(&Basic::imaginary_unit()) {
        return Ok(None);
    }
    let Some(expansion) = expansion(f, x)? else {
        return Ok(None);
    };
    if has_imaginary_parts(&expansion) {
        return Ok(None);
    }
    let (field, mut moving, constant) = match parametric_classes(&radicals, parameters, x, &expansion) {
        Ok(found) => found,
        Err(e) if is_field_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let e: &FunctionField<ConstantField> = field.e();
    moving.retain(|(_, _, a)| !e.is_zero(a));
    if moving.is_empty() {
        return Ok(None);
    }
    let mut solved: Vec<ParametricTerm> = Vec::new();
    let mut failed: Vec<ParametricTerm> = Vec::new();
    for (vector, w, a) in moving {
        match solve_rde_on_curve(e, &field.basis, &field.orders, &e.derivative(&w)?, &a)? {
            None => failed.push((vector, w, a)),
            Some(b) => solved.push((vector, w, b)),
        }
    }
    let elementary: Vec<Basic> = written_parametric_terms(&solved, &expansion.exponentials, &field)?;
    let rest: Vec<Basic> = written_parametric_terms(&failed, &expansion.exponentials, &field)?;
    let mut pieces: Vec<(Basic, Basic)> = Vec::new();
    for (w, a) in constant.iter().filter(|(_, a)| !e.is_zero(a)) {
        pieces.push((exp(&field.constant_expr(w)?)?, field.expr(a)?));
    }
    with_components(f, x, elementary, rest, pieces, &|alpha| {
        integrate_algebraic_part(alpha, x)
    })
}

// Radicals hidden in transcendental functions

/// The functions `L` of the exponents whose doubles have rational exponentials: `e^{2 atanh u}
/// = (1 + u)/(1 - u)` and `e^{2 acoth u} = (u + 1)/(u - 1)`, whatever the branch (`tanh L = u`
/// or `coth L = u` gives them) (`_HalfLog`).
const HALF_LOG: [Function; 2] = [Function::Atanh, Function::Acoth];

/// A term `q L(u)` of an exponent, `q` rational and `L` one of `atanh`, `acoth` of an algebraic
/// function `u` (`_HalfLogTerm`).
struct HalfLogTerm {
    q: Rat,
    atom: Basic,
}

/// An exponential with terms `q L(u)` in its exponent, the rest of the exponent and these terms.
struct HalfLogNode {
    node: Basic,
    rest: Basic,
    terms: Vec<HalfLogTerm>,
}

/// The exponent split into its terms `q L(u)` and the rest (`_half_log_terms`).
fn half_log_terms(argument: &Basic, x: &Basic) -> PolyResult<(Basic, Vec<HalfLogTerm>)> {
    let mut rest: Vec<Basic> = Vec::new();
    let mut terms: Vec<HalfLogTerm> = Vec::new();
    for term in terms_of(argument) {
        let (q, atom) = as_coeff_mul(&term);
        match q.as_rational() {
            Some(q) if is_fn(&atom, &HALF_LOG) && is_algebraic(&atom.args()[0], x) => {
                terms.push(HalfLogTerm { q: q.clone(), atom });
            }
            _ => rest.push(term),
        }
    }
    Ok((add(&rest)?, terms))
}

/// `e^{2 L(u)}`: `(1 + u)/(1 - u)` for `atanh`, `(u + 1)/(u - 1)` for `acoth`
/// (`_half_log_radicand`).
fn half_log_radicand(atom: &Basic) -> R {
    let u: &Basic = &atom.args()[0];
    let above: Basic = add(&[Basic::one(), u.clone()])?;
    let below: Basic = if is_fn(atom, &[Function::Atanh]) {
        add(&[Basic::one(), mul(&[int(-1), u.clone()])?])?
    } else {
        add(&[u.clone(), int(-1)])?
    };
    mul(&[above, pw(&below, &int(-1))?])
}

/// `e^{q L(u)}` as a product of principal powers, the same function at every point: `atanh u =
/// (log(1 + u) - log(1 - u))/2` with the principal logarithms and `acoth u = atanh(1/u)` (the
/// definitions of the numerical values, mpmath's), and `z^r = e^{r log z}`
/// (`_principal_product`).
fn principal_product(term: &HalfLogTerm) -> R {
    let u: &Basic = &term.atom.args()[0];
    let v: Basic = if is_fn(&term.atom, &[Function::Atanh]) {
        u.clone()
    } else {
        pw(u, &int(-1))?
    };
    let half: Rat = &term.q / Rat::from(Int::from(2));
    let above: Basic = add(&[Basic::one(), v.clone()])?;
    let below: Basic = add(&[Basic::one(), mul(&[int(-1), v])?])?;
    mul(&[
        pw(&above, &Basic::from_rational(half.clone()))?,
        pw(&below, &Basic::from_rational(-half))?,
    ])
}

/// Whether the rational function `e` of `x` is zero (`_is_rational_zero`).
fn is_rational_zero(e: &Basic) -> PolyResult<bool> {
    Ok(cancel(e, &[])? == Basic::zero())
}

/// Whether `y^n - R` is irreducible over the algebraic closure of `Q`, with `x`: `R` is not a
/// `p`-th power for a prime `p | n` (Kummer; over an algebraically closed field of constants `-4
/// R^4` is a fourth power, so that this is the whole condition), that is the multiplicities of
/// the factors of `R` have no common divisor with `n` (`_irreducible_radical`).
fn irreducible_radical(r: &Basic, n: &Int, x: &Basic) -> PolyResult<bool> {
    let (numerator, denominator) = as_numer_denom(&cancel(r, &[])?)?;
    let mut common: Int = n.clone();
    for part in [numerator, denominator] {
        if !part.has(x) {
            continue;
        }
        for (_, k) in sqf_list(&part, std::slice::from_ref(x))?.1 {
            let Some(k) = k.as_rational().filter(|k| denom(k) == Int::ONE) else {
                return Ok(false);
            };
            common = gcd(&common, &numer(k));
        }
    }
    Ok(common == Int::ONE)
}

/// Whether `node` is built from `x` and the `allowed` exponentials by sums, products, integer
/// powers, the logarithm, the arc tangent and `atanh`, `acoth` (`admissible` in
/// `_mapped_back`).
fn admissible(node: &Basic, x: &Basic, allowed: &[Basic]) -> bool {
    if !node.has(x) || node == x || allowed.contains(node) {
        return true;
    }
    if node.is_add() || node.is_mul() {
        return node.args().iter().all(|a| admissible(a, x, allowed));
    }
    if node.is_pow() {
        return is_integer_class(&node.args()[1]) && admissible(&node.args()[0], x, allowed);
    }
    is_fn(node, &[Function::Log, Function::Atan, Function::Atanh, Function::Acoth])
        && admissible(&node.args()[0], x, allowed)
}

/// `e`, written in `x` and the principal powers of `R` (equal to `r` as a rational function) with
/// exponents in `Z/n`, with each power `R^{k/n}` replaced by `e^{2 k L/n}`, that is `R^{k // n}
/// e^{2 (k % n) L/n}`; `None` when `e` has another radical, or a function other than the
/// logarithm, the arc tangent and `atanh`, `acoth` (the functions whose derivatives are rational
/// in their argument) (`_mapped_back`).
fn mapped_back(e: &Basic, x: &Basic, r: &Basic, n: &Int, l: &Basic) -> PolyResult<Option<Basic>> {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let mut allowed: Vec<Basic> = Vec::new();
    for node in atoms(e, &|node| {
        node.is_pow() && !is_integer_class(&node.args()[1]) && node.args()[0].has(x)
    }) {
        let (base, exponent) = (&node.args()[0], &node.args()[1]);
        let Some(exponent) = exponent.as_rational() else {
            return Ok(None);
        };
        if !is_rational_function(base, std::slice::from_ref(x)) {
            return Ok(None);
        }
        let k: Rat = exponent * Rat::from(n.clone());
        if denom(&k) != Int::ONE || !is_rational_zero(&add(&[base.clone(), mul(&[int(-1), r.clone()])?])?)? {
            return Ok(None);
        }
        // R^(k/n) = (R^(1/n))^k for the principal powers, so w^k, which is
        // R^(k // n) w^(k % n) (w^n = R)
        let (whole, part) = div_mod_floor(&numer(&k), n);
        let multiple: Rat = Rat::from(Int::from(2) * &part) / Rat::from(n.clone());
        let power: Basic = exp(&mul(&[Basic::from_rational(multiple), l.clone()])?)?;
        if !allowed.contains(&power) {
            allowed.push(power.clone());
        }
        let mut image: Basic = pw(r, &Basic::integer(whole))?;
        if !part.is_zero() {
            image = mul(&[image, power])?;
        }
        rule.push((node.clone(), image));
    }
    let mapped: Basic = if rule.is_empty() { e.clone() } else { xrep(e, &rule)? };
    if !admissible(&mapped, x, &allowed) {
        return Ok(None);
    }
    allowed.sort_by_cached_key(sort_key);
    Ok(Some(tidy(&collected(&mapped, x, &allowed)?, x)?))
}

/// `e` with its terms rational in `x` and the `atoms` written as `sum_m c_m(x) m`, `m` the
/// monomials in the atoms and the `c_m` in lowest terms (when their common denominator is free of
/// the atoms) (`_collected`).
fn collected(e: &Basic, x: &Basic, atoms: &[Basic]) -> R {
    if atoms.is_empty() {
        return Ok(e.clone());
    }
    let symbols: Vec<Basic> = atoms.iter().map(|_| unique_dummy("w")).collect();
    let rule: Vec<(Basic, Basic)> = atoms.iter().cloned().zip(symbols.iter().cloned()).collect();
    let has_symbol = |a: &Basic| symbols.iter().any(|s| a.has(s));
    let mut variables: Vec<Basic> = vec![x.clone()];
    variables.extend(symbols.iter().cloned());
    let (algebraic, other): (Vec<Basic>, Vec<Basic>) = terms_of(&xrep(e, &rule)?)
        .into_iter()
        .partition(|t| is_rational_function(t, &variables));
    if algebraic.is_empty() {
        return Ok(e.clone());
    }
    let (numerator, denominator) = fraction(&cancel(&add(&algebraic)?, &[])?)?;
    if has_symbol(&denominator) {
        return Ok(e.clone());
    }
    let mut groups: Vec<(Basic, Basic)> = Vec::new();
    for term in terms_of(&expand(&numerator)?) {
        let (key, coefficient): (Vec<Basic>, Vec<Basic>) = factors_of(&term).into_iter().partition(has_symbol);
        let (key, coefficient) = (mul(&key)?, mul(&coefficient)?);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = add(&[entry.1.clone(), coefficient])?,
            None => groups.push((key, coefficient)),
        }
    }
    let inverse: Basic = pw(&denominator, &int(-1))?;
    let mut terms: Vec<Basic> = Vec::new();
    for (key, c) in groups {
        terms.push(mul(&[cancel(&mul(&[c, inverse.clone()])?, &[])?, key])?);
    }
    terms.extend(other);
    let back: Vec<(Basic, Basic)> = symbols.iter().cloned().zip(atoms.iter().cloned()).collect();
    xrep(&add(&terms)?, &back)
}

/// `visit` in `_tidy`.
fn tidy_rule(node: &Basic, x: &Basic, rule: &mut Vec<(Basic, Basic)>) -> PolyResult<()> {
    if !node.has(x) || node.is_symbol() {
        return Ok(());
    }
    let rational_in_x = |a: &Basic| is_rational_function(a, std::slice::from_ref(x));
    if rational_in_x(node) {
        let simpler: Basic = cancel(node, &[])?;
        if simpler != *node {
            rule.push((node.clone(), simpler));
        }
        return Ok(());
    }
    if node.is_mul() {
        // the rational factors of a product together
        // (-2*(1/2 - x/2)*exp(atanh(x)/2) is (x - 1)*exp(atanh(x)/2))
        let (rational, others): (Vec<Basic>, Vec<Basic>) = node.args().iter().cloned().partition(rational_in_x);
        if rational.len() > 1 && rational.iter().any(|a| a.has(x)) {
            let mut factors: Vec<Basic> = vec![cancel(&mul(&rational)?, &[])?];
            for a in &others {
                factors.push(tidy(a, x)?);
            }
            rule.push((node.clone(), mul(&factors)?));
            return Ok(());
        }
    }
    for a in node.args() {
        tidy_rule(a, x, rule)?;
    }
    Ok(())
}

/// `e` with its largest subexpressions rational in `x` in lowest terms (`x/(1 - x) + 1 + 1/(1 -
/// x)` is `2/(1 - x)`) (`_tidy`).
fn tidy(e: &Basic, x: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    tidy_rule(e, x, &mut rule)?;
    if rule.is_empty() {
        return Ok(e.clone());
    }
    xrep(e, &rule)
}

/// [`risch_integrate_separate`] with the default options; `None` for its
/// `NotImplementedError`.
fn integrate_rewritten(f: &Basic, x: &Basic) -> PolyResult<Option<Integral>> {
    match risch_integrate_separate(f, x, None, "log", None, "piecewise") {
        Ok(found) => Ok(Some(found)),
        Err(e) if unsupported_constant(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The integral of `f`, rational in `x` and in exponentials `e^{c + q L(u)}` (`c` constant) of
/// one `L(u)` with `u` rational in `x`: with `w = e^{2 L(u)/n}`, a root of `y^n = R` for `R = e^{2
/// L(u)}` rational (`n` the least common denominator of the `q/2`: `e^{q L(u)} = w^{q n/2}`), `f`
/// is a rational function of `x` and `w`, integrated with the principal root `R^{1/n}` in the
/// place of `w` (one radicand: the changes of variable of [`super::algebraic`] and Trager's
/// algorithm). When `y^n - R` is irreducible over the rational functions with algebraic
/// constants, `w` and `R^{1/n}` are conjugate over them (`w = zeta R^{1/n}`, `zeta^n = 1`, on each
/// region); an identity `D F = f` of the field and of the logarithms and arc tangents of its
/// elements holds with any conjugate, so that the answer, written in the powers of `R^{1/n}`, is
/// an antiderivative with each power `R^{k/n}` replaced by `w^k = e^{2 k L(u)/n}` (and a proof
/// that the integral is not elementary is one for the conjugate). `None` when `f` is not of this
/// form or the answer has other radicals (`_integrate_single_radicand`).
fn integrate_single_radicand(f: &Basic, x: &Basic, nodes: &[HalfLogNode]) -> PolyResult<Option<Integral>> {
    let Some(atom) = nodes.iter().flat_map(|n| &n.terms).map(|t| &t.atom).next() else {
        return Ok(None);
    };
    if nodes.iter().flat_map(|n| &n.terms).any(|t| t.atom != *atom) {
        return Ok(None);
    }
    if !is_rational_function(&atom.args()[0], std::slice::from_ref(x)) {
        return Ok(None);
    }
    let two: Rat = Rat::from(Int::from(2));
    let mut n: Int = Int::ONE;
    for node in nodes {
        if node.rest.has(x) {
            return Ok(None);
        }
        for term in &node.terms {
            // e^(q L) = w^(q n/2)
            n = lcm(&n, &denom(&(&term.q / &two)));
        }
    }
    let r: Basic = half_log_radicand(atom)?;
    if !irreducible_radical(&r, &n, x)? {
        return Ok(None);
    }
    let w: Basic = unique_dummy("w");
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in nodes {
        let mut k: Rat = Rat::ZERO;
        for term in &node.terms {
            k += &term.q * Rat::from(n.clone()) / &two;
        }
        let power: Basic = pw(&w, &Basic::integer(numer(&k)))?;
        rule.push((node.node.clone(), mul(&[exp(&node.rest)?, power])?));
    }
    let g: Basic = xrep(f, &rule)?;
    if !is_rational_function(&g, &[x.clone(), w.clone()]) {
        return Ok(None);
    }
    let root: Basic = pw(&r, &Basic::from_rational(Rat::ONE / Rat::from(n.clone())))?;
    if !(root.is_pow() && root.args()[0] == r) {
        return Ok(None);
    }
    let Some((a, i)) = integrate_rewritten(&xrep(&g, &[(w, root)])?, x)? else {
        return Ok(None);
    };
    let Some(mapped) = mapped_back(&a, x, &r, &n, atom)? else {
        return Ok(None);
    };
    if !matches!(i.head(), Head::NonElementaryIntegral) {
        return Ok(Some((mapped, Basic::zero())));
    }
    if mapped == Basic::zero() {
        return Ok(Some((mapped, non_elementary_integral(f, x)?)));
    }
    let Some(rest) = mapped_back(&i.args()[0], x, &r, &n, atom)? else {
        return Ok(None);
    };
    Ok(Some((mapped, non_elementary_integral(&rest, x)?)))
}

/// `f` with every `tan(k atan(u)/2)` and `cot(k atan(u)/2)`, `k` odd and `u` algebraic, written
/// through `tan(atan(u)/2) = u/(1 + sqrt(1 + u^2))` (`tan(a/2) = sin(a)/(1 + cos(a))`, and
/// `cos(atan(u)) = 1/sqrt(1 + u^2)`, `sin(atan(u)) = u cos(atan(u))` for the principal branches,
/// equal off the cuts of the arc tangent, which are those of the root), and every `e^{sqrt(-1) k
/// atan(u)}`, `k` an integer, as `((1 + sqrt(-1) u)/sqrt(1 + u^2))^k` (`cos(a) + sqrt(-1)
/// sin(a)`) (`_tangent_half_arcs`).
fn tangent_half_arcs(f: &Basic, x: &Basic) -> R {
    let arc_of = |atom: &Basic| is_fn(atom, &[Function::Atan]) && is_algebraic(&atom.args()[0], x);
    // 1 + u^2
    let square = |u: &Basic| add(&[Basic::one(), pw(u, &int(2))?]);
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(f, &|a| is_fn(a, &[Function::Tan, Function::Cot])) {
        let (q, atom) = as_coeff_mul(&node.args()[0]);
        let Some(q) = q.as_rational().filter(|q| denom(q) == Int::from(2) && arc_of(&atom)) else {
            continue;
        };
        let u: &Basic = &atom.args()[0];
        let below: Basic = add(&[Basic::one(), pw(&square(u)?, &small_rational(1, 2))?])?;
        let half: Basic = mul(&[u.clone(), pw(&below, &int(-1))?])?;
        let y: Basic = unique_dummy("y");
        let expanded: Basic = expand_trig(&tan(&mul(&[Basic::integer(numer(q)), y.clone()])?)?)?;
        let multiple: Basic = xrep(&expanded, &[(tan(&y)?, half)])?;
        let image: Basic = if is_fn(&node, &[Function::Tan]) {
            multiple
        } else {
            pw(&multiple, &int(-1))?
        };
        rule.push((node.clone(), image));
    }
    for node in atoms(f, &|a| is_fn(a, &[Function::Exp])) {
        let Some((real, imaginary)) = complex_parts(&node.args()[0])? else {
            continue;
        };
        if real != Basic::zero() {
            continue;
        }
        let (q, atom) = as_coeff_mul(&imaginary);
        if !(arc_of(&atom) && is_integer_class(&q)) {
            continue;
        }
        let u: &Basic = &atom.args()[0];
        let above: Basic = add(&[Basic::one(), mul(&[Basic::imaginary_unit(), u.clone()])?])?;
        let unit: Basic = mul(&[above, pw(&square(u)?, &small_rational(-1, 2))?])?;
        rule.push((node.clone(), pw(&unit, &q)?));
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    xrep(f, &rule)
}

/// The integral of `f` with the algebraic functions written as transcendental ones rewritten:
/// the exponentials `e^{c + sum q_j L_j(u_j)}` (`L` `atanh` or `acoth`, `q_j` rational, `u_j`
/// algebraic), the tangents of half arc tangents and `e^{sqrt(-1) k atan(u)}`, which the
/// differential extension refuses (`Cannot integrate over algebraic extensions`); `None` when `f`
/// has none of them or the rewritten integral is not decided (`_integrate_hidden_radicals`).
///
/// One `L(u)` with `u` rational and constant `c`: the root `w = e^{2 L(u)/n}` of `y^n = e^{2
/// L(u)}` ([`integrate_single_radicand`], the answer written with `w`); otherwise, or when that
/// fails, each `e^{q L(u)}` as a product of principal powers of `1 +- u` (`1 +- 1/u` for `acoth`),
/// the same function at every point.
fn integrate_hidden_radicals(f: &Basic, x: &Basic) -> PolyResult<Option<Integral>> {
    let mut rewritten: Basic = tangent_half_arcs(f, x)?;
    if rewritten == *f {
        let mut nodes: Vec<HalfLogNode> = Vec::new();
        for node in atoms(f, &|a| is_fn(a, &[Function::Exp])) {
            let (rest, terms) = half_log_terms(&node.args()[0], x)?;
            if !terms.is_empty() {
                nodes.push(HalfLogNode { node, rest, terms });
            }
        }
        if nodes.is_empty() {
            return Ok(None);
        }
        if nodes.iter().flat_map(|n| &n.terms).any(|t| denom(&t.q) != Int::ONE) {
            if let Some(found) = integrate_single_radicand(f, x, &nodes)? {
                return Ok(Some(found));
            }
        }
        let mut rule: Vec<(Basic, Basic)> = Vec::new();
        for node in &nodes {
            let mut factors: Vec<Basic> = vec![exp(&node.rest)?];
            for term in &node.terms {
                factors.push(principal_product(term)?);
            }
            rule.push((node.node.clone(), mul(&factors)?));
        }
        rewritten = xrep(f, &rule)?;
    }
    let Some((a, n)) = integrate_rewritten(&rewritten, x)? else {
        return Ok(None);
    };
    if a == Basic::zero() && matches!(n.head(), Head::NonElementaryIntegral) {
        return Ok(Some((a, non_elementary_integral(f, x)?)));
    }
    Ok(Some((a, n)))
}

/// The integral of `f`, a Laurent polynomial in exponentials of algebraic functions
/// (`exp`, and `sin`, `cos`, `sinh`, `cosh` through them) or a polynomial in one tangent of
/// an algebraic function divided by a power of `1 + tan^2`, with coefficients algebraic
/// functions of `x`, as [`risch_integrate_separate`] returns it: `(ans, i)` with `ans`
/// elementary and `i` a `NonElementaryIntegral` (proved) or 0. `None` when `f` is not such
/// an integrand, has no radical (the transcendental Risch algorithm then applies), or the
/// integral is not decided (see the module documentation)
/// (`integrate_algebraic_exponential`).
///
/// `stage` is the place of the call in [`risch_integrate_separate`]: [`Stage::First`]
/// (before the changes of variable of [`super::algebraic`]) integrates only the integrands
/// with one radicand rational in `x`, whose curve is cheap, and [`Stage::Last`] (after them)
/// only the others; [`Stage::Any`] integrates both. The order is a choice of speed and of
/// the form of the answer, not of the verdict, which both methods decide.
///
/// At the stages [`Stage::Last`] and [`Stage::Any`], an integrand none of these methods takes
/// goes on to [`super::mixed_exponential`]: radicals of several radicands mixing `x` with the
/// top of the tower ([`integrate_mixed_radicals`]), and exponentials of a radical whose
/// radicand mixes `x` with an exponential ([`integrate_exponential_of_radical`]).
pub fn integrate_algebraic_exponential(f: &Basic, x: &Basic, stage: Stage) -> PolyResult<Option<Integral>> {
    let mut found: Option<Integral> = integrate_over_curve(f, x, stage)?;
    if found.is_none() && stage != Stage::First {
        found = integrate_mixed_radicals(f, x, "log", None, "piecewise")?;
        if found.is_none() {
            found = integrate_exponential_of_radical(f, x)?;
        }
    }
    Ok(found)
}

/// [`integrate_algebraic_exponential`] without [`super::mixed_exponential`]
/// (`_integrate_algebraic_exponential`).
fn integrate_over_curve(f: &Basic, x: &Basic, stage: Stage) -> PolyResult<Option<Integral>> {
    if !f.has(x) {
        return Ok(None);
    }
    let functions = |fs: &[Function]| atoms(f, &|a| is_fn(a, fs));
    let moving = |fs: &[Function]| functions(fs).iter().any(|a| a.has(x));
    let mut parameters: Vec<Basic> = f.free_symbols().into_iter().filter(|s| s != x).collect();
    parameters.sort_by_cached_key(sort_key);
    let refused: [Function; 6] = [
        Function::Tan,
        Function::Cot,
        Function::Log,
        Function::Atanh,
        Function::Acoth,
        Function::Atan,
    ];
    if !parameters.is_empty() && moving(&refused) {
        return Ok(None);
    }
    let arcs: [Function; 3] = [Function::Atanh, Function::Acoth, Function::Atan];
    if parameters.is_empty() && stage != Stage::Last && !functions(&arcs).is_empty() {
        if let Some(found) = integrate_hidden_radicals(f, x)? {
            return Ok(Some(found));
        }
    }
    let radicals: Vec<Basic> = radicals_of(f, x);
    let Some(first) = radicals.first() else {
        return Ok(None);
    };
    let base: &Basic = &first.args()[0];
    let plain: bool =
        radicals.iter().all(|r| r.args()[0] == *base) && is_rational_function(base, std::slice::from_ref(x));
    if (stage == Stage::First && !plain) || (stage == Stage::Last && plain) {
        return Ok(None);
    }
    if !parameters.is_empty() {
        return integrate_parametric_exponentials(f, x, &parameters);
    }
    let mut arguments: Vec<Basic> = Vec::new();
    for node in functions(&[Function::Tan, Function::Cot]) {
        if node.has(x) && !arguments.contains(&node.args()[0]) {
            arguments.push(node.args()[0].clone());
        }
    }
    if let Some(argument) = arguments.first() {
        if arguments.len() > 1 {
            return Ok(None);
        }
        let node: Basic = tan(argument)?;
        if moving(&EXPONENTIAL) {
            return integrate_exponentials_tangent(f, x, &node);
        }
        return integrate_tangent(f, x, &node);
    }
    if moving(&[Function::Log]) {
        return integrate_exponentials_logarithms(f, x);
    }
    let Some(expansion) = expansion(f, x)? else {
        return Ok(None);
    };
    integrate_exponentials(f, x, &expansion)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::parsing::parse;
    use crate::polys::functionfields::function_field;

    fn symbol(name: &str) -> Basic {
        crate::core::symbol::Symbol::new(name, &[]).0
    }

    #[test]
    fn the_equation_on_a_curve() {
        let (x, y) = (symbol("x"), symbol("y"));
        let e: NumberCurve = function_field(&parse("y**2 - x", true).unwrap(), &x, &y, rationals()).unwrap();
        let basis: Vec<Element> = e.normal_basis().unwrap();
        let orders: Vec<i64> = e.pole_orders_at_infinity(&basis).unwrap();
        let v: Element = e.element(&y).unwrap();
        // (2 sqrt(x) - 2) exp(sqrt(x))
        let b = solve_rde_on_curve(&e, &basis, &orders, &e.derivative(&v).unwrap(), &e.one()).unwrap();
        assert_eq!(e.as_expr(&b.unwrap()).unwrap().to_string(), "2*y - 2");
        let g: Element = e.derivative(&e.element(&x).unwrap()).unwrap();
        assert!(solve_rde_on_curve(&e, &basis, &orders, &g, &v).unwrap().is_none());
    }

    #[test]
    fn exponentials_and_tangents() {
        let x: Basic = symbol("x");
        let text = |f: &str| -> (String, String) {
            let f: Basic = parse(f, true).unwrap();
            let (a, n) = integrate_algebraic_exponential(&f, &x, Stage::Any).unwrap().unwrap();
            (a.to_string(), n.to_string())
        };
        assert_eq!(
            text("x**2*sin(sqrt(x**3 + 1))"),
            (
                "-2*sqrt(x**3 + 1)*cos(sqrt(x**3 + 1))/3 + 2*sin(sqrt(x**3 + 1))/3".to_string(),
                "0".to_string()
            )
        );
        assert_eq!(text("exp(x)/sqrt(x**3 + 1)").0, "0");
    }

    #[test]
    fn normal_denominators_and_parameters() {
        let x: Basic = symbol("x");
        let text = |f: &str| -> (String, String) {
            let f: Basic = parse(f, true).unwrap();
            let (a, n) = integrate_algebraic_exponential(&f, &x, Stage::Any).unwrap().unwrap();
            (a.to_string(), n.to_string())
        };
        // the residue 1/V' at tan(V) = 0 is not a constant
        assert_eq!(text("cot(sqrt(x**3 + 1))").0, "0");
        assert_eq!(text("x**2*cot(sqrt(x**3 + 1))/sqrt(x**3 + 1)").1, "0");
        assert_eq!(
            text("x**2*exp(a*sqrt(x**3 + 1))/sqrt(x**3 + 1)"),
            ("2*exp(a*sqrt(x**3 + 1))/(3*a)".to_string(), "0".to_string())
        );
    }

    #[test]
    fn independence_of_logarithms() {
        let x: Basic = symbol("x");
        let u = |text: &str| parse(text, true).unwrap();
        assert!(independent_logarithms(&[u("x"), u("x + 1")], &x).unwrap());
        assert!(!independent_logarithms(&[u("x"), u("x**2")], &x).unwrap());
        assert!(!independent_logarithms(&[u("x"), u("x + 1"), u("x/(x + 1)")], &x).unwrap());
    }

    #[test]
    fn irreducible_radicals() {
        let x: Basic = symbol("x");
        let r = |text: &str| parse(text, true).unwrap();
        assert!(irreducible_radical(&r("(x + 1)/(1 - x)"), &Int::from(4), &x).unwrap());
        assert!(!irreducible_radical(&r("(x + 1)**2/(1 - x)**2"), &Int::from(4), &x).unwrap());
    }
}
