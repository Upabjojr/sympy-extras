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
//! remove the poles at both roots. Other denominators in `\theta` (`\cot
//! V`, `1/(1 + \tan V)`) are not handled.
//!
//! **Sines and cosines** of algebraic functions are written through
//! `e^{\pm \sqrt{-1}\, V}`, with the constants `\mathbb{Q}(\sqrt{-1})`; for a
//! real integrand the coefficients of conjugate exponents are conjugate and
//! the answer is written back with `\cos` and `\sin`.
//!
//! **Exponentials of** `\operatorname{atanh}`: `e^{k \operatorname{atanh} u}`
//! (`k` an integer, `u` algebraic) is the algebraic function `(1 + u)^{k/2}
//! (1 - u)^{-k/2}` at every point (principal logarithms and powers), which
//! the differential extension of `risch` refuses ("Cannot integrate
//! over algebraic extensions"); the integrand is rewritten so and
//! integrated again.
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
//! `NotImplementedError`): parameters and constants other than rational
//! numbers (and `\sqrt{-1}` from the trigonometric functions), exponentials
//! inside radicals or of transcendental functions, logarithms (task A2),
//! denominators which are not monomials in the exponentials (or a constant
//! times a power of `1 + \tan^2 V` in the tangent), a tangent together with
//! exponentials or with another tangent, and several constant exponents of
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

use super::risch::{
    add, atoms, exp, int, is_fn, is_non_elementary, log, mul, non_elementary_integral, pw, risch_integrate_separate,
    small_rational, unique_dummy, unsupported_constant, xrep,
};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is_integer_class, polynomial_like, terms_of, PolynomialKind};
use crate::core::function::expand_default as expand;
use crate::core::sorting::sort_key;
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::hyperbolic::{cosh, sinh};
use crate::functions::elementary::trigonometric::{cos, sin};
use crate::integrals::curves::{normal_basis, AlgebraicIntegrand, Fraction, KPoly};
use crate::numbers::{denom, div_floor, numer, rat, Int, Rat};
use crate::polys::densebasic::dup_degree;
use crate::polys::domains::algebraicfield::AlgebraicField;
use crate::polys::domains::domain::Domain;
use crate::polys::domains::fractionfield::FracElement;
use crate::polys::functionfields::FunctionField;
use crate::polys::puiseux::{rationals, Number};

type R = PolyResult<Basic>;
/// An elementary part and a part proved not elementary (or 0).
type Integral = (Basic, Basic);
/// An element of a function field over a number field.
type Element = crate::polys::functionfields::Element<AlgebraicField>;
/// A function field over a number field.
type NumberCurve = FunctionField<AlgebraicField>;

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
fn degree(p: &KPoly) -> i64 {
    dup_degree(p) as i64
}

/// The coefficient of `x^k` of the dense polynomial `p` (`_coefficient`).
fn coefficient(p: &KPoly, k: i64, field: &AlgebraicField) -> Number {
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
/// where the equation is a linear system over the constants. `NotImplementedError` when
/// the solution of the system does not solve the equation (an internal inconsistency).
pub fn solve_rde_on_curve(
    e: &NumberCurve,
    basis: &[Element],
    orders: &[i64],
    g: &Element,
    a: &Element,
) -> PolyResult<Option<Element>> {
    if e.is_zero(a) {
        return Ok(Some(e.zero()));
    }
    let (k_field, r, kx, n) = (&e.k, &e.r, &e.kx, e.n);
    let coordinates: Vec<Fraction> = e.coordinates(a, basis)?;
    let mut d_a: KPoly = r.one();
    for c in &coordinates {
        if !c.numer.is_empty() {
            d_a = r.lcm(&d_a, &c.denom);
        }
    }
    // the poles of Q b are bounded by those of a less one: Q = gcd(d_a, d_a')
    let q: KPoly = r.gcd(&d_a, &r.diff(&d_a));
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
    let q2: KPoly = r.mul(&q, &q);
    let dq: KPoly = r.diff(&q);
    // L(w_i)/Q = (w_i' + g w_i)/Q and w_i, by their coordinates in the powers of Y
    let used: BTreeSet<usize> = columns.iter().map(|(i, _)| *i).collect();
    let mut us: BTreeMap<usize, Vec<Fraction>> = BTreeMap::new();
    let inverse_q: Fraction = kx.new_element(r.one(), q.clone())?;
    for i in &used {
        let w: &Element = &basis[*i];
        let image: Element = e.add(&e.derivative(w)?, &e.mul(g, w));
        us.insert(*i, e.scaled(&image, &inverse_q).coefficients);
    }
    let x_poly: KPoly = vec![k_field.one(), k_field.zero()];
    let mut rows: Vec<Vec<Number>> = Vec::new();
    for l in 0..n {
        crate::timeout::check()?;
        let a_l: &Fraction = &a.coefficients[l];
        // the common denominator of the coordinate l of every column and of a
        let mut common: KPoly = r.one();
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
        let mut numerators: Vec<KPoly> = Vec::new();
        for (i, j) in &columns {
            let (u, w) = (&us[i][l], &basis[*i].coefficients[l]);
            let mut total: KPoly = r.zero();
            let power: KPoly = r.pow(&x_poly, *j);
            if !u.numer.is_empty() {
                let scale: KPoly = r.exquo(&common, &u.denom)?;
                total = r.add(&total, &r.mul(&power, &r.mul(&u.numer, &scale)));
            }
            if !w.numer.is_empty() {
                // D(x^j/Q) = (j x^(j-1) Q - x^j Q')/Q^2
                let mut derivative: KPoly = r.mul(&power, &r.neg(&dq));
                if *j > 0 {
                    let lower: KPoly = r.mul(&r.pow(&x_poly, j - 1), &r.from_int(*j as i64));
                    derivative = r.add(&derivative, &r.mul(&lower, &q));
                }
                let scale: KPoly = r.exquo(&common, &r.mul(&w.denom, &q2))?;
                total = r.add(&total, &r.mul(&derivative, &r.mul(&w.numer, &scale)));
            }
            numerators.push(total);
        }
        let mut rhs: KPoly = r.zero();
        if !a_l.numer.is_empty() {
            rhs = r.mul(&a_l.numer, &r.exquo(&common, &a_l.denom)?);
        }
        let top: i64 = numerators.iter().map(degree).fold(degree(&rhs), i64::max);
        for k in 0..=top {
            let mut row: Vec<Number> = numerators.iter().map(|p| coefficient(p, k, k_field)).collect();
            row.push(k_field.neg(&coefficient(&rhs, k, k_field)));
            if row.iter().any(|c| !k_field.is_zero(c)) {
                rows.push(row);
            }
        }
    }
    let size: usize = columns.len();
    let kernel: Vec<Vec<Number>> = k_field.nullspace(&rows, size + 1)?;
    let Some(vector) = kernel.iter().find(|v| !k_field.is_zero(&v[size])) else {
        return Ok(None);
    };
    let scale: Number = k_field.invert(&vector[size])?;
    let mut b: Element = e.zero();
    for ((i, j), c) in columns.iter().zip(vector) {
        let value: Number = k_field.mul(c, &scale);
        if !k_field.is_zero(&value) {
            let factor: Fraction = kx.new_element(r.mul(&vec![value], &r.pow(&x_poly, *j)), q.clone())?;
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
    integrand: AlgebraicIntegrand,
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
            integrand,
            gaussian,
            e,
            orders,
            basis,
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

/// The integral of a rational function of `node = tan(w)`, `w` algebraic, whose
/// denominator is a power of `1 + tan(w)^2`: the polynomial part by the polynomial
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
    let g: Basic = xrep(f, &[(node.clone(), theta.clone())])?;
    let radicals: Vec<Basic> = radicals_of(f, x);
    if radicals.is_empty() {
        return Ok(None);
    }
    // a denominator with the tangent: the constants Q(sqrt(-1)) of the
    // special polynomial 1 + tan**2
    let special: bool = !atoms(&g, &|p| {
        integer_exponent(p).is_some_and(|n| n < Int::ZERO) && p.args()[0].has(&theta)
    })
    .is_empty();
    let prepared = || -> PolyResult<(CurveField, Element, Option<TanFraction>)> {
        let field: CurveField = CurveField::new(&add(&radicals)?, x, special)?;
        let v: Element = field.element(w)?;
        let fraction: Option<TanFraction> = tan_fraction(&g, &theta, x, &field, &mut HashMap::new())?;
        Ok((field, v, fraction))
    };
    let (field, v, fraction) = match prepared() {
        Ok(found) => found,
        Err(e) if is_field_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some((top, m)) = fraction else {
        return Ok(None);
    };
    let e: &NumberCurve = &field.e;
    let kx = &e.kx;
    let dv: Element = e.derivative(&v)?;
    if e.is_zero(&dv) {
        return Ok(None);
    }
    if m != 0 && !field.gaussian {
        return Ok(None);
    }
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
    let mut elementary: Vec<Basic> = vec![poly_expr(&q, &field, node)?];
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

/// `f` with every `e^{c + q atanh(u)}`, `q` an integer and `u` algebraic, written as `e^c
/// (1 + u)^{q/2} (1 - u)^{-q/2}`: the same function at every point (`atanh(u) = (log(1 +
/// u) - log(1 - u))/2` with the principal logarithms, and `z^r = e^{r log(z)}`), an
/// algebraic function of `u` which the differential extension refuses (`Cannot integrate
/// over algebraic extensions`). Other rational `q` give roots of higher index of two
/// radicands, on which the algebraic integrators spend a minute before refusing: not
/// rewritten (`_atanh_radicals`).
fn atanh_radicals(f: &Basic, x: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for node in atoms(f, &|a| is_fn(a, &[Function::Exp])) {
        let argument: &Basic = &node.args()[0];
        let terms: Vec<Basic> = if argument.is_add() {
            argument.args().to_vec()
        } else {
            vec![argument.clone()]
        };
        let mut others: Vec<Basic> = Vec::new();
        let mut factors: Vec<Basic> = Vec::new();
        for term in terms {
            let (q, atom): (Basic, Basic) =
                if term.is_mul() && term.args().len() == 2 && term.args()[0].as_rational().is_some() {
                    (term.args()[0].clone(), term.args()[1].clone())
                } else {
                    (Basic::one(), term.clone())
                };
            if is_fn(&atom, &[Function::Atanh]) && is_integer_class(&q) && is_algebraic(&atom.args()[0], x) {
                let u: &Basic = &atom.args()[0];
                let half: Basic = mul(&[q, small_rational(1, 2)])?;
                let below: Basic = add(&[Basic::one(), mul(&[int(-1), u.clone()])?])?;
                factors.push(mul(&[
                    pw(&add(&[Basic::one(), u.clone()])?, &half)?,
                    pw(&below, &mul(&[int(-1), half.clone()])?)?,
                ])?);
            } else {
                others.push(term);
            }
        }
        if !factors.is_empty() {
            let mut image: Vec<Basic> = vec![exp(&add(&others)?)?];
            image.extend(factors);
            rule.push((node.clone(), mul(&image)?));
        }
    }
    if rule.is_empty() {
        return Ok(f.clone());
    }
    xrep(f, &rule)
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
pub fn integrate_algebraic_exponential(f: &Basic, x: &Basic, stage: Stage) -> PolyResult<Option<Integral>> {
    if f.free_symbols().iter().any(|s| s != x) || !f.has(x) {
        return Ok(None);
    }
    if stage != Stage::Last && !atoms(f, &|a| is_fn(a, &[Function::Atanh])).is_empty() {
        let rewritten: Basic = atanh_radicals(f, x)?;
        if rewritten != *f {
            let (a, n) = match risch_integrate_separate(&rewritten, x, None, "log", None, "piecewise") {
                Ok(found) => found,
                Err(e) if unsupported_constant(&e) => return Ok(None),
                Err(e) => return Err(e),
            };
            if a == Basic::zero() && matches!(n.head(), Head::NonElementaryIntegral) {
                return Ok(Some((a, non_elementary_integral(f, x)?)));
            }
            return Ok(Some((a, n)));
        }
    }
    let radicals: Vec<Basic> = radicals_of(f, x);
    let Some(first) = radicals.first() else {
        return Ok(None);
    };
    let base: &Basic = &first.args()[0];
    let plain: bool = radicals.iter().all(|r| r.args()[0] == *base)
        && polynomial_like(base, std::slice::from_ref(x), PolynomialKind::Rational) == Some(true);
    if (stage == Stage::First && !plain) || (stage == Stage::Last && plain) {
        return Ok(None);
    }
    let mut tangents: Vec<Basic> = atoms(f, &|a| is_fn(a, &[Function::Tan]) && a.has(x));
    tangents.sort_by_cached_key(sort_key);
    if let Some(tangent) = tangents.first() {
        if tangents.len() > 1 || !atoms(f, &|a| is_fn(a, &EXPONENTIAL) && a.has(x)).is_empty() {
            return Ok(None);
        }
        return integrate_tangent(f, x, tangent);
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
}
