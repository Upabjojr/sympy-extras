//! Logarithmic parts written as sums over the roots of a polynomial,
//! ported from `sympy_extras.integrals.logsums`.
//!
//! The logarithmic part of an integral (rational, or algebraic by Trager's
//! algorithm) is a sum `sum_rho rho log v_rho` over the residues `rho` of
//! the integrand. When the residues are the roots of an irreducible
//! polynomial `R(z)` of degree three or more, writing each root in closed
//! form gives an answer of many lines, or none at all when the roots have
//! no radicals; the form of the algorithms of Lazard, Rioboo and Trager is
//! instead `sum_{R(alpha) = 0} alpha log v(alpha, x, y)`, `v(z, x, y)` a
//! function whose coefficients are polynomials in `z` with rational
//! coefficients, computed once over the field `QQ(alpha) = QQ[z]/(R)` of a
//! generic root: the conjugates of `alpha` give the conjugate functions,
//! because the integrand is defined over the rationals. This module holds
//! what the integrators share for that form:
//!
//! - the choice of the form ([`written_explicitly`], the option `rootsum`
//!   of [`rootsum_form`]);
//! - the number field of a generic root ([`root_field`]) written in the
//!   variable of the sum;
//! - the trace of a rational function of `x` over `QQ(alpha)`
//!   ([`trace_of_fraction`]), the sum of its conjugates, by the norm of the
//!   denominator (a resultant) and Newton's power sums: the exact sum of the
//!   logarithmic derivatives of the terms, which the integrators compare
//!   with the integrand;
//! - the sum itself ([`logarithm_sum`]), a `RootSum` node of
//!   `scale z log(argument)`.
//!
//! The sum is an antiderivative wherever none of its logarithms crosses its
//! branch cut; like the explicit form, it may differ from a continuous
//! antiderivative by a piecewise constant (docs/conventions.md).

// References: M. Bronstein, Symbolic Integration I, 2nd ed., Springer, 2005, sections 2.5 and 2.6;
// Symbolic integration tutorial, ISSAC 1998, section 2.4; B. M. Trager, Integration of algebraic
// functions, PhD thesis, MIT, 1984.

use std::cell::Cell;

use crate::core::add::add;
use crate::core::basic::Basic;
use crate::core::mul::mul;
use crate::core::power::pow;
use crate::core::Symbol;
use crate::error::PolyResult;
use crate::numbers::{denom, gcd, is_negative, isqrt, lcm, numer, rat_is_negative, Int, Rat};
use crate::polys::densebasic::dup_strip;
use crate::polys::domains::{AlgebraicField, Domain, PolynomialRing, RationalField, QQ};
use crate::polys::euclidtools::dup_resultant;
use crate::polys::polyclasses::DensePoly;

/// An element of a number field: its coordinates in the powers of the
/// generator, highest first (`Number`).
pub type Number = Vec<Rat>;

thread_local! {
    /// The form of the logarithmic parts asked for: `Some(true)` a sum over
    /// the roots of every factor of degree two or more, `Some(false)`
    /// explicit logarithms always, `None` the rule of
    /// [`written_explicitly`] (`_CHOICE`).
    static CHOICE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The guard of [`rootsum_form`]: the previous form comes back when it is
/// dropped.
#[must_use = "the form holds until the guard is dropped"]
pub struct RootsumForm {
    previous: Option<bool>,
}

impl Drop for RootsumForm {
    fn drop(&mut self) {
        CHOICE.with(|c| c.set(self.previous));
    }
}

/// Until the guard is dropped, the logarithmic parts of the algebraic
/// integrators are written as sums over the roots (`Some(true)`),
/// explicitly (`Some(false)`) or by the rule of [`written_explicitly`]
/// (`None`, the default) (`rootsum_form`).
pub fn rootsum_form(choice: Option<bool>) -> RootsumForm {
    RootsumForm {
        previous: CHOICE.with(|c| c.replace(choice)),
    }
}

/// The form asked for by the enclosing [`rootsum_form`]
/// (`rootsum_choice`).
pub fn rootsum_choice() -> Option<bool> {
    CHOICE.with(|c| c.get())
}

/// Whether the rational `q` is the square of a rational (`_is_square`).
fn is_square(q: &Rat) -> bool {
    if rat_is_negative(q) {
        return false;
    }
    let square = |n: &Int| -> bool {
        let r: Int = isqrt(n);
        &r * &r == *n
    };
    square(&numer(q)) && square(&denom(q))
}

/// Whether the roots of the irreducible polynomial `t` (rational
/// coefficients, highest degree first) are written explicitly in a
/// logarithmic part rather than summed over: always for a linear `t` or with
/// `choice` `Some(false)`; never with `choice` `Some(true)`; otherwise
/// (`None`) when the roots have short closed forms: degree at most two, a
/// binomial `a z^d + c`, or an even quartic `a z^4 + b z^2 + c` whose roots
/// generate a field of degree four (`a c` or `a c (b^2 - 4 a c)` a square:
/// the Galois groups `V4` and `C4`, the roots written with two square roots)
/// (`written_explicitly`).
pub fn written_explicitly(t: &[Rat], choice: Option<bool>) -> bool {
    let d: usize = t.len().saturating_sub(1);
    if d <= 1 || choice == Some(false) {
        return true;
    }
    if choice == Some(true) {
        return false;
    }
    if d == 2 || t[1..d].iter().all(|c| c.is_zero()) {
        return true;
    }
    if d == 4 && t[1].is_zero() && t[3].is_zero() {
        let (a, b, c) = (&t[0], &t[2], &t[4]);
        let ac: Rat = a * c;
        let discriminant: Rat = b * b - Rat::from(Int::from(4)) * &ac;
        return is_square(&ac) || is_square(&(&ac * discriminant));
    }
    false
}

/// The field `QQ[t]/(T)` of a generic root of the irreducible `coefficients`
/// (rational, highest first, degree at least two), its generator written as
/// the variable `t` of the sum, so that its elements are written as
/// polynomials in `t` (`root_field`).
pub fn root_field(coefficients: &[Rat], t: &Basic) -> PolyResult<AlgebraicField> {
    let lc: &Rat = &coefficients[0];
    AlgebraicField::new(coefficients.iter().map(|c| c / lc).collect(), t.clone())
}

/// Newton's power sums `p_0, ..., p_{d-1}` of the roots of the minimal
/// polynomial of the generator of `k` (`d = [K : QQ]`) (`power_sums`).
pub fn power_sums(k: &AlgebraicField) -> Vec<Rat> {
    // monic, highest first: t^d + e[1] t^(d-1) + ... + e[d]
    let e: &[Rat] = &k.minpoly;
    let d: usize = k.degree;
    let mut sums: Vec<Rat> = vec![Rat::from(Int::from(d))];
    for j in 1..d {
        let mut total: Rat = Rat::from(Int::from(j)) * &e[j];
        for i in 1..j {
            total += &e[i] * &sums[j - i];
        }
        sums.push(-total);
    }
    sums
}

/// The trace of the element `c` of a number field over the rationals, the
/// sum of its conjugates (`sums` from [`power_sums`]) (`trace`).
pub fn trace(c: &Number, sums: &[Rat]) -> Rat {
    let mut total: Rat = Rat::ZERO;
    for (a, s) in c.iter().rev().zip(sums) {
        if !a.is_zero() {
            total += a * s;
        }
    }
    total
}

/// The polynomial `p` in `x` over `k` as a polynomial in the generator over
/// `QQ[x]` (dense, highest degree first) (`_bivariate`).
fn bivariate(p: &DensePoly<AlgebraicField>, k: &AlgebraicField, r: &PolynomialRing<RationalField>) -> Vec<Vec<Rat>> {
    let mut columns: Vec<Vec<Rat>> = vec![vec![Rat::ZERO; p.rep.len()]; k.degree];
    for (i, c) in p.rep.iter().enumerate() {
        for (j, a) in c.iter().rev().enumerate() {
            // the coefficient of generator^j x^(n - i)
            columns[j][i] = a.clone();
        }
    }
    let stripped: Vec<Vec<Rat>> = columns.iter().rev().map(|column| dup_strip(column, &QQ)).collect();
    dup_strip(&stripped, r)
}

/// The norm of the polynomial `p` in `x` over `k`, the product of its
/// conjugates: the resultant in the generator of its minimal polynomial and
/// `p`, a polynomial in `x` over the rationals (`norm`).
pub fn norm(p: &DensePoly<AlgebraicField>, k: &AlgebraicField) -> DensePoly<RationalField> {
    let r: PolynomialRing<RationalField> = PolynomialRing::new(QQ, p.gen.name());
    let minpoly: Vec<Vec<Rat>> = k
        .minpoly
        .iter()
        .map(|c| if c.is_zero() { Vec::new() } else { vec![c.clone()] })
        .collect();
    let value: Vec<Rat> = dup_resultant(&minpoly, &bivariate(p, k, &r), &r);
    DensePoly::new(&value, QQ, p.gen.clone())
}

/// A polynomial over the rationals as one over `k` (`lifted`).
pub fn lifted(p: &DensePoly<RationalField>, k: &AlgebraicField) -> DensePoly<AlgebraicField> {
    let rep: Vec<Number> = p.rep.iter().map(|c| k.from_rational(c)).collect();
    DensePoly::new(&rep, k.clone(), p.gen.clone())
}

/// The trace over `QQ(x)` of the rational function `a/b` of `QQ(alpha)(x)`
/// (`k = QQ(alpha)`): `(numerator, denominator)` with `a/b` summed over the
/// conjugates of `alpha`, as `Tr(a N(b)/b)/N(b)`, `N(b)` the norm of `b`
/// (`trace_of_fraction`).
pub fn trace_of_fraction(
    a: &DensePoly<AlgebraicField>,
    b: &DensePoly<AlgebraicField>,
    k: &AlgebraicField,
) -> PolyResult<(DensePoly<RationalField>, DensePoly<RationalField>)> {
    let n: DensePoly<RationalField> = norm(b, k);
    let cofactor: DensePoly<AlgebraicField> = lifted(&n, k).exquo(b)?;
    let product: DensePoly<AlgebraicField> = a.mul(&cofactor)?;
    let sums: Vec<Rat> = power_sums(k);
    let numerator: Vec<Rat> = product.rep.iter().map(|c| trace(c, &sums)).collect();
    Ok((DensePoly::new(&numerator, QQ, a.gen.clone()), n))
}

/// The element `c` of a number field as a polynomial in `t`
/// (`element_expr`).
pub fn element_expr(c: &Number, t: &Basic) -> PolyResult<Basic> {
    let mut parts: Vec<Basic> = Vec::new();
    for (i, a) in c.iter().enumerate() {
        if !a.is_zero() {
            let q: Basic = Basic::from_rational(a.clone());
            parts.push(times_power(q, t, c.len() - 1 - i)?);
        }
    }
    add(&parts)
}

/// `value x^k`.
fn times_power(value: Basic, x: &Basic, k: usize) -> PolyResult<Basic> {
    match k {
        0 => Ok(value),
        1 => mul(&[value, x.clone()]),
        _ => mul(&[value, pow(x, &Basic::int(k as i64))?]),
    }
}

/// The polynomial `p` in its generator over a number field, the
/// coefficients as polynomials in `t` (`poly_expr`).
pub fn poly_expr(p: &DensePoly<AlgebraicField>, t: &Basic) -> PolyResult<Basic> {
    let mut parts: Vec<Basic> = Vec::new();
    for (i, c) in p.rep.iter().enumerate() {
        if !c.is_empty() {
            parts.push(times_power(element_expr(c, t)?, &p.gen.0, p.rep.len() - 1 - i)?);
        }
    }
    add(&parts)
}

/// The number of digits of the coefficients (a measure of how long the
/// printed polynomials are) (`_size`).
fn size(polys: &[DensePoly<AlgebraicField>]) -> usize {
    let mut total: usize = 0;
    for a in polys.iter().flat_map(|p| p.rep.iter().flatten()) {
        if !a.is_zero() {
            total += a.numerator().to_string().len() + a.denominator().to_string().len() + 1;
        }
    }
    total
}

/// `polys` multiplied by the constant of `k` among one and the inverses of
/// their leading coefficients which gives the shortest coefficients (the
/// argument of a logarithm is defined up to a constant factor)
/// (`smallest_scaling`).
pub fn smallest_scaling(
    polys: Vec<DensePoly<AlgebraicField>>,
    k: &AlgebraicField,
) -> PolyResult<Vec<DensePoly<AlgebraicField>>> {
    let mut best_size: usize = size(&polys);
    let mut best: Option<Vec<DensePoly<AlgebraicField>>> = None;
    for p in &polys {
        if p.is_zero() || k.is_one(&p.LC()) {
            continue;
        }
        let inverse: Number = k.invert(&p.LC())?;
        let candidate: Vec<DensePoly<AlgebraicField>> = polys.iter().map(|q| q.mul_ground(&inverse)).collect();
        let candidate_size: usize = size(&candidate);
        if candidate_size < best_size {
            best_size = candidate_size;
            best = Some(candidate);
        }
    }
    Ok(best.unwrap_or(polys))
}

/// `RootSum(T(t), Lambda(t, body))`, the sum of `body` over the roots `t` of
/// the polynomial `coefficients` (rational, highest first), written with
/// integer coprime coefficients and a positive leading one
/// (`expression_sum`).
pub fn expression_sum(coefficients: &[Rat], t: &Basic, body: &Basic) -> PolyResult<Basic> {
    let mut common: Int = Int::ONE;
    for c in coefficients {
        common = lcm(&common, &denom(c));
    }
    let scale: Rat = Rat::from(common);
    let integers: Vec<Int> = coefficients.iter().map(|c| numer(&(c * &scale))).collect();
    let mut content: Int = Int::ZERO;
    for a in &integers {
        content = gcd(&content, a);
    }
    if is_negative(&integers[0]) {
        content = -content;
    }
    let n: usize = integers.len() - 1;
    let mut parts: Vec<Basic> = Vec::new();
    for (i, a) in integers.iter().enumerate() {
        if !a.is_zero() {
            let power: Basic = pow(t, &Basic::int((n - i) as i64))?;
            parts.push(mul(&[Basic::integer(a / &content), power])?);
        }
    }
    Ok(crate::polys::rootoftools::node(&add(&parts)?, t, body, t))
}

/// `RootSum(T(t), Lambda(t, scale t log(argument)))`, the sum of
/// `scale t log(argument)` over the roots `t` of the polynomial
/// `coefficients` (rational, highest first) (`logarithm_sum`).
pub fn logarithm_sum(coefficients: &[Rat], t: &Basic, scale: &Rat, argument: &Basic) -> PolyResult<Basic> {
    let logarithm: Basic = crate::functions::elementary::exponential::log(argument)?;
    let body: Basic = mul(&[Basic::from_rational(scale.clone()), t.clone(), logarithm])?;
    expression_sum(coefficients, t, &body)
}

/// The polynomial over `k` with these coefficients (highest first) in the
/// symbol `x`, the argument of [`trace_of_fraction`].
pub fn poly_over(coefficients: &[Number], k: &AlgebraicField, x: &Symbol) -> DensePoly<AlgebraicField> {
    DensePoly::new(coefficients, k.clone(), x.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numbers::rat;

    fn q(values: &[i64]) -> Vec<Rat> {
        values.iter().map(|v| rat(*v, 1)).collect()
    }

    fn symbol(name: &str) -> Symbol {
        Symbol::new(name, &[])
    }

    #[test]
    fn the_choice_of_the_form() {
        for explicit in [
            &[1, -3][..],
            &[1, 0, 2],
            &[9, 0, 3, 0, 1],
            &[1, 0, 4, 0, 2],
            &[1, 0, 0, 0, 0, 0, 3],
        ] {
            assert!(written_explicitly(&q(explicit), None));
        }
        for summed in [
            &[961, 0, -279, 0, 28, 0, -1][..],
            &[448, 0, -48, 0, 1],
            &[1, 0, 1, 1],
            &[1, 0, -2, 0, -1],
        ] {
            assert!(!written_explicitly(&q(summed), None));
        }
        assert!(!written_explicitly(&q(&[1, 0, 2]), Some(true)));
        assert!(written_explicitly(&q(&[1, -3]), Some(true)));
        assert!(written_explicitly(&q(&[1, 0, 1, 1]), Some(false)));
        assert_eq!(rootsum_choice(), None);
        {
            let _outer = rootsum_form(Some(true));
            assert_eq!(rootsum_choice(), Some(true));
            {
                let _inner = rootsum_form(Some(false));
                assert_eq!(rootsum_choice(), Some(false));
            }
            assert_eq!(rootsum_choice(), Some(true));
        }
        assert_eq!(rootsum_choice(), None);
    }

    #[test]
    fn docstring_examples() -> PolyResult<()> {
        let (t, x) = (symbol("t"), symbol("x"));
        let k = root_field(&q(&[2, 0, 1, 1]), &t.0)?;
        let alpha = k.alpha();
        let cube = k.mul(&alpha, &k.mul(&alpha, &alpha));
        assert_eq!(element_expr(&cube, &t.0)?.to_string(), "-t/2 - 1/2");
        let k = root_field(&q(&[1, 0, -1, -1]), &t.0)?;
        assert_eq!(trace(&k.mul(&k.alpha(), &k.alpha()), &power_sums(&k)), rat(2, 1));
        let k = root_field(&q(&[1, 0, -2]), &t.0)?;
        let b = poly_over(&[k.one(), k.alpha()], &k, &x);
        assert_eq!(norm(&b, &k).to_expr()?.to_string(), "x**2 - 2");
        let (n, d) = trace_of_fraction(&poly_over(&[k.one()], &k, &x), &b, &k)?;
        assert_eq!(n.to_expr()?.to_string(), "2*x");
        assert_eq!(d.to_expr()?.to_string(), "x**2 - 2");
        let argument = add(&[x.0.clone(), mul(&[Basic::int(-1), t.0.clone()])?])?;
        let sum = logarithm_sum(
            &[rat(1, 2), rat(0, 1), rat(1, 3), rat(1, 1)],
            &t.0,
            &Rat::ONE,
            &argument,
        )?;
        assert_eq!(sum.to_string(), "RootSum(3*t**3 + 2*t + 6, Lambda(t, t*log(-t + x)))");
        Ok(())
    }
}
