//! Port of `sympy_extras/integrals/elliptickernels.py`: integrals of the
//! complete elliptic integrals `K` and `E` as kernels.
//!
//! Two families of `Integral(f, (x, a, b))` with `elliptic_k(c*x)` or
//! `elliptic_e(c*x)` in the integrand:
//!
//! - `p(x)*K(c*x) + q(x)*E(c*x)` with polynomials `p` and `q`: the
//!   antiderivative is `A(x)*K(c*x) + B(x)*E(c*x)` with polynomials `A` and
//!   `B`, found by undetermined coefficients from the derivatives
//!   `dK/dm = (E - (1 - m) K)/(2 m (1 - m))`, `dE/dm = (E - K)/(2 m)`
//!   ([`kernel_antiderivative`]; Byrd–Friedman 610, 611). At an end with
//!   `c*x = 1`, where `K` has a logarithmic singularity, `A` vanishes and
//!   the value is `B` (`E(1) = 1`);
//! - `x**(alpha - 1)*(1 - x)**(beta - 1)` times `K(x)` or `E(x)` over
//!   `(0, 1)`: the hypergeometric series of the kernel integrated term by
//!   term against the beta density (Gradshteyn–Ryzhik 7.512.5), kept when
//!   the series at one has a closed form which agrees with the quadrature
//!   ([`beta_weight_integral`]).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;

use crate::core::basic::{Basic, Function, Head};
use crate::core::symbol::Dummy;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Rat;
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The degree of the polynomial factors beyond which the ansatz is not
/// tried (`_MAX_DEGREE`).
const MAX_DEGREE: i64 = 12;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(parts: &[Basic]) -> R {
    crate::core::add::add(parts)
}
fn a2(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn pw(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn d2(a: &Basic, b: &Basic) -> R {
    m2(a, &pw(b, &int(-1))?)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn elliptic_k(m: &Basic) -> R {
    crate::functions::special::elliptic_integrals::elliptic(Function::EllipticK, std::slice::from_ref(m))
}
fn elliptic_e(m: &Basic) -> R {
    crate::functions::special::elliptic_integrals::elliptic(Function::EllipticE, std::slice::from_ref(m))
}
fn half() -> Basic {
    Basic::half()
}
fn add_args(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn is_kernel(e: &Basic) -> bool {
    matches!(e.head(), Head::Function(Function::EllipticK | Function::EllipticE)) && e.args().len() == 1
}
fn has_kernel(e: &Basic) -> bool {
    e.preorder().iter().any(is_kernel)
}
fn is_zero(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn infinite(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity | Head::NegativeInfinity)
}
fn has_infinities(e: &Basic) -> bool {
    e.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Infinity | Head::NegativeInfinity | Head::ComplexInfinity | Head::NaN
        )
    })
}

/// The errors after which the Python gives up: a time limit and a gap of
/// the port go on.
fn soft<T>(r: PolyResult<T>) -> PolyResult<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::TimeLimit(m)) => Err(PolyError::TimeLimit(m)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            Err(PolyError::NotImplemented(m))
        }
        Err(_) => Ok(None),
    }
}

/// `(p, q, c)` for `f = p(x)*K(c*x) + q(x)*E(c*x)` with `p` and `q` free
/// of the two functions and `c` free of `x` (`_split`).
fn split(f: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic, Basic)>> {
    let mut p: Basic = Basic::zero();
    let mut q: Basic = Basic::zero();
    let mut scale: Option<Basic> = None;
    for term in add_args(&expand(f)?) {
        let kernels: Vec<Basic> = mul_args(&term).into_iter().filter(is_kernel).collect();
        if kernels.len() != 1 {
            return Ok(None);
        }
        let node: &Basic = &kernels[0];
        let c: Basic = cancel(&d2(&node.args()[0], x)?)?;
        if c.has(x) || is_zero(&c) || scale.as_ref().is_some_and(|s| *s != c) {
            return Ok(None);
        }
        scale = Some(c);
        let coefficient: Basic = d2(&term, node)?;
        if has_kernel(&coefficient) {
            return Ok(None);
        }
        if matches!(node.head(), Head::Function(Function::EllipticK)) {
            p = a2(&p, &coefficient)?;
        } else {
            q = a2(&q, &coefficient)?;
        }
    }
    Ok(scale.map(|c| (p, q, c)))
}

fn degree(e: &Basic, x: &Basic) -> PolyResult<Option<i64>> {
    if is_zero(e) {
        return Ok(Some(0));
    }
    let polynomial: bool = crate::core::expr::polynomial_like(
        e,
        std::slice::from_ref(x),
        crate::core::expr::PolynomialKind::Polynomial,
    ) == Some(true);
    if !polynomial {
        return Ok(None);
    }
    let Some(poly) = soft(Poly::new(e, std::slice::from_ref(x)))? else {
        return Ok(None);
    };
    soft(poly.degree(0))
}

/// Polynomials `A` and `B` in `x` with `d/dx (A*K(c*x) + B*E(c*x)) =
/// p*K(c*x) + q*E(c*x)`, by undetermined coefficients: the coefficients of
/// `K` and of `E` in `2*x*(1 - c*x)` times the difference of the two sides
/// vanish identically (`_ansatz`).
fn ansatz(p: &Basic, q: &Basic, c: &Basic, x: &Basic) -> PolyResult<Option<(Basic, Basic)>> {
    let (Some(dp), Some(dq)) = (degree(p, x)?, degree(q, x)?) else {
        return Ok(None);
    };
    if dp.max(dq) > MAX_DEGREE {
        return Ok(None);
    }
    let n: i64 = dp.max(dq) + 1;
    let unknown_a: Vec<Basic> = (0..=n).map(|i| Dummy::new(&format!("a{}", i), &[]).0).collect();
    let unknown_b: Vec<Basic> = (0..=n).map(|i| Dummy::new(&format!("b{}", i), &[]).0).collect();
    let mut a_terms: Vec<Basic> = Vec::new();
    let mut b_terms: Vec<Basic> = Vec::new();
    for i in 0..=n {
        let power: Basic = pw(x, &int(i))?;
        a_terms.push(m2(&unknown_a[i as usize], &power)?);
        b_terms.push(m2(&unknown_b[i as usize], &power)?);
    }
    let big_a: Basic = add(&a_terms)?;
    let big_b: Basic = add(&b_terms)?;
    let complement: Basic = s2(&int(1), &m2(c, x)?)?;
    let w: Basic = m2(&m2(&int(2), x)?, &complement)?;
    let first: Basic = expand(&add(&[
        m2(&w, &diff(&big_a, x)?)?,
        crate::core::mul::neg(&m2(&complement, &big_a)?)?,
        crate::core::mul::neg(&m2(&complement, &big_b)?)?,
        crate::core::mul::neg(&m2(&w, p)?)?,
    ])?)?;
    let second: Basic = expand(&add(&[
        m2(&w, &diff(&big_b, x)?)?,
        big_a.clone(),
        m2(&complement, &big_b)?,
        crate::core::mul::neg(&m2(&w, q)?)?,
    ])?)?;
    let mut equations: Vec<Basic> = Vec::new();
    for e in [&first, &second] {
        let Some(poly) = soft(Poly::new(e, std::slice::from_ref(x)))? else {
            return Ok(None);
        };
        for coefficient in poly.all_coeffs()? {
            if !is_zero(&coefficient) {
                equations.push(coefficient);
            }
        }
    }
    let unknowns: Vec<Basic> = unknown_a.iter().chain(unknown_b.iter()).cloned().collect();
    let Some(solution) = crate::solvers::linsolve::solve_linear_unique(&equations, &unknowns)? else {
        return Ok(None);
    };
    let rule: Vec<(Basic, Basic)> = unknowns.into_iter().zip(solution).collect();
    Ok(Some((
        crate::core::subs::subs_mapping(&big_a, &rule)?,
        crate::core::subs::subs_mapping(&big_b, &rule)?,
    )))
}

/// An antiderivative of `f = p(x)*K(c*x) + q(x)*E(c*x)` for polynomials
/// `p` and `q` and `c` free of `x`, of the form `A(x)*K(c*x) +
/// B(x)*E(c*x)`; `None` for another shape (`kernel_antiderivative`).
pub fn kernel_antiderivative(f: &Basic, x: &Basic) -> OptR {
    let Some((p, q, c)) = split(f, x)? else {
        return Ok(None);
    };
    let Some((big_a, big_b)) = ansatz(&p, &q, &c, x)? else {
        return Ok(None);
    };
    let m: Basic = m2(&c, x)?;
    Ok(Some(a2(&m2(&big_a, &elliptic_k(&m)?)?, &m2(&big_b, &elliptic_e(&m)?)?)?))
}

/// `A*K(c*x) + B*E(c*x)` at the point: where `c*x = 1` the function `K`
/// has a logarithmic singularity which the zero of `A` removes, and the
/// value is `B` (`_at`).
fn at(big_a: &Basic, big_b: &Basic, c: &Basic, x: &Basic, point: &Basic) -> OptR {
    let m: Basic = cancel(&m2(c, point)?)?;
    if m == Basic::one() {
        if !is_zero(&cancel(&subs(big_a, x, point)?)?) {
            return Ok(None);
        }
        return Ok(Some(subs(big_b, x, point)?));
    }
    let value: Basic = a2(
        &m2(&subs(big_a, x, point)?, &elliptic_k(&m)?)?,
        &m2(&subs(big_b, x, point)?, &elliptic_e(&m)?)?,
    )?;
    Ok(if has_infinities(&value) { None } else { Some(value) })
}

/// `Integral(f, (x, a, b))` over a finite range for `f = p(x)*K(c*x) +
/// q(x)*E(c*x)` with polynomials `p` and `q`, from
/// [`kernel_antiderivative`], which is continuous on the line; with a
/// symbol for `c` the values of it which put the singularity of `K` at an
/// end of the range are cases of their own (`kernel_integral`).
pub fn kernel_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptR {
    if infinite(a) || infinite(b) || a.has(x) || b.has(x) {
        return Ok(None);
    }
    let Some((p, q, c)) = split(f, x)? else {
        return Ok(None);
    };
    let Some((big_a, big_b)) = ansatz(&p, &q, &c, x)? else {
        return Ok(None);
    };
    let (Some(upper), Some(lower)) = (at(&big_a, &big_b, &c, x, b)?, at(&big_a, &big_b, &c, x, a)?) else {
        return Ok(None);
    };
    let generic: Basic = s2(&upper, &lower)?;
    let has_k: bool = generic
        .preorder()
        .iter()
        .any(|n| matches!(n.head(), Head::Function(Function::EllipticK)));
    if !c.is_symbol() || !has_k {
        return Ok(Some(generic));
    }
    let mut cases: Vec<(Basic, Basic)> = Vec::new();
    for end in [b, a] {
        if is_zero(end) || !end.free_symbols().is_empty() {
            continue;
        }
        // c*end = 1: the logarithmic singularity of K at this end
        let special: Basic = d2(&int(1), end)?;
        let (Some(a_), Some(b_)) = (soft(subs(&big_a, &c, &special))?, soft(subs(&big_b, &c, &special))?) else {
            return Ok(None);
        };
        let (Some(upper_), Some(lower_)) = (at(&a_, &b_, &special, x, b)?, at(&a_, &b_, &special, x, a)?) else {
            return Ok(None);
        };
        cases.push((s2(&upper_, &lower_)?, crate::core::relational::eq(&c, &special)?));
    }
    if cases.is_empty() {
        return Ok(Some(generic));
    }
    cases.push((generic, crate::core::logic::true_()));
    Ok(Some(crate::functions::elementary::piecewise::piecewise(&cases)?))
}

fn exponent_of(factor: &Basic, base: &Basic) -> Option<Rat> {
    if factor == base {
        return Some(Rat::ONE);
    }
    if factor.is_pow() && factor.args()[0] == *base && factor.args()[1].is_number_node() {
        return factor.args()[1].as_rational().cloned();
    }
    None
}

/// `Integral(x**(alpha - 1)*(1 - x)**(beta - 1)*K(x), (x, 0, 1))` (or with
/// `E(x)`) for rational `alpha > 0` and `beta > 0`, by the hypergeometric
/// series of the kernel integrated against the beta density; `None` for
/// another shape, or when the series at one has no closed form which
/// agrees with the quadrature of the integral (`beta_weight_integral`).
pub fn beta_weight_integral(f: &Basic, x: &Basic, a: &Basic, b: &Basic) -> OptR {
    if !is_zero(a) || *b != Basic::one() {
        return Ok(None);
    }
    let (constant, rest) = crate::core::expr::as_independent(f, x, false)?;
    let mut kernel: Option<Basic> = None;
    let mut alpha: Rat = Rat::ONE;
    let mut beta_: Rat = Rat::ONE;
    let complement: Basic = s2(&int(1), x)?;
    for factor in mul_args(&rest) {
        if is_kernel(&factor) {
            if kernel.is_some() || factor.args()[0] != *x {
                return Ok(None);
            }
            kernel = Some(factor);
            continue;
        }
        if let Some(e) = exponent_of(&factor, x) {
            alpha += e;
            continue;
        }
        let Some(e) = exponent_of(&factor, &complement) else {
            return Ok(None);
        };
        beta_ += e;
    }
    let Some(kernel) = kernel else {
        return Ok(None);
    };
    if alpha <= Rat::ZERO || beta_ <= Rat::ZERO {
        return Ok(None);
    }
    let complete_k: bool = matches!(kernel.head(), Head::Function(Function::EllipticK));
    let first: Basic = if complete_k { half() } else { Basic::from_rational(crate::numbers::rat(-1, 2)) };
    let (alpha_e, beta_e) = (Basic::from_rational(alpha.clone()), Basic::from_rational(beta_.clone()));
    let function: Basic = crate::functions::special::hyper::hyper(
        &[first, half(), alpha_e.clone()],
        &[int(1), a2(&alpha_e, &beta_e)?],
        &int(1),
    )?;
    let series: Basic = crate::simplify::hyperexpand::hyperexpand(
        &function,
        false,
        crate::simplify::hyperexpand::Rewrite::Default,
        None,
    )?;
    let unwanted: bool = series.preorder().iter().any(|n| {
        matches!(
            n.head(),
            Head::Hyper | Head::MeijerG | Head::Function(Function::ExpPolar)
        )
    });
    if unwanted || has_infinities(&series) || !series.free_symbols().is_empty() {
        return Ok(None);
    }
    let weight: Basic = crate::functions::special::beta_functions::beta(&alpha_e, Some(&beta_e))?;
    let value: Basic = crate::core::mul::mul(&[constant.clone(), Basic::pi(), half(), weight, series])?;
    // the closed form of a series at one is checked: the expansion of a
    // hypergeometric function at its singular point is not always right
    let prec: usize = crate::numeric::dps_to_prec(30);
    let Some(number) = crate::core::evalf::numeric_value(&d2(&value, &constant)?, prec) else {
        return Ok(None);
    };
    let u: Basic = Dummy::new("u", &[]).0;
    let integrand: Basic = crate::core::mul::mul(&[
        pw(&u, &Basic::from_rational(&alpha - Rat::ONE))?,
        pw(&s2(&int(1), &u)?, &Basic::from_rational(&beta_ - Rat::ONE))?,
        if complete_k { elliptic_k(&u)? } else { elliptic_e(&u)? },
    ])?;
    let Some(expected) = quadrature(&integrand, &u, prec) else {
        return Ok(None);
    };
    let (nr, ni) = crate::core::evalf::parts(&number);
    let to_rat = crate::assumptions::ivarith::real_to_rat;
    let (er, ei) = (to_rat(&expected.0), to_rat(&expected.1));
    let (dr, di) = (to_rat(&nr) - &er, to_rat(&ni) - &ei);
    // |d| <= 1e-12 (1 + |expected|), compared in squares
    let distance: Rat = &dr * &dr + &di * &di;
    let scale: Rat = Rat::ONE / Rat::from(crate::numbers::Int::from(10u8).pow(12));
    let size: Rat = &er * &er + &ei * &ei;
    // (1 + |e|)**2 >= 1 + |e|**2: a bound on the safe side of the Python's
    if distance > &scale * &scale * (Rat::ONE + size) {
        return Ok(None);
    }
    Ok(Some(value))
}

/// `mpmath.quad(g, [0, 1/2, 1])` of the integrand in `u` at `prec` bits.
fn quadrature(g: &Basic, u: &Basic, prec: usize) -> Option<crate::integrals::quadrature::Value> {
    use crate::integrals::quadrature::{quad, Point};
    let mut f = |t: &crate::core::evalf::Real| -> Option<crate::integrals::quadrature::Value> {
        let point: Basic = Basic::from_rational(crate::assumptions::ivarith::real_to_rat(t));
        let mut rule: HashMap<Basic, Basic> = HashMap::new();
        rule.insert(u.clone(), point);
        let at: Basic = crate::core::function::xreplace_evaluated(g, &rule).ok()?;
        let value = crate::core::evalf::numeric_value(&at, prec + 10)?;
        Some(crate::core::evalf::parts(&value))
    };
    let points: Vec<Point> = vec![
        Point::Finite(crate::core::evalf::real_int(&crate::numbers::Int::ZERO, prec)),
        Point::Finite(crate::core::evalf::real_rat(&crate::numbers::rat(1, 2), prec)),
        Point::Finite(crate::core::evalf::real_int(&crate::numbers::Int::ONE, prec)),
    ];
    let (value, _) = quad(&mut f, &points, prec)?;
    Some(value)
}
