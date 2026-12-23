//! The orthogonal polynomials, part 1, ported from
//! `sympy_extras.functions.special.polynomials`: `legendre`,
//! `chebyshevt`, `chebyshevu`, `hermite`, `laguerre` and `assoc_laguerre`.
//! A numerical order gives the polynomial (from the three-term
//! recurrences, written as SymPy's `Poly.as_expr` writes it), negative
//! orders are reflected; a symbolic order keeps the node but takes out
//! `-x` and evaluates at `0`, `1` and `oo`; the derivatives in `x` and the
//! conjugates.
//!
//!
//! Part 2: `jacobi`, `gegenbauer`, `assoc_legendre`, `hermite_prob` with
//! SymPy's reductions (`jacobi(n, a, a, x)` through `gegenbauer`,
//! `chebyshevt`, `legendre`, `chebyshevu`; `jacobi(n, a, -a, x)` through
//! `assoc_legendre`; at `x = 0` a `hyper`), `chebyshevt_root`, `chebyshevu_root` and
//! `jacobi_normalized`.
//!
//! Not ported: the values of a node (a non-integer order: mpmath's
//! hypergeometric continuations).

// PORTED FROM SYMPY: sympy/functions/special/polynomials.py (legendre, chebyshevt,
// chebyshevu, hermite, laguerre, assoc_laguerre, jacobi, gegenbauer, assoc_legendre,
// hermite_prob, chebyshevt_root, chebyshevu_root, jacobi_normalized) and the recurrences of
// sympy/polys/orthopolys.py (SymPy 1.14)
// Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
// see sympy_extras/LICENSE-SymPy.

use crate::core::add::{add, sub};
use crate::core::assumptions::{FactList, Predicate};
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{is, is_true};
use crate::core::function::{expand_with, Hints};
use crate::core::mul::{div, mul};
use crate::core::parameters::evaluate;
use crate::core::power::pow;
use crate::core::printing::could_extract_minus_sign;
use crate::error::{not_ported, value_error, PolyResult};
use crate::numbers::{denom, numer, Int};

type Coefficients = Vec<Basic>;

fn node(f: Function, args: Vec<Basic>) -> Basic {
    Basic::new(Head::Function(f), args)
}

fn int(n: i64) -> Basic {
    Basic::integer(n.into())
}

fn rational(p: i64, q: i64) -> PolyResult<Basic> {
    Basic::rational(Int::from(p), Int::from(q))
}

fn neg(e: &Basic) -> PolyResult<Basic> {
    mul(&[Basic::negative_one(), e.clone()])
}

fn expand(e: &Basic) -> PolyResult<Basic> {
    expand_with(e, true, Hints::DEFAULT)
}

/// `x*p`.
fn shift(p: &Coefficients) -> Coefficients {
    let mut q: Coefficients = vec![Basic::zero()];
    q.extend(p.iter().cloned());
    q
}

/// `sum(c*p)`, the coefficients expanded.
fn combine(terms: &[(Basic, Coefficients)]) -> PolyResult<Coefficients> {
    let size: usize = terms.iter().map(|(_, p)| p.len()).max().unwrap_or(0);
    let mut result: Coefficients = Vec::new();
    for k in 0..size {
        let mut parts: Vec<Basic> = Vec::new();
        for (c, p) in terms {
            if k < p.len() {
                parts.push(mul(&[c.clone(), p[k].clone()])?);
            }
        }
        result.push(expand(&add(&parts)?)?);
    }
    Ok(result)
}

/// `p_n` from `p_0`, `p_1` and `p_{k+1} = step(k, p_k, p_{k-1})`.
fn recurrence(
    n: i64,
    first: Coefficients,
    second: Coefficients,
    step: &dyn Fn(i64, &Coefficients, &Coefficients) -> PolyResult<Coefficients>,
) -> PolyResult<Coefficients> {
    if n == 0 {
        return Ok(first);
    }
    let (mut previous, mut current) = (first, second);
    for k in 1..n {
        let next: Coefficients = step(k, &current, &previous)?;
        previous = std::mem::replace(&mut current, next);
    }
    Ok(current)
}

/// SymPy's `Poly.as_expr`: `sum(c_k*x**k)`.
fn as_expr(coefficients: &Coefficients, x: &Basic) -> PolyResult<Basic> {
    let mut terms: Vec<Basic> = Vec::new();
    for (k, c) in coefficients.iter().enumerate() {
        if !(c.as_rational().is_some_and(|v| v.is_zero()) && c.is_number_node()) {
            terms.push(mul(&[c.clone(), pow(x, &int(k as i64))?])?);
        }
    }
    add(&terms)
}

fn legendre_coefficients(n: i64) -> PolyResult<Coefficients> {
    // (k + 1)*P_{k+1} = (2k + 1)*x*P_k - k*P_{k-1}
    recurrence(n, vec![Basic::one()], vec![Basic::zero(), Basic::one()], &|k, p, q| {
        combine(&[
            (rational(2 * k + 1, k + 1)?, shift(p)),
            (rational(-k, k + 1)?, q.clone()),
        ])
    })
}

fn chebyshev_coefficients(n: i64, second: Coefficients) -> PolyResult<Coefficients> {
    // p_{k+1} = 2*x*p_k - p_{k-1}
    recurrence(n, vec![Basic::one()], second, &|_, p, q| {
        combine(&[(int(2), shift(p)), (Basic::negative_one(), q.clone())])
    })
}

fn hermite_coefficients(n: i64) -> PolyResult<Coefficients> {
    // H_{k+1} = 2*x*H_k - 2*k*H_{k-1}
    recurrence(n, vec![Basic::one()], vec![Basic::zero(), int(2)], &|k, p, q| {
        combine(&[(int(2), shift(p)), (int(-2 * k), q.clone())])
    })
}

fn laguerre_coefficients(n: i64, alpha: &Basic) -> PolyResult<Coefficients> {
    // (k + 1)*L_{k+1} = (2k + 1 + alpha - x)*L_k - (k + alpha)*L_{k-1}
    let second: Coefficients = vec![expand(&add(&[Basic::one(), alpha.clone()])?)?, Basic::negative_one()];
    recurrence(n, vec![Basic::one()], second, &|k, p, q| {
        let inverse: Basic = rational(1, k + 1)?;
        combine(&[
            (
                mul(&[inverse.clone(), add(&[int(2 * k + 1), alpha.clone()])?])?,
                p.clone(),
            ),
            (mul(&[Basic::negative_one(), inverse.clone()])?, shift(p)),
            (
                mul(&[Basic::negative_one(), inverse, add(&[int(k), alpha.clone()])?])?,
                q.clone(),
            ),
        ])
    })
}

/// The order as an integer (`_integer`), refused when huge.
fn integer(n: &Basic) -> PolyResult<Option<i64>> {
    match n.as_rational() {
        Some(v) if n.is_number_node() && denom(v) == Int::ONE => {
            let order: i64 = i64::try_from(&numer(v))
                .ok()
                .filter(|o| o.abs() <= 5000)
                .ok_or_else(|| not_ported("a huge order"))?;
            Ok(Some(order))
        }
        _ => Ok(None),
    }
}

/// The orthogonal polynomials (both parts).
pub fn is_orthogonal(f: Function) -> bool {
    matches!(
        f,
        Function::Legendre
            | Function::ChebyshevT
            | Function::ChebyshevU
            | Function::Hermite
            | Function::Laguerre
            | Function::AssocLaguerre
            | Function::Jacobi
            | Function::Gegenbauer
            | Function::AssocLegendre
            | Function::HermiteProb
    )
}

/// Whether the arguments fit the head.
pub fn arity_fits(f: Function, n: usize) -> bool {
    match f {
        Function::Jacobi => n == 4,
        Function::AssocLaguerre | Function::Gegenbauer | Function::AssocLegendre => n == 3,
        _ => n == 2,
    }
}

pub fn legendre(n: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::Legendre, &[n.clone(), x.clone()])
}

pub fn chebyshevt(n: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::ChebyshevT, &[n.clone(), x.clone()])
}

pub fn chebyshevu(n: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::ChebyshevU, &[n.clone(), x.clone()])
}

pub fn hermite(n: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::Hermite, &[n.clone(), x.clone()])
}

pub fn laguerre(n: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::Laguerre, &[n.clone(), x.clone()])
}

pub fn assoc_laguerre(n: &Basic, alpha: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::AssocLaguerre, &[n.clone(), alpha.clone(), x.clone()])
}

/// `(-1)**n*f(n, -x)` when `x` has a minus sign (`_minus_x`).
fn minus_x(f: Function, n: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    // for an integer degree only: the functions of a noninteger degree have
    // no parity (legendre(1/2, -x) is real on (-1, 1))
    if is_true(n, Predicate::integer) && could_extract_minus_sign(x) {
        let inner: Basic = orthogonal(f, &[n.clone(), neg(x)?])?;
        return Ok(Some(mul(&[pow(&Basic::negative_one(), n)?, inner])?));
    }
    Ok(None)
}

/// The evaluating function of the orthogonal polynomials of part 1.
pub fn orthogonal(f: Function, args: &[Basic]) -> PolyResult<Basic> {
    if !evaluate() {
        return Ok(node(f, args.to_vec()));
    }
    Ok(eval(f, args)?.unwrap_or_else(|| node(f, args.to_vec())))
}

fn eval(f: Function, args: &[Basic]) -> PolyResult<Option<Basic>> {
    match f {
        Function::Jacobi => return jacobi_eval(args),
        Function::Gegenbauer => return gegenbauer_eval(args),
        Function::AssocLegendre => return assoc_legendre_eval(args),
        Function::HermiteProb => return hermite_prob_eval(args),
        _ => {}
    }
    use crate::functions::combinatorial::factorials::binomial;
    use crate::functions::elementary::exponential::exp;
    use crate::functions::elementary::trigonometric::cos;
    use crate::functions::special::gamma_functions::gamma;
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    let pi: Basic = Basic::pi();
    let n: &Basic = &args[0];
    let x: &Basic = args.last().expect("an argument");
    if f == Function::Laguerre && is(n, Predicate::integer) == Some(false) {
        return Err(value_error("Error: n should be an integer.".to_string()));
    }
    if f == Function::AssocLaguerre && is_true(&args[1], Predicate::zero) {
        return Ok(Some(laguerre(n, x)?));
    }
    let Some(order) = integer(n)? else {
        if n.is_number_class() {
            return Ok(None);
        }
        let is_zero: bool = is_true(x, Predicate::zero);
        let infinity: bool = matches!(x.head(), Head::Infinity);
        // at oo for a positive order only: the polynomial of order 0 is 1
        // (SymPy returns oo for any symbolic order)
        let positive: bool = is_true(n, Predicate::positive);
        return Ok(match f {
            Function::Legendre => {
                if let Some(r) = minus_x(f, n, x)? {
                    return Ok(Some(r));
                }
                let minus_n: Basic = neg(n)?;
                if could_extract_minus_sign(n) && !could_extract_minus_sign(&sub(&minus_n, &one)?) {
                    return Ok(Some(legendre(&sub(&minus_n, &one)?, x)?));
                }
                if is_zero {
                    let g1: Basic = gamma(&sub(&half, &div(n, &int(2))?)?)?;
                    let g2: Basic = gamma(&add(&[one.clone(), div(n, &int(2))?])?)?;
                    Some(div(&pow(&pi, &half)?, &mul(&[g1, g2])?)?)
                } else if *x == one {
                    Some(one)
                } else if infinity && positive {
                    Some(Basic::oo())
                } else {
                    None
                }
            }
            Function::ChebyshevT => {
                if let Some(r) = minus_x(f, n, x)? {
                    return Ok(Some(r));
                }
                if could_extract_minus_sign(n) {
                    return Ok(Some(chebyshevt(&neg(n)?, x)?));
                }
                if is_zero {
                    Some(cos(&mul(&[half, pi, n.clone()])?)?)
                } else if *x == one {
                    Some(one)
                } else if infinity && positive {
                    Some(Basic::oo())
                } else {
                    None
                }
            }
            Function::ChebyshevU => {
                if let Some(r) = minus_x(f, n, x)? {
                    return Ok(Some(r));
                }
                if could_extract_minus_sign(n) {
                    if *n == Basic::negative_one() {
                        return Ok(Some(Basic::zero()));
                    }
                    let shifted: Basic = sub(&neg(n)?, &int(2))?;
                    if !could_extract_minus_sign(&shifted) {
                        return Ok(Some(neg(&chebyshevu(&shifted, x)?)?));
                    }
                }
                if is_zero {
                    Some(cos(&mul(&[half, pi, n.clone()])?)?)
                } else if *x == one {
                    Some(add(&[one, n.clone()])?)
                } else if infinity && positive {
                    Some(Basic::oo())
                } else {
                    None
                }
            }
            Function::Hermite => {
                if let Some(r) = minus_x(f, n, x)? {
                    return Ok(Some(r));
                }
                if is_zero {
                    let top: Basic = mul(&[pow(&int(2), n)?, pow(&pi, &half)?])?;
                    Some(div(&top, &gamma(&div(&sub(&one, n)?, &int(2))?)?)?)
                } else if infinity && positive {
                    Some(Basic::oo())
                } else {
                    None
                }
            }
            Function::Laguerre => {
                let minus_n: Basic = neg(n)?;
                if could_extract_minus_sign(n)
                    && !could_extract_minus_sign(&sub(&minus_n, &one)?)
                    && !matches!(x.head(), Head::Infinity | Head::NegativeInfinity)
                {
                    return Ok(Some(mul(&[exp(x)?, laguerre(&sub(&minus_n, &one)?, &neg(x)?)?])?));
                }
                if is_zero {
                    Some(one)
                } else if matches!(x.head(), Head::NegativeInfinity) && positive {
                    Some(Basic::oo())
                } else if infinity && positive && is_true(n, Predicate::integer) {
                    Some(mul(&[pow(&Basic::negative_one(), n)?, Basic::oo()])?)
                } else {
                    None
                }
            }
            _ => {
                let alpha: &Basic = &args[1];
                if is_zero {
                    // (SymPy has binomial(n + alpha, alpha), 0 for a negative integer alpha: the value at n = 1,
                    // alpha = -2 is -1)
                    Some(binomial(&add(&[n.clone(), alpha.clone()])?, n)?)
                } else if infinity && is_true(n, Predicate::positive) {
                    Some(mul(&[pow(&Basic::negative_one(), n)?, Basic::oo()])?)
                } else if matches!(x.head(), Head::NegativeInfinity) && is_true(n, Predicate::positive) {
                    Some(Basic::oo())
                } else {
                    None
                }
            }
        });
    };
    Ok(Some(match f {
        Function::Legendre => {
            let order: i64 = if order < 0 { -order - 1 } else { order };
            as_expr(&legendre_coefficients(order)?, x)?
        }
        Function::ChebyshevT => as_expr(&chebyshev_coefficients(order.abs(), vec![Basic::zero(), one])?, x)?,
        Function::ChebyshevU => {
            if order < 0 {
                if order == -1 {
                    return Ok(Some(Basic::zero()));
                }
                neg(&as_expr(
                    &chebyshev_coefficients(-order - 2, vec![Basic::zero(), int(2)])?,
                    x,
                )?)?
            } else {
                as_expr(&chebyshev_coefficients(order, vec![Basic::zero(), int(2)])?, x)?
            }
        }
        Function::Hermite => {
            if order < 0 {
                // Hermite's function, not a polynomial (SymPy raises a ValueError: the derivative
                // 2*n*hermite(n - 1, x) could not be taken at n = 0)
                return Ok(None);
            }
            as_expr(&hermite_coefficients(order)?, x)?
        }
        Function::Laguerre => {
            if order < 0 {
                mul(&[exp(x)?, laguerre(&int(-order - 1), &neg(x)?)?])?
            } else {
                as_expr(&laguerre_coefficients(order, &Basic::zero())?, x)?
            }
        }
        _ => {
            if order < 0 {
                // the value of gamma(n + alpha + 1)/(gamma(n + 1)*gamma(alpha + 1))*1F1(-n; alpha + 1; x) (SymPy
                // raises a ValueError: the derivative -assoc_laguerre(n - 1, alpha + 1, x) could not be taken at n = 0)
                return Ok(vanishing_degree(&add(&[args[1].clone(), n.clone(), one])?));
            }
            as_expr(&laguerre_coefficients(order, &args[1])?, x)?
        }
    }))
}

/// The derivative in the argument `argindex` (from 1, `fdiff`).
pub fn orthogonal_fdiff(f: Function, e: &Basic, argindex: usize) -> PolyResult<Basic> {
    let args: &[Basic] = e.args();
    let one: Basic = Basic::one();
    let n: &Basic = &args[0];
    let x: &Basic = args.last().expect("an argument");
    if argindex == args.len() {
        let x2m1: Basic = sub(&pow(x, &int(2))?, &one)?;
        return match f {
            Function::Jacobi => {
                let (a, b): (&Basic, &Basic) = (&args[1], &args[2]);
                let inner: Basic = jacobi(
                    &sub(n, &one)?,
                    &add(&[a.clone(), one.clone()])?,
                    &add(&[b.clone(), one.clone()])?,
                    x,
                )?;
                lmul(&[Basic::half(), add(&[a.clone(), b.clone(), n.clone(), one])?, inner])
            }
            Function::Gegenbauer => {
                let a: &Basic = &args[1];
                let inner: Basic = gegenbauer(&sub(n, &one)?, &add(&[a.clone(), one])?, x)?;
                lmul(&[int(2), a.clone(), inner])
            }
            Function::AssocLegendre => {
                let m: &Basic = &args[1];
                let first: Basic = lmul(&[x.clone(), n.clone(), assoc_legendre(n, m, x)?])?;
                let second: Basic = mul(&[add(&[m.clone(), n.clone()])?, assoc_legendre(&sub(n, &one)?, m, x)?])?;
                lmul(&[div(&one, &x2m1)?, sub(&first, &second)?])
            }
            Function::HermiteProb => mul(&[n.clone(), hermite_prob(&sub(n, &one)?, x)?]),
            Function::Legendre => mul(&[
                div(n, &x2m1)?,
                sub(&mul(&[x.clone(), legendre(n, x)?])?, &legendre(&sub(n, &one)?, x)?)?,
            ]),
            Function::ChebyshevT => mul(&[n.clone(), chebyshevu(&sub(n, &one)?, x)?]),
            Function::ChebyshevU => {
                let n1: Basic = add(&[n.clone(), one.clone()])?;
                let top: Basic = sub(
                    &mul(&[n1.clone(), chebyshevt(&n1, x)?])?,
                    &mul(&[x.clone(), chebyshevu(n, x)?])?,
                )?;
                div(&top, &x2m1)
            }
            Function::Hermite => mul(&[int(2), n.clone(), hermite(&sub(n, &one)?, x)?]),
            Function::Laguerre => neg(&assoc_laguerre(&sub(n, &one)?, &one, x)?),
            _ => neg(&assoc_laguerre(&sub(n, &one)?, &add(&[args[1].clone(), one])?, x)?),
        };
    }
    let v: &Basic = &args[argindex - 1];
    let elsewhere: bool = args
        .iter()
        .enumerate()
        .any(|(k, w)| k != argindex - 1 && w.free_symbols().contains(v));
    if v.is_symbol() && !elsewhere {
        return Ok(crate::core::function::derivative_node(e, &[(v.clone(), 1)]));
    }
    Ok(crate::core::function::subs_fdiff(e, argindex))
}

/// Whether the function of the degree `n` has conjugate values at conjugate
/// arguments: a polynomial, or `x` off `(-oo, -1)` and `n` real (not
/// SymPy's, which took `legendre(1/2, -3/2) = -0.25 + 1.17*I` for its own
/// conjugate; the degree was not conjugated) (`_off_cut`).
fn off_cut(n: &Basic, x: &Basic) -> PolyResult<bool> {
    if is(n, Predicate::integer) == Some(true) {
        return Ok(true);
    }
    if is(n, Predicate::extended_real) != Some(true) {
        return Ok(false);
    }
    if is(x, Predicate::extended_real) == Some(false) {
        return Ok(true);
    }
    let above: Basic = crate::core::add::add(&[x.clone(), Basic::one()])?;
    Ok(is(&above, Predicate::extended_nonnegative) == Some(true))
}

/// The conjugate (`_eval_conjugate`): `f(n, conjugate(x))`, the
/// parameters after `n` conjugated too (`jacobi(n, conjugate(a),
/// conjugate(b), conjugate(x))`, ...), the degree of the associated functions
/// also.
pub fn orthogonal_conjugate(f: Function, e: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::elementary::complexes::conjugate;
    let args: &[Basic] = e.args();
    if f == Function::AssocLaguerre {
        // binomial(n + alpha, n)*hyper([-n], [alpha + 1], x) has no cut: every argument conjugated (SymPy keeps the
        // degree, assoc_laguerre(1 + I, 2, 1/3) was conjugated to assoc_laguerre(1 + I, 2, 1/3) itself)
        let new: Vec<Basic> = args.iter().map(conjugate).collect::<PolyResult<_>>()?;
        return Ok(Some(orthogonal(f, &new)?));
    }
    if f == Function::AssocLegendre {
        // (1 - x**2)**(m/2) and the hypergeometric function in (1 - x)/2 have their cuts on the real axis out of
        // [-1, 1]: conjugate values at conjugate arguments off them, or for a polynomial (SymPy conjugates for any x
        // and keeps the degree: conjugate(assoc_legendre(1, 1, 2)), I*sqrt(3), was assoc_legendre(1, 1, 2) =
        // -I*sqrt(3))
        let (n, m, x) = (&args[0], &args[1], &args[2]);
        let polynomial: bool =
            is_true(n, Predicate::integer) && is_true(n, Predicate::nonnegative) && is_true(m, Predicate::even);
        let inside: bool = is_true(&sub(&Basic::one(), &pow(x, &int(2))?)?, Predicate::extended_nonnegative);
        if !(polynomial || inside || is(x, Predicate::extended_real) == Some(false)) {
            return Ok(None);
        }
        let new: Vec<Basic> = args.iter().map(conjugate).collect::<PolyResult<_>>()?;
        return Ok(Some(orthogonal(f, &new)?));
    }
    if !off_cut(&args[0], args.last().expect("an argument"))? {
        return Ok(None);
    }
    let mut new: Vec<Basic> = vec![args[0].clone()];
    for a in &args[1..] {
        new.push(conjugate(a)?);
    }
    Ok(Some(orthogonal(f, &new)?))
}

/// The facts (`_eval_facts`).
pub fn orthogonal_facts() -> FactList {
    let mut facts: FactList = FactList::new();
    facts.set(Predicate::commutative, true);
    facts
}

// ---------------------------------------------------------------------
// Part 2: jacobi, gegenbauer, assoc_legendre, hermite_prob
// ---------------------------------------------------------------------

pub fn jacobi(n: &Basic, a: &Basic, b: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::Jacobi, &[n.clone(), a.clone(), b.clone(), x.clone()])
}

pub fn gegenbauer(n: &Basic, a: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::Gegenbauer, &[n.clone(), a.clone(), x.clone()])
}

pub fn assoc_legendre(n: &Basic, m: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::AssocLegendre, &[n.clone(), m.clone(), x.clone()])
}

pub fn hermite_prob(n: &Basic, x: &Basic) -> PolyResult<Basic> {
    orthogonal(Function::HermiteProb, &[n.clone(), x.clone()])
}

/// The product evaluated left to right, as Python evaluates SymPy's
/// `a*b/c*d` (`_lmul`).
fn lmul(factors: &[Basic]) -> PolyResult<Basic> {
    let mut result: Basic = factors[0].clone();
    for f in &factors[1..] {
        result = mul(&[result, f.clone()])?;
    }
    Ok(result)
}

fn hermite_prob_coefficients(n: i64) -> PolyResult<Coefficients> {
    // He_{k+1} = x*He_k - k*He_{k-1}
    recurrence(n, vec![Basic::one()], vec![Basic::zero(), Basic::one()], &|k, p, q| {
        combine(&[(Basic::one(), shift(p)), (int(-k), q.clone())])
    })
}

fn gegenbauer_coefficients(n: i64, a: &Basic) -> PolyResult<Coefficients> {
    // k*C_k = 2*(k + a - 1)*x*C_{k-1} - (k + 2*a - 2)*C_{k-2}
    let second: Coefficients = vec![Basic::zero(), expand(&mul(&[int(2), a.clone()])?)?];
    recurrence(n, vec![Basic::one()], second, &|k, p, q| {
        let j: i64 = k + 1;
        combine(&[
            (mul(&[rational(2, j)?, add(&[int(j - 1), a.clone()])?])?, shift(p)),
            (
                mul(&[rational(-1, j)?, add(&[int(j - 2), mul(&[int(2), a.clone()])?])?])?,
                q.clone(),
            ),
        ])
    })
}

/// `binomial(top, k)` as an expanded polynomial in `top`.
fn binomial_polynomial(top: &Basic, k: i64) -> PolyResult<Basic> {
    let mut product: Basic = Basic::one();
    let mut factorial: Int = Int::ONE;
    for i in 0..k {
        product = mul(&[product, sub(top, &int(i))?])?;
        factorial *= Int::from(i + 1);
    }
    expand(&mul(&[Basic::rational(Int::ONE, factorial)?, product])?)
}

/// The coefficients of `((x + shift)/2)**power`.
fn power_coefficients(shift: i64, power: i64) -> PolyResult<Vec<Basic>> {
    let mut result: Vec<Basic> = Vec::new();
    let mut choose: Int = Int::ONE;
    let two_power: Int = Int::from(2).pow(power as usize);
    for k in 0..=power {
        if k > 0 {
            choose = choose * Int::from(power - k + 1) / Int::from(k);
        }
        let sign: Int = Int::from(shift).pow((power - k) as usize);
        result.push(Basic::rational(choose.clone() * sign, two_power.clone())?);
    }
    Ok(result)
}

/// `P_n^(a, b) = sum(binomial(n + a, n - s)*binomial(n + b, s)
/// *((x - 1)/2)**s*((x + 1)/2)**(n - s))`, the coefficients expanded.
fn jacobi_coefficients(n: i64, a: &Basic, b: &Basic) -> PolyResult<Coefficients> {
    let mut coefficients: Vec<Vec<Basic>> = vec![Vec::new(); (n + 1) as usize];
    for s in 0..=n {
        let weight: Basic = mul(&[
            binomial_polynomial(&add(&[int(n), a.clone()])?, n - s)?,
            binomial_polynomial(&add(&[int(n), b.clone()])?, s)?,
        ])?;
        let minus: Vec<Basic> = power_coefficients(-1, s)?;
        let plus: Vec<Basic> = power_coefficients(1, n - s)?;
        for (i, c) in minus.iter().enumerate() {
            for (j, d) in plus.iter().enumerate() {
                coefficients[i + j].push(mul(&[c.clone(), d.clone(), weight.clone()])?);
            }
        }
    }
    coefficients.iter().map(|terms| expand(&add(terms)?)).collect()
}

fn derivative_coefficients(coefficients: &Coefficients, order: i64) -> PolyResult<Coefficients> {
    let mut result: Coefficients = coefficients.clone();
    for _ in 0..order {
        let mut next: Coefficients = Vec::new();
        for (k, c) in result.iter().enumerate().skip(1) {
            next.push(mul(&[int(k as i64), c.clone()])?);
        }
        if next.is_empty() {
            next.push(Basic::zero());
        }
        result = next;
    }
    Ok(result)
}

/// `gamma(top)/gamma(n + 1)` at a negative integer `n`: 0, but where
/// `gamma(top)` may have a pole as well (`laguerre(-1, x)` is `exp(x)`):
/// `None` there (`_vanishing_degree`).
fn vanishing_degree(top: &Basic) -> Option<Basic> {
    if is_true(top, Predicate::positive) || crate::core::expr::is_false(top, Predicate::integer) {
        Some(Basic::zero())
    } else {
        None
    }
}

fn jacobi_eval(args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::combinatorial::factorials::{factorial, rf};
    use crate::functions::special::gamma_functions::gamma;
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    let (n, a, b, x) = (&args[0], &args[1], &args[2], &args[3]);
    if a == b {
        if *a == rational(-1, 2)? {
            return Ok(Some(lmul(&[div(&rf(&half, n)?, &factorial(n)?)?, chebyshevt(n, x)?])?));
        }
        if is_true(a, Predicate::zero) {
            return Ok(Some(legendre(n, x)?));
        }
        if *a == half {
            let top: Basic = rf(&rational(3, 2)?, n)?;
            let bottom: Basic = factorial(&add(&[n.clone(), one])?)?;
            return Ok(Some(lmul(&[div(&top, &bottom)?, chebyshevu(n, x)?])?));
        }
        let twice: Basic = add(&[mul(&[int(2), a.clone()])?, one.clone()])?;
        if !(is_true(&twice, Predicate::integer) && is_true(&twice, Predicate::nonpositive)) {
            // (rf(2*a + 1, n) is 0 for 2*a + 1 = 0, -1, ... and n > -2*a - 1: jacobi(3, -1, -1, 11) was nan, the
            // polynomial is 660; SymPy too)
            let top: Basic = rf(&add(&[a.clone(), one.clone()])?, n)?;
            let bottom: Basic = rf(&twice, n)?;
            let inner: Basic = gegenbauer(n, &add(&[a.clone(), half])?, x)?;
            return Ok(Some(lmul(&[div(&top, &bottom)?, inner])?));
        }
    }
    let numbers: bool = crate::core::assumptions::is_number(n) && crate::core::assumptions::is_number(x);
    if *b == neg(a)?
        && !n.is_integer_value()
        && *x != one
        && *x != Basic::negative_one()
        && !is_true(x, Predicate::infinite)
        && !(numbers && !between_cuts(x)?)
    {
        // (Ferrers' function is the one between -1 and 1, infinite at the ends: in SymPy jacobi(4, 3/2, -3/2, -1) is
        // 0, not -5/128, jacobi(n, a, -a, 1) a product of zoo**a, and jacobi(0, 1, -1, x) an error. The polynomial,
        // below, for a degree which is a number)
        let half_a: Basic = div(a, &int(2))?;
        let ratio: Basic = div(
            &gamma(&add(&[n.clone(), a.clone(), one.clone()])?)?,
            &gamma(&add(&[n.clone(), one.clone()])?)?,
        )?;
        return Ok(Some(lmul(&[
            ratio,
            pow(&add(&[one.clone(), x.clone()])?, &half_a)?,
            pow(&pow(&sub(&one, x)?, &half_a)?, &Basic::negative_one())?,
            assoc_legendre(n, &neg(a)?, x)?,
        ])?));
    }
    if !n.is_number_class() {
        // (an integer degree only: no parity otherwise)
        if is_true(n, Predicate::integer) && could_extract_minus_sign(x) {
            let inner: Basic = jacobi(n, b, a, &neg(x)?)?;
            return Ok(Some(mul(&[pow(&Basic::negative_one(), n)?, inner])?));
        }
        if is_true(x, Predicate::zero) {
            use crate::functions::special::hyper::hyper;
            let parameters: Vec<Basic> = vec![sub(&neg(b)?, n)?, neg(n)?];
            let series: Basic = hyper(&parameters, &[add(&[a.clone(), one.clone()])?], &Basic::negative_one())?;
            return Ok(Some(lmul(&[
                pow(&int(2), &neg(n)?)?,
                gamma(&add(&[a.clone(), n.clone(), one.clone()])?)?,
                pow(
                    &mul(&[gamma(&add(&[a.clone(), one.clone()])?)?, factorial(n)?])?,
                    &Basic::negative_one(),
                )?,
                series,
            ])?));
        }
        if *x == one {
            return Ok(Some(div(&rf(&add(&[a.clone(), one])?, n)?, &factorial(n)?)?));
        }
        if matches!(x.head(), Head::Infinity) && is_true(n, Predicate::positive) {
            // the leading coefficient is rf(a + b + n + 1, n)/(2**n*n!), which vanishes when a + b is a negative
            // integer above -2*n - 1 (SymPy raises a ValueError for every integer a + b + 2*n)
            let total: Basic = add(&[a.clone(), b.clone(), n.clone(), one])?;
            if is_true(&total, Predicate::positive) {
                return Ok(Some(Basic::oo()));
            }
            if is_true(&add(&[a.clone(), b.clone()])?, Predicate::integer) {
                return Ok(None);
            }
            return Ok(Some(mul(&[rf(&total, n)?, Basic::oo()])?));
        }
        return Ok(None);
    }
    let Some(order) = integer(n)? else {
        return Ok(None);
    };
    if order < 0 {
        // (as assoc_laguerre; SymPy raises a ValueError)
        return Ok(vanishing_degree(&add(&[a.clone(), n.clone(), one])?));
    }
    Ok(Some(as_expr(&jacobi_coefficients(order, a, b)?, x)?))
}

fn gegenbauer_eval(args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::core::logic::true_;
    use crate::core::relational::gt;
    use crate::functions::combinatorial::factorials::rf;
    use crate::functions::elementary::complexes::re;
    use crate::functions::elementary::trigonometric::{cos, sec};
    use crate::functions::special::gamma_functions::gamma;
    let one: Basic = Basic::one();
    let half: Basic = Basic::half();
    let pi: Basic = Basic::pi();
    let (n, a, x) = (&args[0], &args[1], &args[2]);
    // (an integer degree only: the function of a negative degree which is
    // not an integer is not 0)
    if is_true(n, Predicate::negative) && is_true(n, Predicate::integer) {
        return Ok(Some(Basic::zero()));
    }
    if *a == half {
        return Ok(Some(legendre(n, x)?));
    }
    if *a == one {
        return Ok(Some(chebyshevu(n, x)?));
    }
    if !n.is_number_class() {
        let two_a: Basic = mul(&[int(2), a.clone()])?;
        if two_a
            .as_rational()
            .is_some_and(|r| r.is_int() && *r <= crate::numbers::Rat::from(0))
        {
            // (1 - 2*x*t + t**2)**(-a) with 2*a = -m: the closed forms below
            // are quotients of gamma functions at their poles, where the
            // polynomials of degree n <= m are not 0 (SymPy returns 0 for
            // a = -1 and every n); for an integer a the generating function
            // is a polynomial of degree m in t: 0 for n > m
            if a.as_rational().is_some_and(|r| r.is_int())
                && is_true(&add(&[n.clone(), two_a.clone()])?, Predicate::positive)
            {
                return Ok(Some(Basic::zero()));
            }
            if is_true(n, Predicate::integer) && could_extract_minus_sign(x) {
                return Ok(Some(mul(&[
                    pow(&Basic::negative_one(), n)?,
                    gegenbauer(n, a, &neg(x)?)?,
                ])?));
            }
            return Ok(None);
        }
        let n1: Basic = add(&[n.clone(), one.clone()])?;
        if *x == Basic::negative_one() {
            if gt(&re(a)?, &half)? == true_() {
                // the pole of the functions of a noninteger order: the
                // polynomials have the value (-1)**n*C(n, a, 1) there
                return Ok(match crate::core::expr::is(n, Predicate::integer) {
                    Some(false) => Some(Basic::zoo()),
                    Some(true) if is_true(n, Predicate::nonnegative) => Some(div(
                        &mul(&[
                            pow(&Basic::negative_one(), n)?,
                            gamma(&add(&[two_a.clone(), n.clone()])?)?,
                        ])?,
                        &mul(&[gamma(&two_a)?, gamma(&n1)?])?,
                    )?),
                    _ => None,
                });
            }
            let top: Basic = lmul(&[
                cos(&mul(&[pi.clone(), add(&[a.clone(), n.clone()])?])?)?,
                sec(&mul(&[pi, a.clone()])?)?,
                gamma(&add(&[two_a.clone(), n.clone()])?)?,
            ])?;
            let bottom: Basic = lmul(&[gamma(&two_a)?, gamma(&n1)?])?;
            return Ok(Some(div(&top, &bottom)?));
        }
        // (an integer degree only: no parity otherwise)
        if is_true(n, Predicate::integer) && could_extract_minus_sign(x) {
            let inner: Basic = gegenbauer(n, a, &neg(x)?)?;
            return Ok(Some(mul(&[pow(&Basic::negative_one(), n)?, inner])?));
        }
        if is_true(x, Predicate::zero) {
            let top: Basic = lmul(&[
                pow(&int(2), n)?,
                pow(&pi, &half)?,
                gamma(&add(&[a.clone(), mul(&[half.clone(), n.clone()])?])?)?,
            ])?;
            let bottom: Basic = lmul(&[gamma(&div(&sub(&one, n)?, &int(2))?)?, gamma(&n1)?, gamma(a)?])?;
            return Ok(Some(div(&top, &bottom)?));
        }
        if *x == one {
            let bottom: Basic = mul(&[gamma(&two_a)?, gamma(&n1)?])?;
            return Ok(Some(div(&gamma(&add(&[two_a, n.clone()])?)?, &bottom)?));
        }
        if matches!(x.head(), Head::Infinity) && is_true(n, Predicate::positive) {
            return Ok(Some(mul(&[rf(a, n)?, Basic::oo()])?));
        }
        return Ok(None);
    }
    let Some(order) = integer(n)? else {
        return Ok(None);
    };
    Ok(Some(as_expr(&gegenbauer_coefficients(order, a)?, x)?))
}

/// Whether the number `x` is not on the cuts `(-oo, -1]` and `[1, oo)`
/// (`_between_cuts`).
fn between_cuts(x: &Basic) -> PolyResult<bool> {
    if crate::core::expr::is_false(x, Predicate::extended_real) {
        return Ok(true);
    }
    Ok(is_true(&sub(&Basic::one(), &pow(x, &int(2))?)?, Predicate::positive))
}

/// `assoc_legendre(n, -m, x)` for `0 <= n < m`, not a multiple of the
/// function of the order `m` (which is 0): `((1 - x)/(1 + x))**(m/2)/m!*2F1(-n,
/// n + 1; m + 1; (1 - x)/2)` (DLMF 14.3.1), a finite sum. SymPy raises a
/// `ValueError`, also for the derivative of `assoc_legendre(n, -1, x)` at `n =
/// 1`. The power is written `(1 - x**2)**(m/2)/(1 + x)**m`, as in the other
/// functions (`_legendre_below_the_degree`).
fn legendre_below_the_degree(n: i64, m: i64, x: &Basic) -> PolyResult<Option<Basic>> {
    use crate::functions::combinatorial::factorials::{factorial, rf};
    if *x == Basic::negative_one() {
        return Ok(Some(Basic::zoo()));
    }
    if matches!(x.head(), Head::NaN) {
        return Ok(Some(Basic::nan()));
    }
    if crate::core::expr::is_false(x, Predicate::finite) {
        return Ok(None);
    }
    let one: Basic = Basic::one();
    let half: Basic = div(&sub(&one, x)?, &int(2))?;
    let mut terms: Vec<Basic> = Vec::new();
    for k in 0..=n {
        crate::timeout::check()?;
        let bottom: Basic = mul(&[rf(&int(m + 1), &int(k))?, factorial(&int(k))?])?;
        terms.push(mul(&[
            rf(&int(-n), &int(k))?,
            rf(&int(n + 1), &int(k))?,
            pow(&half, &int(k))?,
            div(&one, &bottom)?,
        ])?);
    }
    Ok(Some(mul(&[
        pow(&sub(&one, &pow(x, &int(2))?)?, &rational(m, 2)?)?,
        pow(&add(&[one.clone(), x.clone()])?, &int(-m))?,
        div(&one, &factorial(&int(m))?)?,
        add(&terms)?,
    ])?))
}

fn assoc_legendre_eval(args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::core::symbol::Dummy;
    use crate::functions::combinatorial::factorials::factorial;
    use crate::functions::special::gamma_functions::gamma;
    let one: Basic = Basic::one();
    let (n, m, x) = (&args[0], &args[1], &args[2]);
    if let (Some(degree), Some(negated)) = (integer(n)?, integer(&neg(m)?)?) {
        if degree >= 0 && negated > degree {
            return legendre_below_the_degree(degree, negated, x);
        }
    }
    if could_extract_minus_sign(m) && is_true(m, Predicate::integer) {
        // (an integer order: DLMF 14.9.3 has a term in the function of the second kind for another one, where SymPy's
        // value was wrong, or zoo at a pole of the factorials; an order of unknown integrality is left)
        let minus_m: Basic = neg(m)?;
        let ratio: Basic = div(&factorial(&add(&[m.clone(), n.clone()])?)?, &factorial(&sub(n, m)?)?)?;
        return Ok(Some(lmul(&[
            pow(&Basic::negative_one(), &minus_m)?,
            ratio,
            assoc_legendre(n, &minus_m, x)?,
        ])?));
    }
    if *m == Basic::zero() {
        return Ok(Some(legendre(n, x)?));
    }
    if *x == Basic::zero() {
        let top: Basic = mul(&[pow(&int(2), m)?, pow(&Basic::pi(), &Basic::half())?])?;
        let g1: Basic = gamma(&div(&sub(&sub(&one, m)?, n)?, &int(2))?)?;
        let g2: Basic = gamma(&sub(&one, &div(&sub(m, n)?, &int(2))?)?)?;
        return Ok(Some(div(&top, &mul(&[g1, g2])?)?));
    }
    let (Some(nn), Some(mm)) = (integer(n)?, integer(m)?) else {
        return Ok(None);
    };
    if nn < 0 {
        // DLMF 14.9.5 (SymPy raises a ValueError, and the derivative in x could not be taken at n = 0)
        return Ok(Some(assoc_legendre(&int(-nn - 1), m, x)?));
    }
    if mm > nn {
        // the derivative of the order m of a polynomial of the degree n
        return Ok(Some(Basic::zero()));
    }
    // SymPy builds the function in a dummy and substitutes x
    let order: i64 = mm.abs();
    let dummy: Basic = Dummy::new("x", &[]).0;
    let derivative: Basic = as_expr(&derivative_coefficients(&legendre_coefficients(nn)?, order)?, &dummy)?;
    let built: Basic = lmul(&[
        pow(&Basic::negative_one(), &int(order))?,
        pow(&sub(&one, &pow(&dummy, &int(2))?)?, &rational(order, 2)?)?,
        derivative,
    ])?;
    Ok(Some(crate::core::subs::subs(&built, &dummy, x)?))
}

fn hermite_prob_eval(args: &[Basic]) -> PolyResult<Option<Basic>> {
    use crate::functions::special::gamma_functions::gamma;
    let (n, x) = (&args[0], &args[1]);
    let Some(order) = integer(n)? else {
        if n.is_number_class() {
            return Ok(None);
        }
        if let Some(r) = minus_x(Function::HermiteProb, n, x)? {
            return Ok(Some(r));
        }
        if is_true(x, Predicate::zero) {
            // He_n(0) = 2**(-n/2)*H_n(0) (SymPy leaves the power of 2 out)
            let bottom: Basic = gamma(&div(&sub(&Basic::one(), n)?, &int(2))?)?;
            let top: Basic = mul(&[pow(&int(2), &div(n, &int(2))?)?, pow(&Basic::pi(), &Basic::half())?])?;
            return Ok(Some(div(&top, &bottom)?));
        }
        if matches!(x.head(), Head::Infinity) && is_true(n, Predicate::positive) {
            return Ok(Some(Basic::oo()));
        }
        return Ok(None);
    };
    if order < 0 {
        return Ok(None); // (as for hermite; SymPy builds a ValueError without raising it)
    }
    Ok(Some(as_expr(&hermite_prob_coefficients(order)?, x)?))
}

fn check_root_index(n: &Basic, k: &Basic) -> PolyResult<()> {
    use crate::core::logic::true_;
    use crate::core::relational::{le, lt};
    if !(le(&Basic::zero(), k)? == true_() && lt(k, n)? == true_()) {
        return Err(value_error(format!(
            "must have 0 <= k < n, got k = {} and n = {}",
            k, n
        )));
    }
    Ok(())
}

/// The `k`-th root of `chebyshevt(n, x)`, `cos(pi*(2*k + 1)/(2*n))`.
pub fn chebyshevt_root(n: &Basic, k: &Basic) -> PolyResult<Basic> {
    use crate::functions::elementary::trigonometric::cos;
    check_root_index(n, k)?;
    let top: Basic = mul(&[Basic::pi(), add(&[mul(&[int(2), k.clone()])?, Basic::one()])?])?;
    cos(&div(&top, &mul(&[int(2), n.clone()])?)?)
}

/// The `k`-th root of `chebyshevu(n, x)`, `cos(pi*(k + 1)/(n + 1))`.
pub fn chebyshevu_root(n: &Basic, k: &Basic) -> PolyResult<Basic> {
    use crate::functions::elementary::trigonometric::cos;
    check_root_index(n, k)?;
    let top: Basic = mul(&[Basic::pi(), add(&[k.clone(), Basic::one()])?])?;
    cos(&div(&top, &add(&[n.clone(), Basic::one()])?)?)
}

/// The Jacobi polynomial divided by the square root of its norm.
pub fn jacobi_normalized(n: &Basic, a: &Basic, b: &Basic, x: &Basic) -> PolyResult<Basic> {
    use crate::functions::combinatorial::factorials::factorial;
    use crate::functions::special::gamma_functions::gamma;
    let one: Basic = Basic::one();
    let power: Basic = pow(&int(2), &add(&[a.clone(), b.clone(), one.clone()])?)?;
    let gammas: Basic = mul(&[
        gamma(&add(&[n.clone(), a.clone(), one.clone()])?)?,
        gamma(&add(&[n.clone(), b.clone(), one.clone()])?)?,
    ])?;
    let inner: Basic = div(
        &mul(&[power, gammas])?,
        &add(&[mul(&[int(2), n.clone()])?, a.clone(), b.clone(), one.clone()])?,
    )?;
    let factor: Basic = div(
        &inner,
        &mul(&[factorial(n)?, gamma(&add(&[n.clone(), a.clone(), b.clone(), one])?)?])?,
    )?;
    div(&jacobi(n, a, b, x)?, &pow(&factor, &Basic::half())?)
}

// ---------------------------------------------------------------------
// numerical values (mpmath's hypergeometric definitions)

/// The value of an orthogonal polynomial at the values of its arguments
/// (a non-integer order: an integer one is a polynomial already), by
/// mpmath's definitions through `hyp2f1` and `hyp1f1`: `chebyt`, `chebyu`,
/// `legendre`, `gegenbauer`, `jacobi`, `laguerre`; `None` for the others
/// and where the series of `hyper_value` is not ported.
pub fn orthogonal_value(
    f: Function,
    values: &[crate::core::evalf::Complex],
    prec: usize,
) -> Option<crate::core::evalf::Complex> {
    use crate::core::evalf::{complex_real, real_int, real_rat, Complex};
    use crate::functions::special::gamma_numeric::gamma;
    use crate::functions::special::hyper::hyper_value;
    let wp: usize = prec + 20;
    let c = |p: i64, q: i64| -> Complex { complex_real(real_rat(&crate::numbers::rat(p, q), wp), wp) };
    let one: Complex = complex_real(real_int(&Int::ONE, wp), wp);
    let half_one_minus = |x: &Complex| -> Complex { &(&one - x) / &c(2, 1) };
    // binomial(m + k, k) for numbers: gamma(m + k + 1)/(gamma(k + 1)*gamma(m + 1))
    let binomial = |top: &Complex, k: &Complex| -> Option<Complex> {
        let a: Complex = gamma(&(top + &one), wp)?;
        let b: Complex = gamma(&(k + &one), wp)?;
        let d: Complex = gamma(&(&(top - k) + &one), wp)?;
        let den: Complex = &b * &d;
        if den.is_zero() {
            return None;
        }
        Some(&a / &den)
    };
    let n: &Complex = &values[0];
    let mn: Complex = -n;
    match f {
        Function::ChebyshevT => hyper_value(&[mn, n.clone()], &[c(1, 2)], &half_one_minus(&values[1]), prec),
        Function::ChebyshevU => {
            let h: Complex = hyper_value(&[mn, n + &c(2, 1)], &[c(3, 2)], &half_one_minus(&values[1]), prec)?;
            Some(&(n + &one) * &h)
        }
        Function::Legendre => hyper_value(
            &[mn, n + &one],
            std::slice::from_ref(&one),
            &half_one_minus(&values[1]),
            prec,
        ),
        Function::Gegenbauer => {
            let a: &Complex = &values[1];
            let (nr, ni) = crate::core::evalf::parts(n);
            let degree: f64 = nr.to_f64().value();
            if ni == crate::core::evalf::Real::ZERO && degree == degree.trunc() && (0.0..=10000.0).contains(&degree) {
                // a polynomial, by its recurrence k*C(k) = 2*x*(k + a -
                // 1)*C(k - 1) - (k + 2*a - 2)*C(k - 2): mpmath's product of a
                // binomial coefficient and a 2F1 is 0 for every degree where
                // 2*a is a nonpositive integer
                let x: &Complex = &values[2];
                let k_of = |k: i64| c(k, 1);
                let (mut before, mut value): (Complex, Complex) = (c(0, 1), c(1, 1));
                for k in 1..=(degree as i64) {
                    let kk: Complex = k_of(k);
                    let first: Complex = &(&(&k_of(2) * x) * &(&(&kk + a) - &k_of(1))) * &value;
                    let second: Complex = &(&(&kk + &(a + a)) - &k_of(2)) * &before;
                    let next: Complex = &(&first - &second) / &kk;
                    before = value;
                    value = next;
                }
                return Some(value);
            }
            let two_a: Complex = a + a;
            let b: Complex = binomial(&(&(n + &two_a) - &one), n)?;
            let h: Complex = hyper_value(&[mn, n + &two_a], &[a + &c(1, 2)], &half_one_minus(&values[2]), prec)?;
            Some(&b * &h)
        }
        Function::Jacobi => {
            let (a, b, x) = (&values[1], &values[2], &values[3]);
            let value: Option<Complex> = binomial(&(n + a), n).and_then(|k| {
                let h: Complex = hyper_value(&[mn, &(&(n + a) + b) + &one], &[a + &one], &half_one_minus(x), prec)?;
                Some(&k * &h)
            });
            // the quotients of gamma functions at their poles: no value for the polynomial jacobi(7, -7, -12, -7) =
            // 5406720, which its sum gives, as the evaluated function does
            value.or_else(|| jacobi_sum_value(values, prec))
        }
        Function::Hermite => hermite_value(n, &values[1], prec),
        Function::HermiteProb => {
            // hermite_prob(n, x) = 2**(-n/2)*hermite(n, x/sqrt(2))
            let root_two: Complex = crate::core::evalf::complex_sqrt(&c(2, 1), wp);
            let h: Complex = hermite_value(n, &(&values[1] / &root_two), prec)?;
            let scale: Complex = (&(&mn / &c(2, 1)) * &c(2, 1).ln()).exp();
            Some(&scale * &h)
        }
        Function::Laguerre => {
            let x: &Complex = &values[1];
            let (nr, ni) = crate::core::evalf::parts(n);
            let zero: crate::core::evalf::Real = crate::core::evalf::Real::ZERO;
            if ni == zero && nr < zero && nr.clone() == nr.floor() {
                // Kummer's relation, as in the evaluation (a pole of gamma over another)
                let order: Complex = &mn - &one;
                let value: Complex = hyper_value(&[-&order], std::slice::from_ref(&one), &-x, prec)?;
                return Some(&x.exp() * &value);
            }
            hyper_value(&[mn], std::slice::from_ref(&one), x, prec)
        }
        Function::AssocLaguerre if values[1].is_zero() => {
            orthogonal_value(Function::Laguerre, &[n.clone(), values[2].clone()], prec)
        }
        Function::AssocLaguerre => {
            let (a, z) = (&values[1], &values[2]);
            let k: Complex = binomial(&(n + a), n)?;
            let h: Complex = hyper_value(&[mn], &[a + &one], z, prec)?;
            Some(&k * &h)
        }
        _ => None,
    }
}

/// The value of a Jacobi polynomial by the sum of `binomial(n + a, n -
/// k)*binomial(n + b, k)*((x - 1)/2)**k*((x + 1)/2)**(n - k)`, `None` for a
/// degree which is not a nonnegative integer.
fn jacobi_sum_value(values: &[crate::core::evalf::Complex], prec: usize) -> Option<crate::core::evalf::Complex> {
    use crate::core::evalf::{complex_real, parts, real_int, Complex, Real};
    let (re, im) = parts(&values[0]);
    if im != Real::ZERO || re < Real::ZERO || re.clone() != re.floor() {
        return None;
    }
    let degree: i64 = re.to_int().value().try_into().ok()?;
    let wp: usize = prec + 2 * usize::try_from(degree).ok()? + 40;
    let c = |k: i64| -> Complex { complex_real(real_int(&Int::from(k), wp), wp) };
    // the binomial coefficients binomial(top, k), k = 0, ..., degree
    let binomials = |top: &Complex| -> Vec<Complex> {
        let mut row: Vec<Complex> = vec![c(1)];
        for k in 1..=degree {
            let factor: Complex = &(top - &c(k - 1)) / &c(k);
            let next: Complex = &row[(k - 1) as usize] * &factor;
            row.push(next);
        }
        row
    };
    let powers = |base: &Complex| -> Vec<Complex> {
        let mut row: Vec<Complex> = vec![c(1)];
        for k in 1..=degree {
            let next: Complex = &row[(k - 1) as usize] * base;
            row.push(next);
        }
        row
    };
    let first: Vec<Complex> = binomials(&(&c(degree) + &values[1]));
    let second: Vec<Complex> = binomials(&(&c(degree) + &values[2]));
    let below: Vec<Complex> = powers(&(&(&values[3] - &c(1)) / &c(2)));
    let above: Vec<Complex> = powers(&(&(&values[3] + &c(1)) / &c(2)));
    let mut total: Complex = c(0);
    for k in 0..=(degree as usize) {
        let rest: usize = degree as usize - k;
        total = &total + &(&(&first[rest] * &second[k]) * &(&below[k] * &above[rest]));
    }
    Some(total)
}

/// The value of Hermite's function `hermite(n, z)` of any degree (mpmath's
/// `hermite`), by its two Kummer functions (DLMF 12.7.2, 12.4.1 through
/// `H_n(z) = 2**(n/2)*U(-n - 1/2, sqrt(2)*z)`): `2**n*sqrt(pi)*(M(-n/2, 1/2,
/// z**2)/gamma((1 - n)/2) - 2*z*M((1 - n)/2, 3/2, z**2)/gamma(-n/2))`;
/// one of the terms is 0 for an integer degree (a polynomial); `None` where
/// the series is not ported.
fn hermite_value(
    n: &crate::core::evalf::Complex,
    z: &crate::core::evalf::Complex,
    prec: usize,
) -> Option<crate::core::evalf::Complex> {
    use crate::core::evalf::{complex_real, real_rat, Complex, Real};
    use crate::functions::special::gamma_numeric::gamma;
    use crate::functions::special::hyper::hyper_value;
    let wp: usize = prec + 20;
    let c = |p: i64, q: i64| -> Complex { complex_real(real_rat(&crate::numbers::rat(p, q), wp), wp) };
    let square: Complex = z * z;
    let half_n: Complex = n / &c(2, 1);
    let first_top: Complex = -&half_n;
    let second_top: Complex = &c(1, 2) - &half_n;
    let first: Complex = hyper_value(std::slice::from_ref(&first_top), &[c(1, 2)], &square, prec)?;
    let second: Complex = hyper_value(std::slice::from_ref(&second_top), &[c(3, 2)], &square, prec)?;
    // 1/gamma, 0 at the poles of gamma (one of the two terms, for an integer degree)
    let over_gamma = |value: &Complex, top: &Complex| -> Option<Complex> {
        match gamma(top, wp) {
            Some(g) if g.is_zero() => None,
            Some(g) => Some(value / &g),
            None => {
                let (re, im) = crate::core::evalf::parts(top);
                let pole: bool = im == Real::ZERO && re <= Real::ZERO && re.clone() == re.floor();
                pole.then(|| c(0, 1))
            }
        }
    };
    let bracket: Complex = &over_gamma(&first, &second_top)? - &(&(&c(2, 1) * z) * &over_gamma(&second, &first_top)?);
    let root_pi: Complex = crate::core::evalf::complex_sqrt(&complex_real(Real::pi(wp), wp), wp);
    let power: Complex = (n * &c(2, 1).ln()).exp();
    Some(&(&power * &root_pi) * &bracket)
}

/// Whether `e` is one of the errors which the expansions of this module
/// catch (`ValueError`, `NotImplementedError`, `PoleError`); a gap of the
/// port is not one of them.
fn expansion_refused(e: &crate::error::PolyError) -> bool {
    match e {
        crate::error::PolyError::Value(_) | crate::error::PolyError::Pole(_) => true,
        crate::error::PolyError::NotImplemented(m) => !m.starts_with(crate::error::NOT_PORTED_PREFIX),
        _ => false,
    }
}

/// The number of terms `k` with `k*exponent < max(n, 1)` and one more:
/// `-((-max(n, 1)*q)//p) + 1` for `exponent = p/q > 0`.
pub(crate) fn terms_for(n: i64, exponent: &crate::numbers::Rat) -> Option<i64> {
    let p: i64 = i64::try_from(&numer(exponent)).ok()?;
    let q: i64 = i64::try_from(&denom(exponent)).ok()?;
    let top: i64 = n.max(1).checked_mul(q)?;
    Some(-((-top).div_euclid(p)) + 1)
}

/// The expansion to `O(x**n)` of `f(degree, argument)`, a function which is
/// entire in its argument for any degree (Hermite's functions), where the
/// argument has a finite limit `c` at `x = 0` without being meromorphic
/// there (`sqrt(x)`): the Taylor series in `argument - c`, by the
/// derivatives in the argument. `None` in another case (the generic
/// expansion by the derivatives in `x` is right there).
///
/// The generic expansion differentiates in `x`: the derivative of
/// `hermite(m, sqrt(x))` is `m*hermite(m - 1, sqrt(x))/sqrt(x)`, whose
/// value at 0, `zoo*m*hermite(m - 1, 0)`, is not known to be infinite for a
/// symbol `m` and was taken for a coefficient (and so on to the order 129
/// for Gruntz's algorithm: 19 s for the limit of
/// `exp(-s*t)*hermite(m, sqrt(t))/sqrt(t)` at 0, which came out as
/// `oo*(zoo*2**m*m/gamma(1 - m/2) + ...)`) (`_taylor_in_the_argument`).
fn taylor_in_the_argument(
    f: &Basic,
    x: &Basic,
    n: i64,
    logx: Option<&Basic>,
    cdir: &Basic,
) -> PolyResult<Option<Basic>> {
    let Head::Function(class) = f.head() else {
        return Ok(None);
    };
    let (degree, argument) = (&f.args()[0], &f.args()[1]);
    if degree.free_symbols().contains(x) || !argument.free_symbols().contains(x) {
        return Ok(None);
    }
    if crate::core::meromorphic::is_meromorphic(argument, x, &Basic::zero())? == Some(true) {
        return Ok(None);
    }
    let attempt = || -> PolyResult<Option<(Basic, Basic)>> {
        let mut at: Basic = crate::core::subs::subs(argument, x, &Basic::zero())?;
        if matches!(at.head(), Head::NaN) {
            let direction: &str = if is(cdir, Predicate::negative) == Some(true) {
                "-"
            } else {
                "+"
            };
            at = crate::core::limits::limit(argument, x, &Basic::zero(), direction)?;
        }
        if matches!(at.head(), Head::Limit) || at.has(x) || is(&at, Predicate::finite) != Some(true) {
            return Ok(None);
        }
        let (_, exponent) = crate::core::series::leadterm(&sub(argument, &at)?, x, logx, cdir)?;
        Ok(Some((at, exponent)))
    };
    let (at, exponent) = match attempt() {
        Ok(Some(found)) => found,
        Ok(None) => return Ok(None),
        Err(e) if expansion_refused(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(ratio) = exponent.as_rational().filter(|r| **r > crate::numbers::Rat::ZERO) else {
        return Ok(None);
    };
    let Some(terms) = terms_for(n, ratio) else {
        return Ok(None);
    };
    let y: Basic = crate::core::symbol::Dummy::new("y", &[]).0;
    let mut derivative: Basic = orthogonal(*class, &[degree.clone(), y.clone()])?;
    let distance: Basic = sub(argument, &at)?;
    let mut parts: Vec<Basic> = Vec::new();
    let mut factorial: Int = Int::ONE;
    for k in 0..terms {
        if k != 0 {
            derivative = crate::core::function::diff(&derivative, &[(y.clone(), 1)])?;
            factorial *= Int::from(k);
        }
        parts.push(div(
            &mul(&[crate::core::subs::subs(&derivative, &y, &at)?, pow(&distance, &int(k))?])?,
            &Basic::integer(factorial.clone()),
        )?);
    }
    let expanded: Basic = crate::core::series::eval_nseries(&add(&parts)?, x, n, logx, cdir)?;
    Ok(Some(add(&[
        expanded,
        crate::core::order::order_at_zero(&pow(x, &int(n))?, x)?,
    ])?))
}

/// `Hermite._eval_nseries` and `HermiteProb._eval_nseries`: the generic
/// expansion, but the Taylor series in the argument where that is not
/// meromorphic ([`taylor_in_the_argument`]); `None` for the generic one.
pub fn hermite_nseries(f: &Basic, x: &Basic, n: i64, logx: Option<&Basic>, cdir: &Basic) -> PolyResult<Option<Basic>> {
    if !matches!(f.head(), Head::Function(Function::Hermite | Function::HermiteProb)) {
        return Ok(None);
    }
    taylor_in_the_argument(f, x, n, logx, cdir)
}
