//! Port of `sympy_extras/integrals/deltafunctions.py`: antiderivatives of
//! expressions with Dirac delta functions. The integral of
//! `f(x)*DiracDelta(x - a)` is `f(a)*Heaviside(x - a)`; a delta of a
//! polynomial argument is first written by its simple roots, and the
//! derivatives of the delta are integrated by parts. The terms without a
//! delta go to the verified methods of [`crate::integrals::indefinite`].

#![allow(clippy::mutable_key_type)]

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function};
use crate::core::expr::is;
use crate::error::{PolyError, PolyResult};
use crate::numbers::Int;

type R = PolyResult<Basic>;

fn a2(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn s2(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn m2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn d2(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn p2(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn is_delta(e: &Basic) -> bool {
    e.is_function(Function::DiracDelta)
}
fn has_delta(e: &Basic) -> bool {
    e.preorder().iter().any(is_delta)
}
fn dirac_delta(x: &Basic, k: Option<&Basic>) -> R {
    crate::functions::special::delta_functions::dirac_delta(x, k)
}
fn heaviside(x: &Basic) -> R {
    crate::functions::special::delta_functions::heaviside(x, None)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn mul_args(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}
fn is_polynomial_error(e: &PolyError) -> bool {
    matches!(e, PolyError::Polys(..) | PolyError::HeuristicGCDFailed(_))
}

fn is_not_ported(e: &PolyError) -> bool {
    matches!(e, PolyError::NotImplemented(m) if m.starts_with(crate::error::NOT_PORTED_PREFIX))
}

/// `e.as_poly(x)`: `None` when it is not a polynomial in `x`.
pub(crate) fn as_poly(e: &Basic, x: &Basic) -> PolyResult<Option<crate::polys::polytools::Poly>> {
    use crate::error::PolysErrorKind;
    match crate::polys::polytools::Poly::new(e, std::slice::from_ref(x)) {
        Ok(p) => Ok(Some(p)),
        Err(PolyError::Polys(PolysErrorKind::PolynomialError | PolysErrorKind::GeneratorsNeeded, _)) => Ok(None),
        Err(e) => Err(e),
    }
}

fn order(d: &Basic) -> Basic {
    d.args().get(1).cloned().unwrap_or_else(Basic::zero)
}

/// Whether the argument of `d` is linear in `x` (`is_simple`).
pub fn is_simple(d: &Basic, x: &Basic) -> PolyResult<bool> {
    Ok(match as_poly(&d.args()[0], x)? {
        Some(p) => p.degree(0)? == 1,
        None => false,
    })
}

/// The roots of `poly` when they are all found, simple and real (or of
/// unknown reality, with parameters), else `None`. The roots in radicals
/// first; where they are not all found or their reality is not known, the
/// isolated real ones of a polynomial over the rationals (SymPy goes on with
/// the roots it has: `DiracDelta((x - 1)*(x**5 - x - 1))` lost the real root of
/// the quintic) (`simple_real_roots`).
pub fn simple_real_roots(poly: &crate::polys::polytools::Poly, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let degree: i64 = poly.degree(0)?;
    let expr: Basic = poly.as_expr()?;
    let pairs: Vec<(Basic, usize)> =
        match crate::polys::polyroots::roots(&expr, std::slice::from_ref(x), true, true, None) {
            Ok(found) => found.iter().map(|(r, m)| (r.clone(), *m)).collect(),
            Err(e) if is_not_ported(&e) => return Err(e),
            Err(e)
                if is_polynomial_error(&e)
                    || matches!(
                        e,
                        PolyError::Value(_) | PolyError::Type(_) | PolyError::Index(_) | PolyError::NotImplemented(_)
                    ) =>
            {
                Vec::new()
            }
            Err(e) => return Err(e),
        };
    let known: bool = pairs.iter().map(|(_, m)| *m as i64).sum::<i64>() == degree;
    if known
        && pairs
            .iter()
            .any(|(r, m)| is(r, Predicate::real) == Some(false) || *m != 1)
    {
        return Ok(None);
    }
    if known
        && pairs
            .iter()
            .all(|(r, _)| is(r, Predicate::real) == Some(true) || !r.free_symbols().is_empty())
    {
        return Ok(Some(pairs.into_iter().map(|(r, _)| r).collect()));
    }
    if poly
        .all_coeffs()?
        .iter()
        .any(|c| is(c, Predicate::rational) != Some(true))
    {
        return Ok(None);
    }
    // (increasing: equal roots are neighbours)
    let isolated: Vec<Basic> = crate::polys::complexrootof::real_roots(&expr, Some(x), true)?;
    if isolated.windows(2).any(|pair| pair[0] == pair[1]) {
        return Ok(None);
    }
    Ok(Some(isolated))
}

/// `d` written by the simple real roots of its argument,
/// `sum(DiracDelta(x - r)/|g'(r)|)`; `d` itself when its argument has no
/// `x`, a complex or multiple root, or `d` is a derivative
/// (`expand_diracdelta`).
pub fn expand_diracdelta(d: &Basic, x: &Basic) -> R {
    let g: &Basic = &d.args()[0];
    if !g.has(x) || order(d) != Basic::zero() {
        return Ok(d.clone());
    }
    let Some(poly) = as_poly(g, x)? else {
        return Ok(d.clone());
    };
    let simple: Vec<Basic> = simple_real_roots(&poly, x)?.unwrap_or_default();
    if simple.is_empty() {
        return Ok(d.clone());
    }
    let derivative: Basic =
        crate::functions::elementary::complexes::abs_(&crate::core::function::diff(g, &[(x.clone(), 1)])?)?;
    let mut result: Basic = Basic::zero();
    for r in &simple {
        let term: Basic = d2(
            &dirac_delta(&s2(x, r)?, None)?,
            &crate::core::subs::subs(&derivative, x, r)?,
        )?;
        result = a2(&result, &term)?;
    }
    Ok(result)
}

/// The factors of the product `node` with a simple delta in front:
/// `(delta, rest)`; `(None, expanded)` when there is no simple delta but
/// the deltas could be expanded, `(None, None)` when nothing changes
/// (`change_mul`).
pub fn change_mul(node: &Basic, x: &Basic) -> PolyResult<(Option<Basic>, Option<Basic>)> {
    let mut new_args: Vec<Basic> = Vec::new();
    let mut dirac: Option<Basic> = None;
    let mut sorted_args: Vec<Basic> = mul_args(node);
    sorted_args.sort_by_cached_key(crate::core::sorting::sort_key);
    for arg in &sorted_args {
        let factor: Basic = if arg.is_pow() && is_delta(&arg.args()[0]) {
            new_args.push(p2(&arg.args()[0], &s2(&arg.args()[1], &Basic::one())?)?);
            arg.args()[0].clone()
        } else {
            arg.clone()
        };
        if dirac.is_none() && is_delta(&factor) && is_simple(&factor, x)? {
            dirac = Some(factor);
        } else {
            new_args.push(factor);
        }
    }
    let Some(dirac) = dirac else {
        let mut expanded_args: Vec<Basic> = Vec::new();
        for arg in &sorted_args {
            if is_delta(arg) {
                expanded_args.push(expand_diracdelta(arg, x)?);
            } else if arg.is_pow() && is_delta(&arg.args()[0]) {
                expanded_args.push(p2(&expand_diracdelta(&arg.args()[0], x)?, &arg.args()[1])?);
            } else {
                expanded_args.push(arg.clone());
            }
        }
        if expanded_args != sorted_args {
            return Ok((None, Some(expand(&crate::core::mul::mul(&expanded_args)?)?)));
        }
        return Ok((None, None));
    };
    Ok((Some(dirac), Some(crate::core::mul::mul(&new_args)?)))
}

/// An antiderivative of `g`: its terms with a delta by [`deltaintegrate`],
/// the others by the verified methods (`_integrate`).
fn integrate(g: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let mut parts: Vec<Basic> = Vec::new();
    for term in crate::core::expr::terms_of(g) {
        let (coeff, rest) = crate::core::expr::as_independent(&term, x, false)?;
        if !rest.has(x) {
            parts.push(m2(&term, x)?);
            continue;
        }
        let found: Option<Basic> = if has_delta(&rest) {
            deltaintegrate(&rest, x)?
        } else {
            crate::integrals::indefinite::verified_antiderivative(&rest, x, &[], None)?.map(|v| v.0)
        };
        let Some(found) = found else {
            return Ok(None);
        };
        parts.push(m2(&coeff, &found)?);
    }
    Ok(Some(crate::core::add::add(&parts)?))
}

fn solve_linear(e: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    let Some(p) = as_poly(e, x)? else {
        return Ok(None);
    };
    if p.degree(0)? != 1 {
        return Ok(None);
    }
    let c: Vec<Basic> = p.all_coeffs()?;
    Ok(Some(d2(&crate::core::mul::neg(&c[1])?, &c[0])?))
}

/// An antiderivative of `f`, which has delta functions; `None` when `f`
/// has no delta or a delta which cannot be simplified (`deltaintegrate`).
pub fn deltaintegrate(f: &Basic, x: &Basic) -> PolyResult<Option<Basic>> {
    if !has_delta(f) {
        return Ok(None);
    }
    if is_delta(f) {
        let h: Basic = expand_diracdelta(f, x)?;
        if h == *f {
            if is_simple(f, x)? {
                if order(f) == Basic::zero() {
                    return Ok(Some(heaviside(&f.args()[0])?));
                }
                let Some(p) = as_poly(&f.args()[0], x)? else {
                    return Ok(None);
                };
                let lower: Basic = s2(&order(f), &Basic::one())?;
                return Ok(Some(d2(&dirac_delta(&f.args()[0], Some(&lower))?, &p.LC()?)?));
            }
            return Ok(None);
        }
        return integrate(&h, x);
    }
    if f.is_mul() || f.is_pow() {
        let g: Basic = expand(f)?;
        if *f != g {
            return integrate(&g, x);
        }
        let (deltaterm, rest_mult) = change_mul(f, x)?;
        let Some(mut deltaterm) = deltaterm else {
            if let Some(r) = rest_mult {
                return integrate(&r, x);
            }
            return Ok(None);
        };
        let mut rest: Basic = rest_mult.unwrap_or_else(Basic::one);
        let expanded: Basic = expand_diracdelta(&deltaterm, x)?;
        if expanded.is_mul() {
            // factors taken out by the expansion
            let (inner, rest_2) = change_mul(&expanded, x)?;
            let (Some(inner), Some(rest_2)) = (inner, rest_2) else {
                return Ok(None);
            };
            deltaterm = inner;
            rest = m2(&rest, &rest_2)?;
        } else if is_delta(&expanded) {
            deltaterm = expanded;
        } else {
            return Ok(None);
        }
        let Some(point) = solve_linear(&deltaterm.args()[0], x)? else {
            return Ok(None);
        };
        let ord: Basic = order(&deltaterm);
        let Some(q) = ord.as_rational().filter(|q| q.is_int()) else {
            return Ok(None);
        };
        let Ok(n) = i64::try_from(crate::numbers::numer(q)) else {
            return Ok(None);
        };
        let moved: Basic = s2(x, &point)?;
        if n == 0 {
            return Ok(Some(m2(
                &crate::core::subs::subs(&rest, x, &point)?,
                &heaviside(&moved)?,
            )?));
        }
        // rest*DiracDelta(x - p, n) is the sum over j of (-1)**j*binomial(n, j)*rest^(j)(p)*DiracDelta(x - p, n - j)
        // (SymPy keeps the term of the largest j which is not 0, without the binomial, and takes DiracDelta(c*x + d,
        // n) for DiracDelta(x + d/c, n): x*DiracDelta(2*x - 1, 1) gave -Heaviside(x - 1/2), not that over 4)
        let slope: Basic = crate::core::function::derivative(&deltaterm.args()[0], x)?;
        let mut parts: Vec<Basic> = Vec::new();
        let mut derivative: Basic = rest;
        let mut binomial: Int = Int::ONE;
        for j in 0..=n {
            crate::timeout::check()?;
            if j > 0 {
                derivative = crate::core::function::derivative(&derivative, x)?;
                // (-1)**j*binomial(n, j) from the one of j - 1
                binomial = -(binomial * Int::from(n - j + 1) / Int::from(j));
            }
            let coefficient: Basic = m2(
                &Basic::integer(binomial.clone()),
                &crate::core::subs::subs(&derivative, x, &point)?,
            )?;
            if is(&coefficient, Predicate::zero) == Some(true) {
                continue;
            }
            let kernel: Basic = if j == n {
                heaviside(&moved)?
            } else {
                dirac_delta(&moved, Some(&Basic::int(n - 1 - j)))?
            };
            parts.push(m2(&coefficient, &kernel)?);
        }
        let scale: Basic = m2(
            &p2(&slope, &Basic::int(n))?,
            &crate::functions::elementary::complexes::abs_(&slope)?,
        )?;
        return Ok(Some(d2(&crate::core::add::add(&parts)?, &scale)?));
    }
    Ok(None)
}
