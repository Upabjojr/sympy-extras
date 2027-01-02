//! Port of `sympy_extras/series/discreteasymptotic.py`: asymptotic expansions
//! of sequences as `n` tends to infinity, [`discrete_asymptotic`].
//!
//! One entry for the expansions of the sequences given by
//!
//! * an indefinite sum `Sum(f(k), (k, a, u(n)))` with a summand free of `n`:
//!   the Euler–Maclaurin formula with its constant
//!   ([`crate::series::eulermaclaurin::sum_expansion`]); for a hypergeometric
//!   summand growing geometrically or faster, the expansion of the last terms,
//!   which dominate (`Sum(2**k/k, (k, 1, n))` is `2**n/n*(2 + 2/n + 6/n**2 +
//!   ...)`);
//! * a product `Product(f(k), (k, a, u(n)))` of positive factors: the expansion
//!   of the sum of their logarithms
//!   ([`crate::series::eulermaclaurin::product_expansion`]);
//! * a product of gamma functions, factorials, binomials and powers (a
//!   hypergeometric term): Stirling's series
//!   ([`crate::series::stirling::stirling_series`]);
//! * a recurrence with constant coefficients ([`HolonomicSequence`]): the
//!   rational generating function `P(x)/Q(x)`, whose coefficients are given
//!   exactly by its poles
//!   ([`crate::series::singularityanalysis::coefficient_asymptotic`]); a
//!   recurrence whose generating function satisfies a differential equation of
//!   order one, regular at 0, with rational residues: the generating function is
//!   a product of rational powers of polynomials, analysed in the same way (the
//!   central Delannoy numbers, `1/sqrt(1 - 6*x + x**2)`). Other recurrences are
//!   not taken: their leading behaviour, without the constant, is
//!   [`HolonomicSequence::asymptotic_estimate`].

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Head};
use crate::core::expr::{as_numer_denom, is_integer_class, polynomial_like, PolynomialKind};
use crate::core::mul::{div, mul};
use crate::core::order;
use crate::core::power::pow;
use crate::core::subs::subs;
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::functions::combinatorial::exact::factorial;
use crate::functions::special::zeta_functions::bernoulli_polynomial;
use crate::numbers::{abs, numer, rat, rat_from_int, Int, Rat};
use crate::polys::densearith::{dup_mul, dup_rem};
use crate::polys::domains::QQ;
use crate::polys::euclidtools::dup_invert;
use crate::series::singularityanalysis::coefficient_asymptotic;
use crate::solvers::holonomic_sequences::HolonomicSequence;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The order of the expansions when none is asked (the default of the Python).
const DEFAULT_ORDER: i64 = 3;

/// A sequence: an expression in `n`, or a recurrence with its first values
/// (`Union[ExprLike, HolonomicSequence]`).
pub enum Sequence<'a> {
    Expression(&'a Basic),
    Holonomic(&'a HolonomicSequence),
}

/// The asymptotic expansion of the sequence as `n` tends to infinity (see the
/// module for the forms handled), to a remainder `O(n**(-order))` (relative to
/// the growth for a product), the contributions of the poles exactly for a
/// recurrence with constant coefficients; `None` for another form
/// (`discrete_asymptotic`).
pub fn discrete_asymptotic(sequence: &Sequence, n: &Basic, order: i64) -> OptR {
    use crate::series::eulermaclaurin::{product_expansion, sum_expansion};
    let e: &Basic = match sequence {
        Sequence::Holonomic(s) if s.coefficients.iter().all(|p| p.len() <= 1) => return constant_coefficients(s, n),
        Sequence::Holonomic(s) => return first_order_generating_function(s, n, order),
        Sequence::Expression(e) => e,
    };
    if matches!(e.head(), Head::Sum | Head::Product) {
        let limits = crate::concrete::expr_with_limits::limits(e);
        if let [(k, lower, upper)] = limits.as_slice() {
            let function: &Basic = &e.args()[0];
            if function.has(n) || lower.has(n) || !is_integer_class(lower) || !upper.has(n) {
                return Ok(None);
            }
            if matches!(e.head(), Head::Sum) {
                if let Some(found) = sum_expansion(function, k, lower, upper, order, None)? {
                    return found.as_expr().map(Some);
                }
                return last_terms(function, k, upper, order);
            }
            if !upper.is_symbol() {
                return Ok(None);
            }
            return product_expansion(function, k, lower, upper, order)?
                .map(|expansion| expansion.as_expr())
                .transpose();
        }
    }
    if crate::series::stirling::has_gamma_functions(e) {
        let written: Basic =
            crate::core::rewriting::rewrite(e, &[], "gamma", &crate::core::rewriting::RewriteHints::default())?;
        return crate::series::stirling::stirling_series(&written, n, order);
    }
    Ok(None)
}

/// The rational coefficients of a polynomial in `x`, the constant first; `None`
/// for another expression (`_polynomial_coefficients`).
fn polynomial_coefficients(e: &Basic, x: &Basic) -> PolyResult<Option<Vec<Rat>>> {
    let symbols: &[Basic] = std::slice::from_ref(x);
    if polynomial_like(e, symbols, PolynomialKind::Polynomial) != Some(true) || e.free_symbols().iter().any(|s| s != x)
    {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = crate::polys::polytools::Poly::new(e, symbols)?.all_coeffs()?;
    Ok(coefficients
        .iter()
        .rev()
        .map(|c| c.as_rational().filter(|_| c.is_rational_class()).cloned())
        .collect())
}

/// The Stirling numbers of the second kind `S(p, m)`, `m = 0..p`
/// (`_stirling2`).
fn stirling2(p: usize) -> Vec<Int> {
    let mut row: Vec<Int> = vec![Int::ONE];
    for q in 1..=p {
        let mut next: Vec<Int> = vec![Int::ZERO];
        for m in 1..=q {
            let above: Int = row.get(m).map_or(Int::ZERO, |value| Int::from(m) * value);
            next.push(above + &row[m - 1]);
        }
        row = next;
    }
    row
}

/// `sum(j**p*x**j, j >= 0)` for `|x| < 1`: `sum(S(p, m)*m!*x**m/(1 - x)**(m +
/// 1))` (`_power_sum`).
fn power_sum(p: usize, x: &Rat) -> PolyResult<Rat> {
    let rest: Rat = Rat::ONE - x;
    let mut total: Rat = Rat::ZERO;
    for (m, s) in stirling2(p).iter().enumerate() {
        let number: Rat = rat_from_int(&(s * factorial(m as u64)?));
        total += number * x.pow(m as isize) / rest.pow(m as isize + 1);
    }
    Ok(total)
}

/// The coefficient of `w**m` in a sum of powers of `w` (`Expr.coeff(w, m)`).
fn coefficient(e: &Basic, w: &Basic, m: i64) -> R {
    if m == 0 {
        if e == w {
            return Ok(Basic::zero());
        }
        return Ok(crate::core::expr::as_independent(e, w, true)?.0);
    }
    crate::core::expr::coeff(e, &pow(w, &Basic::int(m))?)
}

/// `e.series(w, 0, order).removeO()`.
fn truncated_series(e: &Basic, w: &Basic, order: i64) -> R {
    let found: Basic = crate::core::series::series(e, Some(w), &Basic::zero(), order, "+", None, &Basic::one())?;
    order::remove_o(&found)
}

/// `sum(c_m*point**m)`, the constant first.
fn polynomial_at(coefficients: &[Rat], point: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (m, c) in coefficients.iter().enumerate() {
        terms.push(mul(&[
            Basic::from_rational(c.clone()),
            pow(point, &Basic::int(m as i64))?,
        ])?);
    }
    add(&terms)
}

/// `Sum(t(k), (k, a, N))` for a hypergeometric term whose ratio `r(k) =
/// t(k)/t(k - 1)` (a rational function) tends to `rho`, `|rho| > 1`, or grows
/// like `k**d`: the last terms dominate, `S = t(N)*sum(t(N - j)/t(N), j >= 0)`,
/// and `t(N - j)/t(N) = prod(1/r(N - i), i < j)`. With `rho`, `log(rho/r(N -
/// i))` is a series in `1/N` whose coefficients are polynomials in `i`; summed
/// over `i < j` (Faulhaber) and exponentiated, `t(N - j)/t(N) =
/// rho**(-j)*sum(R_m(j)/N**m)` with polynomials `R_m`, and
/// `sum(j**p*rho**(-j))` is a rational number (Stirling numbers of the second
/// kind); the terms with `j` comparable to `N` are exponentially smaller ([FS]
/// appendix B, [deBruijn] chapter 3). With a growing ratio only the first
/// `order/d` terms count. `None` for another summand (`_last_terms`).
///
/// References: [FS] P. Flajolet, R. Sedgewick, Analytic Combinatorics,
/// Cambridge University Press, 2009. [deBruijn] N. G. de Bruijn, Asymptotic
/// Methods in Analysis, North-Holland, 1958.
fn last_terms(t: &Basic, k: &Basic, upper: &Basic, order: i64) -> OptR {
    use crate::functions::elementary::exponential::{exp, log};
    if !upper.is_symbol() {
        return Ok(None);
    }
    let Some(ratio) = crate::concrete::gosper::hypersimp(t, k)? else {
        return Ok(None);
    };
    let (numerator, denominator) = as_numer_denom(&subs(&ratio, k, &sub(k, &Basic::one())?)?)?;
    let (Some(p), Some(q)) = (
        polynomial_coefficients(&numerator, k)?,
        polynomial_coefficients(&denominator, k)?,
    ) else {
        return Ok(None);
    };
    let (Some(p_lead), Some(q_lead)) = (p.last(), q.last()) else {
        return Ok(None);
    };
    let d: i64 = p.len() as i64 - q.len() as i64;
    let w: Basic = Dummy::new("w", &[(Predicate::positive, true)]).0;
    let i: Basic = Dummy::new("i", &[]).0;
    let j: Basic = Dummy::new("j", &[]).0;
    let point: Basic = sub(&div(&Basic::one(), &w)?, &i)?;
    let inverse: Basic = div(&polynomial_at(&q, &point)?, &polynomial_at(&p, &point)?)?;
    let mut corrections: Vec<Basic> = Vec::new();
    if d == 0 {
        let rho: Rat = p_lead / q_lead;
        if rat_from_int(&abs(&numer(&rho))) <= rat_from_int(&crate::numbers::denom(&rho)) {
            return Ok(None);
        }
        let scaled: Basic = mul(&[Basic::from_rational(rho.clone()), inverse])?;
        let logarithm: Basic = truncated_series(&log(&scaled)?, &w, order)?;
        let mut summed: Vec<Basic> = Vec::new();
        for m in 1..order {
            let Some(c) = polynomial_coefficients(&coefficient(&logarithm, &w, m)?, &i)? else {
                return Ok(None);
            };
            // sum(i**e, 0 <= i < j) = (B_{e+1}(j) - B_{e+1}(0))/(e + 1)
            let mut terms: Vec<Basic> = Vec::new();
            for (e, a) in c.iter().enumerate() {
                let degree: i64 = e as i64 + 1;
                let difference: Basic = sub(
                    &bernoulli_polynomial(degree, &j)?,
                    &bernoulli_polynomial(degree, &Basic::zero())?,
                )?;
                terms.push(mul(&[Basic::from_rational(a / rat(degree, 1)), difference])?);
            }
            summed.push(mul(&[pow(&w, &Basic::int(m))?, add(&terms)?])?);
        }
        let exponential: Basic = if summed.is_empty() {
            Basic::one()
        } else {
            truncated_series(&exp(&add(&summed)?)?, &w, order)?
        };
        let x: Rat = Rat::ONE / rho;
        for m in 0..order {
            let c: Option<Vec<Rat>> = if m == 0 {
                Some(vec![Rat::ONE])
            } else {
                polynomial_coefficients(&coefficient(&exponential, &w, m)?, &j)?
            };
            let Some(c) = c else {
                return Ok(None);
            };
            let mut total: Rat = Rat::ZERO;
            for (e, a) in c.iter().enumerate() {
                total += a * power_sum(e, &x)?;
            }
            corrections.push(div(&Basic::from_rational(total), &pow(upper, &Basic::int(m))?)?);
        }
    } else if d > 0 {
        let mut total: Vec<Basic> = Vec::new();
        // ceil(order/d) + 1 terms
        let most: i64 = -((-order).div_euclid(d)) + 1;
        for count in 0..most {
            let mut factors: Vec<Basic> = Vec::new();
            for shift in 0..count {
                factors.push(subs(&inverse, &i, &Basic::int(shift))?);
            }
            total.push(mul(&factors)?);
        }
        let series: Basic = truncated_series(&add(&total)?, &w, order)?;
        let reciprocal: Basic = div(&Basic::one(), upper)?;
        for m in 0..order {
            let c: Basic = subs(&coefficient(&series, &w, m)?, &w, &reciprocal)?;
            corrections.push(div(&c, &pow(upper, &Basic::int(m))?)?);
        }
    } else {
        return Ok(None);
    }
    corrections.push(order::node(
        &pow(upper, &Basic::int(-order))?,
        &[(upper.clone(), Basic::oo())],
    ));
    Ok(Some(mul(&[subs(t, k, upper)?, add(&corrections)?])?))
}

/// A sequence whose generating function satisfies `q1*f' + q0*f = 0` with
/// `q1(0) != 0` (then the series solution is unique) and `-q0/q1` the
/// logarithmic derivative `sum(c*p'/p)` of a product of powers of the
/// irreducible factors `p` of `q1` with rational `c` (the residues, constant on
/// each factor, of a fraction with simple poles): `f =
/// a(0)*prod((p(x)/p(0))**c)`, whose coefficients are given by singularity
/// analysis (`1/sqrt(1 - 6*x + x**2)` for the central Delannoy numbers)
/// (`_first_order_generating_function`).
fn first_order_generating_function(sequence: &HolonomicSequence, n: &Basic, order: i64) -> OptR {
    let equation = sequence.generating_function(true)?;
    if equation.order() != 1 {
        return Ok(None);
    }
    let (q0, q1): (&Vec<Rat>, &Vec<Rat>) = (&equation.coefficients[0], &equation.coefficients[1]);
    if q1.last().map_or(true, |c| c.is_zero()) || q0.len() >= q1.len() {
        return Ok(None);
    }
    let factors = crate::polys::factortools::dup_qq_factor(q1, &QQ)?.1;
    if factors.iter().any(|(_, multiplicity)| *multiplicity != 1) {
        return Ok(None);
    }
    let numerator: Vec<Rat> = q0.iter().map(|a| -a.clone()).collect();
    let derivative: Vec<Rat> = crate::polys::densetools::dup_diff(q1, 1, &QQ);
    let x: Basic = Dummy::new("x", &[]).0;
    let mut result: Vec<Basic> = vec![Basic::from_rational(sequence.term(0))];
    for (p, _) in &factors {
        let Some(constant) = p.last().filter(|_| p.len() >= 2) else {
            continue;
        };
        // the residue at the roots of p: numerator/q1' modulo p, which must be a rational constant
        let inverse: Vec<Rat> = dup_invert(&dup_rem(&derivative, p, &QQ)?, p, &QQ)?;
        let residue: Vec<Rat> = dup_rem(&dup_mul(&dup_rem(&numerator, p, &QQ)?, &inverse, &QQ), p, &QQ)?;
        if residue.len() > 1 {
            return Ok(None);
        }
        let c: Rat = residue.first().cloned().unwrap_or(Rat::ZERO);
        let ascending: Vec<Rat> = p.iter().rev().cloned().collect();
        let base: Basic = div(&polynomial_at(&ascending, &x)?, &Basic::from_rational(constant.clone()))?;
        result.push(pow(&base, &Basic::from_rational(c))?);
    }
    coefficient_asymptotic(&mul(&result)?, &x, n, order)
}

/// `sum(c_i*a(n + i)) = 0` (`n >= start`): the generating function is
/// `P(x)/Q(x)`, `Q = sum(c_i*x**(r - i))` and `P` the terms of `A(x)*Q(x)` of
/// degree below `r + start` (`_constant_coefficients`).
fn constant_coefficients(sequence: &HolonomicSequence, n: &Basic) -> OptR {
    if sequence.coefficients.iter().any(|p| p.len() > 1) {
        return Ok(None);
    }
    let size: i64 = sequence.order() as i64 + sequence.start;
    let terms: Vec<Rat> = sequence.terms(size);
    let x: Basic = Dummy::new("x", &[]).0;
    // q[j]: the coefficient of x**j
    let q: Vec<Rat> = sequence
        .coefficients
        .iter()
        .rev()
        .map(|p| p.first().cloned().unwrap_or(Rat::ZERO))
        .collect();
    let mut p: Vec<Rat> = Vec::new();
    for j in 0..terms.len() {
        let mut total: Rat = Rat::ZERO;
        for (m, a) in terms.iter().enumerate().take(j + 1) {
            if let Some(c) = q.get(j - m) {
                total += a * c;
            }
        }
        p.push(total);
    }
    let generating: Basic = div(&polynomial_at(&p, &x)?, &polynomial_at(&q, &x)?)?;
    coefficient_asymptotic(&generating, &x, n, DEFAULT_ORDER)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stirling_numbers() {
        let expected: Vec<Int> = [0, 1, 7, 6, 1].iter().map(|v| Int::from(*v)).collect();
        assert_eq!(stirling2(4), expected);
        assert_eq!(stirling2(0), vec![Int::ONE]);
    }

    /// `sum(j**2/2**j) = 6`, `sum(1/2**j) = 2`.
    #[test]
    fn power_sums() {
        assert_eq!(power_sum(2, &rat(1, 2)).unwrap(), rat(6, 1));
        assert_eq!(power_sum(0, &rat(1, 2)).unwrap(), rat(2, 1));
    }
}
