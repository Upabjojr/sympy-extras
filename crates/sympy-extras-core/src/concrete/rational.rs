//! Port of `sympy_extras/concrete/rational.py`: Abramov's decomposition of
//! a rational function `f = g(k + 1) - g(k) + h` with `h` of minimal
//! denominator (the shift classes of the irreducible factors of the
//! denominator), and the definite sums of rational functions: the
//! rational part in closed form, the remainder summed by the summation of
//! the core (polygamma functions) or left as a `Sum`.
//!
//! With `sign = -1` the decomposition is the one of the alternating summand
//! `(-1)^k f`: `f = -g(k + 1) - g(k) + h`, the class moved with the factor
//! `(-1)^j` and the polynomial part solved coefficient by coefficient.
//!
//! [`polygamma_sum`], a method of `Sum.doit` ([`super::sum_methods`]), sums
//! the remainder over the poles `r` of its full partial fraction
//! decomposition [Bronstein], whose roots it writes in radicals: `sum_{k >=
//! a} 1/(k - r)` is `-psi(a - r)` regularised, the higher orders
//! `psi^{(m-1)}` and, for the alternating sums, `(psi((z + 1)/2) -
//! psi(z/2))/2` at `z = a - r` [DLMF] 5.15, 25.11. Two poles whose sum is an
//! integer are reflected, `psi(1 - z) - psi(z) = pi cot(pi z)` [DLMF] 5.5.4
//! and its derivatives 5.15.6 (`pi csc(pi z)` for the alternating sums),
//! after a shift of the argument by `psi(z + 1) = psi(z) + 1/z`; the sums
//! over all the integers are the sums of `pi cot(pi z)` at the poles, as in
//! the residue method [Residues].
//!
//! [Bronstein] M. Bronstein, B. Salvy, Full partial fraction decomposition
//! of rational functions, ISSAC '93; [DLMF] NIST Digital Library of
//! Mathematical Functions, chapters 5 and 25; [Residues] D. S. Mitrinović,
//! J. D. Kečkić, The Cauchy Method of Residues, Reidel, 1984.

#![allow(clippy::mutable_key_type)]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::concrete::karr::SumPoint;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::evalf::{Complex, Real};
use crate::core::expr::{as_independent, as_numer_denom, factors_of, is, terms_of};
use crate::error::{PolyError, PolyResult, NOT_PORTED_PREFIX};
use crate::numbers::Int;
use crate::polys::polytools::Poly;

type R = PolyResult<Basic>;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sub(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_method(e)
}
fn integer_of(e: &Basic) -> Option<i64> {
    let r = e.as_rational()?;
    if !r.is_int() {
        return None;
    }
    i64::try_from(&crate::numbers::numer(r)).ok()
}
fn poly(e: &Basic, k: &Basic) -> PolyResult<Poly> {
    Poly::new(e, std::slice::from_ref(k))
}
fn shifted(e: &Basic, k: &Basic, by: i64) -> R {
    subs(e, k, &add(&[k.clone(), int(by)])?)
}

/// `f = g(k + 1) - g(k) + h` with `h` of minimal denominator, immutable;
/// `f = -g(k + 1) - g(k) + h` for the alternating sums
/// ([`abramov_decomposition`] with `sign = -1`) (`RationalDecomposition`).
#[derive(Clone, Debug, PartialEq)]
pub struct RationalDecomposition {
    pub g: Basic,
    pub h: Basic,
}

impl RationalDecomposition {
    /// Whether `f` has a rational sum (`summable`).
    pub fn summable(&self) -> bool {
        self.h == Basic::zero()
    }
}

/// `j` with `q2(k) == q1(k + j)` for monic polynomials of the same degree
/// (`_shift`).
fn shift_of(q1: &Poly, q2: &Poly, k: &Basic) -> PolyResult<Option<i64>> {
    let d: i64 = q1.degree(0)?;
    if d != q2.degree(0)? || d == 0 {
        return Ok(None);
    }
    let (c1, c2) = (q1.all_coeffs()?[1].clone(), q2.all_coeffs()?[1].clone());
    // the coefficient of k**(d-1) of q1(k + j) is c1 + d*j
    let j: Basic = cancel(&mul(&[sub(&c2, &c1)?, pow(&int(d), &int(-1))?])?)?;
    let Some(j) = integer_of(&j) else {
        return Ok(None);
    };
    if expand(&sub(&shifted(&q1.as_expr()?, k, j)?, &q2.as_expr()?)?)? == Basic::zero() {
        return Ok(Some(j));
    }
    Ok(None)
}

fn not_rational(e: &Basic, k: &Basic) -> PolyError {
    PolyError::Value(format!("{} is not a rational function of {}", e, k))
}

/// The polynomial `g` with `-g(k + 1) - g(k) = p(k)`: its coefficients from
/// the top, `g_m = -(p_m + sum_{l > m} binomial(l, m)*g_l)/2` (the operator
/// is invertible on the polynomials of each degree)
/// (`_alternating_antidifference`).
fn alternating_antidifference(p: &Poly, k: &Basic) -> R {
    // the constant first
    let mut coefficients: Vec<Basic> = p.all_coeffs()?;
    coefficients.reverse();
    let mut g: Vec<Basic> = vec![Basic::zero(); coefficients.len()];
    for m in (0..coefficients.len()).rev() {
        let mut total: Basic = coefficients[m].clone();
        for (l, higher) in g.iter().enumerate().skip(m + 1) {
            let choose: Basic = crate::functions::combinatorial::factorials::binomial(&int(l as i64), &int(m as i64))?;
            total = add(&[total, mul(&[choose, higher.clone()])?])?;
        }
        g[m] = cancel(&mul(&[int(-1), total, Basic::half()])?)?;
    }
    let terms: Vec<Basic> = g
        .iter()
        .enumerate()
        .map(|(m, c)| mul(&[c.clone(), pow(k, &int(m as i64))?]))
        .collect::<PolyResult<_>>()?;
    add(&terms)
}

/// `sign**n` for a sign 1 or -1.
fn sign_power(sign: i64, n: i64) -> i64 {
    if sign == -1 && n % 2 != 0 {
        -1
    } else {
        1
    }
}

/// Abramov's decomposition of a rational function of `k`
/// (`abramov_decomposition`).
///
/// With `sign = -1` the decomposition of the alternating summand `(-1)**k*f`:
/// `f = -g(k + 1) - g(k) + h`, so that `(-1)**k*f` is the difference of
/// `(-1)**k*g` plus `(-1)**k*h`; a term `c(k)/q(k + j)**m` moves to
/// `(-1)**j*c(k - j)/q(k)**m`. In both cases `sum_{k=a}^{b} sign**k*f =
/// sign**(b + 1)*g(b + 1) - sign**a*g(a) + sum_{k=a}^{b} sign**k*h`.
pub fn abramov_decomposition(f: &Basic, k: &Basic, sign: i64) -> PolyResult<RationalDecomposition> {
    if sign != 1 && sign != -1 {
        return Err(PolyError::Value(format!("the sign is 1 or -1, not {}", sign)));
    }
    let expression: Basic = cancel(f)?;
    if crate::core::expr::polynomial_like(
        &expression,
        std::slice::from_ref(k),
        crate::core::expr::PolynomialKind::Rational,
    ) != Some(true)
    {
        return Err(not_rational(&expression, k));
    }
    let (numerator, denominator) = crate::core::expr::as_numer_denom(&expression)?;
    let (num, den) = match (poly(&numerator, k), poly(&denominator, k)) {
        (Ok(n), Ok(d)) => (n, d),
        (Err(PolyError::Polys(..)), _) | (_, Err(PolyError::Polys(..))) => return Err(not_rational(&expression, k)),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let (quotient, remainder) = num.div(&den)?;
    let mut g: Basic = Basic::zero();
    // the polynomial part: sum_{i=0}^{k-1} quotient(i), or the polynomial g
    // with -g(k + 1) - g(k) = quotient(k) for the alternating sums
    if !quotient.is_zero() && sign == -1 {
        g = alternating_antidifference(&quotient, k)?;
    } else if !quotient.is_zero() {
        let i: Basic = crate::core::symbol::Dummy::new("i", &[(Predicate::integer, true)]).0;
        let summand: Basic = subs(&quotient.as_expr()?, k, &i)?;
        let summed: Basic =
            crate::concrete::summations::summation(&summand, &(i, Basic::zero(), add(&[k.clone(), int(-1)])?))?;
        if matches!(summed.head(), Head::Sum) {
            return Err(PolyError::Value("the polynomial part could not be summed".to_string()));
        }
        g = add(&[g, summed])?;
    }
    if remainder.is_zero() {
        return Ok(RationalDecomposition {
            g: cancel(&g)?,
            h: Basic::zero(),
        });
    }
    // the shift classes of the irreducible factors of the denominator
    let (_, factors) = crate::polys::polytools::factor_list(&den.as_expr()?, std::slice::from_ref(k))?;
    let mut classes: Vec<Vec<(Poly, i64)>> = Vec::new();
    for (factor, _) in factors {
        let factor_poly: Poly = poly(&factor, k)?.monic()?;
        let mut placed: bool = false;
        for group in classes.iter_mut() {
            if let Some(j) = shift_of(&group[0].0, &factor_poly, k)? {
                group.push((factor_poly.clone(), j));
                placed = true;
                break;
            }
        }
        if !placed {
            classes.push(vec![(factor_poly, 0)]);
        }
    }
    // partial fractions of the proper part
    let proper: Basic = mul(&[remainder.as_expr()?, pow(&den.as_expr()?, &int(-1))?])?;
    let mut h_terms: Vec<Basic> = Vec::new();
    for (c, q, m) in partial_terms(&proper, k)? {
        let q_poly: Poly = poly(&q, k)?.monic()?;
        let scale: Basic = poly(&q, k)?.LC()?;
        let c_: Basic = mul(&[c, pow(&scale, &int(-m))?])?;
        let q_expr: Basic = q_poly.as_expr()?;
        // the class and the shift of this factor
        let mut found: Option<(usize, i64)> = None;
        'search: for (gi, group) in classes.iter().enumerate() {
            for (member, j) in group {
                if expand(&sub(&member.as_expr()?, &q_expr)?)? == Basic::zero() {
                    found = Some((gi, *j));
                    break 'search;
                }
            }
        }
        let Some((gi, shift)) = found else {
            h_terms.push(mul(&[c_, pow(&q_expr, &int(-m))?])?);
            continue;
        };
        let group: &Vec<(Poly, i64)> = &classes[gi];
        let representative: &Poly = &group[0].0;
        // the leftmost member of the class is the target denominator
        let least: i64 = group.iter().map(|(_, j)| *j).min().unwrap_or(0);
        let offset: i64 = shift - least;
        let target: Basic = shifted(&representative.as_expr()?, k, least)?;
        if offset == 0 {
            h_terms.push(mul(&[c_, pow(&target, &int(-m))?])?);
            continue;
        }
        // c(k)/q(k + offset)^m = sign^offset*c(k - offset)/q(k)^m + sign*G(k + 1) - G(k), with
        // G(k) = sum_{i=0}^{offset-1} sign^(offset - i)*c(k - offset + i)/q(k + i)^m
        h_terms.push(mul(&[
            int(sign_power(sign, offset)),
            shifted(&c_, k, -offset)?,
            pow(&target, &int(-m))?,
        ])?);
        let mut parts: Vec<Basic> = vec![g];
        for i in 0..offset {
            parts.push(mul(&[
                int(sign_power(sign, offset - i)),
                shifted(&c_, k, i - offset)?,
                pow(&shifted(&target, k, i)?, &int(-m))?,
            ])?);
        }
        g = add(&parts)?;
    }
    let h: Basic = if h_terms.is_empty() {
        Basic::zero()
    } else {
        cancel(&add(&h_terms)?)?
    };
    Ok(RationalDecomposition { g: cancel(&g)?, h })
}

/// `(c(k), q(k), m)` for the terms `c/q**m` of the partial fraction
/// expansion of a proper rational function (`_partial_terms`).
fn partial_terms(proper: &Basic, k: &Basic) -> PolyResult<Vec<(Basic, Basic, i64)>> {
    let mut result: Vec<(Basic, Basic, i64)> = Vec::new();
    let expanded: Basic = crate::polys::partfrac::apart(proper, Some(k), false)?;
    let terms: Vec<Basic> = if expanded.is_add() {
        expanded.args().to_vec()
    } else {
        vec![expanded]
    };
    for term in terms {
        let mut c: Basic = int(1);
        let mut q: Option<Basic> = None;
        let mut m: i64 = 1;
        let factors: Vec<Basic> = if term.is_mul() {
            term.args().to_vec()
        } else {
            vec![term]
        };
        for factor in factors {
            let negative_power: Option<i64> = if factor.is_pow() && factor.args()[0].has(k) {
                integer_of(&factor.args()[1]).filter(|e| *e < 0)
            } else {
                None
            };
            if let Some(e) = negative_power {
                q = Some(factor.args()[0].clone());
                m = -e;
            } else if factor.has(k)
                && crate::core::expr::polynomial_like(
                    &factor,
                    std::slice::from_ref(k),
                    crate::core::expr::PolynomialKind::Polynomial,
                ) != Some(true)
            {
                let (inner_numerator, inner_denominator) = crate::core::expr::as_numer_denom(&factor)?;
                q = Some(inner_denominator);
                c = mul(&[c, inner_numerator])?;
            } else {
                c = mul(&[c, factor])?;
            }
        }
        if let Some(q) = q {
            result.push((c, q, m));
        }
    }
    Ok(result)
}

/// `sum_{k=lo}^{hi} f` for a rational function (`rational_sum`).
pub fn rational_sum(f: &Basic, k: &Basic, lo: &Basic, hi: &Basic, special_values: bool) -> R {
    if !k.is_symbol() {
        return Err(PolyError::Type(format!(
            "the index of summation must be a symbol, not {}",
            k
        )));
    }
    let decomposition: RationalDecomposition = abramov_decomposition(f, k, 1)?;
    let (g, h) = (&decomposition.g, &decomposition.h);
    let mut total: Basic = sub(&subs(g, k, &add(&[hi.clone(), int(1)])?)?, &subs(g, k, lo)?)?;
    if *h != Basic::zero() {
        total = add(&[
            total,
            crate::concrete::summations::summation_with(h, &(k.clone(), lo.clone(), hi.clone()), false)?,
        ])?;
    }
    let symbols: Vec<Basic> = total.free_symbols().into_iter().collect();
    let value: Basic =
        if crate::core::expr::polynomial_like(&total, &symbols, crate::core::expr::PolynomialKind::Rational)
            == Some(true)
        {
            crate::polys::polytools::factor(&cancel(&total)?, &[], false, true)?
        } else {
            total
        };
    if !special_values {
        return Ok(value);
    }
    let at_point = |point: &SumPoint| -> PolyResult<Option<Basic>> {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        Ok(Some(rational_sum(&f.xreplace(&rule), k, lo, hi, true)?))
    };
    crate::concrete::karr::with_special_values_sum(
        &value,
        f,
        std::slice::from_ref(k),
        &[lo.clone(), hi.clone()],
        &at_point,
        true,
        None,
    )
}

// ---------------------------------------------------------------------------
// sums of rational functions by the polygamma functions of their poles

type R2 = PolyResult<Option<Basic>>;

fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn subs_mapping(e: &Basic, pairs: &[(Basic, Basic)]) -> R {
    crate::core::subs::subs_mapping(e, pairs)
}
fn diff(e: &Basic, x: &Basic) -> R {
    crate::core::function::diff(e, &[(x.clone(), 1)])
}
fn has_head(e: &Basic, pred: &dyn Fn(&Head) -> bool) -> bool {
    e.preorder().iter().any(|n| pred(n.head()))
}
fn has_imaginary_unit(e: &Basic) -> bool {
    has_head(e, &|h| matches!(h, Head::ImaginaryUnit))
}
fn is_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}
fn is_negative_oo(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}
fn is_rational_in(e: &Basic, symbols: &[Basic]) -> bool {
    crate::core::expr::polynomial_like(e, symbols, crate::core::expr::PolynomialKind::Rational) == Some(true)
}
fn factorial_of(n: i64) -> Int {
    (2..=n).fold(Int::ONE, |f, j| f * Int::from(j))
}
fn power_of_two(n: i64) -> Int {
    Int::ONE << usize::try_from(n).unwrap_or(0)
}
/// The value, `None` for the exceptions `BasePolynomialError`, `ValueError`,
/// `NotImplementedError` and `ArithmeticError` (a part of the port which is
/// missing goes through).
fn or_none<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(v) => Ok(Some(v)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(NOT_PORTED_PREFIX) => Err(PolyError::NotImplemented(m)),
        Err(
            PolyError::Polys(..)
            | PolyError::Value(_)
            | PolyError::NotImplemented(_)
            | PolyError::Arithmetic(_)
            | PolyError::ZeroDivision(_),
        ) => Ok(None),
        Err(e) => Err(e),
    }
}

/// A term `coefficient/(k - root)**order` of the partial fractions
/// (`_Pole`).
struct Pole {
    coefficient: Basic,
    root: Basic,
    order: i64,
}

/// The terms `coefficient/(k - root)**order` over the roots of `polynomial`
/// in `variable` (`coefficient` and `root` are written in `variable`), whose
/// roots are not written in radicals (`_Family`).
struct Family {
    polynomial: Basic,
    variable: Basic,
    coefficient: Basic,
    root: Basic,
    order: i64,
}

impl Family {
    /// The sum of `body` (written in the variable) over the roots.
    fn sum_of(&self, body: &Basic) -> Basic {
        crate::polys::rootoftools::node(&self.polynomial, &self.variable, body, &self.variable)
    }
}

/// The summand as `sum s**k*r(k)` over `s = 1` and `s = -1`, `r` rational
/// functions of `k`: the factors `(-1)**(c*k + d)` of the terms, `c` an
/// integer, gathered; `None` for another summand (`_alternating_parts`).
fn alternating_parts(f: &Basic, k: &Basic) -> PolyResult<Option<Vec<(i64, Basic)>>> {
    // the terms of the sign 1, then those of the sign -1
    let mut found: [(i64, Vec<Basic>); 2] = [(1, Vec::new()), (-1, Vec::new())];
    for term in terms_of(f) {
        let mut negative: bool = false;
        let mut rest: Vec<Basic> = Vec::new();
        for factor in factors_of(&term) {
            if factor.is_pow() && factor.args()[0] == int(-1) && factor.args()[1].has(k) {
                let exponent: &Basic = &factor.args()[1];
                let slope: Basic = diff(exponent, k)?;
                let Some(value) = slope.as_rational().filter(|r| r.is_int()) else {
                    return Ok(None);
                };
                let constant: Basic = expand(&sub(exponent, &mul(&[slope.clone(), k.clone()])?)?)?;
                if constant.has(k) {
                    return Ok(None);
                }
                if crate::numbers::mod_floor(&crate::numbers::numer(value), &Int::from(2)) != Int::ZERO {
                    negative = !negative;
                }
                rest.push(pow(&int(-1), &constant)?);
            } else {
                rest.push(factor);
            }
        }
        found[usize::from(negative)].1.push(mul(&rest)?);
    }
    let mut parts: Vec<(i64, Basic)> = Vec::new();
    for (sign, terms) in &found {
        if terms.is_empty() {
            continue;
        }
        let r: Basic = add(terms)?;
        if !is_rational_in(&r, std::slice::from_ref(k)) {
            return Ok(None);
        }
        parts.push((*sign, r));
    }
    Ok(Some(parts))
}

/// `(c, r, m)` with `term = c/(k - r)**m`, `c` and `r` free of `k`; `None`
/// for another term (`_simple_fraction`).
fn simple_fraction(term: &Basic, k: &Basic) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let (numerator, denominator) = as_numer_denom(term)?;
    if numerator.has(k) {
        return Ok(None);
    }
    let (constant, moving) = as_independent(&denominator, k, false)?;
    let (base, exponent) = crate::core::expr::as_base_exp(&moving)?;
    let Some(m) = integer_of(&exponent).filter(|m| *m >= 1) else {
        return Ok(None);
    };
    let slope: Basic = diff(&base, k)?;
    if slope.has(k) || slope == Basic::zero() {
        return Ok(None);
    }
    let root: Basic = expand(&mul(&[
        int(-1),
        sub(&base, &mul(&[slope.clone(), k.clone()])?)?,
        pow(&slope, &int(-1))?,
    ])?)?;
    if root.has(k) {
        return Ok(None);
    }
    let scale: Basic = mul(&[constant, pow(&slope, &exponent)?])?;
    Ok(Some((mul(&[numerator, pow(&scale, &int(-1))?])?, root, m)))
}

/// `e` expanded, its denominators rationalised (radicals and `I`); a rational
/// function of the parameters cancelled (`_tidy`).
fn tidy(e: &Basic) -> R {
    let expanded: Basic = expand(e)?;
    let symbols: Vec<Basic> = expanded.free_symbols().into_iter().collect();
    if !symbols.is_empty() {
        return if is_rational_in(&expanded, &symbols) {
            cancel(&expanded)
        } else {
            Ok(expanded)
        };
    }
    if !has_head(&expanded, &|h| matches!(h, Head::Pow | Head::ImaginaryUnit)) {
        return Ok(expanded);
    }
    expand(&crate::simplify::radsimp::radsimp(&expanded, true, 4)?)
}

/// The terms of the full partial fraction decomposition of `h` over the roots
/// of its denominator: those written in radicals (the quadratic factors, the
/// binomials, the cyclotomic and the decomposable polynomials; Cardano's and
/// Ferrari's formulas are not taken), and the families of the other factors;
/// `None` when it is not found (`_poles`).
fn poles_of(h: &Basic, k: &Basic) -> PolyResult<Option<(Vec<Pole>, Vec<Family>)>> {
    let Some(expanded) = or_none(crate::polys::partfrac::apart(h, Some(k), true))? else {
        return Ok(None);
    };
    let mut poles: Vec<Pole> = Vec::new();
    let mut families: Vec<Family> = Vec::new();
    for term in terms_of(&expanded) {
        let (constant, rest) = as_independent(&term, k, false)?;
        if !matches!(rest.head(), Head::RootSum) {
            let Some((c, root, order)) = simple_fraction(&rest, k)? else {
                return Ok(None);
            };
            poles.push(Pole {
                coefficient: tidy(&mul(&[constant, c])?)?,
                root,
                order,
            });
            continue;
        }
        let (of, w, body, t) = crate::polys::rootoftools::parts(&rest);
        let Some((c, root, order)) = simple_fraction(body, k)? else {
            return Ok(None);
        };
        let polynomial: Basic = subs(of, t, w)?;
        let found = crate::polys::polyroots::roots(&polynomial, std::slice::from_ref(w), false, false, None)?;
        let degree: i64 = match poly(&polynomial, w).and_then(|p| p.degree(0)) {
            Ok(d) => d,
            Err(PolyError::Polys(..)) => return Ok(None),
            Err(e) => return Err(e),
        };
        if found.values().sum::<usize>() as i64 != degree {
            families.push(Family {
                polynomial,
                variable: w.clone(),
                coefficient: mul(&[constant, c])?,
                root,
                order,
            });
            continue;
        }
        for value in found.keys() {
            poles.push(Pole {
                coefficient: tidy(&mul(&[constant.clone(), subs(&c, w, value)?])?)?,
                root: expand(&subs(&root, w, value)?)?,
                order,
            });
        }
    }
    Ok(Some((poles, families)))
}

/// `sum_{l >= 0} s**l/(l + z)**order` (`s = -1` when `alternating`, else `1`)
/// in polygamma functions; for `s = 1` and the order 1 the regularised value
/// `-digamma(z)` (`_tail`).
fn tail(order: i64, z: &Basic, alternating: bool) -> R {
    use crate::functions::special::gamma_functions::polygamma;
    let j: i64 = order;
    let sign: Int = Int::from(sign_power(-1, j));
    if !alternating {
        if j == 1 {
            return mul(&[int(-1), polygamma(&Basic::zero(), z)?]);
        }
        return mul(&[Basic::rational(sign, factorial_of(j - 1))?, polygamma(&int(j - 1), z)?]);
    }
    let halved = |e: &Basic| -> R { expand(&mul(&[Basic::half(), e.clone()])?) };
    mul(&[
        Basic::rational(sign, power_of_two(j) * factorial_of(j - 1))?,
        add(&[
            polygamma(&int(j - 1), &halved(z)?)?,
            mul(&[int(-1), polygamma(&int(j - 1), &halved(&add(&[z.clone(), int(1)])?)?)?])?,
        ])?,
    ])
}

/// `sum_{k in Z} s**k/(k + z)**order`: `pi*cot(pi*z)` (the principal value)
/// and `pi*csc(pi*z)` for the order 1, and their derivatives times
/// `(-1)**(order - 1)/(order - 1)!` (`_whole_line`).
fn whole_line(order: i64, z: &Basic, alternating: bool) -> R {
    use crate::functions::elementary::trigonometric::{cot, csc};
    let t: Basic = crate::core::symbol::Dummy::new("t", &[]).0;
    let argument: Basic = mul(&[Basic::pi(), t.clone()])?;
    let mut kernel: Basic = if alternating { csc(&argument)? } else { cot(&argument)? };
    for _ in 0..order - 1 {
        kernel = diff(&kernel, &t)?;
    }
    let scale: Basic = Basic::rational(Int::from(sign_power(-1, order - 1)), factorial_of(order - 1))?;
    let value: Basic = mul(&[scale, Basic::pi(), kernel])?;
    expand(&subs(&value, &t, z)?)
}

/// Whether `e` is zero, proved (a number) or after expansion (`_is_zero`).
fn is_zero(e: &Basic) -> PolyResult<bool> {
    let expanded: Basic = expand(e)?;
    if expanded == Basic::zero() {
        return Ok(true);
    }
    Ok(expanded.free_symbols().is_empty() && crate::numeric::proved_zero(&expanded))
}

/// The rational terms a pair of poles may leave when it is reflected: far
/// from its centre the pair stays in polygamma functions (the sum of
/// `1/(k**2 + 1)` from `k = 1000` took 15 s, that from `k = 10**5` had no
/// end) (`_REFLECTED_TERMS`).
const REFLECTED_TERMS: i64 = 100;

/// `c1*T(z) + c2*T(N - z)`, `T` the tail of [`tail`], as `(tails, whole,
/// rational)`: the reflection `T(z) + kappa*T(1 - z) = W(z)`
/// ([`whole_line`]) takes the part of the pair which is symmetric under it to
/// `W`, the shift `T(w + 1) = mu*T(w) + delta(w)` moves `N - z` to `1 - z`
/// with the rational terms `delta`; what is antisymmetric stays in polygamma
/// functions (zero for a summand symmetric about the centre of the pair)
/// (`_reflected_pair`).
fn reflected_pair(
    c1: &Basic,
    c2: &Basic,
    z: &Basic,
    n: i64,
    order: i64,
    alternating: bool,
) -> PolyResult<(Basic, Basic, Basic)> {
    let mu: i64 = if alternating { -1 } else { 1 };
    let sign_of_delta: i64 = if alternating { 1 } else { -1 };
    let parity: i64 = sign_power(-1, order);
    let kappa: i64 = if alternating { -parity } else { parity };
    let w: Basic = sub(&int(1), z)?;
    let m: i64 = n - 1;
    let mut eps: i64 = 1;
    let mut rho: Basic = Basic::zero();
    if m >= 0 {
        for l in 0..m {
            let delta: Basic = pow(&add(&[w.clone(), int(l)])?, &int(-order))?;
            rho = add(&[mul(&[int(mu), rho])?, mul(&[int(sign_of_delta), delta])?])?;
            eps *= mu;
        }
    } else {
        for l in (m + 1..=0).rev() {
            let delta: Basic = pow(&add(&[w.clone(), int(l - 1)])?, &int(-order))?;
            rho = mul(&[int(mu), add(&[rho, mul(&[int(-sign_of_delta), delta])?])?])?;
            eps *= mu;
        }
    }
    let ke: Basic = int(kappa * eps);
    let half: Basic = Basic::half();
    let kc2: Basic = mul(&[ke.clone(), c2.clone()])?;
    let alpha: Basic = expand(&mul(&[half.clone(), sub(c1, &kc2)?])?)?;
    let beta: Basic = expand(&mul(&[half, add(&[c1.clone(), kc2])?])?)?;
    let mut tails: Basic = Basic::zero();
    if !is_zero(&alpha)? {
        let other: Basic = expand(&sub(&int(n), z)?)?;
        tails = add(&[
            mul(&[alpha.clone(), tail(order, z, alternating)?])?,
            mul(&[int(-1), alpha.clone(), ke.clone(), tail(order, &other, alternating)?])?,
        ])?;
    }
    let whole: Basic = if is_zero(&beta)? {
        Basic::zero()
    } else {
        mul(&[beta, whole_line(order, z, alternating)?])?
    };
    let rational: Basic = mul(&[add(&[c2.clone(), mul(&[alpha, ke])?])?, rho])?;
    Ok((tails, whole, rational))
}

fn is_cot(e: &Basic) -> bool {
    e.is_function(Function::Cot)
}

/// Whether `node` is a cotangent or a cosecant of a number with a real and an
/// imaginary part (`_complex_argument`).
fn complex_argument(node: &Basic) -> PolyResult<bool> {
    if !is_cot(node) && !node.is_function(Function::Csc) {
        return Ok(false);
    }
    let argument: &Basic = &node.args()[0];
    if !argument.free_symbols().is_empty() {
        return Ok(false);
    }
    let (x, y) = crate::functions::elementary::complexes::real_imag_parts(argument)?;
    Ok(!is_zero(&x)? && !is_zero(&y)?)
}

/// `cot(x + I*y) = (sin(2*x) - I*sinh(2*y))/(cosh(2*y) - cos(2*x))`, `csc(x +
/// I*y) = 2*(sin(x)*cosh(y) - I*cos(x)*sinh(y))/(cosh(2*y) - cos(2*x))`
/// (`_real_and_imaginary`).
fn real_and_imaginary(node: &Basic) -> R {
    use crate::functions::elementary::hyperbolic::{cosh, sinh};
    use crate::functions::elementary::trigonometric::{cos, sin};
    let (x, y) = crate::functions::elementary::complexes::real_imag_parts(&node.args()[0])?;
    let doubled = |e: &Basic| mul(&[int(2), e.clone()]);
    let minus_i = |factors: &[Basic]| -> R {
        let mut all: Vec<Basic> = vec![int(-1), Basic::imaginary_unit()];
        all.extend_from_slice(factors);
        mul(&all)
    };
    let denominator: Basic = add(&[cosh(&doubled(&y)?)?, mul(&[int(-1), cos(&doubled(&x)?)?])?])?;
    let numerator: Basic = if is_cot(node) {
        add(&[sin(&doubled(&x)?)?, minus_i(&[sinh(&doubled(&y)?)?])?])?
    } else {
        doubled(&add(&[mul(&[sin(&x)?, cosh(&y)?])?, minus_i(&[cos(&x)?, sinh(&y)?])?])?)?
    };
    mul(&[numerator, pow(&denominator, &int(-1))?])
}

/// `e`, a real number, written by its real part (the cotangents and cosecants
/// of complex arguments by the sines, cosines, hyperbolic sines and cosines of
/// their real and imaginary parts), as one fraction; `e` when its imaginary
/// part is not proved zero (`_real_form`).
fn real_form(e: &Basic) -> R {
    if !has_imaginary_unit(e) {
        return Ok(e.clone());
    }
    // (the query of the Python, which may fail, asked with the replacement: a node it refuses is kept)
    let replaced: Basic =
        crate::core::function::replace_where(e, &|node| is_cot(node) || node.is_function(Function::Csc), &|node| {
            if complex_argument(node)? {
                real_and_imaginary(node)
            } else {
                Ok(node.clone())
            }
        })?;
    let (real_part, imaginary_part) = crate::functions::elementary::complexes::real_imag_parts(&replaced)?;
    if !is_zero(&imaginary_part)? || has_imaginary_unit(&real_part) {
        return Ok(e.clone());
    }
    let joined: Basic = crate::polys::rationaltools::together(&real_part, false, true)?;
    crate::core::exprtools::factor_terms(&joined, false, false, false, true)
}

/// `sum_{k >= a} s**k*sum c/(k - r)**m` over the poles: `s**a` times the tails
/// at `a - r`; for an integer `a` the pairs of poles whose sum is an integer
/// reflected ([`reflected_pair`]), the trigonometric part written in real
/// functions when `real` (`_start_terms`).
fn start_terms(poles: &[Pole], a: &Basic, alternating: bool, real: bool) -> R {
    let scale: Basic = if alternating { pow(&int(-1), a)? } else { int(1) };
    let mut by_root: Vec<(Basic, BTreeMap<i64, Basic>)> = Vec::new();
    for pole in poles {
        let place: usize = match by_root.iter().position(|(root, _)| *root == pole.root) {
            Some(place) => place,
            None => {
                by_root.push((pole.root.clone(), BTreeMap::new()));
                by_root.len() - 1
            }
        };
        let coefficients: &mut BTreeMap<i64, Basic> = &mut by_root[place].1;
        let total: Basic = match coefficients.get(&pole.order) {
            Some(c) => add(&[c.clone(), pole.coefficient.clone()])?,
            None => pole.coefficient.clone(),
        };
        coefficients.insert(pole.order, total);
    }
    let mut paired: Vec<bool> = vec![false; by_root.len()];
    let mut tails: Vec<Basic> = Vec::new();
    let mut wholes: Vec<Basic> = Vec::new();
    let mut rationals: Vec<Basic> = Vec::new();
    if let Some(start) = integer_of(a) {
        for first in 0..by_root.len() {
            if paired[first] {
                continue;
            }
            let (r1, c1) = &by_root[first];
            for second in first + 1..by_root.len() {
                if paired[second] {
                    continue;
                }
                let (r2, c2) = &by_root[second];
                let Some(centre) = integer_of(&expand(&add(&[r1.clone(), r2.clone()])?)?) else {
                    continue;
                };
                if start
                    .saturating_mul(2)
                    .saturating_sub(centre)
                    .saturating_sub(1)
                    .saturating_abs()
                    > REFLECTED_TERMS
                {
                    continue;
                }
                paired[first] = true;
                paired[second] = true;
                let z: Basic = expand(&sub(a, r1)?)?;
                let orders: BTreeSet<i64> = c1.keys().chain(c2.keys()).copied().collect();
                let scaled = |c: &BTreeMap<i64, Basic>, order: i64| -> R {
                    mul(&[scale.clone(), c.get(&order).cloned().unwrap_or_else(Basic::zero)])
                };
                for order in orders {
                    let (t, w, q) = reflected_pair(
                        &scaled(c1, order)?,
                        &scaled(c2, order)?,
                        &z,
                        2 * start - centre,
                        order,
                        alternating,
                    )?;
                    tails.push(t);
                    wholes.push(w);
                    rationals.push(q);
                }
                break;
            }
        }
    }
    for (index, (root, coefficients)) in by_root.iter().enumerate() {
        if paired[index] {
            continue;
        }
        let z: Basic = expand(&sub(a, root)?)?;
        for (order, c) in coefficients {
            tails.push(mul(&[scale.clone(), c.clone(), tail(*order, &z, alternating)?])?);
        }
    }
    let mut whole: Basic = add(&wholes)?;
    if real {
        whole = real_form(&whole)?;
    }
    let mut parts: Vec<Basic> = vec![tidy(&add(&rationals)?)?, whole];
    parts.extend(tails);
    add(&parts)
}

/// `sum_{k=a}^{b} sign**k*r(k)` for a rational function `r` by Abramov's
/// decomposition and the polygamma functions of the poles of its remainder,
/// `None` when it does not apply (`_signed_sum`).
fn signed_sum(sign: i64, r: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R2 {
    let alternating: bool = sign == -1;
    let (mut r, mut a, mut b): (Basic, Basic, Basic) = (r.clone(), a.clone(), b.clone());
    if is_negative_oo(&a) && !is_oo(&b) {
        (r, a, b) = (subs(&r, k, &neg(k)?)?, neg(&b)?, Basic::oo());
    }
    let whole_range: bool = is_negative_oo(&a);
    let infinite: bool = is_oo(&b);
    if !infinite && a.free_symbols().is_empty() && b.free_symbols().is_empty() {
        // a number of terms: they are added
        return Ok(None);
    }
    r = cancel(&r)?;
    let (numerator, denominator) = as_numer_denom(&r)?;
    if infinite && !denominator.has(k) {
        return Ok(None);
    }
    let excess = || -> PolyResult<i64> { Ok(poly(&denominator, k)?.degree(0)? - poly(&numerator, k)?.degree(0)?) };
    let excess: i64 = match excess() {
        Ok(d) => d,
        Err(PolyError::Polys(..)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if infinite && excess < (if alternating { 1 } else { 2 }) {
        // divergent
        return Ok(None);
    }
    let Some(RationalDecomposition { g, h }) = or_none(abramov_decomposition(&r, k, sign))? else {
        return Ok(None);
    };
    let s: Basic = int(sign);
    // the first index after the range
    let after = || add(&[b.clone(), int(1)]);
    let mut value: Basic = Basic::zero();
    if !whole_range {
        value = mul(&[int(-1), pow(&s, &a)?, subs(&g, k, &a)?])?;
        if !infinite {
            let end: Basic = after()?;
            value = add(&[value, mul(&[pow(&s, &end)?, subs(&g, k, &end)?])?])?;
        }
    }
    if h == Basic::zero() {
        return Ok(Some(value));
    }
    let Some((poles, families)) = poles_of(&h, k)? else {
        return Ok(None);
    };
    for pole in &poles {
        if let Some(root) = pole.root.as_rational().filter(|q| q.is_int()) {
            let inside: bool = a
                .as_rational()
                .filter(|q| q.is_int())
                .is_some_and(|start| root >= start);
            if whole_range || inside {
                // a term 1/0
                return Ok(None);
            }
        }
    }
    let real: bool = real_summand(&r, k);
    if whole_range {
        let mut terms: Vec<Basic> = Vec::new();
        for pole in &poles {
            terms.push(mul(&[
                pole.coefficient.clone(),
                whole_line(pole.order, &neg(&pole.root)?, alternating)?,
            ])?);
        }
        for family in &families {
            let body: Basic = mul(&[
                family.coefficient.clone(),
                whole_line(family.order, &neg(&family.root)?, alternating)?,
            ])?;
            terms.push(family.sum_of(&body));
        }
        let whole: Basic = add(&terms)?;
        return Ok(Some(add(&[value, if real { real_form(&whole)? } else { whole }])?));
    }
    value = add(&[value, start_terms(&poles, &a, alternating, real)?])?;
    let scale: Basic = pow(&s, &a)?;
    for family in &families {
        let body: Basic = mul(&[
            scale.clone(),
            family.coefficient.clone(),
            tail(family.order, &sub(&a, &family.root)?, alternating)?,
        ])?;
        value = add(&[value, family.sum_of(&body)])?;
    }
    if infinite {
        return Ok(Some(value));
    }
    // the terms after b: sum_{k > b} = s**(b + 1)*tail(b + 1 - r)
    let end: Basic = after()?;
    let end_scale: Basic = mul(&[int(-1), pow(&s, &end)?])?;
    for pole in &poles {
        let z: Basic = expand(&sub(&end, &pole.root)?)?;
        value = add(&[
            value,
            mul(&[
                end_scale.clone(),
                pole.coefficient.clone(),
                tail(pole.order, &z, alternating)?,
            ])?,
        ])?;
    }
    for family in &families {
        let body: Basic = mul(&[
            end_scale.clone(),
            family.coefficient.clone(),
            tail(family.order, &sub(&end, &family.root)?, alternating)?,
        ])?;
        value = add(&[value, family.sum_of(&body)])?;
    }
    Ok(Some(value))
}

/// Whether the only free symbol of `e` is `k`.
fn in_index_alone(e: &Basic, k: &Basic) -> bool {
    let symbols: BTreeSet<Basic> = e.free_symbols();
    symbols.len() == 1 && symbols.contains(k)
}

/// Whether `r` is a rational function of `k` alone with real coefficients (its
/// sums are real) (`_real_summand`).
fn real_summand(r: &Basic, k: &Basic) -> bool {
    in_index_alone(r, k) && !has_imaginary_unit(r)
}

/// `sum_{k=a}^{b} f` for a rational function `f` of `k`, or `(-1)**k` times
/// one, in the polygamma functions of its poles (a method of
/// [`super::sum_methods`]), `None` when it does not apply or its value is not
/// confirmed numerically (`polygamma_sum`).
///
/// The rational part is split off by Abramov's decomposition
/// ([`abramov_decomposition`], with `sign = -1` for the alternating sums);
/// each pole `r` of order `m` of the remainder with the coefficient `c` gives
/// `c*T(a - r) - c*s**(b - a + 1)*T(b + 1 - r)`, `T(z) = sum_{l >= 0} s**l/(l +
/// z)**m` (`-digamma(z)` for `m = 1` and `s = 1`; `s = -1` for the alternating
/// sums, with digamma at `z/2` and `(z + 1)/2`). When the lower end is an
/// integer the poles whose sum is an integer (the conjugate poles of the real
/// part 0 or 1/2, the opposite poles of an even summand) are reflected: the
/// part of the pair symmetric under `z -> 1 - z` is `pi*cot(pi*z)` (`pi*csc`
/// for the alternating sums, and their derivatives for the higher orders),
/// written in real functions (`coth`, `tanh`; `sin`, `sinh`, `cos`, `cosh` of
/// the real and imaginary parts) for a real summand without parameters. The
/// roots are written in radicals (not by Cardano's or Ferrari's formulas); the
/// other factors keep the sum over their roots (`RootSum`). The sums over the
/// whole line are the sums of `pi*cot(pi*z)` over the poles; those from `-oo`
/// are reflected to `oo`.
///
/// The infinite sums need the denominator two degrees above the numerator (one
/// for the alternating sums); a sum of a number of terms is left to the direct
/// summation. The value is generic in the parameters (the isolated values at
/// which it is undefined get their cases in
/// [`eval_sum`](super::summations::eval_sum)), and it is compared with the sum
/// (mpmath's `nsum`, the terms added for a symbolic end) at real and complex
/// values of the parameters: a value which is not confirmed is not returned
/// (when `settings.numerical_checks` is on, as by default).
pub fn polygamma_sum(f: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R2 {
    if is_oo(a) || is_negative_oo(b) || has_head(f, &|h| matches!(h, Head::ComplexInfinity | Head::NaN)) {
        return Ok(None);
    }
    let Some(parts) = alternating_parts(f, k)? else {
        return Ok(None);
    };
    let mut with_poles: bool = false;
    for (_, r) in &parts {
        if as_numer_denom(r)?.1.has(k) {
            with_poles = true;
            break;
        }
    }
    if !with_poles {
        // (the sums of polynomials are SymPy's)
        return Ok(None);
    }
    let mut total: Basic = Basic::zero();
    for (sign, r) in &parts {
        let Some(value) = signed_sum(*sign, r, k, a, b)? else {
            return Ok(None);
        };
        total = add(&[total, value])?;
    }
    if crate::settings::settings().numerical_checks && !confirmed(&total, f, k, a, b)? {
        return Ok(None);
    }
    Ok(Some(total))
}

/// SymPy's residue method
/// ([`eval_sum_residue`](super::summations::eval_sum_residue)) for the sum of
/// `f` over `(k, a, b)`, its value written in real functions for a real summand
/// when it has `I` or `CRootOf` (the cotangents of the complex poles of
/// `1/(k**4 + 1)` were left complex, `tan(sqrt(2)*pi*(1 - I)/2)`, and the poles
/// of `1/(k**6 + 1)` `CRootOf`): the value of [`polygamma_sum`], taken when it
/// has no polygamma function, `RootSum` or `I`. When that value has the sines
/// and cosines of complex poles, the residues (slow at such poles) are not
/// computed; the other values of SymPy's method are kept (`residue_sum`).
pub fn residue_sum(f: &Basic, k: &Basic, a: &Basic, b: &Basic) -> R2 {
    let real: bool = !has_imaginary_unit(f) && in_index_alone(f, k) && (is_negative_oo(a) || is_oo(b));
    let mut reflected: Option<Basic> = None;
    if real {
        reflected = polygamma_sum(f, k, a, b)?.filter(|v| {
            !has_head(v, &|h| {
                matches!(
                    h,
                    Head::ImaginaryUnit | Head::Function(Function::PolyGamma) | Head::RootSum
                )
            })
        });
        let of_complex_poles = |v: &Basic| has_head(v, &|h| matches!(h, Head::Function(Function::Sin | Function::Cos)));
        if reflected.as_ref().is_some_and(of_complex_poles) {
            return Ok(reflected);
        }
    }
    let value: Option<Basic> = crate::concrete::summations::eval_sum_residue(f, &(k.clone(), a.clone(), b.clone()))?;
    if let (Some(v), Some(_)) = (&value, &reflected) {
        if has_head(v, &|h| matches!(h, Head::ImaginaryUnit | Head::ComplexRootOf(_))) {
            return Ok(reflected);
        }
    }
    Ok(value)
}

// -- the numerical confirmation

/// The coefficients of the polynomial `e` in `k`, the constant first; `None`
/// when it is not one (`_coefficients`).
fn coefficients_of(e: &Basic, k: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut by: BTreeMap<usize, Vec<Basic>> = BTreeMap::new();
    for term in terms_of(&expand(e)?) {
        let (coefficient, exponent) = crate::solvers::solvers::as_coeff_exponent(&term, k)?;
        let power: Option<usize> = integer_of(&exponent).and_then(|p| usize::try_from(p).ok());
        let Some(power) = power.filter(|_| !coefficient.has(k)) else {
            return Ok(None);
        };
        by.entry(power).or_default().push(coefficient);
    }
    let top: usize = by.keys().next_back().copied().unwrap_or(0);
    let found: Vec<Basic> = (0..=top)
        .map(|j| add(by.get(&j).map_or(&[], Vec::as_slice)))
        .collect::<PolyResult<_>>()?;
    Ok(Some(found))
}

/// The number at the precision `wp`.
fn at_precision(z: &Complex, wp: usize) -> Complex {
    let (re, im) = crate::core::evalf::parts(z);
    crate::core::evalf::complex(re.with_precision(wp).value(), im.with_precision(wp).value())
}

/// The value at `x` of the polynomial with the coefficients `c`, the constant
/// first.
fn horner(c: &[Complex], x: &Complex, wp: usize) -> Complex {
    let mut total: Complex = crate::core::evalf::complex_real(crate::core::evalf::real_int(&Int::ZERO, wp), wp);
    for v in c.iter().rev() {
        total = &(&total * x) + &at_precision(v, wp);
    }
    total
}

/// The sum of `f` (without parameters) over an infinite range by mpmath's
/// `nsum`, the terms evaluated by Horner's rule from the coefficients; `None`
/// when it is not found (`_numerical_sum`).
fn numerical_sum(f: &Basic, k: &Basic, low: &Basic, high: &Basic, prec: usize) -> PolyResult<Option<(f64, f64)>> {
    use crate::core::evalf::{complex_real, numeric_value, parts, real_int};
    let Some(signed) = alternating_parts(f, k)? else {
        return Ok(None);
    };
    let values_of = |e: &Basic| -> PolyResult<Option<Vec<Complex>>> {
        let Some(coefficients) = coefficients_of(e, k)? else {
            return Ok(None);
        };
        Ok(coefficients.iter().map(|c| numeric_value(c, prec)).collect())
    };
    let mut numeric: Vec<(i64, Vec<Complex>, Vec<Complex>)> = Vec::new();
    for (sign, r) in &signed {
        let (numerator, denominator) = as_numer_denom(r)?;
        let (Some(p), Some(q)) = (values_of(&numerator)?, values_of(&denominator)?) else {
            return Ok(None);
        };
        numeric.push((*sign, p, q));
    }
    let lower: Option<i64> = if is_negative_oo(low) { None } else { integer_of(low) };
    let upper: Option<i64> = if is_oo(high) { None } else { integer_of(high) };
    if (lower.is_none() && !is_negative_oo(low)) || (upper.is_none() && !is_oo(high)) {
        return Ok(None);
    }
    // (each part on its own: the extrapolation of a sum of an alternating and a
    // monotonic series is wrong in the third digit)
    let (mut re_total, mut im_total) = (0f64, 0f64);
    for (sign, p, q) in &numeric {
        let term = |x: i64, wp: usize| -> Option<Complex> {
            let at: Complex = complex_real(real_int(&Int::from(x), wp), wp);
            let bottom: Complex = horner(q, &at, wp);
            if bottom.is_zero() {
                return None;
            }
            let value: Complex = &horner(p, &at, wp) / &bottom;
            Some(if *sign == -1 && x % 2 != 0 { -value } else { value })
        };
        // mpmath's `standardize_infinite`: the terms numbered from 0
        let mut numbered = |j: i64, wp: usize| -> Option<(Real, Real)> {
            let value: Complex = match (lower, upper) {
                (Some(start), _) => term(start + j, wp)?,
                (None, Some(end)) => term(end - j, wp)?,
                (None, None) if j == 0 => term(0, wp)?,
                (None, None) => &term(j, wp)? + &term(-j, wp)?,
            };
            Some(parts(&value))
        };
        let found: Option<(Real, Real)> = match (lower, upper) {
            // (a finite range: the terms added)
            (Some(start), Some(end)) => {
                let mut total: (Real, Real) = (real_int(&Int::ZERO, prec), real_int(&Int::ZERO, prec));
                let mut defined: bool = true;
                for j in 0..=end - start {
                    match numbered(j, prec) {
                        Some((x, y)) => total = (total.0 + x, total.1 + y),
                        None => {
                            defined = false;
                            break;
                        }
                    }
                }
                defined.then_some(total)
            }
            _ => crate::integrals::extrapolation::nsum(&mut numbered, prec),
        };
        let Some((re, im)) = found else {
            return Ok(None);
        };
        re_total += re.to_f64().value();
        im_total += im.to_f64().value();
    }
    Ok(Some((re_total, im_total)))
}

/// Values of the parameters, positive, negative and complex as their
/// assumptions allow (integers for the integer ones), never integers for the
/// others (`_sample_points`).
fn sample_points(parameters: &[Basic]) -> PolyResult<Vec<SumPoint>> {
    if parameters.is_empty() {
        return Ok(vec![Vec::new()]);
    }
    let yes = |p: &Basic, predicates: &[Predicate]| predicates.iter().any(|q| is(p, *q) == Some(true));
    let quotient = |p: i64, q: i64| Basic::rational(Int::from(p), Int::from(q));
    let mut points: Vec<SumPoint> = Vec::new();
    'kinds: for kind in ["positive", "negative", "complex"] {
        let mut point: SumPoint = Vec::new();
        for (index, p) in parameters.iter().enumerate() {
            let index: i64 = index as i64;
            let integer: bool = yes(p, &[Predicate::integer]);
            if kind != "positive" && yes(p, &[Predicate::positive, Predicate::nonnegative]) {
                continue 'kinds;
            }
            if kind == "complex" && yes(p, &[Predicate::real, Predicate::integer, Predicate::extended_real]) {
                continue 'kinds;
            }
            let value: Basic = if kind == "positive" && yes(p, &[Predicate::negative, Predicate::nonpositive]) {
                if integer {
                    int(-2 - index)
                } else {
                    quotient(-17 - 6 * index, 13)?
                }
            } else if integer {
                int(if kind == "positive" { 2 + index } else { -3 - index })
            } else if kind == "positive" {
                quotient(13 + 6 * index, 11)?
            } else if kind == "negative" {
                quotient(-17 - 6 * index, 13)?
            } else {
                add(&[
                    quotient(5 + 2 * index, 7)?,
                    mul(&[Basic::imaginary_unit(), quotient(9 + 4 * index, 8)?])?,
                ])?
            };
            point.push((p.clone(), value));
        }
        points.push(point);
    }
    Ok(points)
}

/// Integer values of the symbols of the limits at which the range has between
/// one and thirty terms (or a finite lower end), at most `limit`
/// (`_end_points`).
fn end_points(ends: &[Basic], a: &Basic, b: &Basic, limit: usize) -> PolyResult<Vec<SumPoint>> {
    const VALUES: [i64; 6] = [0, 3, 1, 8, 2, 5];
    if ends.is_empty() {
        return Ok(vec![Vec::new()]);
    }
    let mut found: Vec<SumPoint> = Vec::new();
    // the places in VALUES, the last one changing first (`itertools.product`)
    let mut places: Vec<usize> = vec![0; ends.len()];
    loop {
        let point: SumPoint = ends
            .iter()
            .zip(&places)
            .map(|(s, place)| (s.clone(), int(VALUES[*place])))
            .collect();
        let (low, high) = (subs_mapping(a, &point)?, subs_mapping(b, &point)?);
        let (first, last) = (integer_of(&low), integer_of(&high));
        if is_oo(&high) || is_negative_oo(&low) {
            if (first.is_some() || is_negative_oo(&low)) && (last.is_some() || is_oo(&high)) {
                found.push(point);
            }
        } else if let (Some(first), Some(last)) = (first, last) {
            if (0..=30).contains(&(last - first)) {
                found.push(point);
            }
        }
        if found.len() == limit {
            return Ok(found);
        }
        let Some(moved) = places.iter().rposition(|place| place + 1 < VALUES.len()) else {
            return Ok(found);
        };
        places[moved] += 1;
        places[moved + 1..].fill(0);
    }
}

/// Whether the closed form `value` agrees with the sum at sample values of the
/// parameters and the ends, at one of them at least, and nowhere disagrees
/// (the terms added, or mpmath's `nsum`) (`_confirmed`).
pub fn confirmed(value: &Basic, f: &Basic, k: &Basic, a: &Basic, b: &Basic) -> PolyResult<bool> {
    use crate::numeric::reliable_complex;
    let sorted = |symbols: BTreeSet<Basic>| -> Vec<Basic> {
        let mut found: Vec<Basic> = symbols.into_iter().filter(Basic::is_symbol).collect();
        found.sort_by_cached_key(crate::core::sorting::sort_key);
        found
    };
    let mut of_ends: BTreeSet<Basic> = a.free_symbols();
    of_ends.extend(b.free_symbols());
    let mut others: BTreeSet<Basic> = f.free_symbols();
    others.extend(value.free_symbols());
    others.retain(|s| s != k && !of_ends.contains(s));
    let (ends, parameters) = (sorted(of_ends), sorted(others));
    let mut agreed: usize = 0;
    let points: Vec<SumPoint> = sample_points(&parameters)?;
    for point in &points {
        for end_point in end_points(&ends, a, b, (6 / points.len()).max(2))? {
            let mut values: SumPoint = point.clone();
            values.extend(end_point);
            let (low, high) = (subs_mapping(a, &values)?, subs_mapping(b, &values)?);
            let Some(closed) = reliable_complex(value, 20, &values) else {
                continue;
            };
            let term: Basic = subs_mapping(f, &values)?;
            let reference: Option<(f64, f64)> = match (integer_of(&low), integer_of(&high)) {
                (Some(first), Some(last)) => {
                    let terms: Vec<Basic> = (first..=last)
                        .map(|j| subs(&term, k, &int(j)))
                        .collect::<PolyResult<_>>()?;
                    reliable_complex(&add(&terms)?, 20, &[])
                }
                _ => numerical_sum(&term, k, &low, &high, 113)?,
            };
            let Some(reference) = reference else {
                continue;
            };
            let error: f64 = (closed.0 - reference.0).hypot(closed.1 - reference.1);
            if error > 1e-10 * reference.0.hypot(reference.1).max(1.0) {
                return Ok(false);
            }
            agreed += 1;
        }
    }
    Ok(agreed > 0)
}

#[cfg(test)]
mod tests {
    use super::{abramov_decomposition, confirmed, polygamma_sum, residue_sum};
    use crate::core::basic::Basic;
    use crate::core::parsing::parse;

    fn read(text: &str) -> Basic {
        parse(text, true).unwrap()
    }
    fn shown(found: Option<Basic>) -> String {
        found.map_or("None".to_string(), |v| v.to_string())
    }

    #[test]
    fn polygamma_sums() {
        // Python: the doctests of polygamma_sum, test_refused_sums
        for (f, high, expected) in [
            ("1/(k**2 + k + 1)", "oo", "sqrt(3)*pi*tanh(sqrt(3)*pi/2)/3"),
            ("(-1)**k/(k**2 + 1)", "oo", "pi/(2*sinh(pi)) + 1/2"),
            (
                "1/(k**2 + 1)",
                "n",
                "-I*polygamma(0, n + 1 - I)/2 + I*polygamma(0, n + 1 + I)/2 + 1/2 + pi*coth(pi)/2",
            ),
            ("k/(k**2 + 1)", "oo", "None"),
            ("1/((k - 3)*(k**2 + 1))", "oo", "None"),
            ("2**k/(k**2 + 1)", "n", "None"),
        ] {
            let found = polygamma_sum(&read(f), &read("k"), &read("0"), &read(high)).unwrap();
            assert_eq!(shown(found), expected, "{}", f);
        }
    }

    #[test]
    fn residue_sums_in_real_functions() {
        // Python: the doctests of residue_sum
        for (f, low, expected) in [
            ("1/(k**4 + 4)", "0", "1/8 + pi*coth(pi)/8"),
            (
                "1/(k**4 + 1)",
                "1",
                "-1/2 + sqrt(2)*pi*(sin(sqrt(2)*pi) + sinh(sqrt(2)*pi))/(4*(-cos(sqrt(2)*pi) + cosh(sqrt(2)*pi)))",
            ),
        ] {
            let found = residue_sum(&read(f), &read("k"), &read(low), &read("oo")).unwrap();
            assert_eq!(shown(found), expected, "{}", f);
        }
    }

    #[test]
    fn a_wrong_value_is_not_confirmed() {
        let (f, k) = (read("1/(k**2 + k + 1)"), read("k"));
        for (value, expected) in [
            ("pi*tanh(sqrt(3)*pi/2)/sqrt(3)", true),
            ("pi*tanh(sqrt(3)*pi/2)/sqrt(3) + 1/1000000", false),
        ] {
            let found = confirmed(&read(value), &f, &k, &read("0"), &read("oo")).unwrap();
            assert_eq!(found, expected, "{}", value);
        }
    }

    #[test]
    fn alternating_decomposition() {
        // Python: the doctests of abramov_decomposition
        for (f, g) in [("(2*k + 1)/(k*(k + 1))", "-1/k"), ("k", "1/4 - k/2")] {
            let found = abramov_decomposition(&read(f), &read("k"), -1).unwrap();
            assert_eq!((found.g.to_string().as_str(), found.summable()), (g, true));
        }
        assert!(abramov_decomposition(&read("k"), &read("k"), 2).is_err());
    }
}
