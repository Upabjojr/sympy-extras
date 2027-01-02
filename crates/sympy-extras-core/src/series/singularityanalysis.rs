//! Port of `sympy_extras/series/singularityanalysis.py`: asymptotics of the
//! coefficients of generating functions by singularity analysis (Flajolet and
//! Odlyzko), [`coefficient_asymptotic`].
//!
//! The coefficient `[x**n] f(x)` of a function analytic at 0 grows like
//! `r**(-n)`, `r` the radius of convergence: the modulus of the singularities
//! of `f` nearest to 0, its *dominant singularities*. Near each of them,
//! `sigma`, the local expansion of `f` in `s = 1 - x/sigma` (a Puiseux
//! expansion for an algebraic function, a Laurent expansion at a pole)
//!
//! `f(x) = sum(c_j*s**alpha_j*log(s)**m_j) + O(s**K)`
//!
//! is transferred term by term ([FO], [FS] VI.2–VI.3): `[x**n](1 -
//! x/sigma)**alpha = sigma**(-n)*gamma(n - alpha)/(gamma(n + 1)*gamma(-alpha))`,
//! which is `binomial(n + j - 1, j - 1)*sigma**(-n)` exactly at a pole of order
//! `j` (`alpha = -j`), nothing for a nonnegative integer `alpha` (a
//! polynomial), and otherwise has the expansion `sigma**(-n)*n**(-alpha -
//! 1)/gamma(-alpha)*(1 + alpha*(alpha + 1)/(2*n) + ...)` of the quotient of
//! gamma functions ([`crate::series::stirling`]); a power of `log(s)` is the
//! derivative in `alpha`; the remainder `O(s**K)` becomes `O(sigma**(-n)*n**(-K -
//! 1))`. The functions handled are analytic in a domain larger than the disc
//! of convergence except at finitely many points (Delta-analytic), which the
//! transfer theorems need: they are built by `+`, `*`, `/` and rational powers
//! from polynomials with rational coefficients, logarithms of such polynomials,
//! and entire functions (`exp`, `sin`, `cos`, `sinh`, `cosh` of such arguments,
//! polynomials).
//!
//! **The dominant singularities** are found exactly: the candidates are the
//! zeros of the polynomials under a root or a logarithm and of the
//! denominators, exact algebraic numbers
//! ([`crate::polys::numberfields::qqbar`]), grouped by their moduli, which are
//! compared exactly. A candidate is a singularity of the power series when the
//! local expansion of the formula along the segment from 0 has a term which is
//! not a nonnegative integer power (the continuation of the power series along
//! the segment is the formula when no radicand and no argument of a logarithm
//! takes a value in `(-oo, 0]` on the segment: checked exactly for real
//! candidates; a function with roots or logarithms which has a candidate off
//! the real axis at a modulus not larger than the radius of convergence is not
//! taken). A candidate which is not a singularity along the segment is not one
//! at all (the slits of the star-shaped domain cut along the rays beyond the
//! candidates can be removed one after the other). The local expansions are
//! computed with the polynomials written exactly in powers of `s`: the
//! coefficients which vanish because `sigma` is a root (of a known
//! multiplicity, by division by its minimal polynomial) are exact zeros, never
//! numbers which only look like zeros.
//!
//! When the dominant singularities are poles, their contributions are exact and
//! the remainder is the contribution of the next singularities, of a larger
//! modulus `r_2`: `O(n**c*r2**(-n))` (none for a rational function whose poles
//! are all taken, `O((2*r)**(-n))` for an entire remainder).
//!
//! References: [FO] P. Flajolet, A. Odlyzko, Singularity analysis of
//! generating functions, SIAM Journal on Discrete Mathematics 3 (1990),
//! 216-240. [FS] P. Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge
//! University Press, 2009, chapters IV (the exponential growth, poles) and VI
//! (singularity analysis), Theorems IV.10, VI.1, VI.2, VI.3, VI.4. [DLMF] NIST
//! Digital Library of Mathematical Functions, 5.11 (the asymptotic expansion
//! of the gamma function).

#![allow(clippy::mutable_key_type)]

use std::collections::HashMap;
use std::sync::Arc;

use crate::core::add::{add, sub};
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Function};
use crate::core::expr::PolynomialKind::Polynomial;
use crate::core::expr::{as_coeff_mul, as_numer_denom, factors_of, is, is_integer_class, polynomial_like, terms_of};
use crate::core::function::{expand_default, expand_method, xreplace_evaluated};
use crate::core::mul::{div, mul, neg};
use crate::core::order;
use crate::core::power::pow;
use crate::core::series::is_order;
use crate::core::subs::subs;
use crate::core::symbol::Dummy;
use crate::error::{arithmetic_error, PolyError, PolyResult};
use crate::functions::combinatorial::exact::{comb, factorial};
use crate::functions::elementary::exponential::log;
use crate::functions::special::gamma_functions::gamma;
use crate::numbers::{denom, div_floor, gcd, lcm, numer, rat, rat_ceil, rat_from_int, rat_is_integer, Int, Rat};
use crate::polys::densearith::{dup_add, dup_mul, dup_quo, dup_rem};
use crate::polys::domains::QQ;
use crate::polys::euclidtools::dup_invert;
use crate::polys::numberfields::qqbar::{algebraic_roots, Algebraic};
use crate::polys::polytools::Poly;
use crate::series::eulermaclaurin::{logs_of_reciprocals, series_within, small_integer};
use crate::timeout::attempt_within;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// A polynomial with rational coefficients, highest degree first.
type Coefficients = Vec<Rat>;
/// The radicals `b(t)**f`, `0 < f < 1`, of a monomial, sorted.
type Radicals = Vec<(Coefficients, Rat)>;
/// A sum of monomials `u*R(t)*prod(b_i(t)**f_i)`: the polynomials `R` by the
/// pairs (`u`, radicals), in the order of insertion.
type Monomials = Vec<((Basic, Radicals), Coefficients)>;

/// The candidates of a modulus group are refused beyond this many
/// (`_MAX_GROUP`).
const MAX_GROUP: usize = 12;

fn time_limit() -> Option<f64> {
    crate::settings::settings().timeout
}

/// A rational number as an expression (`number_from_fraction`).
fn number(value: &Rat) -> Basic {
    Basic::from_rational(value.clone())
}

fn quotient(a: &Basic, b: &Basic) -> R {
    div(a, b)
}

/// `sum(p_i*x**(deg - i))`.
fn polynomial_expr(p: &[Rat], x: &Basic) -> R {
    let mut terms: Vec<Basic> = Vec::new();
    for (i, a) in p.iter().enumerate() {
        terms.push(mul(&[number(a), pow(x, &Basic::int((p.len() - 1 - i) as i64))?])?);
    }
    add(&terms)
}

fn nonzero_polynomial(p: &[Rat]) -> bool {
    p.iter().any(|a| !a.is_zero())
}

/// The polynomials of a generating function: `denominators` (bases of negative
/// integer powers), `branched` (radicands and arguments of logarithms), each a
/// list of rational coefficients (highest degree first) (`_Structure`).
#[derive(Default)]
struct Structure {
    denominators: Vec<Coefficients>,
    branched: Vec<Coefficients>,
}

/// The rational coefficients of a polynomial in `x` (highest degree first),
/// `None` for another expression (`_coefficients`).
fn coefficients_of(e: &Basic, x: &Basic) -> PolyResult<Option<Coefficients>> {
    if polynomial_like(e, std::slice::from_ref(x), Polynomial) != Some(true) || e.free_symbols().iter().any(|s| s != x)
    {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = match Poly::new(e, std::slice::from_ref(x)).and_then(|p| p.all_coeffs()) {
        Ok(found) => found,
        Err(PolyError::TimeLimit(message)) => return Err(PolyError::TimeLimit(message)),
        Err(PolyError::NotImplemented(m)) if m.starts_with(crate::error::NOT_PORTED_PREFIX) => {
            return Err(PolyError::NotImplemented(m))
        }
        Err(_) => return Ok(None),
    };
    Ok(coefficients
        .iter()
        .map(|c| c.as_rational().filter(|_| c.is_rational_class()).cloned())
        .collect())
}

/// Whether `e` is an entire function of `x` built from polynomials and `exp`,
/// `sin`, `cos`, `sinh`, `cosh` (`_entire`).
fn entire(e: &Basic, x: &Basic) -> PolyResult<bool> {
    if !e.has(x) || coefficients_of(e, x)?.is_some() {
        return Ok(true);
    }
    let of_functions: bool = [
        Function::Exp,
        Function::Sin,
        Function::Cos,
        Function::Sinh,
        Function::Cosh,
    ]
    .iter()
    .any(|f| e.is_function(*f));
    if e.is_add() || e.is_mul() || of_functions {
        for a in e.args() {
            if !entire(a, x)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let exponent: &Basic = &e.args()[1];
        return Ok(is_integer_class(exponent)
            && is(exponent, Predicate::positive) == Some(true)
            && entire(&e.args()[0], x)?);
    }
    Ok(false)
}

/// Collect the polynomials of `e`; `false` when `e` is not of the forms
/// handled (`_structure`).
fn structure_of(e: &Basic, x: &Basic, found: &mut Structure) -> PolyResult<bool> {
    if !e.has(x) || entire(e, x)? {
        return Ok(true);
    }
    if e.is_add() || e.is_mul() {
        for a in e.args() {
            if !structure_of(a, x, found)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if e.is_pow() {
        let (base, exponent) = (&e.args()[0], &e.args()[1]);
        if !exponent.is_rational_class() {
            return Ok(false);
        }
        let integer: bool = is_integer_class(exponent);
        if integer && is(exponent, Predicate::positive) == Some(true) {
            return structure_of(base, x, found);
        }
        let Some(p) = coefficients_of(base, x)? else {
            return Ok(false);
        };
        if integer {
            found.denominators.push(p);
        } else {
            found.branched.push(p);
        }
        return Ok(true);
    }
    if e.is_function(Function::Log) {
        let (numerator, denominator) = as_numer_denom(&e.args()[0])?;
        let (Some(p), Some(q)) = (coefficients_of(&numerator, x)?, coefficients_of(&denominator, x)?) else {
            return Ok(false);
        };
        found.branched.push(p);
        if q.len() > 1 {
            found.branched.push(q);
        }
        return Ok(true);
    }
    Ok(false)
}

/// A candidate singularity: its algebraic number, its expression and its
/// squared modulus (`_Candidate`).
#[derive(Clone)]
struct Candidate {
    number: Arc<Algebraic>,
    value: Basic,
    modulus2: Algebraic,
}

/// `_primitive_integer`.
fn primitive_integer(p: &[Rat]) -> Vec<Int> {
    let mut denominator: Int = Int::ONE;
    for c in p {
        denominator = lcm(&denominator, &denom(c));
    }
    let mut integers: Vec<Int> = p.iter().map(|c| numer(c) * (&denominator / denom(c))).collect();
    let mut content: Int = Int::ZERO;
    for i in &integers {
        content = gcd(&content, i);
    }
    if !content.is_zero() {
        integers = integers.into_iter().map(|i| i / &content).collect();
    }
    if integers[0] > Int::ZERO {
        integers
    } else {
        integers.into_iter().map(|i| -i).collect()
    }
}

/// The distinct roots of `p` other than 0, exactly (`_roots`).
fn roots_of(p: &[Rat], x: &Basic) -> PolyResult<Option<Vec<Candidate>>> {
    let expression: Basic = polynomial_expr(p, x)?;
    if p.len() <= 1 {
        return Ok(Some(Vec::new()));
    }
    let listed: Option<Vec<Basic>> = attempt_within(time_limit(), || {
        crate::polys::complexrootof::all_roots(&expression, Some(x), false)
    })?;
    let Some(listed) = listed else {
        return Ok(None);
    };
    let mut found: Vec<Candidate> = Vec::new();
    for root in listed {
        let Some(number) = crate::polys::complexrootof::algebraic_number(&root)? else {
            return Ok(None);
        };
        if number.is_zero() || known_number(&number, &found)? {
            continue;
        }
        let value: Basic = crate::polys::roots::radical_form(&root)?.unwrap_or(root);
        let modulus2: Algebraic = number.mul(&number.conjugate())?;
        found.push(Candidate {
            number,
            value,
            modulus2,
        });
    }
    Ok(Some(found))
}

/// Whether the number is that of one of the candidates.
fn known_number(number: &Algebraic, candidates: &[Candidate]) -> PolyResult<bool> {
    for c in candidates {
        if number.equals(&c.number)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The multiplicity of the algebraic `number` as a root of `p` (exact: the
/// powers of its minimal polynomial which divide `p`) (`_multiplicity`).
fn multiplicity_of(p: &[Rat], number: &Algebraic) -> PolyResult<usize> {
    let minimal: Coefficients = number.minpoly().iter().map(rat_from_int).collect();
    let mut count: usize = 0;
    let mut current: Coefficients = p.to_vec();
    while current.len() >= minimal.len() {
        if nonzero_polynomial(&dup_rem(&current, &minimal, &QQ)?) {
            break;
        }
        current = dup_quo(&current, &minimal, &QQ)?;
        count += 1;
    }
    Ok(count)
}

/// `found[index] += p`.
fn accumulate(found: &mut Monomials, index: (Basic, Radicals), p: Coefficients) {
    match found.iter_mut().find(|(known, _)| *known == index) {
        Some(entry) => entry.1 = dup_add(&entry.1, &p, &QQ),
        None => found.push((index, p)),
    }
}

/// `exponents[b] += f`.
fn add_exponent(exponents: &mut Radicals, b: &[Rat], f: &Rat) {
    match exponents.iter_mut().find(|(known, _)| known == b) {
        Some(entry) => entry.1 += f.clone(),
        None => exponents.push((b.to_vec(), f.clone())),
    }
}

/// The radicals which are left, in one order (the Python sorts by the text:
/// the order is only that of a key).
fn sorted_radicals(mut radicals: Radicals) -> Radicals {
    radicals.retain(|(_, f)| !f.is_zero());
    radicals.sort();
    radicals
}

fn unit_monomial() -> Monomials {
    vec![((Basic::one(), Vec::new()), vec![Rat::ONE])]
}

/// The arithmetic of the local expansions at `sigma`: a symbol `t` for an
/// irrational `sigma`, every rational function of `t` reduced modulo the
/// minimal polynomial (an exact computation in the number field, where a number
/// which vanishes is 0), `sigma` itself for a rational one (`_Field`).
struct Field {
    candidate: Candidate,
    symbol: Option<Basic>,
    minimal: Coefficients,
}

impl Field {
    fn new(c: &Candidate) -> Field {
        Field {
            candidate: c.clone(),
            symbol: if c.number.is_rational() {
                None
            } else {
                Some(Dummy::new("t", &[]).0)
            },
            minimal: c.number.minpoly().iter().map(rat_from_int).collect(),
        }
    }

    fn point(&self) -> Basic {
        self.symbol.clone().unwrap_or_else(|| self.candidate.value.clone())
    }

    fn reduced_polynomial(&self, p: &[Rat]) -> PolyResult<Coefficients> {
        if p.len() < self.minimal.len() {
            return Ok(p.to_vec());
        }
        dup_rem(p, &self.minimal, &QQ)
    }

    fn product_polynomial(&self, p: &[Rat], q: &[Rat]) -> PolyResult<Coefficients> {
        self.reduced_polynomial(&dup_mul(p, q, &QQ))
    }

    /// A rational function of `t` reduced to a polynomial of degree below that
    /// of the minimal polynomial, `None` for another expression (`_rational`).
    fn rational(&self, e: &Basic) -> OptR {
        let Some(t) = &self.symbol else {
            return Ok(None);
        };
        let (numerator, denominator) = as_numer_denom(e)?;
        let (Some(p), Some(q)) = (coefficients_of(&numerator, t)?, coefficients_of(&denominator, t)?) else {
            return Ok(None);
        };
        let inverse: Coefficients = dup_invert(&self.reduced_polynomial(&q)?, &self.minimal, &QQ)?;
        let reduced: Coefficients = self.product_polynomial(&self.reduced_polynomial(&p)?, &inverse)?;
        Ok(Some(polynomial_expr(&reduced, t)?))
    }

    /// `e` with its rational functions of `t` reduced modulo the minimal
    /// polynomial: in a sum each term, in a product the rational factors
    /// together, under a root its radicand (the integer part of the exponent
    /// taken out), so that equal radicands cancel (`reduced`).
    fn reduced(&self, e: &Basic) -> R {
        let Some(t) = &self.symbol else {
            return Ok(e.clone());
        };
        if !e.has(t) {
            return Ok(e.clone());
        }
        if let Some(rational) = self.rational(e)? {
            return Ok(rational);
        }
        if e.is_add() {
            let terms: Vec<Basic> = e.args().iter().map(|a| self.reduced(a)).collect::<PolyResult<_>>()?;
            return add(&terms);
        }
        if !e.is_mul() && !e.is_pow() {
            return self.rebuilt(e);
        }
        let mut rational_part: Vec<Basic> = Vec::new();
        let mut radicals: Vec<(Basic, Rat)> = Vec::new();
        let mut others: Vec<Basic> = Vec::new();
        for factor in factors_of(e) {
            if !factor.has(t) {
                others.push(factor);
                continue;
            }
            if self.rational(&factor)?.is_some() {
                rational_part.push(factor);
                continue;
            }
            if factor.is_pow() {
                if let Some(exponent) = factor.args()[1].as_rational() {
                    let base: Basic = self.reduced(&factor.args()[0])?;
                    let whole: Int = crate::numbers::rat_floor(exponent);
                    rational_part.push(pow(&base, &Basic::integer(whole.clone()))?);
                    let rest: Rat = exponent - rat_from_int(&whole);
                    match radicals.iter_mut().find(|(known, _)| *known == base) {
                        Some(entry) => entry.1 += rest,
                        None => radicals.push((base, rest)),
                    }
                    continue;
                }
            }
            others.push(self.rebuilt(&factor)?);
        }
        let whole: Basic = mul(&rational_part)?;
        let mut factors: Vec<Basic> = vec![if rational_part.is_empty() {
            Basic::one()
        } else {
            self.rational(&whole)?.unwrap_or(whole)
        }];
        for (base, exponent) in &radicals {
            factors.push(pow(base, &number(exponent))?);
        }
        factors.extend(others);
        mul(&factors)
    }

    /// `_rebuilt`.
    fn rebuilt(&self, e: &Basic) -> R {
        let Some(t) = &self.symbol else {
            return Ok(e.clone());
        };
        let mut rules: HashMap<Basic, Basic> = HashMap::new();
        for a in e.args() {
            if a.has(t) {
                rules.insert(a.clone(), self.reduced(a)?);
            }
        }
        if rules.is_empty() {
            return Ok(e.clone());
        }
        xreplace_evaluated(e, &rules)
    }

    /// A reduced expression at `t = sigma` (`value`).
    fn value(&self, e: &Basic) -> R {
        match &self.symbol {
            None => Ok(e.clone()),
            Some(t) => subs(&self.reduced(e)?, t, &self.candidate.value),
        }
    }

    /// Whether `e` is 0 at `t = sigma`: exactly when it is one monomial or none
    /// ([`Field::split`]) or a rational function of `t`, else `false` when its
    /// value is reliably not 0, `None` when it is not decided (`is_zero`).
    fn is_zero(&self, e: &Basic) -> PolyResult<Option<bool>> {
        if let Some(monomials) = self.split(e)?.filter(|m| m.len() <= 1) {
            return Ok(Some(monomials.is_empty()));
        }
        let reduced: Basic = self.reduced(e)?;
        if reduced == Basic::zero() {
            return Ok(Some(true));
        }
        Ok(if self.nonzero(&reduced)? { Some(false) } else { None })
    }

    /// Whether `e` is not 0 at `t = sigma`: exactly for a rational function of
    /// `t`, else by its value with a reliable precision (`nonzero`).
    fn nonzero(&self, e: &Basic) -> PolyResult<bool> {
        if let Some(rational) = self.rational(e)? {
            return Ok(rational != Basic::zero());
        }
        if is(e, Predicate::zero) == Some(false) {
            return Ok(true);
        }
        let zero = crate::core::evalf::Real::ZERO;
        Ok(
            crate::numeric::reliable_value(&self.value(e)?, 30, &[]).is_some_and(|found| {
                let (re, im) = crate::core::evalf::parts(&found);
                re != zero || im != zero
            }),
        )
    }

    /// `_polynomial_value`.
    fn polynomial_value(&self, p: &[Rat]) -> R {
        expand_default(&polynomial_expr(p, &self.candidate.value)?)
    }

    /// `p**k` reduced (`k` negative: the inverse) (`_power`).
    fn power(&self, p: &[Rat], k: i64) -> PolyResult<Coefficients> {
        let reduced: Coefficients = self.reduced_polynomial(p)?;
        let base: Coefficients = if k >= 0 {
            reduced
        } else {
            dup_invert(&reduced, &self.minimal, &QQ)?
        };
        let mut found: Coefficients = vec![Rat::ONE];
        for _ in 0..k.unsigned_abs() {
            crate::timeout::check()?;
            found = self.product_polynomial(&found, &base)?;
        }
        Ok(found)
    }

    /// `e` as a sum of monomials `u*R(t)*prod(b_i(t)**e_i)`, `u` free of `t`,
    /// `R` and `b_i` polynomials reduced modulo the minimal polynomial, `0 < e_i
    /// < 1`: the polynomials `R` by the pairs (`u`, radicals). `None` when `e`
    /// is not of this form (sums, products, integer powers of these, rational
    /// powers of polynomials in `t`) (`split`).
    fn split(&self, e: &Basic) -> PolyResult<Option<Monomials>> {
        if self.symbol.is_none() {
            // a rational sigma: the coefficients are numbers
            let value: Basic = expand_default(e)?;
            if value == Basic::zero() {
                return Ok(Some(Vec::new()));
            }
            if is(&value, Predicate::zero) != Some(false) {
                return Ok(None);
            }
            return Ok(Some(vec![((value, Vec::new()), vec![Rat::ONE])]));
        }
        Ok(self.monomials(e)?.map(|mut found| {
            found.retain(|(_, p)| nonzero_polynomial(p));
            found
        }))
    }

    /// `_monomials`.
    fn monomials(&self, e: &Basic) -> PolyResult<Option<Monomials>> {
        let t: &Basic = match &self.symbol {
            Some(t) if e.has(t) => t,
            _ => {
                let (rational, rest) = as_coeff_mul(e);
                let Some(r) = rational.as_rational().filter(|_| rational.is_rational_class()) else {
                    return Ok(None);
                };
                if r.is_zero() {
                    return Ok(Some(Vec::new()));
                }
                return Ok(Some(vec![((rest, Vec::new()), vec![r.clone()])]));
            }
        };
        if let Some(p) = coefficients_of(e, t)? {
            return Ok(Some(vec![((Basic::one(), Vec::new()), self.reduced_polynomial(&p)?)]));
        }
        if e.is_add() {
            let mut total: Monomials = Vec::new();
            for a in e.args() {
                let Some(part) = self.monomials(a)? else {
                    return Ok(None);
                };
                for (index, q) in part {
                    accumulate(&mut total, index, q);
                }
            }
            return Ok(Some(total));
        }
        if e.is_mul() {
            let mut product: Monomials = unit_monomial();
            for a in e.args() {
                let Some(part) = self.monomials(a)? else {
                    return Ok(None);
                };
                let Some(next) = self.product(&product, &part)? else {
                    return Ok(None);
                };
                product = next;
            }
            return Ok(Some(product));
        }
        if !e.is_pow() || !e.args()[1].is_rational_class() {
            return Ok(None);
        }
        let Some(exponent) = e.args()[1].as_rational() else {
            return Ok(None);
        };
        if let Some(base) = coefficients_of(&e.args()[0], t)? {
            let key: Coefficients = self.reduced_polynomial(&base)?;
            if !nonzero_polynomial(&key) {
                return Ok(None);
            }
            let whole: Int = div_floor(&numer(exponent), &denom(exponent));
            let fraction: Rat = exponent - rat_from_int(&whole);
            let Ok(whole) = i64::try_from(&whole) else {
                return Ok(None);
            };
            let polynomial: Coefficients = self.power(&key, whole)?;
            let radicals: Radicals = if fraction.is_zero() {
                Vec::new()
            } else {
                vec![(key, fraction)]
            };
            return Ok(Some(vec![((Basic::one(), radicals), polynomial)]));
        }
        let Some(exponent) = small_integer(&e.args()[1]) else {
            return Ok(None);
        };
        let Some(mut part) = self.monomials(&e.args()[0])? else {
            return Ok(None);
        };
        if exponent < 0 {
            if part.len() != 1 {
                return Ok(None);
            }
            part = self.inverse(&part[0])?;
        }
        let mut power: Monomials = unit_monomial();
        for _ in 0..exponent.unsigned_abs() {
            crate::timeout::check()?;
            let Some(next) = self.product(&power, &part)? else {
                return Ok(None);
            };
            power = next;
        }
        Ok(Some(power))
    }

    /// `_product`.
    fn product(&self, first: &Monomials, second: &Monomials) -> PolyResult<Option<Monomials>> {
        let mut found: Monomials = Vec::new();
        for ((u, above), p) in first {
            for ((v, below), q) in second {
                let mut polynomial: Coefficients = self.product_polynomial(p, q)?;
                let mut radicals: Radicals = above.clone();
                for (b, f) in below {
                    add_exponent(&mut radicals, b, f);
                    for (known, total) in &mut radicals {
                        if known == b && *total >= Rat::ONE {
                            polynomial = self.product_polynomial(&polynomial, b)?;
                            *total -= Rat::ONE;
                        }
                    }
                }
                let (rational, rest) = as_coeff_mul(&mul(&[u.clone(), v.clone()])?);
                let Some(r) = rational.as_rational().filter(|_| rational.is_rational_class()) else {
                    return Ok(None);
                };
                let scaled: Coefficients = polynomial.iter().map(|a| a * r).collect();
                accumulate(&mut found, (rest, sorted_radicals(radicals)), scaled);
            }
        }
        Ok(Some(found))
    }

    /// `_inverse`, of one monomial.
    fn inverse(&self, single: &((Basic, Radicals), Coefficients)) -> PolyResult<Monomials> {
        let ((u, radicals), p) = single;
        let mut polynomial: Coefficients = self.power(p, -1)?;
        let mut inverted: Radicals = Vec::new();
        for (b, f) in radicals {
            // b**(-f) = b**(-1)*b**(1 - f)
            polynomial = self.product_polynomial(&polynomial, &self.power(b, -1)?)?;
            inverted.push((b.clone(), Rat::ONE - f));
        }
        let reciprocal: Basic = quotient(&Basic::one(), u)?;
        let (rational, mut rest) = as_coeff_mul(&reciprocal);
        match rational.as_rational().filter(|_| rational.is_rational_class()) {
            Some(r) => polynomial = polynomial.iter().map(|a| a * r).collect(),
            None => rest = reciprocal,
        }
        Ok(vec![((rest, sorted_radicals(inverted)), polynomial)])
    }

    /// The product of the radicals at `sigma`.
    fn radicals_value(&self, radicals: &Radicals) -> R {
        let mut factors: Vec<Basic> = Vec::new();
        for (b, f) in radicals {
            factors.push(pow(&self.polynomial_value(b)?, &number(f))?);
        }
        mul(&factors)
    }

    /// `e/d` at `sigma`, computed monomial by monomial in the number field when
    /// `d` is one monomial ([`Field::split`]) (`ratio`).
    fn ratio(&self, e: &Basic, d: &Basic) -> OptR {
        let (Some(numerator), Some(denominator)) = (self.split(e)?, self.split(d)?) else {
            return Ok(None);
        };
        let [((rest, below), polynomial)] = denominator.as_slice() else {
            return Ok(None);
        };
        let inverse: Coefficients = self.power(polynomial, -1)?;
        let mut terms: Vec<Basic> = Vec::new();
        for ((u, above), p) in &numerator {
            let mut q: Coefficients = self.product_polynomial(p, &inverse)?;
            let mut exponents: Radicals = above.clone();
            for (b, f) in below {
                add_exponent(&mut exponents, b, &-f.clone());
            }
            for (b, f) in &mut exponents {
                if *f < Rat::ZERO {
                    q = self.product_polynomial(&q, &self.power(b, -1)?)?;
                    *f += Rat::ONE;
                }
            }
            exponents.retain(|(_, f)| !f.is_zero());
            terms.push(mul(&[
                quotient(u, rest)?,
                self.polynomial_value(&q)?,
                self.radicals_value(&exponents)?,
            ])?);
        }
        Ok(Some(expand_default(&add(&terms)?)?))
    }

    /// `d` at `sigma` when it is one monomial ([`Field::split`])
    /// (`monomial_value`).
    fn monomial_value(&self, d: &Basic) -> OptR {
        let Some(found) = self.split(d)? else {
            return Ok(None);
        };
        let [((rest, radicals), polynomial)] = found.as_slice() else {
            return Ok(None);
        };
        Ok(Some(mul(&[
            rest.clone(),
            expand_default(&self.polynomial_value(polynomial)?)?,
            self.radicals_value(radicals)?,
        ])?))
    }
}

/// `p(sigma*(1 - s))` as a polynomial in `s` with coefficients reduced in the
/// number field: those which vanish because `sigma` is a root of `p` are exact
/// zeros (checked against the multiplicity, found by division by the minimal
/// polynomial) (`_local_polynomial`).
fn local_polynomial(p: &[Rat], field: &Field, s: &Basic) -> R {
    let point: Basic = mul(&[field.point(), sub(&Basic::one(), s)?])?;
    let value: Basic = expand_default(&polynomial_expr(p, &point)?)?;
    if !value.has(s) {
        return field.reduced(&value);
    }
    let coefficients: Vec<Basic> = Poly::new(&value, std::slice::from_ref(s))?
        .all_coeffs()?
        .iter()
        .rev()
        .map(|a| field.reduced(a))
        .collect::<PolyResult<_>>()?;
    let zeros: usize = multiplicity_of(p, &field.candidate.number)?;
    if coefficients.iter().take(zeros).any(|c| *c != Basic::zero()) {
        return Err(arithmetic_error(
            "a coefficient which vanishes at a root was not reduced to 0".to_string(),
        ));
    }
    let mut terms: Vec<Basic> = Vec::new();
    for (i, c) in coefficients.iter().enumerate().skip(zeros) {
        terms.push(mul(&[c.clone(), pow(s, &Basic::int(i as i64))?])?);
    }
    add(&terms)
}

/// `e` at `x = sigma*(1 - s)` with every polynomial in `x` written exactly in
/// powers of `s` ([`local_polynomial`]); with `generic`, its coefficients which
/// are not rational numbers are replaced by symbols, recorded there (the series
/// of the core is much faster on symbols than on polynomials in `t`)
/// (`_localized`).
fn localized(e: &Basic, x: &Basic, field: &Field, s: &Basic, mut generic: Option<&mut Vec<(Basic, Basic)>>) -> R {
    if !e.has(x) {
        return Ok(e.clone());
    }
    if let Some(p) = coefficients_of(e, x)? {
        let local: Basic = local_polynomial(&p, field, s)?;
        let Some(generic) = generic else {
            return Ok(local);
        };
        let coefficients: Vec<Basic> = if local.has(s) {
            let mut found: Vec<Basic> = Poly::new(&local, std::slice::from_ref(s))?.all_coeffs()?;
            found.reverse();
            found
        } else {
            vec![local]
        };
        let mut terms: Vec<Basic> = Vec::new();
        for (i, c) in coefficients.into_iter().enumerate() {
            if c == Basic::zero() {
                continue;
            }
            let written: Basic = if c.is_rational_class() {
                c
            } else if let Some((symbol, _)) = generic.iter().find(|(_, value)| *value == c) {
                symbol.clone()
            } else {
                let symbol: Basic = Dummy::new("c", &[]).0;
                generic.push((symbol.clone(), c));
                symbol
            };
            terms.push(mul(&[written, pow(s, &Basic::int(i as i64))?])?);
        }
        return add(&terms);
    }
    let mut rules: HashMap<Basic, Basic> = HashMap::new();
    for a in e.args() {
        if a.has(x) {
            rules.insert(a.clone(), localized(a, x, field, s, generic.as_deref_mut())?);
        }
    }
    xreplace_evaluated(e, &rules)
}

/// Whether the bases of the powers of `e` with exponents which are not
/// nonnegative integers and the arguments of its logarithms are not 0 at `t =
/// sigma`: the series computed with symbols for the coefficients (whose leading
/// coefficients the core takes nonzero) is then the series of the function
/// (`_defined`).
fn defined(e: &Basic, field: &Field) -> PolyResult<bool> {
    for node in e.atoms(Some(&|n: &Basic| n.is_pow() || n.is_function(Function::Log))) {
        if node.is_pow() {
            let exponent: &Basic = &node.args()[1];
            if is_integer_class(exponent) && is(exponent, Predicate::negative) == Some(false) {
                continue;
            }
        }
        if !field.nonzero(&node.args()[0])? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `coefficient*s**exponent*log(s)**logs`; `raw` is the coefficient in the
/// symbol of the number field ([`Field`]), its value at `sigma` is
/// [`Local::value`] (`_Term`).
#[derive(Clone)]
struct Term {
    raw: Basic,
    exponent: Rat,
    logs: i64,
}

impl Term {
    /// Whether the term is a nonnegative integer power.
    fn regular(&self) -> bool {
        rat_is_integer(&self.exponent) && self.exponent >= Rat::ZERO && self.logs == 0
    }

    /// Whether the term grows faster than the other as `s` tends to 0.
    fn worse_than(&self, other: &Term) -> bool {
        self.exponent < other.exponent || (self.exponent == other.exponent && self.logs > other.logs)
    }
}

/// A local expansion: its terms and the exponent `K` (and log power) of its
/// remainder `O(s**K)`, `None` when it is exact (`_Local`).
struct Local {
    terms: Vec<Term>,
    remainder: Option<Rat>,
    remainder_logs: i64,
    field: Field,
}

impl Local {
    fn bounded_remainder(&self) -> bool {
        self.remainder.as_ref().map_or(true, |k| *k >= Rat::ZERO)
    }

    /// Whether the expansion is a power series (no singularity) (`analytic`).
    fn analytic(&self) -> bool {
        self.terms.iter().all(Term::regular) && self.bounded_remainder()
    }

    /// `singular_terms`.
    fn singular_terms(&self) -> Vec<&Term> {
        self.terms.iter().filter(|t| !t.regular()).collect()
    }

    /// Whether the singular part is a finite sum of negative integer powers (a
    /// pole) and the rest a power series (`poles_only`).
    fn poles_only(&self) -> bool {
        self.terms.iter().all(|t| rat_is_integer(&t.exponent) && t.logs == 0) && self.bounded_remainder()
    }

    /// The coefficient of `t` at `sigma` (`value`).
    fn value(&self, t: &Term) -> R {
        let value: Basic = match self.field.monomial_value(&t.raw)? {
            Some(monomial) => monomial,
            None => self.field.value(&t.raw)?,
        };
        simplified(&value)
    }

    /// The singular term of least exponent (most logs) (`leading`).
    fn leading(&self) -> Option<&Term> {
        self.singular_terms()
            .into_iter()
            .reduce(|best, t| if t.worse_than(best) { t } else { best })
    }
}

/// `(c, e, m)` with `term = c*s**e*log(s)**m`, `e` rational (`_term_parts`).
fn term_parts(term: &Basic, s: &Basic) -> PolyResult<Option<(Basic, Rat, i64)>> {
    let is_log = |e: &Basic| e.is_function(Function::Log) && e.args()[0] == *s;
    let mut coefficient: Vec<Basic> = Vec::new();
    let mut exponent: Rat = Rat::ZERO;
    let mut logs: i64 = 0;
    for factor in factors_of(term) {
        if !factor.has(s) {
            coefficient.push(factor);
        } else if factor == *s {
            exponent += Rat::ONE;
        } else if factor.is_pow() && factor.args()[0] == *s && factor.args()[1].is_rational_class() {
            match factor.args()[1].as_rational() {
                Some(e) => exponent += e.clone(),
                None => return Ok(None),
            }
        } else if is_log(&factor) {
            logs += 1;
        } else if factor.is_pow() && is_log(&factor.args()[0]) {
            match small_integer(&factor.args()[1]) {
                Some(p) if p > 0 => logs += p,
                _ => return Ok(None),
            }
        } else {
            return Ok(None);
        }
    }
    Ok(Some((mul(&coefficient)?, exponent, logs)))
}

/// `found[key] += value`.
fn add_to_scale(found: &mut Vec<((Rat, i64), Basic)>, key: (Rat, i64), value: &Basic) -> PolyResult<()> {
    match found.iter_mut().find(|(known, _)| *known == key) {
        Some(entry) => entry.1 = add(&[entry.1.clone(), value.clone()])?,
        None => found.push((key, value.clone())),
    }
    Ok(())
}

/// The expansion of `f` at `x = sigma*(1 - s)`, `s -> 0+`, to `O(s**count)`
/// (`_local_expansion`).
fn local_expansion(f: &Basic, x: &Basic, c: &Candidate, count: i64) -> PolyResult<Option<Local>> {
    let s: Basic = Dummy::new("s", &[(Predicate::positive, true)]).0;
    let zero: Basic = Basic::zero();
    let field: Field = Field::new(c);
    let mut generic: Vec<(Basic, Basic)> = Vec::new();
    let symbols: Option<&mut Vec<(Basic, Basic)>> = field.symbol.as_ref().map(|_| &mut generic);
    let local: Basic = match localized(f, x, &field, &s, symbols) {
        Ok(local) => local,
        Err(PolyError::Arithmetic(_) | PolyError::ZeroDivision(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut found: Option<Basic> = series_within(&local, &s, &zero, count)?;
    if !generic.is_empty() {
        if let Some(series) = found {
            let rules: HashMap<Basic, Basic> = generic.iter().cloned().collect();
            let written: Basic = xreplace_evaluated(&series, &rules)?;
            found = if defined(&written, &field)? {
                Some(written)
            } else {
                None
            };
        }
        if found.is_none() {
            // the polynomials of t themselves
            found = series_within(&localized(f, x, &field, &s, None)?, &s, &zero, count)?;
        }
    }
    let Some(found) = found else {
        return Ok(None);
    };
    // log(1/s) is -log(s)
    let found: Basic = logs_of_reciprocals(&found, &s)?;
    let mut terms: Vec<((Rat, i64), Basic)> = Vec::new();
    let mut remainder: Option<Rat> = None;
    let mut remainder_logs: i64 = 0;
    for term in terms_of(&found) {
        if is_order(&term) {
            let Some((_, exponent, logs)) = term_parts(&order::parts(&term).0, &s)? else {
                return Ok(None);
            };
            remainder = Some(exponent);
            remainder_logs = logs;
            continue;
        }
        if let Some((coefficient, exponent, logs)) = term_parts(&term, &s)? {
            add_to_scale(&mut terms, (exponent, logs), &coefficient)?;
            continue;
        }
        for piece in terms_of(&expand_method(&term)?) {
            let Some((coefficient, exponent, logs)) = term_parts(&piece, &s)? else {
                return Ok(None);
            };
            add_to_scale(&mut terms, (exponent, logs), &coefficient)?;
        }
    }
    let mut listed: Vec<Term> = Vec::new();
    for ((exponent, logs), coefficient) in terms {
        // exact for no monomial or one (a nonzero polynomial reduced modulo the minimal polynomial times radicals
        // of such polynomials is not 0)
        match field.is_zero(&coefficient)? {
            // a coefficient whose vanishing is not decided: the exponent of the term is not known
            None => return Ok(None),
            Some(true) => {}
            Some(false) => listed.push(Term {
                raw: coefficient,
                exponent,
                logs,
            }),
        }
    }
    Ok(Some(Local {
        terms: listed,
        remainder,
        remainder_logs,
        field,
    }))
}

fn radsimp_within(e: &Basic) -> OptR {
    attempt_within(time_limit(), || crate::simplify::radsimp::radsimp(e, true, 4))
}

/// `e` with its radicals simplified (`radsimp`) when that is shorter
/// (`_simplified`).
fn simplified(e: &Basic) -> R {
    if !is_number(e) || !e.preorder().iter().any(Basic::is_pow) {
        return Ok(e.clone());
    }
    let size = |v: &Basic| v.to_string().chars().count();
    Ok(radsimp_within(e)?
        .filter(|simpler| size(simpler) <= size(e))
        .unwrap_or_else(|| e.clone()))
}

/// Whether every radicand and argument of a logarithm is positive on the
/// segment from 0 to the real candidate (`sigma` excluded): the formula with
/// the principal branches is then the continuation of the power series along it
/// (`_cut_free`).
fn cut_free(branched: &[Coefficients], c: &Candidate) -> PolyResult<bool> {
    let sigma: &Algebraic = &c.number;
    let positive: bool = sigma.sign()? > 0;
    for p in branched {
        if p.last().map_or(true, |constant| *constant <= Rat::ZERO) {
            return Ok(false);
        }
        for root in algebraic_roots(&primitive_integer(p))? {
            if !root.is_real() || root.equals(sigma)? {
                continue;
            }
            let between: bool = if positive {
                root.sign()? >= 0 && root.compare(sigma)? < 0
            } else {
                root.sign()? <= 0 && root.compare(sigma)? > 0
            };
            if between {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// `_analytic_at_zero`.
fn analytic_at_zero(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let Some(found) = series_within(f, x, &Basic::zero(), 2)? else {
        return Ok(false);
    };
    for term in terms_of(&found) {
        if is_order(&term) {
            continue;
        }
        match term_parts(&term, x)? {
            Some((_, exponent, 0)) if rat_is_integer(&exponent) && exponent >= Rat::ZERO => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// The candidates grouped by equal moduli, by increasing modulus (`_groups`).
fn groups_of(candidates: Vec<Candidate>) -> PolyResult<Vec<Vec<Candidate>>> {
    let mut groups: Vec<Vec<Candidate>> = Vec::new();
    for c in candidates {
        let mut position: usize = 0;
        let mut equal: bool = false;
        while position < groups.len() {
            let comparison: i32 = c.modulus2.compare(&groups[position][0].modulus2)?;
            if comparison <= 0 {
                equal = comparison == 0;
                break;
            }
            position += 1;
        }
        if equal {
            groups[position].push(c);
        } else {
            groups.insert(position, vec![c]);
        }
    }
    Ok(groups)
}

/// `1/sigma` in a simple form (`_reciprocal`).
fn reciprocal(c: &Candidate) -> R {
    let value: Basic = quotient(&Basic::one(), &c.value)?;
    Ok(radsimp_within(&value)?.unwrap_or(value))
}

/// `_modulus`.
fn modulus(c: &Candidate) -> R {
    let value: Basic = crate::functions::elementary::complexes::abs_(&c.value)?;
    Ok(radsimp_within(&value)?.unwrap_or(value))
}

/// The coefficients `e_k` of `gamma(n - alpha)/gamma(n + 1) = n**(-alpha -
/// 1)*(e_0 + e_1/n + ...)`, from the expansion of the logarithm of the gamma
/// function ([DLMF] 5.11.8): `log gamma(n + a) - log gamma(n + 1) = (a -
/// 1)*log(n) + sum((-1)**(k + 1)*(B_{k+1}(a) - B_{k+1}(1))/(k*(k + 1)*n**k))`,
/// `B` the Bernoulli polynomials (`_gamma_quotient`).
fn gamma_quotient(alpha: &Rat, count: usize) -> PolyResult<Vec<Rat>> {
    let bernoulli = |m: usize, a: &Rat| -> PolyResult<Rat> {
        let mut total: Rat = Rat::ZERO;
        for j in 0..=m {
            let b: Rat = if j == 1 {
                rat(-1, 2)
            } else {
                crate::functions::special::zeta_functions::bernoulli_number(j as u64)?
            };
            total += rat_from_int(&comb(&Int::from(m), j as u64)?) * b * a.pow((m - j) as isize);
        }
        Ok(total)
    };
    let a: Rat = -alpha.clone();
    let mut logarithm: Vec<Rat> = vec![Rat::ZERO];
    for k in 1..count {
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        let difference: Rat = bernoulli(k + 1, &a)? - bernoulli(k + 1, &Rat::ONE)?;
        logarithm.push(rat(sign, (k * (k + 1)) as i64) * difference);
    }
    let mut found: Vec<Rat> = vec![Rat::ONE];
    for m in 1..count {
        let mut total: Rat = Rat::ZERO;
        for k in 1..=m {
            total += rat(k as i64, 1) * &logarithm[k] * &found[m - k];
        }
        found.push(total / rat(m as i64, 1));
    }
    Ok(found)
}

/// `[x**n] (1 - x/sigma)**alpha*log(1 - x/sigma)**m` without the factor
/// `sigma**(-n)`, to the terms in `n` above `n**cutoff`, and the exponent of
/// its remainder (`None` when the coefficient is exact) (`_transfer`).
fn transfer(t: &Term, n: &Basic, cutoff: &Rat) -> PolyResult<Option<(Basic, Option<Rat>)>> {
    let alpha: &Rat = &t.exponent;
    let exponent: Basic = number(alpha);
    let integer: bool = rat_is_integer(alpha);
    if t.logs == 0 && integer {
        if *alpha >= Rat::ZERO {
            return Ok(Some((Basic::zero(), None)));
        }
        let Ok(j) = i64::try_from(&-numer(alpha)) else {
            return Ok(None);
        };
        // binomial(n + j - 1, j - 1) = (n + 1)*...*(n + j - 1)/(j - 1)!
        let mut factors: Vec<Basic> = Vec::new();
        for i in 1..j {
            factors.push(add(&[n.clone(), Basic::int(i)])?);
        }
        let value: Basic = quotient(
            &expand_method(&mul(&factors)?)?,
            &Basic::integer(factorial((j - 1) as u64)?),
        )?;
        return Ok(Some((value, None)));
    }
    // the expansion of gamma(n - a)/(gamma(n + 1)*gamma(-a)) in n, with 1/gamma(-a) = -sin(pi*a)*gamma(1 + a)/pi,
    // differentiated m times in a at a = alpha
    let order: Rat = -alpha.clone() - Rat::ONE;
    let Ok(count) = i64::try_from(&rat_ceil(&(&order - cutoff))) else {
        return Ok(None);
    };
    let count: usize = count.max(1) as usize;
    let over_powers = |coefficients: &[Basic]| -> R {
        let mut terms: Vec<Basic> = Vec::new();
        for (k, e) in coefficients.iter().take(count).enumerate() {
            terms.push(quotient(e, &pow(n, &Basic::int(k as i64))?)?);
        }
        add(&terms)
    };
    let value: Basic = if t.logs == 0 {
        let coefficients: Vec<Basic> = gamma_quotient(alpha, count)?.iter().map(number).collect();
        let whole: Basic = mul(&[pow(n, &number(&order))?, over_powers(&coefficients)?])?;
        expand_method(&quotient(&whole, &gamma(&neg(&exponent)?)?)?)?
    } else {
        let a: Basic = Dummy::new("a", &[]).0;
        let ratio: Basic = quotient(&gamma(&sub(n, &a)?)?, &gamma(&add(&[n.clone(), Basic::one()])?)?)?;
        let Some(found) = crate::series::stirling::stirling_expansion(&ratio, n, count)?.filter(|f| f.is_power_like())
        else {
            return Ok(None);
        };
        // 1/gamma(-a), written so that it is defined at a = alpha: -sin(pi*a)*gamma(1 + a)/pi at the
        // nonnegative integers
        let reciprocal: Basic = if integer && *alpha >= Rat::ZERO {
            let wave: Basic = crate::functions::elementary::trigonometric::sin(&mul(&[Basic::pi(), a.clone()])?)?;
            quotient(
                &mul(&[Basic::negative_one(), wave, gamma(&add(&[Basic::one(), a.clone()])?)?])?,
                &Basic::pi(),
            )?
        } else {
            quotient(&Basic::one(), &gamma(&neg(&a)?)?)?
        };
        let whole: Basic = mul(&[
            pow(n, &sub(&neg(&a)?, &Basic::one())?)?,
            over_powers(&found.coefficients)?,
            reciprocal,
            found.constant,
            found.rest,
        ])?;
        let derivative: Basic = crate::core::function::diff(&whole, &[(a.clone(), t.logs as u64)])?;
        expand_method(&subs(&derivative, &a, &exponent)?)?
    };
    let mut kept: Vec<Basic> = Vec::new();
    for term in terms_of(&value) {
        let Some((_, scale, _)) = term_parts(&term, n)? else {
            return Ok(None);
        };
        if scale > *cutoff {
            kept.push(term);
        }
    }
    Ok(Some((add(&kept)?, Some(order - rat(count as i64, 1)))))
}

/// `O(bound, (n, oo))`, the node.
fn order_node(bound: &Basic, n: &Basic) -> Basic {
    order::node(bound, &[(n.clone(), Basic::oo())])
}

/// `n**scale*log(n)**logs`.
fn scale_expr(n: &Basic, scale: &Rat, logs: i64) -> R {
    mul(&[pow(n, &number(scale))?, pow(&log(n)?, &Basic::int(logs))?])
}

/// The asymptotic expansion of the coefficient of `x**n` in the power series of
/// `f` at 0, as `n` tends to infinity, with a relative error `O(n**(-order))`
/// at a branch point and exact contributions of poles; `None` when `f` is not
/// of the forms handled (see the module) or its dominant singularities are not
/// decided (`coefficient_asymptotic`).
pub fn coefficient_asymptotic(f: &Basic, x: &Basic, n: &Basic, order: i64) -> OptR {
    let mut structure: Structure = Structure::default();
    if !structure_of(f, x, &mut structure)? || !analytic_at_zero(f, x)? {
        return Ok(None);
    }
    if structure.denominators.is_empty() && structure.branched.is_empty() {
        // a polynomial has no coefficients beyond its degree; another entire function is not taken
        return Ok(coefficients_of(f, x)?.map(|_| Basic::zero()));
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    for p in structure.denominators.iter().chain(&structure.branched) {
        let Some(roots) = roots_of(p, x)? else {
            return Ok(None);
        };
        for c in roots {
            if !known_number(&c.number, &candidates)? {
                candidates.push(c);
            }
        }
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    let groups: Vec<Vec<Candidate>> = groups_of(candidates)?;
    let branched: bool = !structure.branched.is_empty();
    for (position, group) in groups.iter().enumerate() {
        if group.len() > MAX_GROUP {
            return Ok(None);
        }
        let mut dominant: Vec<(&Candidate, Local)> = Vec::new();
        for c in group {
            if branched && (!c.number.is_real() || !cut_free(&structure.branched, c)?) {
                return Ok(None);
            }
            let Some(local) = local_expansion(f, x, c, 1)? else {
                return Ok(None);
            };
            if !local.analytic() {
                dominant.push((c, local));
            }
        }
        if dominant.is_empty() {
            continue;
        }
        if dominant.iter().all(|(_, local)| local.poles_only()) {
            return pole_contributions(f, x, n, &dominant, &groups[position + 1..], &structure);
        }
        return branch_contributions(f, x, n, &dominant, order);
    }
    Ok(None)
}

/// The exact contributions of dominant poles and the order of the next
/// singularities (`_pole_contributions`).
fn pole_contributions(
    f: &Basic,
    x: &Basic,
    n: &Basic,
    dominant: &[(&Candidate, Local)],
    rest: &[Vec<Candidate>],
    structure: &Structure,
) -> OptR {
    let r: &Candidate = dominant[0].0;
    let mut total: Vec<Basic> = Vec::new();
    for (c, first) in dominant {
        if !first.leading().is_some_and(|lead| rat_is_integer(&lead.exponent)) {
            return Ok(None);
        }
        let Some(local) = local_expansion(f, x, c, 0)?.filter(Local::poles_only) else {
            return Ok(None);
        };
        let mut contribution: Vec<Basic> = Vec::new();
        for t in local.singular_terms() {
            let Some((found, _)) = transfer(t, n, &Rat::ZERO)? else {
                return Ok(None);
            };
            contribution.push(mul(&[local.value(t)?, found])?);
        }
        total.push(mul(&[pow(&reciprocal(c)?, n)?, add(&contribution)?])?);
    }
    let main: Basic = add(&total)?;
    let with_order = |bound: &Basic| -> OptR { Ok(Some(add(&[main.clone(), order_node(bound, n)])?)) };
    // the next singular group
    for group in rest {
        let mut singular: Vec<(&Candidate, Local)> = Vec::new();
        for c in group {
            if !structure.branched.is_empty() && (!c.number.is_real() || !cut_free(&structure.branched, c)?) {
                return with_order(&midpoint_bound(r, &group[0], n)?);
            }
            let Some(local) = local_expansion(f, x, c, 1)? else {
                return with_order(&midpoint_bound(r, &group[0], n)?);
            };
            if !local.analytic() {
                singular.push((c, local));
            }
        }
        let Some((next_one, _)) = singular.first() else {
            continue;
        };
        let worst: Option<&Term> = singular
            .iter()
            .filter_map(|(_, local)| local.leading())
            .reduce(|worst, term| if term.worse_than(worst) { term } else { worst });
        let Some(worst) = worst else {
            return Ok(None);
        };
        let growth: Basic = geometric(&quotient(&Basic::one(), &modulus(next_one)?)?, n)?;
        let scale: Rat = -worst.exponent.clone() - Rat::ONE;
        return with_order(&mul(&[growth, scale_expr(n, &scale, worst.logs)?])?);
    }
    if structure.branched.is_empty() && is_rational_function(f, x)? {
        return Ok(Some(main));
    }
    let twice: Basic = mul(&[Basic::int(2), modulus(r)?])?;
    with_order(&geometric(&quotient(&Basic::one(), &twice)?, n)?)
}

/// `base**n`, written `q**(-n)` for `base = 1/q` (an order term keeps that
/// form) (`_geometric`).
fn geometric(base: &Basic, n: &Basic) -> R {
    if let Some(value) = base.as_rational().filter(|_| base.is_rational_class()) {
        if numer(value) == Int::ONE {
            return pow(&Basic::integer(denom(value)), &neg(n)?);
        }
    }
    pow(base, n)
}

/// `((|r| + |r2|)/2)**(-n)`: the remainder is analytic in the disc of radius
/// `|r2|` (`_midpoint_bound`).
fn midpoint_bound(r: &Candidate, next_one: &Candidate, n: &Basic) -> R {
    geometric(&quotient(&Basic::int(2), &add(&[modulus(r)?, modulus(next_one)?])?)?, n)
}

/// `_rational`.
fn is_rational_function(f: &Basic, x: &Basic) -> PolyResult<bool> {
    let (numerator, denominator) = as_numer_denom(f)?;
    Ok(coefficients_of(&numerator, x)?.is_some() && coefficients_of(&denominator, x)?.is_some())
}

/// The expansion of the coefficients at dominant singularities which are not
/// all poles, with a relative error `O(n**(-order))`: for each singularity
/// `C*rho**n*n**beta*(1 + c_1/n + ...)`, the quotients `c_k` computed in the
/// number field of `sigma` (`_branch_contributions`).
fn branch_contributions(f: &Basic, x: &Basic, n: &Basic, dominant: &[(&Candidate, Local)], order: i64) -> OptR {
    let mut alpha: Option<Rat> = None;
    for (_, local) in dominant {
        let Some(lead) = local.leading() else {
            return Ok(None);
        };
        if !alpha.as_ref().is_some_and(|least| *least <= lead.exponent) {
            alpha = Some(lead.exponent.clone());
        }
    }
    let Some(alpha) = alpha else {
        return Ok(None);
    };
    let cutoff: Rat = -alpha.clone() - rat(1 + order, 1);
    let Ok(count) = i64::try_from(&rat_ceil(&(alpha + rat(order, 1)))) else {
        return Ok(None);
    };
    let count: i64 = count + 1;
    let mut total: Vec<Basic> = Vec::new();
    let mut logs: i64 = 0;
    for (c, _) in dominant {
        let Some(expansion) = local_expansion(f, x, c, count)? else {
            return Ok(None);
        };
        let field: &Field = &expansion.field;
        if let Some(remainder) = &expansion.remainder {
            if -remainder.clone() - Rat::ONE > cutoff {
                return Ok(None);
            }
        }
        logs = logs.max(expansion.remainder_logs);
        let mut by_scale: Vec<((Rat, i64), Basic)> = Vec::new();
        for t in expansion.singular_terms() {
            let Some((found, _)) = transfer(t, n, &cutoff)? else {
                return Ok(None);
            };
            for term in terms_of(&found) {
                if term == Basic::zero() {
                    continue;
                }
                let Some((coefficient, scale, power)) = term_parts(&term, n)? else {
                    return Ok(None);
                };
                add_to_scale(&mut by_scale, (scale, power), &mul(&[t.raw.clone(), coefficient])?)?;
            }
        }
        let mut kept: Vec<((Rat, i64), Basic)> = Vec::new();
        for (key, value) in by_scale {
            match field.is_zero(&value)? {
                None => return Ok(None),
                Some(true) => {}
                Some(false) => kept.push((key, value)),
            }
        }
        let Some((lead_key, leading)) = kept.iter().reduce(|best, t| if t.0 > best.0 { t } else { best }) else {
            continue;
        };
        let growth: Basic = pow(&reciprocal(c)?, n)?;
        let most_logs: i64 = kept.iter().map(|((_, power), _)| *power).max().unwrap_or(0);
        if most_logs != 0 {
            // with logarithms: the terms as they are, not divided by the first
            let mut terms: Vec<Basic> = Vec::new();
            for ((scale, power), coefficient) in &kept {
                terms.push(mul(&[
                    growth.clone(),
                    simplified(&field.value(coefficient)?)?,
                    scale_expr(n, scale, *power)?,
                ])?);
            }
            let bound: Basic = mul(&[growth, scale_expr(n, &cutoff, most_logs)?])?;
            terms.push(order_node(&bound, n));
            total.push(add(&terms)?);
            continue;
        }
        let value: Basic = simplified(&match field.monomial_value(leading)? {
            Some(monomial) => monomial,
            None => field.value(leading)?,
        })?;
        let mut rest: Vec<Basic> = vec![Basic::one()];
        for (key, coefficient) in &kept {
            if key == lead_key {
                continue;
            }
            let ratio: Basic = simplified(&match field.ratio(coefficient, leading)? {
                Some(exact) => exact,
                None => field.value(&quotient(coefficient, leading)?)?,
            })?;
            if ratio != Basic::zero() {
                rest.push(mul(&[ratio, pow(n, &number(&(&key.0 - &lead_key.0)))?])?);
            }
        }
        rest.push(order_node(&pow(n, &number(&(&cutoff - &lead_key.0)))?, n));
        total.push(mul(&[value, growth, scale_expr(n, &lead_key.0, 0)?, add(&rest)?])?);
    }
    if total.len() <= 1 {
        return Ok(total.pop());
    }
    let growth: Basic = geometric(&quotient(&Basic::one(), &modulus(dominant[0].0)?)?, n)?;
    let bound: Basic = mul(&[growth, scale_expr(n, &cutoff, logs)?])?;
    let mut terms: Vec<Basic> = total.iter().map(order::remove_o).collect::<PolyResult<_>>()?;
    terms.push(order_node(&bound, n));
    Ok(Some(add(&terms)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `gamma(n - 1/2)/gamma(n + 1) = n**(-3/2)*(1 + 3/(8*n) + ...)`.
    #[test]
    fn quotient_of_gamma_functions() {
        assert_eq!(gamma_quotient(&rat(1, 2), 2).unwrap(), vec![Rat::ONE, rat(3, 8)]);
    }

    /// `x**2/2 - 3/4` is `2*x**2 - 3` up to a factor.
    #[test]
    fn primitive_part() {
        assert_eq!(
            primitive_integer(&[rat(-1, 2), Rat::ZERO, rat(3, 4)]),
            vec![Int::from(2), Int::ZERO, Int::from(-3)]
        );
    }

    /// The coefficients of `1/(1 - x)**3` are `(n + 1)*(n + 2)/2` exactly.
    #[test]
    fn pole_of_order_three() {
        let x: Basic = crate::core::symbol::Symbol::new("x", &[]).0;
        let n: Basic =
            crate::core::symbol::Symbol::new("n", &[(Predicate::integer, true), (Predicate::positive, true)]).0;
        let f: Basic = pow(&sub(&Basic::one(), &x).unwrap(), &Basic::int(-3)).unwrap();
        let found: Basic = coefficient_asymptotic(&f, &x, &n, 3).unwrap().unwrap();
        let product: Basic = mul(&[
            Basic::half(),
            add(&[n.clone(), Basic::one()]).unwrap(),
            add(&[n, Basic::int(2)]).unwrap(),
        ])
        .unwrap();
        assert_eq!(found, expand_method(&product).unwrap());
    }
}
