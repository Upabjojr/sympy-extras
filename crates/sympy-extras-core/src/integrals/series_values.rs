//! Port of `sympy_extras/integrals/series_values.py`: definite integrals
//! whose value is a convergent series.
//!
//! Euler's method ([`super::series`]) expands a factor of the integrand,
//! integrates the terms and sums the series in closed form. Some integrals
//! have no closed form in the standard functions, but the series of the
//! integrated terms converges, absolutely and fast: Johann Bernoulli's
//! *sophomore's dream*, `Integral(x**x, (x, 0, 1)) = Sum((-1)**(n + 1)*n**(-n),
//! (n, 1, oo))`. This module answers such integrals with the series as an
//! unevaluated `Sum`, the summand in closed form, when the interchange of the
//! sum and the integral is proved and the series converges; a series which a
//! summation algorithm closes is summed (the closed form is preferred).
//!
//! 1. **Exponentials of logarithmic monomials over** `(0, 1)`: the integrand
//!    is `C*x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)` (the powers
//!    `x**(c*x**alpha)` written so), `alpha > 0`, `m, p` nonnegative integers.
//!    The exponential is expanded and the moments are Euler's integrals
//!    `Integral(x**s*log(x)**n, (x, 0, 1)) = (-1)**n*n!/(s + 1)**(n + 1)`
//!    (`Re(s) > -1`; [DLMF] 5.2.1), so that the integral is the sum over `k >=
//!    0` of `c**k*(-1)**(m*k + p)*(m*k + p)!/(k!*(alpha*k + beta + 1)**(m*k +
//!    p + 1))`.
//!
//!    *Justification.* On `(0, 1]` the function `x**alpha*|log(x)|**m` is
//!    bounded by `(m/(alpha*e))**m` (its maximum, at `x = exp(-m/alpha)`), so
//!    that the series of the integrals of the absolute values of the terms is
//!    at most `exp(|c|*(m/(alpha*e))**m)` times `Integral(|x**beta*log(x)**p|,
//!    (x, 0, 1))`, finite when `Re(beta) > -1`; the theorem on series of
//!    integrable functions ([Rudin] 1.38) gives the interchange and the
//!    absolute convergence. The condition is exactly where the integral
//!    converges, the exponential being bounded and bounded away from zero. A
//!    symbolic `alpha` which may be `0` gets the case `Eq(alpha, 0)`, and a
//!    negative `alpha` is refused (the moments of the large `k` diverge).
//!
//! 2. **Exponentials of polynomials over the half line and the line**: the
//!    integrand is `C*x**beta*exp(Q(x))`, `Q` a polynomial of degree `d >= 2`
//!    whose leading coefficient has a negative real part. The kernel
//!    `exp(c_d*x**d)` is kept, whose moments are gamma values ([DLMF] 5.9.1),
//!    and the exponential of the lower terms is expanded: one term `p*x**i` by
//!    the exponential series, two terms `p*x**i + q*x**(2*i)` by the generating
//!    function of the Hermite polynomials, `exp(2*y*t - t**2) =
//!    Sum(H_n(y)*t**n/n!)` ([DLMF] 18.12.15) at `t = sqrt(-q)*x**i`. Over the
//!    real line the polynomial is first depressed (`x -> x -
//!    c_(d-1)/(d*c_d)`).
//!
//!    *Justification.* The coefficients of the expanded exponential are
//!    bounded in absolute value by those of `exp(|p|*|x|**i +
//!    |q|*|x|**(2*i))`, and `exp(|p|*|x|**i + |q|*|x|**(2*i) +
//!    Re(c_d)*|x|**d)` is integrable since `2*i < d`: [Rudin] 1.38 again.
//!
//! The series which a summation algorithm closes (a single lower term, whose
//! terms split into hypergeometric series by the residue of the index modulo
//! `d/gcd(i, d)`; the exponent `m = 0` of the first family) are summed by
//! [`super::series::sum_series`]; the others are returned as the unevaluated
//! `Sum` (a decision, see `docs/conventions.md`).
//!
//! References: J. Bernoulli, *Opera Omnia*, vol. 3, 1742, p. 376; W. Dunham,
//! *The Calculus Gallery*, 2005, chapter 3; J. M. Borwein, D. H. Bailey, R.
//! Girgensohn, *Experimentation in Mathematics*, 2004, section 1.1; [DLMF]
//! 5.2.1, 5.9.1, 18.12.15; [Rudin] *Real and Complex Analysis*, 3rd ed.,
//! Theorem 1.38.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{as_independent, is, is_expr, is_integer_class};
use crate::error::PolyResult;
use crate::integrals::conditions::ConditionalValue;

type R = PolyResult<Basic>;
type OptCV = PolyResult<Option<ConditionalValue>>;

/// The names tried for the index of a series, the first one not among the
/// names of the symbols of the integrand taken (`_INDEX_NAMES`).
const INDEX_NAMES: [&str; 6] = ["n", "k", "j", "m", "l", "i"];
/// The largest residue modulus by which a series is split into
/// hypergeometric series to be summed (`_MOST_RESIDUES`).
const MOST_RESIDUES: i64 = 12;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn plus(a: &Basic, b: &Basic) -> R {
    crate::core::add::add(&[a.clone(), b.clone()])
}
fn minus(a: &Basic, b: &Basic) -> R {
    crate::core::add::sub(a, b)
}
fn times(a: &Basic, b: &Basic) -> R {
    crate::core::mul::mul(&[a.clone(), b.clone()])
}
fn over(a: &Basic, b: &Basic) -> R {
    crate::core::mul::div(a, b)
}
fn neg(a: &Basic) -> R {
    crate::core::mul::neg(a)
}
fn pow(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
fn sqrt(a: &Basic) -> R {
    pow(a, &Basic::half())
}
fn exp(e: &Basic) -> R {
    crate::functions::elementary::exponential::exp(e)
}
fn log(e: &Basic) -> R {
    crate::functions::elementary::exponential::log(e)
}
fn factorial(e: &Basic) -> R {
    crate::functions::combinatorial::factorials::factorial(e)
}
fn gt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::gt(a, b)
}
fn lt(a: &Basic, b: &Basic) -> R {
    crate::core::relational::lt(a, b)
}
fn re(e: &Basic) -> R {
    crate::functions::elementary::complexes::re(e)
}
fn expand_mul(e: &Basic) -> R {
    crate::core::function::expand_mul(e, true)
}
fn expand(e: &Basic) -> R {
    crate::core::function::expand_default(e)
}
fn subs(e: &Basic, old: &Basic, new: &Basic) -> R {
    crate::core::subs::subs(e, old, new)
}
fn and_(a: &Basic, b: &Basic) -> Basic {
    crate::core::logic::and_(&[a.clone(), b.clone()])
}
fn true_() -> Basic {
    crate::core::logic::true_()
}
fn ask(q: &Basic, assumptions: &[Basic]) -> PolyResult<Option<bool>> {
    crate::assumptions::ask::ask(q, assumptions, None)
}
/// The value of an `Integer` node.
fn integer_of(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&crate::numbers::numer(e.as_rational()?)).ok()
}
/// `(-1)**n`.
fn sign_of(n: i64) -> Basic {
    int(if n.rem_euclid(2) == 0 { 1 } else { -1 })
}

/// A nonnegative integer index whose name is not that of a symbol of `e`
/// (the printed series must not read as a sum over a parameter) (`_index`).
fn index(e: &Basic) -> Basic {
    let taken: BTreeSet<String> = e
        .free_symbols()
        .into_iter()
        .map(|s| crate::core::Symbol(s).name().to_string())
        .collect();
    let numbered = (1..).map(|i: usize| format!("n{}", i));
    let name: String = INDEX_NAMES
        .iter()
        .map(|n| n.to_string())
        .chain(numbered)
        .find(|n| !taken.contains(n))
        .expect("a name not taken");
    crate::core::Symbol::new(&name, &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0
}

/// `f = constant * prefactor * exp(exponent)`: the factors of `f` free of `x`,
/// the other factors, and the exponents of its exponentials and of its powers
/// with an exponent depending on `x` (`x**g` read as `exp(g*log(x))`)
/// (`_ExponentialForm`).
struct ExponentialForm {
    constant: Basic,
    prefactor: Basic,
    exponent: Basic,
}

fn factors(e: &Basic) -> Vec<Basic> {
    if e.is_mul() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

fn terms(e: &Basic) -> Vec<Basic> {
    if e.is_add() {
        e.args().to_vec()
    } else {
        vec![e.clone()]
    }
}

/// Whether the inequality `relation` follows from the assumptions, `false`
/// for one between numbers which are not real.
fn follows(relation: R, assumptions: &[Basic]) -> PolyResult<bool> {
    match relation.and_then(|q| ask(&q, assumptions)) {
        Ok(found) => Ok(found == Some(true)),
        Err(e) if crate::error::is_non_real_comparison(&e) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Whether `c > 0` follows from the assumptions (`false` for a number which
/// is not real) (`_positive`).
fn positive(c: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if is(c, Predicate::extended_real) == Some(false) {
        return Ok(false);
    }
    follows(gt(c, &Basic::zero()), assumptions)
}

/// The form `constant * prefactor * exp(exponent)` of `f`, `None` for a power
/// with an exponent depending on `x` whose base is neither `x` nor a positive
/// constant (its logarithm would need a branch) (`_exponential_form`).
fn exponential_form(f: &Basic, x: &Basic, assumptions: &[Basic]) -> PolyResult<Option<ExponentialForm>> {
    let mut constant: Basic = Basic::one();
    let mut prefactor: Basic = Basic::one();
    let mut exponent: Basic = Basic::zero();
    for g in factors(f) {
        if !g.has(x) {
            constant = times(&constant, &g)?;
        } else if g.is_function(Function::Exp) {
            exponent = plus(&exponent, &g.args()[0])?;
        } else if g.is_pow() && g.args()[1].has(x) {
            let (base, power) = (&g.args()[0], &g.args()[1]);
            if base == x || (!base.has(x) && positive(base, assumptions)?) {
                exponent = plus(&exponent, &times(power, &log(base)?)?)?;
            } else {
                return Ok(None);
            }
        } else {
            prefactor = times(&prefactor, &g)?;
        }
    }
    Ok(Some(ExponentialForm {
        constant,
        prefactor,
        exponent,
    }))
}

/// `coefficient * x**power * log(x)**logarithms` (`_LogMonomial`).
struct LogMonomial {
    coefficient: Basic,
    power: Basic,
    logarithms: i64,
}

/// `e` as `c * x**alpha * log(x)**m` with `c` and `alpha` free of `x` and `m` a
/// nonnegative integer; `None` otherwise (`_log_monomial`).
fn log_monomial(e: &Basic, x: &Basic) -> PolyResult<Option<LogMonomial>> {
    let is_log = |g: &Basic| g.is_function(Function::Log) && g.args()[0] == *x;
    let (coefficient, rest) = as_independent(e, x, e.is_add())?;
    let mut power: Basic = Basic::zero();
    let mut logarithms: i64 = 0;
    for g in factors(&rest) {
        if g == Basic::one() {
            continue;
        }
        if g == *x {
            power = plus(&power, &Basic::one())?;
        } else if g.is_pow() && g.args()[0] == *x && !g.args()[1].has(x) {
            power = plus(&power, &g.args()[1])?;
        } else if is_log(&g) {
            logarithms += 1;
        } else if let (true, Some(n)) = (
            g.is_pow() && is_log(&g.args()[0]),
            g.args().get(1).and_then(integer_of).filter(|n| *n > 0),
        ) {
            logarithms += n;
        } else {
            return Ok(None);
        }
    }
    Ok(Some(LogMonomial {
        coefficient,
        power,
        logarithms,
    }))
}

/// `Sum(term, (k, start, oo))` in closed form when, split by the residue of
/// `k - start` modulo `modulus`, every part is a hypergeometric series which
/// [`super::series::sum_series`] sums; `None` otherwise (a summand which is not
/// hypergeometric is not given to the summation algorithms, which would spend
/// their time limits on it) (`_closed`).
fn closed(term: &Basic, k: &Basic, start: i64, modulus: i64, assumptions: &[Basic]) -> PolyResult<Option<Basic>> {
    if modulus > MOST_RESIDUES {
        return Ok(None);
    }
    let t: Basic =
        crate::integrals::series::fresh("t", &[(Predicate::integer, true), (Predicate::nonnegative, true)]);
    let mut parts: Vec<Basic> = Vec::new();
    for r in 0..modulus {
        let at: Basic = plus(&plus(&times(&int(modulus), &t)?, &int(start))?, &int(r))?;
        let part: Basic = subs(term, k, &at)?;
        if !is_expr(&part) || crate::concrete::gosper::consecutive_ratio(&part, &t)?.is_none() {
            return Ok(None);
        }
        parts.push(part);
    }
    let summed = || -> PolyResult<Option<Basic>> {
        let mut total: Basic = Basic::zero();
        for part in &parts {
            match crate::integrals::series::sum_series(part, &t, 0, assumptions)? {
                Some(found) if !found.has(&t) => total = plus(&total, &found)?,
                _ => return Ok(None),
            }
        }
        Ok(Some(total))
    };
    // (the parts share half of the time limit: sum_series tries several
    // algorithms, each within the whole limit)
    let half: Option<f64> = crate::settings::settings().timeout.map(|s| s / 2.0);
    Ok(crate::timeout::attempt_within(half, summed)?.flatten())
}

/// The closed form of `Sum(term, (k, start, oo))` when one is found
/// ([`closed`], the parts of the residues modulo `modulus`; not tried when
/// `modulus` is `None`, for a summand which no residue class makes
/// hypergeometric), the unevaluated sum otherwise (`_series`).
fn series(term: &Basic, k: &Basic, start: i64, modulus: Option<i64>, assumptions: &[Basic]) -> R {
    if let Some(modulus) = modulus {
        if let Some(found) = closed(term, k, start, modulus, assumptions)? {
            return Ok(found);
        }
    }
    crate::concrete::expr_with_limits::node(Head::Sum, term, &[(k.clone(), int(start), Basic::oo())])
}

/// The term of the series of `x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)`
/// over `(0, 1)` and the first value of its index `k`: `c**k/k!` times the
/// moment `(-1)**n*n!/(s + 1)**(n + 1)` of `x**s*log(x)**n` at `s = alpha*j +
/// beta`, `n = m*j + p`, with `j = k - start` (`_log_term`).
///
/// When `alpha` and `(beta + 1)/alpha` are positive integers and `m >= 1`, the
/// index starts at `start = (beta + 1)/alpha`, so that the base of the power is
/// `alpha*k` (Bernoulli's form, `Sum((-1)**(k + 1)*k**(-k), (k, 1, oo))` for
/// `x**x`); a factor of `(m*j + p)!/j!` equal to that base is cancelled against
/// it, and a sign `(-1)**(j + e)` is written with `e` in `{0, 1}`.
fn log_term(k: &Basic, c: &Basic, alpha: &Basic, beta: &Basic, m: i64, p: i64) -> PolyResult<(Basic, i64)> {
    let one: Basic = Basic::one();
    let beta1: Basic = plus(beta, &one)?;
    let shift: Basic = over(&beta1, alpha)?;
    let mut start: i64 = 0;
    if m >= 1 && integer_of(alpha).is_some_and(|a| a > 0) {
        if let Some(s) = integer_of(&shift).filter(|s| *s > 0) {
            start = s;
        }
    }
    let j: Basic = minus(k, &int(start))?;
    let base: Basic = plus(&plus(&times(alpha, &j)?, beta)?, &one)?;
    let count: Basic = plus(&times(&int(m), &j)?, &int(p))?;
    let mut exponent: Basic = neg(&plus(&count, &one)?)?;
    // (m*j + p)!/j!
    let ratio: Basic = if m == 0 {
        over(&factorial(&int(p))?, &factorial(&j)?)?
    } else if m == 1 {
        let mut ratio: Basic = one.clone();
        for i in 1..=p {
            if *alpha == one && beta1 == int(i) {
                // the factor j + i is the base
                exponent = plus(&exponent, &one)?;
            } else {
                ratio = times(&ratio, &plus(&j, &int(i))?)?;
            }
        }
        ratio
    } else {
        over(&factorial(&count)?, &factorial(&j)?)?
    };
    let sigma: Basic = times(&sign_of(m), c)?;
    let sign: Basic = if sigma == int(-1) {
        pow(&int(-1), &plus(k, &int((p - start).rem_euclid(2)))?)?
    } else if sigma == one {
        sign_of(p)
    } else {
        times(&sign_of(p), &pow(&sigma, &j)?)?
    };
    Ok((times(&times(&sign, &ratio)?, &pow(&base, &exponent)?)?, start))
}

/// `Integral(f, (x, 0, 1))` for `f = C*x**beta*log(x)**p *
/// exp(c*x**alpha*log(x)**m)` (powers `x**(c*x**alpha)` included) as the series
/// of the module documentation, with the condition `Re(beta) > -1`, exactly
/// where the integral converges; `None` for another integrand or range, a
/// negative `alpha`, or several terms of the exponent to expand
/// (`exponential_log_series`).
///
/// The index is shifted so that the base of the power is `alpha*n` when `(beta
/// + 1)/alpha` is a positive integer (Bernoulli's form of the series). A
/// symbolic `alpha` not known to be positive gets the case `Eq(alpha, 0)` when
/// `m <= 1` (where the integrand is `x**(beta + c)*log(x)**p`, or
/// `exp(c)*x**beta*log(x)**p`), and the condition `alpha > 0` otherwise.
pub fn exponential_log_series(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let (zero, one) = (Basic::zero(), Basic::one());
    if *a != zero || *b != one {
        return Ok(None);
    }
    let Some(form) = exponential_form(f, x, assumptions)? else {
        return Ok(None);
    };
    if form.exponent == zero {
        return Ok(None);
    }
    let Some(pre) = log_monomial(&expand_mul(&form.prefactor)?, x)? else {
        return Ok(None);
    };
    let mut constant: Basic = times(&form.constant, &pre.coefficient)?;
    let (mut beta, p) = (pre.power, pre.logarithms);
    // the terms of the exponent, grouped by (alpha, m)
    let mut groups: Vec<(Basic, i64, Basic)> = Vec::new();
    for t in terms(&expand_mul(&form.exponent)?) {
        let Some(monomial) = log_monomial(&t, x)? else {
            return Ok(None);
        };
        match groups
            .iter_mut()
            .find(|g| g.0 == monomial.power && g.1 == monomial.logarithms)
        {
            Some(group) => group.2 = plus(&group.2, &monomial.coefficient)?,
            None => groups.push((monomial.power, monomial.logarithms, monomial.coefficient)),
        }
    }
    let mut expanded: Vec<(Basic, i64, Basic)> = Vec::new();
    for (alpha, m, c) in groups {
        if c == zero {
            continue;
        }
        if alpha != zero {
            expanded.push((alpha, m, c));
        } else if m == 0 {
            constant = times(&constant, &exp(&c)?)?;
        } else if m == 1 {
            beta = plus(&beta, &c)?;
        } else {
            // exp(c*log(x)**2) is not bounded on (0, 1): no dominating function
            return Ok(None);
        }
    }
    let [(alpha, m, c)] = expanded.as_slice() else {
        return Ok(None);
    };
    let m: i64 = *m;
    if is(alpha, Predicate::extended_real) == Some(false)
        || alpha.has(x)
        || ask(&lt(alpha, &zero)?, assumptions)? == Some(true)
    {
        // (x**alpha*log(x)**m is bounded on (0, 1] for alpha > 0 only)
        return Ok(None);
    }
    let convergent: Basic = gt(&re(&beta)?, &int(-1))?;
    if matches!(convergent.head(), Head::BooleanFalse) || ask(&convergent, assumptions)? == Some(false) {
        return Ok(None);
    }
    let k: Basic = index(f);
    let (term, start) = log_term(&k, c, alpha, &beta, m, p)?;
    // (the series with m >= 1 are not hypergeometric: k is in the base and the exponent)
    let modulus: Option<i64> = if m == 0 { Some(1) } else { None };
    let value: Basic = times(&constant, &series(&term, &k, start, modulus, assumptions)?)?;
    let above: Basic = gt(alpha, &zero)?;
    if ask(&above, assumptions)? == Some(true) {
        return Ok(Some(ConditionalValue::new(value, convergent)));
    }
    if m > 1 {
        return Ok(Some(ConditionalValue::new(value, and_(&convergent, &above))));
    }
    // alpha = 0: the integrand x**(beta + c)*log(x)**p (m = 1) or
    // exp(c)*x**beta*log(x)**p (m = 0), Euler's integral; the case is a
    // branch of the value, the condition the disjunction of the two (a
    // value in the cases form of ConditionalValue::cases, with the branch
    // Eq(alpha, 0) & (re(beta + c) > -1), is refused by the numerical
    // check, which finds no sample in that region)
    let at_zero: Basic = if m == 1 { plus(&beta, c)? } else { beta.clone() };
    let factor: Basic = if m == 0 { exp(c)? } else { one.clone() };
    let numerator: Basic = times(
        &times(&times(&constant, &factor)?, &sign_of(p))?,
        &factorial(&int(p))?,
    )?;
    let zero_value: Basic = over(&numerator, &pow(&plus(&at_zero, &one)?, &int(p + 1))?)?;
    let vanishes: Basic = crate::core::relational::eq(alpha, &zero)?;
    Ok(Some(ConditionalValue::new(
        crate::functions::elementary::piecewise::piecewise(&[(zero_value, vanishes.clone()), (value, true_())])?,
        crate::core::logic::or_(&[
            and_(&convergent, &above),
            and_(&vanishes, &gt(&re(&at_zero)?, &int(-1))?),
        ]),
    )))
}

/// Whether `re(c) < 0` follows from the assumptions (`ask` decides `-a < 0`
/// from `a > 0` but not `re(-a) < 0`) (`_negative_real_part`).
fn negative_real_part(c: &Basic, assumptions: &[Basic]) -> PolyResult<bool> {
    if ask(&lt(&re(c)?, &Basic::zero())?, assumptions)? == Some(true) {
        return Ok(true);
    }
    if is(c, Predicate::extended_real) == Some(false) {
        return Ok(false);
    }
    follows(lt(c, &Basic::zero()), assumptions)
}

/// The coefficients `[c_0, ..., c_d]` of an expanded polynomial in `x` with
/// coefficients free of `x` (any numbers: the typed `Poly` of the Python has no
/// domain for the Gaussian integers yet), `None` for anything else
/// (`_coefficients`).
fn coefficients_of(e: &Basic, x: &Basic) -> PolyResult<Option<Vec<Basic>>> {
    let mut found: BTreeMap<i64, Basic> = BTreeMap::new();
    for t in terms(e) {
        let Some(monomial) = log_monomial(&t, x)? else {
            return Ok(None);
        };
        let Some(n) = integer_of(&monomial.power).filter(|n| *n >= 0 && monomial.logarithms == 0) else {
            return Ok(None);
        };
        let before: Basic = found.remove(&n).unwrap_or_else(Basic::zero);
        found.insert(n, plus(&before, &monomial.coefficient)?);
    }
    let degree: i64 = found
        .iter()
        .filter(|(_, c)| **c != Basic::zero())
        .map(|(n, _)| *n)
        .max()
        .unwrap_or(0);
    Ok(Some(
        (0..=degree)
            .map(|n| found.get(&n).cloned().unwrap_or_else(Basic::zero))
            .collect(),
    ))
}

/// The coefficient of `t**n` in `exp(p*t + q*t**2)`:
/// `sqrt(-q)**n*H_n(p/(2*sqrt(-q)))/n!` ([DLMF] 18.12.15; the parity of `H_n`
/// makes it independent of the branch of the root) (`_hermite_coefficient`).
fn hermite_coefficient(p: &Basic, q: &Basic, n: &Basic) -> R {
    let rho: Basic = sqrt(&neg(q)?)?;
    let argument: Basic = over(p, &times(&int(2), &rho)?)?;
    let polynomial: Basic = crate::functions::special::polynomials::hermite(n, &argument)?;
    over(&times(&pow(&rho, n)?, &polynomial)?, &factorial(n)?)
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// `Integral(f, (x, a, b))` over `(0, oo)`, `(-oo, 0)` or `(-oo, oo)` for `f =
/// C*x**beta*exp(Q(x))`, `Q` a polynomial of degree `d >= 2` with a leading
/// coefficient of negative real part, as the series of the module
/// documentation: the kernel `exp(c_d*x**d)` kept, the exponential of the other
/// terms expanded when they are a single term `p*x**i` or a pair `p*x**i +
/// q*x**(2*i)` (Hermite's generating function). Over the line `beta` is a
/// nonnegative integer and `Q` is depressed first; over a half line the
/// condition is `Re(beta) > -1`, exactly where the integral converges. `None`
/// for other integrands (three or more lower terms, a leading coefficient whose
/// real part is not known to be negative) (`exponential_polynomial_series`).
pub fn exponential_polynomial_series(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    let (zero, one) = (Basic::zero(), Basic::one());
    let (oo, minus_oo) = (Basic::oo(), Basic::negative_oo());
    if *a == minus_oo && *b == zero {
        let flipped: Basic = subs(f, x, &neg(x)?)?;
        if !is_expr(&flipped) {
            return Ok(None);
        }
        return exponential_polynomial_series(&flipped, x, &zero, &oo, assumptions);
    }
    let line: bool = *a == minus_oo;
    if *b != oo || !(line || *a == zero) {
        return Ok(None);
    }
    let Some(form) = exponential_form(f, x, assumptions)? else {
        return Ok(None);
    };
    let Some(pre) = log_monomial(&expand_mul(&form.prefactor)?, x)?.filter(|m| m.logarithms == 0) else {
        return Ok(None);
    };
    let mut constant: Basic = times(&form.constant, &pre.coefficient)?;
    let beta: Basic = pre.power;
    let exponent: Basic = expand(&form.exponent)?;
    let Some(mut coefficients) = coefficients_of(&exponent, x)? else {
        return Ok(None);
    };
    let d: usize = coefficients.len() - 1;
    if d < 2 {
        return Ok(None);
    }
    let leading: Basic = coefficients[d].clone();
    if !negative_real_part(&leading, assumptions)? {
        return Ok(None);
    }
    let whole: Option<i64> = integer_of(&beta);
    if line {
        if !whole.is_some_and(|n| n >= 0) || d % 2 == 1 {
            return Ok(None);
        }
        if coefficients[d - 1] != zero && d >= 3 && beta == zero {
            // depressed: x -> x - c_(d-1)/(d*c_d)
            let centre: Basic = over(&coefficients[d - 1], &times(&int(d as i64), &leading)?)?;
            let shifted: Basic = subs(&exponent, x, &minus(x, &centre)?)?;
            if !is_expr(&shifted) {
                return Ok(None);
            }
            match coefficients_of(&expand(&shifted)?, x)? {
                Some(found) if found.len() == d + 1 => coefficients = found,
                _ => return Ok(None),
            }
        }
    }
    let lower: Vec<(i64, Basic)> = (1..d)
        .filter(|i| coefficients[*i] != zero)
        .map(|i| (i as i64, coefficients[i].clone()))
        .collect();
    constant = times(&constant, &exp(&coefficients[0])?)?;
    let lam: Basic = neg(&leading)?;
    let k: Basic = index(f);
    let b0: i64 = whole.unwrap_or(0);
    let degree: Basic = int(d as i64);

    let moment = |s: &Basic| -> R {
        // Integral(x**(s + beta)*exp(-lam*x**d), (x, 0, oo)), DLMF 5.9.1
        let argument: Basic = over(&plus(&plus(s, &beta)?, &one)?, &degree)?;
        let gamma: Basic = crate::functions::special::gamma_functions::gamma(&argument)?;
        over(&gamma, &times(&degree, &pow(&lam, &argument)?)?)
    };
    let coefficient = |n: &Basic| -> PolyResult<Option<Basic>> {
        // the coefficient of x**(i*n) in the expanded exponential
        match lower.as_slice() {
            [(_, p)] => Ok(Some(over(&pow(p, n)?, &factorial(n)?)?)),
            [(i1, p), (i2, q)] => {
                if *i2 != 2 * i1 || ask(&crate::core::relational::ne(q, &zero)?, assumptions)? != Some(true) {
                    // (sqrt(-q) divides: a q which may vanish is refused)
                    return Ok(None);
                }
                Ok(Some(hermite_coefficient(p, q, n)?))
            }
            _ => Ok(None),
        }
    };

    if lower.is_empty() {
        let value: Basic = if line && b0 % 2 == 1 {
            zero
        } else {
            times(&moment(&zero)?, &int(if line { 2 } else { 1 }))?
        };
        let condition: Basic = if line { true_() } else { gt(&re(&beta)?, &int(-1))? };
        return Ok(Some(ConditionalValue::new(times(&constant, &value)?, condition)));
    }
    if lower.len() > 2 {
        return Ok(None);
    }
    let i: i64 = lower[0].0;
    // a single lower term: hypergeometric series by the residues of the index
    // modulo d/gcd(i, d); Hermite's coefficients are not hypergeometric
    let mut modulus: Option<i64> = if lower.len() == 1 {
        Some(d as i64 / gcd(i, d as i64))
    } else {
        None
    };
    if !line {
        let Some(c0) = coefficient(&k)? else {
            return Ok(None);
        };
        let term: Basic = times(&c0, &moment(&times(&int(i), &k)?)?)?;
        let convergent: Basic = gt(&re(&beta)?, &int(-1))?;
        if matches!(convergent.head(), Head::BooleanFalse) || ask(&convergent, assumptions)? == Some(false) {
            return Ok(None);
        }
        let value: Basic = times(&constant, &series(&term, &k, 0, modulus, assumptions)?)?;
        return Ok(Some(ConditionalValue::new(value, convergent)));
    }
    // the line: only the even powers x**(i*n + beta) count, twice
    let n: Basic = if i % 2 == 0 {
        if b0 % 2 == 1 {
            return Ok(Some(ConditionalValue::new(zero, true_())));
        }
        k.clone()
    } else {
        modulus = modulus.map(|m| (m / 2).max(1));
        plus(&times(&int(2), &k)?, &int(b0 % 2))?
    };
    let Some(c0) = coefficient(&n)? else {
        return Ok(None);
    };
    let term: Basic = times(&times(&int(2), &c0)?, &moment(&times(&int(i), &n)?)?)?;
    let value: Basic = times(&constant, &series(&term, &k, 0, modulus, assumptions)?)?;
    Ok(Some(ConditionalValue::new(value, true_())))
}

/// `Integral(f, (x, a, b))` as a convergent series, summed in closed form when
/// a summation algorithm closes it and an unevaluated `Sum` otherwise:
/// [`exponential_log_series`] over `(0, 1)`,
/// [`exponential_polynomial_series`] over the half lines and the line; `None`
/// when neither applies. See the module documentation for the justification of
/// the termwise integration (`series_value`).
pub fn series_value(f: &Basic, x: &Basic, a: &Basic, b: &Basic, assumptions: &[Basic]) -> OptCV {
    if let Some(found) = exponential_log_series(f, x, a, b, assumptions)? {
        return Ok(Some(found));
    }
    exponential_polynomial_series(f, x, a, b, assumptions)
}
