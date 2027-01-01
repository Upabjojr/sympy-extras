//! Port of `sympy_extras/series/eulermaclaurin.py`: asymptotic expansions of
//! sums and products by the Euler–Maclaurin formula, with the constant
//! ([`sum_expansion`], [`product_expansion`]).
//!
//! For `f(k) = k**(-s)*log(k)**m` the Euler–Maclaurin formula gives, for every
//! complex `s != 1` ([DLMF] 25.11.43, 2.10.1, [deBruijn] 3.6),
//!
//! `sum(k**(-s), k = 1..N) = zeta(s) + N**(1 - s)/(1 - s) + N**(-s)/2 +
//! sum(B_{2j}/(2j)!*(-s)*(-s - 1)*...*(-s - 2j + 2)*N**(-s - 2j + 1), j = 1..p)
//! + O(N**(-s - 2p - 1))`,
//!
//! uniformly in `s` on compact sets, so that the `m`-th derivative in `s` is
//! the expansion of `sum(k**(-s)*log(k)**m)` (times `(-1)**m`), with the
//! constant `(-1)**m*zeta^(m)(s)`. At `s = 1` the pole of `zeta` cancels that
//! of `N**(1 - s)/(1 - s)`: `zeta(s) = 1/(s - 1) + sum((-1)**m*gamma_m*(s -
//! 1)**m/m!)` (the Stieltjes constants, [DLMF] 25.2.4) gives `log(N)**(m +
//! 1)/(m + 1)` and the constant `gamma_m` (`sum(1/k) = log(N) + gamma + ...`).
//!
//! A summand `f` free of `N` is expanded at `k = oo` (the series of the core)
//! into monomials `c*k**(-s)*log(k)**m` and a remainder `O(k**(-sigma))`,
//! `sigma > 1`. With `D` the monomials of `Re(s) <= 1` (the divergent part)
//! and `g = f - D`, summable,
//!
//! `sum(f(k), k = a..N) = sum(g(k), k = a..oo) + sum(c*(K_{s,m} -
//! sum(k**(-s)*log(k)**m, k = 1..a-1)), over D) + sum(c*N_{s,m}(N), over all)
//! + O(N**(1 - sigma))`,
//!
//! `K_{s,m}` the constant and `N_{s,m}(N)` the terms in `N` of the formula
//! above: the tail `sum(k**(-s)*log(k)**m, k > N)` of a convergent monomial is
//! `-N_{s,m}(N)`. The infinite sum of `g` is given in closed form when the
//! summation finds one, else unevaluated. The constants of the derivatives of
//! `zeta` are written in closed form at `0` and at the negative even integers
//! (`zeta'(0) = -log(2*pi)/2`, `zeta'(-2j) = (-1)**j*(2j)!*zeta(2j +
//! 1)/(2*(2*pi)**(2j))`, [DLMF] 25.6.11, 25.6.15), else as
//! `Subs(Derivative(zeta(s), s), s, -1)` (`-zeta'(-1) + 1/12` is the logarithm
//! of Glaisher's constant).
//!
//! A product of positive factors is the exponential of the sum of their
//! logarithms: `Product(k**k, (k, 1, N))` is `A*N**(N**2/2 + N/2 +
//! 1/12)*exp(-N**2/4)*(1 + 1/(720*N**2) + ...)`.
//!
//! References: [DLMF] NIST Digital Library of Mathematical Functions, 2.10
//! (sums and sequences), 25.2, 25.6, 25.11 (the Riemann and Hurwitz zeta
//! functions). [deBruijn] N. G. de Bruijn, Asymptotic Methods in Analysis,
//! North-Holland, 1958, chapter 3 (the Euler–Maclaurin sum formula). [FS] P.
//! Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge University Press,
//! 2009, appendix B.

#![allow(clippy::mutable_key_type)]

use std::cell::RefCell;
use std::collections::HashMap;

use crate::core::add::{add, sub};
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head};
use crate::core::expr::{factors_of, is, is_integer_class, is_true, terms_of};
use crate::core::mul::{div, mul, neg};
use crate::core::order;
use crate::core::power::pow;
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{PolyError, PolyResult};
use crate::functions::combinatorial::exact::{comb, factorial};
use crate::functions::elementary::exponential::{exp, log};
use crate::numbers::{numer, rat, Int, Rat};
use crate::timeout::attempt_within;

type R = PolyResult<Basic>;
type OptR = PolyResult<Option<Basic>>;

/// The exponents `(e, m)` of `N**e*log(N)**m`.
pub type Scale = (Basic, i64);

/// The series of the summand is asked to this many more orders when its
/// remainder is too large (`_MAX_EXTRA_ORDERS`).
const MAX_EXTRA_ORDERS: i64 = 6;

/// `(-1)**m`.
fn parity(m: i64) -> i64 {
    if m.rem_euclid(2) == 0 {
        1
    } else {
        -1
    }
}

fn is_sum(e: &Basic) -> bool {
    matches!(e.head(), Head::Sum)
}
fn is_product(e: &Basic) -> bool {
    matches!(e.head(), Head::Product)
}
fn is_limit(e: &Basic) -> bool {
    matches!(e.head(), Head::Limit)
}
fn has_any(e: &Basic, kind: fn(&Basic) -> bool) -> bool {
    e.preorder().iter().any(kind)
}

/// The value of an integer which fits a machine word, `None` for another
/// expression.
pub(crate) fn small_integer(e: &Basic) -> Option<i64> {
    if !is_integer_class(e) {
        return None;
    }
    i64::try_from(&numer(e.as_rational()?)).ok()
}

/// `e.series(x, x0, count)` within the time limit, `None` when it is not
/// found (a time out, or an expansion the core refuses: `sin(k)` at `k = oo`)
/// (`_series`, here and in `singularityanalysis.py`).
pub(crate) fn series_within(e: &Basic, x: &Basic, x0: &Basic, count: i64) -> OptR {
    let found: OptR = attempt_within(crate::settings::settings().timeout, || {
        crate::core::series::series(e, Some(x), x0, count, "+", None, &Basic::one())
    });
    match found {
        Err(PolyError::Pole(_)) => Ok(None),
        other => other,
    }
}

/// A third of the time limit of the settings (for the summations of the
/// constant) (`_budget`).
fn budget() -> Option<f64> {
    crate::settings::settings().timeout.map(|seconds| seconds / 3.0)
}

/// `coefficient*N**exponent*log(N)**logs` (`Monomial`).
#[derive(Clone, Debug)]
pub struct Monomial {
    pub coefficient: Basic,
    pub exponent: Basic,
    pub logs: i64,
}

/// `N**exponent*log(N)**logs`.
fn scale_expr(point: &Basic, exponent: &Basic, logs: i64) -> R {
    mul(&[pow(point, exponent)?, pow(&log(point)?, &Basic::int(logs))?])
}

impl Monomial {
    pub fn as_expr(&self, point: &Basic) -> R {
        mul(&[self.coefficient.clone(), scale_expr(point, &self.exponent, self.logs)?])
    }
}

/// Whether `N**a.0*log(N)**a.1` grows faster than the other
/// (`_larger_scale`).
fn larger_scale(a: &Scale, b: &Scale) -> PolyResult<bool> {
    let difference: Basic = sub(&a.0, &b.0)?;
    if is_true(&difference, Predicate::zero) {
        return Ok(a.1 > b.1);
    }
    Ok(is_true(&difference, Predicate::extended_positive))
}

/// The order term of `bound` at `N = oo` (`order(bound, (N, oo))` for a
/// symbol `N`, the node `Order(bound)` for another expression).
fn order_at_infinity(bound: &Basic, point: &Basic) -> R {
    if point.is_symbol() {
        return order::order(bound, &[(point.clone(), Basic::oo())]);
    }
    Ok(order::node(bound, &[]))
}

/// `constant + sum(terms) + O(N**error_exponent*log(N)**error_logs)` at `N =
/// oo`; `terms` the monomials in `N` (decreasing), `exact` whether there is no
/// remainder (a polynomial summand), `convergent` whether the series converges
/// (its sum is then the constant) (`SumExpansion`).
#[derive(Clone, Debug)]
pub struct SumExpansion {
    pub point: Basic,
    pub constant: Basic,
    pub terms: Vec<Monomial>,
    pub error_exponent: Basic,
    pub error_logs: i64,
    pub exact: bool,
    pub convergent: bool,
}

impl SumExpansion {
    /// The expansion without its remainder (`truncated`).
    pub fn truncated(&self) -> R {
        let mut terms: Vec<Basic> = vec![self.constant.clone()];
        for t in &self.terms {
            terms.push(t.as_expr(&self.point)?);
        }
        add(&terms)
    }

    /// `N**error_exponent*log(N)**error_logs`: the remainder is a bounded
    /// multiple of it (`bound`).
    pub fn bound(&self) -> R {
        scale_expr(&self.point, &self.error_exponent, self.error_logs)
    }

    /// The expansion with its order term (none when it is exact) (`as_expr`).
    pub fn as_expr(&self) -> R {
        let main: Basic = self.truncated()?;
        if self.exact {
            return Ok(main);
        }
        add(&[main, order_at_infinity(&self.bound()?, &self.point)?])
    }
}

/// The monomials `c*k**e*log(k)**m` of a function at `k = oo` and the order of
/// its remainder `O(k**(-sigma)*log(k)**mu)` (`sigma` `None` when the expansion
/// is exact) (`_Expansion`).
pub struct Expansion {
    pub monomials: Vec<(Scale, Basic)>,
    pub sigma: Option<Basic>,
    pub mu: i64,
}

/// `found[key] += value`, in the order of insertion (a Python dictionary).
fn accumulate(found: &mut Vec<(Scale, Basic)>, key: Scale, value: &Basic) -> PolyResult<()> {
    match found.iter_mut().find(|(k, _)| *k == key) {
        Some(entry) => entry.1 = add(&[entry.1.clone(), value.clone()])?,
        None => found.push((key, value.clone())),
    }
    Ok(())
}

/// `(c, e, m)` with `term = c*k**e*log(k)**m`, `None` when the term is not of
/// this form (`_monomial`).
pub(crate) fn monomial(term: &Basic, k: &Basic) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let is_log = |e: &Basic| e.is_function(Function::Log) && e.args()[0] == *k;
    let mut coefficient: Vec<Basic> = Vec::new();
    let mut exponent: Basic = Basic::zero();
    let mut logs: i64 = 0;
    for factor in factors_of(term) {
        if !factor.has(k) {
            coefficient.push(factor);
        } else if factor == *k {
            exponent = add(&[exponent, Basic::one()])?;
        } else if factor.is_pow() && factor.args()[0] == *k && !factor.args()[1].has(k) {
            exponent = add(&[exponent, factor.args()[1].clone()])?;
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
    if !crate::core::expr::is_comparable(&exponent) {
        return Ok(None);
    }
    Ok(Some((mul(&coefficient)?, exponent, logs)))
}

/// `e` with `log(1/k)` written `-log(k)` (the series of the core at infinity
/// writes them so) (`_logs_of_reciprocals`).
pub(crate) fn logs_of_reciprocals(e: &Basic, k: &Basic) -> R {
    let reciprocal: Basic = div(&Basic::one(), k)?;
    let mut rules: Vec<(Basic, Basic)> = Vec::new();
    for node in e.atoms(Some(&|n: &Basic| n.is_function(Function::Log))) {
        if node.args()[0] == reciprocal {
            rules.push((node, neg(&log(k)?)?));
        }
    }
    if rules.is_empty() {
        return Ok(e.clone());
    }
    subs_mapping(e, &rules)
}

/// The monomials of `f` at `k = oo` with a remainder of order at most
/// `k**(-sigma)` (times a power of `log(k)`), `None` when the series of the
/// core is not found or has terms of another form (exponentials,
/// `log(log(k))`, a negative power of `log(k)`) (`expansion_at_infinity`).
pub fn expansion_at_infinity(f: &Basic, k: &Basic, sigma: i64) -> PolyResult<Option<Expansion>> {
    for extra in 0..MAX_EXTRA_ORDERS {
        let count: i64 = sigma + 1 + extra;
        let Some(found) = series_within(f, k, &Basic::oo(), count)? else {
            return Ok(None);
        };
        let s: Basic = logs_of_reciprocals(&found, k)?;
        let (orders, others): (Vec<Basic>, Vec<Basic>) =
            terms_of(&s).into_iter().partition(crate::core::series::is_order);
        let main: Basic = add(&others)?;
        let mut monomials: Vec<(Scale, Basic)> = Vec::new();
        for term in terms_of(&crate::core::function::expand_method(&main)?) {
            if !term.has(k) {
                accumulate(&mut monomials, (Basic::zero(), 0), &term)?;
                continue;
            }
            let Some((c, e, m)) = monomial(&term, k)? else {
                return Ok(None);
            };
            accumulate(&mut monomials, (e, m), &c)?;
        }
        monomials.retain(|(_, c)| *c != Basic::zero());
        if orders.is_empty() {
            return Ok(Some(Expansion {
                monomials,
                sigma: None,
                mu: 0,
            }));
        }
        if orders.len() != 1 {
            return Ok(None);
        }
        let (bound, _) = order::parts(&orders[0]);
        let Some((_, e_o, m_o)) = monomial(&logs_of_reciprocals(&bound, k)?, k)? else {
            return Ok(None);
        };
        let reached: Basic = neg(&e_o)?;
        if is_true(&sub(&reached, &Basic::int(sigma))?, Predicate::extended_nonnegative) {
            return Ok(Some(Expansion {
                monomials,
                sigma: Some(reached),
                mu: m_o,
            }));
        }
    }
    Ok(None)
}

/// `(-1)**m` times the `m`-th derivative of `zeta` at `s` (`s != 1`), in
/// closed form at `0` and the negative even integers for `m = 1`
/// (`_zeta_derivative_constant`).
fn zeta_derivative_constant(s: &Basic, m: i64) -> R {
    use crate::functions::special::zeta_functions::zeta;
    if m == 0 {
        return zeta(s, None);
    }
    let two_pi: Basic = mul(&[Basic::int(2), Basic::pi()])?;
    if m == 1 {
        if let Some(p) = small_integer(s).filter(|p| *p <= 0 && p % 2 == 0) {
            if p == 0 {
                return div(&log(&two_pi)?, &Basic::int(2));
            }
            let j: i64 = -p / 2;
            // zeta'(-2j) = (-1)**j*(2j)!*zeta(2j + 1)/(2*(2*pi)**(2j)) [DLMF 25.6.11]
            let c: Int = Int::from(-parity(j)) * factorial(2 * j as u64)?;
            return div(
                &mul(&[Basic::integer(c), zeta(&Basic::int(2 * j + 1), None)?])?,
                &mul(&[Basic::int(2), pow(&two_pi, &Basic::int(2 * j))?])?,
            );
        }
    }
    let z: Basic = Symbol::new("s", &[]).0;
    let derivative: Basic = crate::core::function::diff(&zeta(&z, None)?, &[(z.clone(), m as u64)])?;
    mul(&[Basic::int(parity(m)), subs(&derivative, &z, s)?])
}

/// The constant `K` of `sum(k**(-s)*log(k)**m, (k, 1, N))`
/// (`_regularized_constant`).
fn regularized_constant(s: &Basic, m: i64) -> R {
    if *s == Basic::one() {
        if m == 0 {
            return Ok(Basic::euler_gamma());
        }
        return crate::functions::special::zeta_functions::stieltjes(&Basic::int(m), None);
    }
    zeta_derivative_constant(s, m)
}

/// `(-z)*(-z - 1)*...*(-z - count + 1)` (`_falling`).
fn falling(z: &Basic, count: i64) -> R {
    let minus: Basic = neg(z)?;
    let mut factors: Vec<Basic> = Vec::new();
    for t in 0..count {
        factors.push(sub(&minus, &Basic::int(t))?);
    }
    mul(&factors)
}

/// The terms `N_{s,m}(N)` of `sum(k**(-s)*log(k)**m, (k, 1, N))` with an
/// exponent above `below`, and the scale of the first one left out (its
/// remainder) (`_monomial_terms`).
fn monomial_terms(s: &Basic, m: i64, below: &Basic) -> PolyResult<(Vec<Monomial>, Scale)> {
    let mut terms: Vec<Monomial> = Vec::new();
    let sign: i64 = parity(m);
    let choose = |i: i64| comb(&Int::from(m), i as u64);
    let rest: Basic = sub(&Basic::one(), s)?;
    if *s == Basic::one() {
        terms.push(Monomial {
            coefficient: Basic::from_rational(rat(1, m + 1)),
            exponent: Basic::zero(),
            logs: m + 1,
        });
    } else {
        for i in 0..=m {
            // the i-th derivative of 1/(1 - z) and the (m - i)-th of N**(1 - z)
            let number: Int = Int::from(sign * parity(m - i)) * choose(i)? * factorial(i as u64)?;
            terms.push(Monomial {
                coefficient: div(&Basic::integer(number), &pow(&rest, &Basic::int(i + 1))?)?,
                exponent: rest.clone(),
                logs: m - i,
            });
        }
    }
    let minus: Basic = neg(s)?;
    terms.push(Monomial {
        coefficient: Basic::half(),
        exponent: minus.clone(),
        logs: m,
    });
    let z: Basic = Dummy::new("z", &[]).0;
    let mut j: i64 = 1;
    loop {
        crate::timeout::check()?;
        let exponent: Basic = add(&[minus.clone(), Basic::int(1 - 2 * j)])?;
        if !is_true(&sub(&exponent, below)?, Predicate::extended_positive) {
            return Ok((terms, (exponent, m)));
        }
        let p: Basic = falling(&z, 2 * j - 1)?;
        let b: Rat = crate::functions::special::zeta_functions::bernoulli_number(2 * j as u64)?
            / Rat::from(factorial(2 * j as u64)?);
        for i in 0..=m {
            let derivative: Basic = if i > 0 {
                subs(&crate::core::function::diff(&p, &[(z.clone(), i as u64)])?, &z, s)?
            } else {
                subs(&p, &z, s)?
            };
            let number: Rat = Rat::from(Int::from(sign * parity(m - i)) * choose(i)?) * b.clone();
            let c: Basic = crate::core::function::expand_method(&mul(&[Basic::from_rational(number), derivative])?)?;
            if c != Basic::zero() {
                terms.push(Monomial {
                    coefficient: c,
                    exponent: exponent.clone(),
                    logs: m - i,
                });
            }
        }
        j += 1;
    }
}

/// The monomials with equal scales added, in decreasing order (`_collected`).
fn collected(terms: &[Monomial]) -> PolyResult<Vec<Monomial>> {
    let mut by_scale: Vec<(Scale, Basic)> = Vec::new();
    for t in terms {
        accumulate(&mut by_scale, (t.exponent.clone(), t.logs), &t.coefficient)?;
    }
    let mut ordered: Vec<(Scale, Basic)> = Vec::new();
    for (key, c) in by_scale {
        let c: Basic = crate::core::function::expand_method(&c)?;
        if c == Basic::zero() {
            continue;
        }
        let mut position: usize = 0;
        while position < ordered.len() && !larger_scale(&key, &ordered[position].0)? {
            position += 1;
        }
        ordered.insert(position, (key, c));
    }
    Ok(ordered
        .into_iter()
        .map(|((exponent, logs), coefficient)| Monomial {
            coefficient,
            exponent,
            logs,
        })
        .collect())
}

thread_local! {
    /// The closed forms of the infinite sums found (only those: a sum whose
    /// closed form was not found in the time given is tried again)
    /// (`_ClosedForms`).
    static CLOSED_FORMS: RefCell<HashMap<Basic, Basic>> = RefCell::new(HashMap::new());
    /// The index of the keys of the closed forms (`_INDEX`).
    static INDEX: Basic = Dummy::new("k", &[]).0;
}

/// `Sum(g, (k, a, oo))` in closed form when the summation finds one, else
/// unevaluated (`infinite_sum`).
pub fn infinite_sum(g: &Basic, k: &Basic, a: &Basic) -> R {
    let up_to_infinity = |f: &Basic, index: &Basic| {
        crate::concrete::expr_with_limits::node(Head::Sum, f, &[(index.clone(), a.clone(), Basic::oo())])
    };
    let whole: Basic = up_to_infinity(g, k)?;
    // (keyed with one index: the summands of the expansions have their own dummy indices)
    let index: Basic = INDEX.with(Basic::clone);
    let rename: HashMap<Basic, Basic> = HashMap::from([(k.clone(), index.clone())]);
    let key: Basic = up_to_infinity(&g.xreplace(&rename), &index)?;
    if let Some(known) = CLOSED_FORMS.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(known);
    }
    let closed: Option<Basic> = attempt_within(budget(), || crate::core::function::doit(&whole))?;
    if let Some(closed) = closed {
        if !has_any(&closed, is_sum) && !has_any(&closed, is_limit) && is_true(&closed, Predicate::finite) {
            CLOSED_FORMS.with(|c| c.borrow_mut().insert(key, closed.clone()));
            return Ok(closed);
        }
    }
    Ok(whole)
}

/// `Limit(e, M, oo).doit(deep=False)` within the budget when it is a finite
/// number without symbols.
fn finite_limit(e: &Basic, index: &Basic) -> OptR {
    let found: Option<Basic> = attempt_within(budget(), || {
        crate::core::limits::doit(&crate::core::limits::limit_node(e, index, &Basic::oo(), "+")?, false)
    })?;
    Ok(found.filter(|f| !has_any(f, is_limit) && f.free_symbols().is_empty() && is_true(f, Predicate::finite)))
}

/// A positive integer dummy.
fn positive_index(name: &str) -> Basic {
    Dummy::new(name, &[(Predicate::integer, true), (Predicate::positive, true)]).0
}

/// The constant of `Sum(f, (k, a, N))` as the limit of its closed form less
/// the terms in `N`, when the summation finds the closed form (`Sum(1/k -
/// log(1 + 1/k), (k, 1, N))` is `harmonic(N) - log(N + 1)`, whose constant is
/// `EulerGamma`; the infinite sum has no closed form)
/// (`_constant_of_closed_form`).
fn constant_of_closed_form(f: &Basic, k: &Basic, a: &Basic, terms: &[Monomial]) -> OptR {
    let point: Basic = positive_index("N");
    let limits = [(k.clone(), a.clone(), point.clone())];
    let partial: Option<Basic> = attempt_within(budget(), || {
        crate::core::function::doit(&crate::concrete::expr_with_limits::node(Head::Sum, f, &limits)?)
    })?;
    let Some(partial) = partial.filter(|p| !has_any(p, is_sum)) else {
        return Ok(None);
    };
    let mut growing: Vec<Basic> = Vec::new();
    for t in terms {
        growing.push(t.as_expr(&point)?);
    }
    finite_limit(&sub(&partial, &add(&growing)?)?, &point)
}

/// The asymptotic expansion of `Sum(f, (k, a, N))` as `N` tends to infinity,
/// with the constant, to `O(N**(-order))` (times a power of `log(N)` when the
/// terms have one), `None` when `f` has no expansion at infinity in powers of
/// `k` and `log(k)` or the lower limit is not an integer (`sum_expansion`).
///
/// The constant is exact: zeta values, Stieltjes constants, derivatives of
/// zeta, the infinite sum of the summand less its divergent part (in closed
/// form when the summation finds one, else an unevaluated `Sum`). A given
/// `constant` (a symbol, say) is put in its place, and the sums which give it
/// are not computed: a limit which does not depend on it is found without them.
pub fn sum_expansion(
    f: &Basic,
    k: &Basic,
    a: &Basic,
    point: &Basic,
    order: i64,
    constant: Option<&Basic>,
) -> PolyResult<Option<SumExpansion>> {
    if !is_integer_class(a) || (point.is_symbol() && f.has(point)) {
        return Ok(None);
    }
    // (a limit beyond a machine word: the terms below 1, or those of the divergent part, are as many)
    let Some(mut start) = small_integer(a) else {
        return Ok(None);
    };
    let placeholder: Option<&Basic> = constant;
    // (an index positive from 1 on: the series at infinity knows the signs)
    let index: Basic = positive_index("k");
    let function: Basic = subs(f, k, &index)?;
    let (original, k): (&Basic, &Basic) = (k, &index);
    let Some(expansion) = expansion_at_infinity(&function, k, order + 1)? else {
        return Ok(None);
    };
    // the terms below 1 first: the monomials are not defined at k = 0
    let mut constant: Basic = Basic::zero();
    while start < 1 {
        crate::timeout::check()?;
        let value: Basic = subs(&function, k, &Basic::int(start))?;
        if !is_true(&value, Predicate::finite) {
            return Ok(None);
        }
        constant = add(&[constant, value])?;
        start += 1;
    }
    let mut divergent: Basic = Basic::zero();
    let mut terms: Vec<Monomial> = Vec::new();
    let below: Basic = Basic::int(-order);
    let mut error: Scale = (below.clone(), 0);
    for ((e, m), c) in &expansion.monomials {
        let s: Basic = neg(e)?;
        if !is_true(&s, Predicate::extended_real) {
            return Ok(None);
        }
        let (found, left_out) = monomial_terms(&s, *m, &below)?;
        for t in found {
            terms.push(Monomial {
                coefficient: mul(&[c.clone(), t.coefficient])?,
                exponent: t.exponent,
                logs: t.logs,
            });
        }
        if larger_scale(&left_out, &error)? {
            error = left_out;
        }
        if !is_true(&sub(&s, &Basic::one())?, Predicate::extended_positive) {
            // the divergent part: its constant and its first terms
            let growing: Basic = scale_expr(k, e, *m)?;
            divergent = add(&[divergent, mul(&[c.clone(), growing.clone()])?])?;
            let mut first: Vec<Basic> = Vec::new();
            for j in 1..start {
                crate::timeout::check()?;
                first.push(subs(&growing, k, &Basic::int(j))?);
            }
            let regular: Basic = sub(&regularized_constant(&s, *m)?, &add(&first)?)?;
            constant = add(&[constant, mul(&[c.clone(), regular])?])?;
        }
    }
    let polynomial: bool = expansion.sigma.is_none()
        && expansion
            .monomials
            .iter()
            .all(|((e, m), _)| is_integer_class(e) && is(e, Predicate::negative) == Some(false) && *m == 0);
    if let Some(sigma) = &expansion.sigma {
        let remainder: Scale = (sub(&Basic::one(), sigma)?, expansion.mu);
        if larger_scale(&remainder, &error)? {
            error = remainder;
        }
    }
    let g: Basic = sub(&function, &divergent)?;
    let mut kept: Vec<Monomial> = Vec::new();
    for t in collected(&terms)? {
        if t.exponent == Basic::zero() && t.logs == 0 {
            constant = add(&[constant, t.coefficient])?;
        } else {
            kept.push(t);
        }
    }
    let convergent: bool = divergent == Basic::zero() && !polynomial;
    let expanded = |constant: Basic, terms: Vec<Monomial>, exact: bool| SumExpansion {
        point: point.clone(),
        constant,
        terms,
        error_exponent: error.0.clone(),
        error_logs: error.1,
        exact,
        convergent,
    };
    if let Some(placeholder) = placeholder.filter(|_| !polynomial) {
        return Ok(Some(expanded(placeholder.clone(), kept, false)));
    }
    if !polynomial && crate::core::function::expand_method(&g)? != Basic::zero() {
        let rest: Basic = infinite_sum(&g, k, &Basic::int(start))?;
        if has_any(&rest, is_sum) {
            // the partial sums in closed form: the constant is the limit of their difference with the terms
            if let Some(closed) = constant_of_closed_form(&function, k, a, &kept)? {
                // (the whole constant: the limit of the closed form of the sum from the lower limit)
                return Ok(Some(expanded(closed, kept, false)));
            }
        }
        constant = add(&[constant, rest])?;
    }
    // (a polynomial: the terms of the Euler-Maclaurin formula end above the remainder, which is 0)
    let rename: HashMap<Basic, Basic> = HashMap::from([(k.clone(), original.clone())]);
    Ok(Some(expanded(constant.xreplace(&rename), kept, polynomial)))
}

/// `constant*N**power*exp(growth)*(1 + corrections +
/// O(N**error_exponent*log(N)**error_logs))` (`ProductExpansion`).
#[derive(Clone, Debug)]
pub struct ProductExpansion {
    pub point: Basic,
    pub constant: Basic,
    pub power: Basic,
    pub growth: Basic,
    pub corrections: Basic,
    pub error_exponent: Basic,
    pub error_logs: i64,
}

impl ProductExpansion {
    /// The expansion without the factor which tends to 1 (`prefactor`).
    pub fn prefactor(&self) -> R {
        mul(&[
            self.constant.clone(),
            pow(&self.point, &self.power)?,
            exp(&self.growth)?,
        ])
    }

    /// The expansion with its order term (`as_expr`).
    pub fn as_expr(&self) -> R {
        let bound: Basic = scale_expr(&self.point, &self.error_exponent, self.error_logs)?;
        let rest: Basic = add(&[
            Basic::one(),
            self.corrections.clone(),
            order_at_infinity(&bound, &self.point)?,
        ])?;
        mul(&[self.prefactor()?, rest])
    }
}

/// The terms of `exp(d) - 1 = d + d**2/2 + ...` above the remainder of `found`,
/// `d` the sum `decaying` of its terms which tend to 0; `None` when a term is
/// not a monomial.
fn exponentiated(found: &SumExpansion, decaying: &Basic, point: &Basic) -> OptR {
    use crate::core::function::expand_method;
    // exp(d) = 1 + d + d**2/2 + ... while the powers of d are above the remainder: d is O(N**(-lam))
    let mut least: Option<(f64, Basic)> = None;
    for t in &found.terms {
        if !is_true(&t.exponent, Predicate::extended_negative) {
            continue;
        }
        let exponent: Basic = neg(&t.exponent)?;
        let size: f64 = crate::core::evalf::to_float(&exponent)?;
        if !least.as_ref().is_some_and(|(smallest, _)| *smallest <= size) {
            least = Some((size, exponent));
        }
    }
    let Some((_, lam)) = least else {
        return Err(crate::error::value_error("no term tends to 0".to_string()));
    };
    let mut total: Basic = Basic::zero();
    let mut power_term: Basic = Basic::one();
    let mut degree: i64 = 0;
    loop {
        crate::timeout::check()?;
        degree += 1;
        power_term = expand_method(&mul(&[power_term, decaying.clone()])?)?;
        total = add(&[total, div(&power_term, &Basic::integer(factorial(degree as u64)?))?])?;
        let next: Basic = mul(&[Basic::int(-(degree + 1)), lam.clone()])?;
        if !is_true(&sub(&next, &found.error_exponent)?, Predicate::extended_positive) {
            break;
        }
    }
    let error: Scale = (found.error_exponent.clone(), found.error_logs);
    let mut kept: Vec<Basic> = Vec::new();
    for term in terms_of(&expand_method(&total)?) {
        let Some((_, exponent, logs)) = monomial(&term, point)? else {
            return Ok(None);
        };
        if larger_scale(&(exponent, logs), &error)? {
            kept.push(term);
        }
    }
    Ok(Some(add(&kept)?))
}

/// The asymptotic expansion of `Product(f, (k, a, N))` as `N` tends to
/// infinity for factors `f(k)` positive from `k = a` on: the exponential of
/// the expansion of the sum of their logarithms ([`sum_expansion`]), `None`
/// when it is not found (`product_expansion`).
pub fn product_expansion(
    f: &Basic,
    k: &Basic,
    a: &Basic,
    point: &Basic,
    order: i64,
) -> PolyResult<Option<ProductExpansion>> {
    if !is_integer_class(a) {
        return Ok(None);
    }
    let j: Basic = Dummy::new("j", &[(Predicate::integer, true), (Predicate::nonnegative, true)]).0;
    if !is_true(&subs(f, k, &add(&[a.clone(), j])?)?, Predicate::positive) {
        return Ok(None);
    }
    let index: Basic = if is_true(a, Predicate::positive) {
        positive_index("k")
    } else {
        k.clone()
    };
    let logarithm: Basic = crate::core::function::expand_log(&log(&subs(f, k, &index)?)?, true, false, false)?;
    let Some(found) = sum_expansion(&logarithm, &index, a, point, order, None)? else {
        return Ok(None);
    };
    let mut power: Basic = Basic::zero();
    let mut growth: Basic = Basic::zero();
    let mut decaying: Basic = Basic::zero();
    for t in &found.terms {
        if t.logs == 1 && is_true(&t.exponent, Predicate::extended_nonnegative) {
            // c*N**e*log(N): a factor N**(c*N**e)
            power = add(&[power, mul(&[t.coefficient.clone(), pow(point, &t.exponent)?])?])?;
        } else if is_true(&t.exponent, Predicate::extended_positive) || (t.exponent == Basic::zero() && t.logs > 1) {
            growth = add(&[growth, t.as_expr(point)?])?;
        } else if is_true(&t.exponent, Predicate::extended_negative) {
            decaying = add(&[decaying, t.as_expr(point)?])?;
        } else {
            return Ok(None);
        }
    }
    let mut corrections: Basic = Basic::zero();
    if decaying != Basic::zero() {
        match exponentiated(&found, &decaying, point)? {
            Some(kept) => corrections = kept,
            None => return Ok(None),
        }
    }
    let rename: HashMap<Basic, Basic> = HashMap::from([(index, k.clone())]);
    let mut constant: Basic = exp(&found.constant)?.xreplace(&rename);
    let product_to = |upper: &Basic| {
        crate::concrete::expr_with_limits::node(Head::Product, f, &[(k.clone(), a.clone(), upper.clone())])
    };
    if power == Basic::zero() && growth == Basic::zero() {
        // a convergent product: the constant is the infinite product, in closed form when it has one
        let whole: Basic = product_to(&Basic::oo())?;
        let closed: Option<Basic> = attempt_within(budget(), || crate::core::function::doit(&whole))?
            .filter(|c| !has_any(c, is_product) && !has_any(c, is_limit) && is_true(c, Predicate::finite));
        if let Some(closed) = closed {
            constant = closed;
        } else if has_any(&found.constant, is_sum) {
            constant = whole;
        }
    } else if has_any(&found.constant, is_sum) {
        // the partial products in closed form: the constant is the limit of their quotient by the growth
        let upper: Basic = positive_index("N");
        let partial: Option<Basic> = attempt_within(budget(), || crate::core::function::doit(&product_to(&upper)?))?;
        if let Some(partial) = partial.filter(|p| !has_any(p, is_product)) {
            let at: HashMap<Basic, Basic> = HashMap::from([(point.clone(), upper.clone())]);
            let growing: Basic = mul(&[pow(&upper, &power.xreplace(&at))?, exp(&growth.xreplace(&at))?])?;
            if let Some(value) = finite_limit(&div(&partial, &growing)?, &upper)? {
                if is(&value, Predicate::zero) == Some(false) {
                    constant = value;
                }
            }
        }
    }
    Ok(Some(ProductExpansion {
        point: point.clone(),
        constant,
        power,
        growth,
        corrections,
        error_exponent: found.error_exponent,
        error_logs: found.error_logs,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index() -> Basic {
        Symbol::new("k", &[(Predicate::integer, true), (Predicate::positive, true)]).0
    }

    /// `k**2*log(k)**3/5` is `1/5*k**2*log(k)**3`, `sin(k)` is no monomial.
    #[test]
    fn monomials() {
        let k: Basic = index();
        let fifth: Basic = Basic::from_rational(rat(1, 5));
        let term: Basic = mul(&[fifth.clone(), scale_expr(&k, &Basic::int(2), 3).unwrap()]).unwrap();
        assert_eq!(monomial(&term, &k).unwrap(), Some((fifth, Basic::int(2), 3)));
        let wave: Basic = crate::functions::elementary::trigonometric::sin(&k).unwrap();
        assert_eq!(monomial(&wave, &k).unwrap(), None);
    }

    /// `zeta'(-2) = -zeta(3)/(4*pi**2)`.
    #[test]
    fn derivative_of_zeta() {
        let found: Basic = zeta_derivative_constant(&Basic::int(-2), 1).unwrap();
        assert_eq!(found.to_string(), "zeta(3)/(4*pi**2)");
    }

    /// `sum(1/k) = log(N) + 1/(2*N) - 1/(12*N**2) + O(N**(-4))`.
    #[test]
    fn harmonic_terms() {
        let (terms, error) = monomial_terms(&Basic::one(), 0, &Basic::int(-4)).unwrap();
        let shown: Vec<String> = terms
            .iter()
            .map(|t| format!("{} {} {}", t.coefficient, t.exponent, t.logs))
            .collect();
        assert_eq!(shown, ["1 0 1", "1/2 -1 0", "-1/12 -2 0"]);
        assert_eq!(error, (Basic::int(-4), 0));
    }
}
