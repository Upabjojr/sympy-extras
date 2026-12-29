//! Port of `sympy_extras/solvers/nonlinear_recurrences.py`, whose documentation
//! follows.
//!
//! Nonlinear recurrences: periodic, multiplicative, Riccati and conjugate maps.
//!
//! The nonlinear methods of `rsolve`, which
//! `rsolve_nonlinear` tries in this order after the linear one (a
//! recurrence is written with `y(n + i)`, its least shift moved to `y(n)`,
//! and it holds for every `n >= 0`):
//!
//! * `rsolve_periodic`: an **autonomous** recurrence `y(n + m) = F(y(n), ..., y(n + m - 1))`,
//!   `F` rational, whose map `(y_0, ..., y_(m-1)) -> (y_1, ..., y_m)`
//!   has a finite order `p`: the iterates are
//!   computed on symbols until they come back to them, an identity of
//!   rational functions which proves that every solution has the period
//!   `p`; the solution is a `Piecewise` in `Mod(n, p)`. Möbius maps of
//!   finite order (`y(n + 1) = -1/(y(n) + 1)`, period 3; the order of a
//!   Möbius map with rational coefficients is 2, 3, 4 or 6), Lyness'
//!   recurrence `y(n + 2) = (y(n + 1) + 1)/y(n)` (period 5), Todd's
//!   `y(n + 3) = (1 + y(n + 1) + y(n + 2))/y(n)` (period 8) (5),
//!   `y(n + 2) = y(n + 1)/y(n)` (period 6). A periodic map is birational,
//!   so `F` must be of degree one in `y(n)`; the search stops at the
//!   period `_PERIOD_BOUND` or when the degree of an iterate (in the
//!   unknowns and the parameters) passes `_DEGREE_BOUND`. A Möbius map
//!   `(a*y + b)/(c*y + d)` is searched only when `(a + d)**2/(a*d - b*c)`
//!   is a number (`2 + 2*cos(2*pi*j/p)` for the order `p`), up to the
//!   order 6 when it is rational, `_MOBIUS_PERIOD_BOUND` otherwise.
//! * `rsolve_multiplicative`: `y(n + m) = c(n)*y(n)**e_0*...*y(n + m - 1)**e_(m-1)`
//!   with rational exponents. The logarithms satisfy the linear
//!   recurrence `w(n + m) = e_0*w(n) + ... + e_(m-1)*w(n + m - 1) + log c(n)`,
//!   solved without taking a logarithm: `y(n) = y(0)**E_0(n)*...*y(m - 1)**E_(m-1)(n)*C(n)`,
//!   the exponents `E_j` solving the homogeneous
//!   recurrence from `E_j(i) = [i = j]` (by
//!   `rsolve_linear`), and `C(n)` the
//!   solution from `C(0) = ... = C(m - 1) = 1`: a factor `b` free of `n`
//!   and a power `b**g(n)` of a base free of `n` give `b**G(n)`, `G`
//!   solving the recurrence with the right-hand side `1` or `g(n)` from
//!   zeros, and the other factors `r(n)` give `Product(r(j)**h(n - 1 - j), (j, 0, n - 1))`,
//!   `h = E_(m-1)` the impulse response (with `e_0 = -1`,
//!   `m = 1`, `y(n)*y(n + 1) = r(n)`, the products over the even and
//!   the odd `j` instead, closed by
//!   `product`).
//! * `rsolve_riccati`: `y(n + 1) = (a*y(n) + b)/(c*y(n) + d)`, the
//!   coefficients functions of `n`, `c != 0`, `a*d - b*c != 0` (4).
//!   With a solution `p` free of `n` (a common root of `c*p**2 + (d - a)*p - b`
//!   for every `n`; `p = 0` when `b = 0`, the *Bernoulli*
//!   case `y(n + 1) = a*y(n)/(c*y(n) + d)`) the substitution `y = p + 1/v`
//!   gives the first order linear recurrence `v(n + 1) = (c*p + d)**2/(a*d - b*c)*v(n) + c*(c*p + d)/(a*d - b*c)`;
//!   otherwise
//!   `c(n)*y(n) + d(n) = u(n + 1)/u(n)` gives the second order one `u(n +
//!   2) - (d(n + 1) + a(n)*c(n + 1)/c(n))*u(n + 1) + c(n + 1)/c(n)*(a(n)*d(n)
//!   - b(n)*c(n))*u(n) = 0` from `u(0) = 1`, `u(1) = c(0)*y(0) + d(0)`. Both are solved by `rsolve_linear`. The substitutions fail at the nonnegative integer zeros of `a*d
//!   - b*c` (and of `c`
//!   for the second): the first values up to the last of them
//!   are computed by the recurrence, and the solution starts after it, the
//!   first values cases `Eq(n, k)`. When `a*d - b*c` vanishes identically
//!   every step after the first gives `a/c`.
//! * `rsolve_map`: an autonomous first order `y(n + 1) = f(y(n))`, `f`
//!   a rational function of degree `k >= 2` with an *exceptional point* (a
//!   point whose preimage is itself, or a cycle of two such points) (1)
//!   (2): the critical points of multiplicity `k - 1` (the multiple roots
//!   of `P'*Q - P*Q'` for `f = P/Q`, and infinity) are the candidates.
//!   Two of them fixed: the Möbius map `M` sending them to `0` and
//!   infinity conjugates `f` to `c*z**k`; swapped: to `c*z**(-k)`; one
//!   fixed: `M` sending it to infinity conjugates `f` to a polynomial,
//!   which is solved when it is affinely conjugate to a monomial or to a
//!   Chebyshev polynomial up to sign, `A*g(x) + B = s*D_k(A*x + B)`, `s = +-1`,
//!   `D_k(t + 1/t) = t**k + t**(-k)` the Dickson polynomial
//!   (`D_k(2*x) = 2*T_k(x)`) (3). Then with `w(0) = t + 1/t`, `w(n) = s**n*(t**(k**n) + t**(-k**n))`.
//!   Examples: `y(n + 1) = y(n)**2 - 2`,
//!   `2*y(n)**2 - 1`, the Chebyshev polynomials, the logistic map `r*y*(1 - y)`
//!   at `r = 4` (Schröder's `sin(2**n*t)**2` (6)) and `r = 2`,
//!   Newton's iteration `(y**2 + a)/(2*y)` for a square root. The maps
//!   without an exceptional point (Lattès maps, `y**2 + c` for `c != 0, -2`)
//!   are not solved.
//!
//! Behaviour decisions (also in `docs/conventions.md`):
//!
//! * without initial values the free values are the constants `C0, C1, ...`
//!   (`y(0), ..., y(m - 1)`); `init` gives values for some of them;
//!   a value at an index `>= m` gives `None`;
//! * no logarithm is taken: with integer exponents a multiplicative
//!   recurrence is solved for every value, negative and complex ones
//!   included. With other rational exponents the powers are the principal
//!   ones: the solution is returned when it is right for every value (first
//!   order, exponent `|e| < 1`, the factors of `c(n)` positive: the
//!   argument of `y(n)` stays in `(-pi, pi]`), or when the initial values
//!   given are positive numbers and the factors of `c(n)` are positive
//!   (every value is then positive); otherwise `None`;
//! * the iterates of a map conjugate to a Chebyshev polynomial are written
//!   with `2*cos(k**n*acos(w(0)/2))` when `w(0)` is a real number in
//!   `[-2, 2]`, with `t**(k**n) + t**(-k**n)`, `t = (w(0) + sqrt(w(0)**2 - 4))/2`,
//!   otherwise (both are right for every complex value);
//! * an initial value at which the closed form is undefined though the
//!   sequence is (the point a conjugacy sends to infinity, which is fixed or
//!   in a 2-cycle) gets its own case `Eq(C0, value)`;
//! * a periodic solution is `Piecewise((y(0), Eq(Mod(n, p), 0)), ..., (y(p - 1), True))`,
//!   also for a multiplicative or a Riccati recurrence which is
//!   periodic (`y(n + 1) = 1/y(n)`);
//! * the cases of the isolated values of the parameters (a Riccati recurrence
//!   or a map) have the time of
//!   `with_special_values`; when it runs
//!   out before they are all found and decided the answer is `None`, as for
//!   `rsolve_linear`, not the general
//!   formula, which may be undefined at a value not reached.
//!
//! The module is written on the core and does not import SymPy.
//!
//! # References
//!
//! 1. A. F. Beardon, *Iteration of Rational Functions*, Graduate Texts in
//!    Mathematics 132, Springer, 1991, §4.1 (exceptional points: a rational
//!    map with one is conjugate to a polynomial, with two to `z**(+-k)`).
//! 2. J. F. Ritt, Periodic functions with a multiplication theorem, Trans.
//!    Amer. Math. Soc. 23 (1922) 16–25 (the rational maps with closed form
//!    iterates: powers, Chebyshev polynomials and Lattès maps).
//! 3. R. Lidl, G. L. Mullen, G. Turnwald, *Dickson Polynomials*, Longman,
//!    1993, ch. 2.
//! 4. S. Elaydi, *An Introduction to Difference Equations*, 3rd ed.,
//!    Springer, 2005, ch. 2 (Riccati equations reduced to linear ones).
//! 5. E. A. Grove, G. Ladas, *Periodicities in Nonlinear Difference
//!    Equations*, Chapman & Hall/CRC, 2005 (Lyness' and Todd's recurrences).
//! 6. E. Schröder, Ueber iterirte Functionen, Math. Ann. 3 (1870)
//!    296–322.

#![allow(clippy::mutable_key_type)]

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::concrete::products::product;
use crate::concrete::summations::summation;
use crate::core::assumptions::{is_number, Predicate};
use crate::core::basic::{Basic, Head, RelOp, UndefinedFunction};
use crate::core::expr::is;
use crate::core::function::{expand_default as expand, Hints};
use crate::core::logic::true_;
use crate::core::printing::could_extract_minus_sign;
use crate::core::relational::rel;
use crate::core::sorting::sort_key;
use crate::core::subs::{subs, subs_mapping};
use crate::core::symbol::{Dummy, Symbol};
use crate::error::{PolyError, PolyResult};
use crate::functions::elementary::piecewise::{piecewise, piecewise_fold};
use crate::numbers::{abs, denom, is_negative, numer, rat, Int, Rat};
use crate::polys::polytools::{Poly, PolyOrExpr};
use crate::simplify::radsimp::{denom_of, numer_of};
use crate::solvers::recurr::{
    factors_of, integer_value, pairs_of, piecewise as piecewise_cases, rsolve_linear, symbol_name,
};
use crate::solvers::recurrence_systems::{difference, function_of, index_of, polynomial};
use crate::solvers::rsolve::{init_values, shifts_in, Values};
use crate::special_values::{undefined_at, with_complete_special_values, Point as ParameterPoint, MAX_POINTS};

type R = PolyResult<Basic>;

/// The longest period looked for ([`MOBIUS_PERIOD_BOUND`] for the first
/// order).
const PERIOD_BOUND: usize = 12;
const MOBIUS_PERIOD_BOUND: usize = 30;
/// The largest total degree of an iterate in the search for a period.
const DEGREE_BOUND: i64 = 12;

fn int(n: i64) -> Basic {
    Basic::int(n)
}
fn ratio_of(p: i64, q: i64) -> Basic {
    Basic::from_rational(rat(p, q))
}
fn add(args: &[Basic]) -> R {
    crate::core::add::add(args)
}
fn mul(args: &[Basic]) -> R {
    crate::core::mul::mul(args)
}
/// `mul(MINUS_ONE, a)`.
fn minus(a: &Basic) -> R {
    mul(&[int(-1), a.clone()])
}
/// `add(a, mul(MINUS_ONE, b))`.
fn sub(a: &Basic, b: &Basic) -> R {
    add(&[a.clone(), minus(b)?])
}
fn power(a: &Basic, b: &Basic) -> R {
    crate::core::power::pow(a, b)
}
/// `power(a, k)` for an integer `k`.
fn power_int(a: &Basic, k: i64) -> R {
    power(a, &int(k))
}
fn inverse(a: &Basic) -> R {
    power_int(a, -1)
}
fn sqrt(a: &Basic) -> R {
    power(a, &Basic::half())
}
fn cancel(e: &Basic) -> R {
    crate::polys::polytools::cancel(e, &[])
}
fn together(e: &Basic) -> R {
    crate::polys::rationaltools::together(e, false, true)
}
fn radsimp(e: &Basic) -> R {
    crate::simplify::radsimp::radsimp(e, true, 4)
}
fn modulo(a: &Basic, b: i64) -> R {
    crate::core::modulo::modulo(a, &int(b))
}
/// The node `Eq(a, b)`, not evaluated.
fn equation_node(a: &Basic, b: &Basic) -> Basic {
    rel(RelOp::Eq, a, b)
}
fn zero_node(e: &Basic) -> bool {
    *e == Basic::zero()
}
fn one_node(e: &Basic) -> bool {
    *e == Basic::one()
}
fn holds(e: &Basic, p: Predicate) -> bool {
    is(e, p) == Some(true)
}
fn has_any(e: &Basic, symbols: &[Basic]) -> bool {
    symbols.iter().any(|s| e.has(s))
}
/// The coefficient of degree `k` of a univariate polynomial.
fn nth(p: &Poly, k: i64) -> R {
    match u32::try_from(k) {
        Ok(k) => p.nth(&[k]),
        Err(_) => Ok(Basic::zero()),
    }
}
/// The value, `None` for a `BasePolynomialError`.
fn unless_polynomial_error<T>(found: PolyResult<T>) -> PolyResult<Option<T>> {
    match found {
        Ok(value) => Ok(Some(value)),
        Err(PolyError::Polys(..)) => Ok(None),
        Err(error) => Err(error),
    }
}
/// The free symbols in the canonical order.
fn sorted_symbols(symbols: impl IntoIterator<Item = Basic>) -> Vec<Basic> {
    let mut found: Vec<Basic> = symbols.into_iter().collect();
    found.sort_by_cached_key(sort_key);
    found
}
/// `(base, exponent)` of a power, `(factor, 1)` of another factor.
fn base_and_exponent(factor: &Basic) -> (Basic, Basic) {
    if factor.is_pow() {
        (factor.args()[0].clone(), factor.args()[1].clone())
    } else {
        (factor.clone(), Basic::one())
    }
}

// ---------------------------------------------------------------------------
// the equation

/// The application of the function of `y` at `point` (`_at`).
fn at(y: &Basic, point: &Basic) -> R {
    function_of(y)?.apply(vec![point.clone()])
}

/// `name(n)` for a new undefined function (`_applied`).
fn applied(name: &str, n: &Basic) -> R {
    let function: Arc<UndefinedFunction> = Arc::new(UndefinedFunction::new(name, None, &[]));
    function.apply(vec![n.clone()])
}

fn constant(i: i64) -> Basic {
    Symbol::new(&format!("C{}", i), &[]).0
}

/// `e` with `n` replaced by `n + k` (`_shifted`).
fn shifted(e: &Basic, n: &Basic, k: i64) -> R {
    subs(e, n, &add(&[n.clone(), int(k)])?)
}

/// Whether an infinity or `nan` is in `e` (`_undefined`).
fn undefined(e: &Basic) -> bool {
    e.preorder().iter().any(|a| {
        matches!(
            a.head(),
            Head::ComplexInfinity | Head::NaN | Head::Infinity | Head::NegativeInfinity
        )
    })
}

/// `y(n + m) = value`, the shift `y(n + i)` written as `unknowns[i]`
/// (`_Explicit`).
struct Explicit {
    value: Basic,
    unknowns: Vec<Basic>,
    n: Basic,
    values: Values,
}

impl Explicit {
    fn order(&self) -> usize {
        self.unknowns.len()
    }

    /// The first values: given, or the constants `C0, C1, ...`.
    fn start(&self) -> Vec<Basic> {
        (0..self.order() as i64)
            .map(|i| self.values.get(&i).cloned().unwrap_or_else(|| constant(i)))
            .collect()
    }
}

/// The recurrence solved for its highest shift, the least moved to `y(n)`;
/// `None` when it is not of degree one in the highest shift, when its least
/// shift is above `y(n)` (`y(0)` free in another sense) or when `init` gives a
/// value beyond the first `m` (`_explicit`).
fn explicit_form(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Explicit>> {
    let values: Values = init_values(init, y)?;
    let n: Basic = index_of(y)?;
    let mut expr: Basic = difference(equation)?;
    let shifts: Vec<i64> = shifts_in(&expr, y, &n)?;
    let least: i64 = shifts[0];
    if least > 0 {
        return Ok(None);
    }
    if least != 0 {
        expr = shifted(&expr, &n, -least)?;
    }
    let m: i64 = shifts[shifts.len() - 1] - least;
    if m < 1 || values.keys().any(|k| *k < 0 || *k >= m) {
        return Ok(None);
    }
    let mut unknowns: Vec<Basic> = (0..=m).map(|i| Dummy::new(&format!("u{}", i), &[]).0).collect();
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    for (s, u) in (0..=m).zip(&unknowns) {
        rule.push((at(y, &add(&[n.clone(), int(s)])?)?, u.clone()));
    }
    let replaced: Basic = subs_mapping(&expr, &rule)?;
    let top: Basic = unknowns.pop().expect("m >= 1");
    let fraction: Basic = together(&replaced)?;
    if denom_of(&fraction)?.has(&top) {
        return Ok(None);
    }
    let Some(poly) = polynomial(&numer_of(&fraction)?, std::slice::from_ref(&top))? else {
        return Ok(None);
    };
    if poly.degree(0)? != 1 {
        return Ok(None);
    }
    let coefficients: Vec<Basic> = poly.all_coeffs()?;
    let (a, b): (&Basic, &Basic) = (&coefficients[0], &coefficients[1]);
    if a.has(&top) || b.has(&top) {
        return Ok(None);
    }
    Ok(Some(Explicit {
        value: together(&mul(&[int(-1), b.clone(), inverse(a)?])?)?,
        unknowns,
        n,
        values,
    }))
}

/// The numerator and the denominator of `e` as polynomials in `gens` whose
/// coefficients are free of them; `None` when `e` is no rational function of
/// them (`_rational`).
fn rational(e: &Basic, gens: &[Basic]) -> PolyResult<Option<(Poly, Poly)>> {
    let e: Basic = cancel(e)?;
    let Some(p) = polynomial(&numer_of(&e)?, gens)? else {
        return Ok(None);
    };
    let Some(q) = polynomial(&denom_of(&e)?, gens)? else {
        return Ok(None);
    };
    for part in [&p, &q] {
        if part.coeffs()?.iter().any(|c| has_any(c, gens)) {
            return Ok(None);
        }
    }
    Ok(Some((p, q)))
}

/// Whether `e` is proved zero (by cancellation, or as a number) (`_is_zero`).
fn is_zero(e: &Basic) -> PolyResult<bool> {
    let reduced: Basic = cancel(&expand(e)?)?;
    if zero_node(&reduced) {
        return Ok(true);
    }
    if !is_number(&reduced) {
        return Ok(zero_node(&cancel(&radsimp(&reduced)?)?));
    }
    Ok(crate::numeric::proved_zero(&reduced))
}

/// The sequence of period `terms.len()` repeating `terms` (`_cyclic`).
fn cyclic(terms: &[Basic], n: &Basic) -> R {
    let p: usize = terms.len();
    if p == 1 {
        return Ok(terms[0].clone());
    }
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (i, term) in terms[..p - 1].iter().enumerate() {
        pairs.push((term.clone(), equation_node(&modulo(n, p as i64)?, &int(i as i64))));
    }
    pairs.push((terms[p - 1].clone(), true_()));
    Ok(piecewise_cases(&pairs))
}

/// `Piecewise((firsts[0], Eq(n, 0)), ..., (general, True))`, without the first
/// values which `general` gives (`_with_first_values`).
fn with_first_values(firsts: &[Basic], general: &Basic, n: &Basic) -> R {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (i, v) in firsts.iter().enumerate() {
        let index: Basic = int(i as i64);
        let here: Basic = subs(general, n, &index)?;
        if !undefined(&here) && !has_product(&here) && is_zero(&sub(&here, v)?)? {
            continue;
        }
        pairs.push((v.clone(), equation_node(n, &index)));
    }
    if pairs.is_empty() {
        return Ok(general.clone());
    }
    pairs.push((general.clone(), true_()));
    piecewise(&pairs)
}

fn has_product(e: &Basic) -> bool {
    e.preorder().iter().any(|t| matches!(t.head(), Head::Product))
}

// ---------------------------------------------------------------------------
// periodic recurrences

/// The iterates `Y_0, ..., Y_(p-1)` (in the unknowns) of a map of finite order
/// `p`; `None` when none is found within the bounds (`_period`).
fn period_of(map: &Basic, unknowns: &[Basic]) -> PolyResult<Option<Vec<Basic>>> {
    let m: usize = unknowns.len();
    let Some((p, q)) = rational(map, unknowns)? else {
        return Ok(None);
    };
    if p.degree(0)?.max(q.degree(0)?) != 1 {
        return Ok(None);
    }
    let mut bound: usize = PERIOD_BOUND;
    if m == 1 {
        // a Moebius map has the finite order p > 1 only if trace**2/det is
        // 2 + 2*cos(2*pi*j/p), j prime to p: a number, and 0, 1, 2, 3 (p =
        // 2, 3, 4, 6) when it is rational (the iteration below proves it)
        let (a, b, c, d) = (nth(&p, 1)?, nth(&p, 0)?, nth(&q, 1)?, nth(&q, 0)?);
        let det: Basic = cancel(&add(&[mul(&[a.clone(), d.clone()])?, mul(&[int(-1), b, c])?])?)?;
        if zero_node(&det) {
            return Ok(None);
        }
        let ratio: Basic = cancel(&mul(&[power_int(&add(&[a, d])?, 2)?, inverse(&det)?])?)?;
        if !ratio.free_symbols().is_empty() {
            return Ok(None);
        }
        if ratio.is_rational_class() {
            if !(0..=3).any(|k| ratio == int(k)) {
                return Ok(None);
            }
            bound = 6;
        } else {
            bound = MOBIUS_PERIOD_BOUND;
        }
    }
    // the degrees in the parameters too: they grow when the map is not periodic
    let mut gens: Vec<Basic> = unknowns.to_vec();
    gens.extend(sorted_symbols(
        map.free_symbols().into_iter().filter(|s| !unknowns.contains(s)),
    ));
    let mut terms: Vec<Basic> = unknowns.to_vec();
    while terms.len() < bound + m {
        let rule: HashMap<Basic, Basic> = unknowns
            .iter()
            .cloned()
            .zip(terms[terms.len() - m..].iter().cloned())
            .collect();
        let following: Basic = cancel(&map.xreplace(&rule))?;
        let Some((top, bottom)) = rational(&following, &gens)? else {
            return Ok(None);
        };
        if top.total_degree().max(bottom.total_degree()) > DEGREE_BOUND {
            return Ok(None);
        }
        terms.push(following);
        let p: usize = terms.len() - m;
        if terms[p..] == *unknowns {
            terms.truncate(p);
            return Ok(Some(terms));
        }
    }
    Ok(None)
}

/// The solution of an autonomous recurrence `y(n + m) = F(y(n), ..., y(n + m -
/// 1))`, `F` rational, all of whose solutions are periodic, as a `Piecewise` in
/// `Mod(n, p)`; `None` when no period is found (see the module documentation),
/// or when a value of the sequence from `init` is undefined
/// (`rsolve_periodic`): `Piecewise((C0, Eq(Mod(n, 3), 0)), (-1/(C0 + 1),
/// Eq(Mod(n, 3), 1)), ((-C0 - 1)/C0, True))` for `y(n + 1) = -1/(y(n) + 1)`.
pub fn rsolve_periodic(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let Some(explicit) = explicit_form(equation, y, init)? else {
        return Ok(None);
    };
    if explicit.value.has(&explicit.n) {
        return Ok(None);
    }
    let Some(period) = period_of(&explicit.value, &explicit.unknowns)? else {
        return Ok(None);
    };
    let (m, p): (usize, usize) = (explicit.order(), period.len());
    let start: Vec<Basic> = explicit.start();
    let mut values: Vec<Basic> = start.clone();
    // the values by the recurrence, up to the return to the initial ones
    while values.len() < p + m {
        let rule: HashMap<Basic, Basic> = explicit
            .unknowns
            .iter()
            .cloned()
            .zip(values[values.len() - m..].iter().cloned())
            .collect();
        let following: Basic = cancel(&explicit.value.xreplace(&rule))?;
        if undefined(&following) {
            return Ok(None);
        }
        values.push(following);
    }
    for (i, first) in start.iter().enumerate() {
        if !is_zero(&sub(&values[p + i], first)?)? {
            return Ok(None);
        }
    }
    cyclic(&values[..p], &explicit.n).map(Some)
}

// ---------------------------------------------------------------------------
// multiplicative recurrences

fn expand_power_base(e: &Basic) -> R {
    let hints = Hints {
        mul: false,
        multinomial: false,
        power_base: true,
        power_exp: false,
        log: false,
        force: false,
        complex: false,
        trig: false,
        func: false,
    };
    crate::core::function::expand_with(e, true, hints)
}

/// The value of an `Integer` or a `Rational`.
fn rational_value(e: &Basic) -> Option<Rat> {
    if e.is_rational_class() {
        e.as_rational().cloned()
    } else {
        None
    }
}

/// `(c, [e_0, ...])` with `value = c*unknowns[0]**e_0*...`, the exponents
/// rational numbers and `c` free of the unknowns (`_monomial`).
fn monomial_of(value: &Basic, unknowns: &[Basic]) -> PolyResult<Option<(Basic, Vec<Rat>)>> {
    let mut exponents: Vec<Rat> = vec![Rat::ZERO; unknowns.len()];
    let mut coefficient: Vec<Basic> = Vec::new();
    for factor in factors_of(&expand_power_base(value)?) {
        let (base, exponent) = base_and_exponent(&factor);
        if let Some(i) = unknowns.iter().position(|u| *u == base) {
            let Some(e) = rational_value(&exponent) else {
                return Ok(None);
            };
            exponents[i] = &exponents[i] + &e;
        } else if has_any(&factor, unknowns) {
            return Ok(None);
        } else {
            coefficient.push(factor);
        }
    }
    Ok(Some((mul(&coefficient)?, exponents)))
}

/// `c(n) = constant*base_0**exponent_0(n)*...*rest(n)` (`_Coefficient`).
struct Coefficient {
    constant: Basic,
    powers: Vec<(Basic, Basic)>,
    rest: Basic,
}

fn split_coefficient(c: &Basic, n: &Basic) -> PolyResult<Coefficient> {
    let mut constants: Vec<Basic> = Vec::new();
    let mut powers: Vec<(Basic, Basic)> = Vec::new();
    let mut rest: Vec<Basic> = Vec::new();
    for factor in factors_of(c) {
        if !factor.has(n) {
            constants.push(factor);
        } else if factor.is_pow() && !factor.args()[0].has(n) {
            powers.push(base_and_exponent(&factor));
        } else {
            rest.push(factor);
        }
    }
    Ok(Coefficient {
        constant: mul(&constants)?,
        powers,
        rest: mul(&rest)?,
    })
}

fn positive(e: &Basic) -> bool {
    holds(e, Predicate::positive)
}

fn real_polynomial(g: &Basic, n: &Basic) -> PolyResult<bool> {
    let Some(poly) = polynomial(g, std::slice::from_ref(n))? else {
        return Ok(false);
    };
    Ok(poly.coeffs()?.iter().all(|c| holds(c, Predicate::real)))
}

/// Whether `e` is proved positive at every integer `n >= 0`: a product of
/// positive constants and of rational functions of `n` whose coefficients are
/// nonnegative numbers, the constant terms positive (or of positive powers of
/// them) (`_positive_for_nonnegative`).
fn positive_for_nonnegative(e: &Basic, n: &Basic) -> PolyResult<bool> {
    for factor in factors_of(e) {
        if !factor.has(n) {
            if !positive(&factor) {
                return Ok(false);
            }
            continue;
        }
        let (base, exponent) = base_and_exponent(&factor);
        if !base.has(n) {
            if !(positive(&base) && real_polynomial(&exponent, n)?) {
                return Ok(false);
            }
            continue;
        }
        if exponent.has(n) || !holds(&exponent, Predicate::real) {
            return Ok(false);
        }
        let Some(poly) = polynomial(&base, std::slice::from_ref(n))? else {
            return Ok(false);
        };
        let coefficients: Vec<Basic> = poly.all_coeffs()?;
        if !coefficients
            .iter()
            .all(|c| is_number(c) && holds(c, Predicate::nonnegative))
            || !coefficients.last().is_some_and(positive)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the closed form with principal powers is right for non-integer
/// exponents (see the module documentation) (`_principal_powers_hold`).
fn principal_powers_hold(
    coefficient: &Coefficient,
    exponents: &[Rat],
    start: &[Basic],
    given: bool,
    n: &Basic,
) -> PolyResult<bool> {
    if !positive(&coefficient.constant) && !one_node(&coefficient.constant) {
        return Ok(false);
    }
    for (b, g) in &coefficient.powers {
        if !(positive(b) && real_polynomial(g, n)?) {
            return Ok(false);
        }
    }
    if !one_node(&coefficient.rest) && !positive_for_nonnegative(&coefficient.rest, n)? {
        return Ok(false);
    }
    if exponents.len() == 1 && rat(-1, 1) < exponents[0] && exponents[0] < rat(1, 1) {
        return Ok(true);
    }
    Ok(given && start.iter().all(|v| is_number(v) && positive(v)))
}

/// `prod_(j < n) r(j)**((-1)**(n - 1 - j))` by the parity of `n`, the products
/// over the even and the odd `j` closed by `product` (`_alternating_product`).
fn alternating_product(r: &Basic, n: &Basic) -> R {
    let i: Basic = index_symbol(r);
    let bound: Basic = Dummy::new("N", &[]).0;
    let step = |shift: i64| -> R { subs(r, n, &add(&[mul(&[int(2), i.clone()])?, int(shift)])?) };
    let limit = (i.clone(), Basic::zero(), add(&[bound.clone(), int(-1)])?);
    let even: Basic = product(&mul(&[step(1)?, inverse(&step(0)?)?])?, &limit)?;
    let odd: Basic = mul(&[
        subs(r, n, &Basic::zero())?,
        product(&mul(&[step(2)?, inverse(&step(1)?)?])?, &limit)?,
    ])?;
    let half: Basic = Basic::half();
    piecewise(&[
        (
            subs(&even, &bound, &mul(&[n.clone(), half.clone()])?)?,
            equation_node(&modulo(n, 2)?, &Basic::zero()),
        ),
        (
            subs(&odd, &bound, &mul(&[add(&[n.clone(), int(-1)])?, half])?)?,
            true_(),
        ),
    ])
}

/// A symbol for an index which is not in `avoid` (`_index_symbol`).
fn index_symbol(avoid: &Basic) -> Basic {
    let free: BTreeSet<Basic> = avoid.free_symbols();
    ["j", "k", "i", "l"]
        .iter()
        .map(|name| Symbol::new(name, &[]).0)
        .find(|candidate| !free.contains(candidate))
        .unwrap_or_else(|| Dummy::new("j", &[]).0)
}

/// `z(n + m) - e_0*z(n) - ... - e_(m-1)*z(n + m - 1)` (`_linear_operator`).
fn linear_operator(exponents: &[Rat], z: &Basic, n: &Basic) -> R {
    let value = |i: usize| -> R { at(z, &add(&[n.clone(), int(i as i64)])?) };
    let mut terms: Vec<Basic> = vec![value(exponents.len())?];
    for (i, e) in exponents.iter().enumerate() {
        terms.push(mul(&[minus(&Basic::from_rational(e.clone()))?, value(i)?])?);
    }
    add(&terms)
}

/// The solution of `y(n + m) = c(n)*y(n)**e_0*...*y(n + m - 1)**e_(m-1)` with
/// rational exponents: `y(0)**E_0(n)*...*C(n)` (see the module documentation);
/// `None` for another equation, for a linear one (left to [`rsolve_linear`]),
/// when the linear recurrence of the exponents is not solved, or when the
/// principal powers of non-integer exponents are not proved right
/// (`rsolve_multiplicative`): `C0**(3**n)*c**(3**n/2 - 1/2)` for `y(n + 1) =
/// c*y(n)**3`, `2**(2**n - n - 1)` for `y(n + 1) = 2**n*y(n)**2`, `y(0) = 1`.
pub fn rsolve_multiplicative(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let Some(explicit) = explicit_form(equation, y, init)? else {
        return Ok(None);
    };
    let (m, n): (usize, &Basic) = (explicit.order(), &explicit.n);
    let Some((c, exponents)) = monomial_of(&explicit.value, &explicit.unknowns)? else {
        return Ok(None);
    };
    if zero_node(&c) || exponents.iter().all(|e| *e == Rat::ZERO) {
        return Ok(None);
    }
    if exponents.iter().filter(|e| **e == Rat::ONE).count() == 1
        && exponents.iter().filter(|e| **e != Rat::ZERO).count() == 1
    {
        // y(n + m) = c(n)*y(n + i): linear
        return Ok(None);
    }
    let coefficient: Coefficient = split_coefficient(&c, n)?;
    let start: Vec<Basic> = explicit.start();
    if !exponents.iter().all(|e| e.is_int())
        && !principal_powers_hold(&coefficient, &exponents, &start, explicit.values.len() == m, n)?
    {
        return Ok(None);
    }
    let z: Basic = applied("_e", n)?;
    let operator: Basic = linear_operator(&exponents, &z, n)?;
    // the values [i = which] at the first indices (0 for none)
    let unit = |which: Option<usize>| -> PolyResult<Vec<(Basic, Basic)>> {
        (0..m)
            .map(|i| Ok((at(&z, &int(i as i64))?, int(i64::from(Some(i) == which)))))
            .collect()
    };
    let mut factors: Vec<Basic> = Vec::new();
    let mut impulse: Basic = Basic::zero();
    for (which, first) in start.iter().enumerate() {
        let Some(exponent) = rsolve_linear(&operator, &z, Some(&unit(Some(which))?))? else {
            return Ok(None);
        };
        factors.push(power(first, &exponent)?);
        impulse = exponent;
    }
    let zeros: Vec<(Basic, Basic)> = unit(None)?;
    let mut rest: Basic = coefficient.rest;
    if !one_node(&coefficient.constant) {
        let Some(exponent) = rsolve_linear(&add(&[operator.clone(), int(-1)])?, &z, Some(&zeros))? else {
            return Ok(None);
        };
        factors.push(power(&coefficient.constant, &exponent)?);
    }
    for (base, g) in &coefficient.powers {
        match rsolve_linear(&sub(&operator, g)?, &z, Some(&zeros))? {
            None => rest = mul(&[rest, power(base, g)?])?,
            Some(exponent) => factors.push(power(base, &exponent)?),
        }
    }
    if !one_node(&rest) {
        if m == 1 && exponents[0] == rat(-1, 1) {
            factors.push(alternating_product(&rest, n)?);
        } else {
            let index: Basic = index_symbol(&add(&[rest.clone(), impulse.clone()])?);
            let term: Basic = power(
                &subs(&rest, n, &index)?,
                &subs(&impulse, n, &add(&[n.clone(), int(-1), minus(&index)?])?)?,
            )?;
            factors.push(crate::concrete::expr_with_limits::node(
                Head::Product,
                &term,
                &[(index, Basic::zero(), add(&[n.clone(), int(-1)])?)],
            )?);
        }
    }
    mul(&factors).map(Some)
}

// ---------------------------------------------------------------------------
// the cases of the parameters

fn parameters_of(expr: &Basic, values: &Values, n: &Basic) -> Vec<Basic> {
    let mut free: BTreeSet<Basic> = expr.free_symbols();
    for e in values.values() {
        free.extend(e.free_symbols());
    }
    sorted_symbols(
        free.into_iter()
            .filter(|s| matches!(s.head(), Head::Symbol(_)) && s != n),
    )
}

/// The factors of the numerator of `e` free of `n`: their zeros in the
/// parameters make `e` vanish for every `n` (`_free_of_n_factors`).
fn free_of_n_factors(e: &Basic, n: &Basic) -> PolyResult<Vec<Basic>> {
    let num: Basic = numer_of(&together(e)?)?;
    let symbols: Vec<Basic> = sorted_symbols(num.free_symbols());
    if symbols.is_empty() {
        return Ok(Vec::new());
    }
    let Some((_, factors)) = unless_polynomial_error(Poly::new(&num, &symbols).and_then(|p| p.factor_list()))? else {
        return Ok(Vec::new());
    };
    let mut found: Vec<Basic> = Vec::new();
    for (f, _) in factors {
        let f: Basic = f.as_expr()?;
        if !f.has(n) && !f.free_symbols().is_empty() {
            found.push(f);
        }
    }
    Ok(found)
}

/// `value` with a case for each isolated value of the parameters of the
/// equation at which it is undefined, or at which the recurrence degenerates
/// (`degenerate_parts` vanish there: a lower degree, a map which is constant),
/// solved again there by [`rsolve`](crate::solvers::rsolve::rsolve)
/// ([`with_complete_special_values`]). The cases of the first values and of the
/// initial values come after them. `None` when the time of the cases runs out
/// before they are all found and decided, as for [`rsolve_linear`] (known bugs,
/// batch 31): `value` may be undefined at a value not reached (Newton's map
/// `(y**2 + a)/(2*y)` is `0/0` at `a = 0`) (`_with_parameter_cases`).
fn with_parameter_cases(
    value: &Basic,
    equation: &Basic,
    y: &Basic,
    values: &Values,
    degenerate_parts: &[Basic],
) -> PolyResult<Option<Basic>> {
    let n: Basic = index_of(y)?;
    let expr: Basic = difference(equation)?;
    let parameters: Vec<Basic> = parameters_of(&expr, values, &n);
    if parameters.is_empty() {
        return Ok(Some(value.clone()));
    }
    let mut heads: Vec<(Basic, Basic)> = Vec::new();
    let mut tail: Basic = value.clone();
    if let Some(mut pairs) = pairs_of(value) {
        if let Some((last, condition)) = pairs.pop() {
            let free_of_parameters = |c: &Basic| {
                let free: BTreeSet<Basic> = c.free_symbols();
                !parameters.iter().any(|p| free.contains(p))
            };
            if condition == true_() && pairs.iter().all(|(_, c)| free_of_parameters(c)) {
                heads = pairs;
                tail = last;
            }
        }
    }
    let compute = |point: &ParameterPoint, _: &[Basic]| -> PolyResult<Option<Basic>> {
        let rule: HashMap<Basic, Basic> = point.iter().cloned().collect();
        let start: Vec<(Basic, Basic)> = values.iter().map(|(k, v)| (int(*k), v.xreplace(&rule))).collect();
        crate::solvers::rsolve::rsolve(&expr.xreplace(&rule), y, &start)
    };
    let defined = |point: &ParameterPoint| -> bool {
        let fails = |e: &Basic| undefined_at(e, point).unwrap_or(true);
        !fails(&expr) && !values.values().any(fails)
    };
    let degenerate = |_: &Basic| -> PolyResult<Vec<Basic>> { Ok(degenerate_parts.to_vec()) };
    let marker: Basic = Dummy::new("generic", &[]).0;
    let marked: Basic = add(&[tail.clone(), marker.clone()])?;
    let Some(found) = with_complete_special_values(
        &marked,
        &parameters,
        &[],
        &compute,
        Some(&defined),
        false,
        None,
        true,
        Some(&degenerate),
        false,
        &[],
        MAX_POINTS,
        false,
        true,
    )?
    else {
        return Ok(None);
    };
    if found == marked {
        return Ok(Some(value.clone()));
    }
    let Some(mut pairs) = pairs_of(&found) else {
        return Ok(Some(value.clone()));
    };
    let generic: Option<(Basic, Basic)> = pairs.pop();
    if generic != Some((marked, true_())) || pairs.iter().any(|(e, c)| e.has(&marker) || c.has(&marker)) {
        return Ok(Some(value.clone()));
    }
    pairs.extend(heads);
    match pairs_of(&tail) {
        Some(branches) => pairs.extend(branches),
        None => pairs.push((tail, true_())),
    }
    Ok(Some(piecewise_cases(&pairs)))
}

// ---------------------------------------------------------------------------
// Riccati recurrences

/// `y(n + 1) = (a*y(n) + b)/(c*y(n) + d)` (`_Moebius`).
struct Moebius {
    a: Basic,
    b: Basic,
    c: Basic,
    d: Basic,
}

impl Moebius {
    /// The coefficients at `n + k` (`at`).
    fn at(&self, n: &Basic, k: i64) -> PolyResult<Moebius> {
        Ok(Moebius {
            a: shifted(&self.a, n, k)?,
            b: shifted(&self.b, n, k)?,
            c: shifted(&self.c, n, k)?,
            d: shifted(&self.d, n, k)?,
        })
    }

    /// The value after `v` at the index `k` (`step`).
    fn step(&self, n: &Basic, k: i64, v: &Basic) -> R {
        let point: Basic = int(k);
        let a: Basic = subs(&self.a, n, &point)?;
        let b: Basic = subs(&self.b, n, &point)?;
        let c: Basic = subs(&self.c, n, &point)?;
        let d: Basic = subs(&self.d, n, &point)?;
        let den: Basic = cancel(&add(&[mul(&[c, v.clone()])?, d])?)?;
        if zero_node(&den) {
            return Ok(Basic::atom(Head::ComplexInfinity));
        }
        cancel(&mul(&[add(&[mul(&[a, v.clone()])?, b])?, inverse(&den)?])?)
    }

    fn determinant(&self) -> R {
        cancel(&add(&[
            mul(&[self.a.clone(), self.d.clone()])?,
            mul(&[int(-1), self.b.clone(), self.c.clone()])?,
        ])?)
    }
}

fn moebius_form(explicit: &Explicit) -> PolyResult<Option<Moebius>> {
    if explicit.order() != 1 {
        return Ok(None);
    }
    let Some((p, q)) = rational(&explicit.value, &explicit.unknowns)? else {
        return Ok(None);
    };
    if p.degree(0)? > 1 || q.degree(0)? > 1 {
        return Ok(None);
    }
    Ok(Some(Moebius {
        a: nth(&p, 1)?,
        b: nth(&p, 0)?,
        c: nth(&q, 1)?,
        d: nth(&q, 0)?,
    }))
}

/// The root `-b/a` of the linear polynomial `a*x + b`.
fn root_of_linear(factor: &Poly) -> R {
    cancel(&mul(&[int(-1), nth(factor, 0)?, inverse(&nth(factor, 1)?)?])?)
}

/// The nonnegative integer zeros in `n` of the numerator of `e` which its
/// linear factors give (`_nonnegative_integer_zeros`).
fn nonnegative_integer_zeros(e: &Basic, n: &Basic) -> PolyResult<Vec<i64>> {
    let num: Basic = numer_of(&together(e)?)?;
    if !num.has(n) {
        return Ok(Vec::new());
    }
    let Some(poly) = polynomial(&num, std::slice::from_ref(n))? else {
        return Ok(Vec::new());
    };
    if poly.coeffs()?.iter().any(|c| c.has(n)) {
        return Ok(Vec::new());
    }
    let mut zeros: Vec<i64> = Vec::new();
    for (factor, _) in poly.factor_list()?.1 {
        if factor.degree(0)? == 1 {
            zeros.extend(integer_value(&root_of_linear(&factor)?).filter(|root| *root >= 0));
        }
    }
    Ok(zeros)
}

/// The solutions free of `n` (and of the unknown) which the linear factors of
/// `c*p**2 + (d - a)*p - b`, common to every `n`, give (`_constant_solutions`).
fn constant_solutions(form: &Moebius, n: &Basic) -> PolyResult<Vec<Basic>> {
    let p: Basic = Dummy::new("p", &[]).0;
    let num: Basic = numer_of(&together(&add(&[
        mul(&[form.c.clone(), power_int(&p, 2)?])?,
        mul(&[sub(&form.d, &form.a)?, p.clone()])?,
        minus(&form.b)?,
    ])?)?)?;
    // the powers c**g(n) are independent of n for this purpose
    let kernels: Vec<Basic> = sorted_symbols(num.atoms(Some(&|e: &Basic| {
        e.is_pow() && e.args()[1].has(n) && !e.args()[0].has(n)
    })));
    let mut gens: Vec<Basic> = vec![n.clone()];
    gens.extend(kernels);
    let Some(by_n) = polynomial(&num, &gens)? else {
        return Ok(if zero_node(&form.b) {
            vec![Basic::zero()]
        } else {
            Vec::new()
        });
    };
    let mut common: Option<Poly> = None;
    for coefficient in by_n.coeffs()? {
        if coefficient.has(n) {
            return Ok(Vec::new());
        }
        let Some(part) = polynomial(&coefficient, std::slice::from_ref(&p))? else {
            return Ok(Vec::new());
        };
        common = Some(match common {
            None => part,
            Some(so_far) => so_far.gcd(&part)?,
        });
    }
    let Some(common) = common else {
        return Ok(Vec::new());
    };
    if common.degree(0)? < 1 {
        return Ok(Vec::new());
    }
    let mut found: Vec<Basic> = Vec::new();
    for (factor, _) in common.factor_list()?.1 {
        if factor.degree(0)? == 1 {
            found.push(root_of_linear(&factor)?);
        }
    }
    found.sort_by_cached_key(|v| (!zero_node(v), sort_key(v)));
    Ok(found)
}

/// The powers `b**g(n)` of an expression, each masked by a dummy for `b**h(n)`
/// or by its reciprocal.
#[derive(Default)]
struct PowerKernels {
    /// the powers and what they are replaced by
    masks: HashMap<Basic, Basic>,
    /// the dummies and the powers `b**h(n)`
    unmasks: Vec<(Basic, Basic)>,
}

/// The powers `b**g(n)` of `e` outside its sums and products, each mapped to a
/// dummy for `b**h(n)` or to its reciprocal, `h` the exponent with no minus sign
/// to extract and `1/b` written `b` (`(1/a)**n` is `1/a**n`: `n` is an integer)
/// (`_power_kernels`).
fn power_kernels(e: &Basic, n: &Basic, found: &mut PowerKernels) -> PolyResult<()> {
    if matches!(e.head(), Head::Sum | Head::Product) {
        return Ok(());
    }
    if e.is_pow() && e.args()[1].has(n) && !e.args()[0].has(n) && !found.masks.contains_key(e) {
        let (mut base, mut exponent) = base_and_exponent(e);
        if base.is_pow() && base.args()[1] == int(-1) {
            exponent = minus(&exponent)?;
            base = base.args()[0].clone();
        }
        let sign: bool = could_extract_minus_sign(&exponent);
        let kernel: Basic = power(&base, &if sign { minus(&exponent)? } else { exponent })?;
        let known: Option<Basic> = found
            .unmasks
            .iter()
            .find(|(_, k)| *k == kernel)
            .map(|(dummy, _)| dummy.clone());
        let dummy: Basic = match known {
            Some(dummy) => dummy,
            None => {
                let dummy: Basic = Dummy::new("k", &[]).0;
                found.unmasks.push((dummy.clone(), kernel));
                dummy
            }
        };
        found
            .masks
            .insert(e.clone(), if sign { inverse(&dummy)? } else { dummy });
        return Ok(());
    }
    for argument in e.args() {
        power_kernels(argument, n, found)?;
    }
    Ok(())
}

/// Whether `s` is a constant `C0`, `C1`, ... .
fn is_constant_symbol(s: &Basic) -> bool {
    let name: String = symbol_name(s);
    name.strip_prefix('C')
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
}

/// A quotient of exponential sums brought to one fraction (the powers `b**n`
/// kept whole: their bases are not expanded) (`_tidy_branch`).
fn tidy_branch(e: &Basic, n: &Basic) -> R {
    let mut found: PowerKernels = PowerKernels::default();
    power_kernels(e, n, &mut found)?;
    let masked: Basic = if found.masks.is_empty() {
        e.clone()
    } else {
        e.xreplace(&found.masks)
    };
    let combined: Basic = crate::simplify::powsimp::powsimp_default(&expand(&together(&masked)?)?)?;
    let fraction: Basic = together(&combined)?;
    let tidied: Basic = if combined.free_symbols().iter().any(is_constant_symbol) {
        fraction
    } else {
        cancel(&fraction)?
    };
    // (subs rather than xreplace: the terms are sorted again)
    if found.unmasks.is_empty() {
        Ok(tidied)
    } else {
        subs_mapping(&tidied, &found.unmasks)
    }
}

/// `e` with its `Piecewise` parts folded, the cases `Eq(n, k)` with `k < 0`
/// dropped and the others evaluated at their point (`_tidy`).
fn tidy(e: &Basic, n: &Basic) -> R {
    let folded: Basic = piecewise_fold(e, Some(true))?;
    let Some(branches) = pairs_of(&folded) else {
        return tidy_branch(&folded, n);
    };
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (value, condition) in branches {
        let mut value: Basic = value;
        if matches!(condition.head(), Head::Relational(RelOp::Eq)) && condition.args()[0] == *n {
            let index: &Basic = &condition.args()[1];
            if let (true, Some(k)) = (index.is_integer_value(), index.as_rational()) {
                if *k < Rat::ZERO {
                    continue;
                }
                value = subs(&value, n, index)?;
            }
        }
        pairs.push((tidy_branch(&value, n)?, condition));
    }
    piecewise(&pairs)
}

fn first_values(form: &Moebius, n: &Basic, y0: &Basic, count: i64) -> PolyResult<Option<Vec<Basic>>> {
    let mut values: Vec<Basic> = vec![y0.clone()];
    for k in 0..count {
        let following: Basic = form.step(n, k, &values[values.len() - 1])?;
        if undefined(&following) {
            return Ok(None);
        }
        values.push(following);
    }
    Ok(Some(values))
}

/// `y = p + 1/v`, `v` the solution of a first order linear recurrence (`p` a
/// solution free of `n`) (`_riccati_by_solution`).
fn riccati_by_solution(form: &Moebius, p: &Basic, n: &Basic, y0: &Basic) -> PolyResult<Option<Basic>> {
    let det: Basic = form.determinant()?;
    let e: Basic = cancel(&add(&[mul(&[form.c.clone(), p.clone()])?, form.d.clone()])?)?;
    let bad: Vec<i64> = nonnegative_integer_zeros(&det, n)?;
    let start: i64 = bad.iter().max().map_or(0, |last| last + 1);
    let Some(mut firsts) = first_values(form, n, y0, start)? else {
        return Ok(None);
    };
    let first: Basic = firsts.pop().expect("the value at start");
    if is_zero(&sub(&first, p)?)? {
        return with_first_values(&firsts, p, n).map(Some);
    }
    let a: Basic = shifted(&cancel(&mul(&[power_int(&e, 2)?, inverse(&det)?])?)?, n, start)?;
    let b: Basic = shifted(&cancel(&mul(&[form.c.clone(), e, inverse(&det)?])?)?, n, start)?;
    let t: Basic = Dummy::new("T", &[]).0;
    let Some(solution) = first_order_linear(&a, &b, n, &t)? else {
        return Ok(None);
    };
    let general: Basic = subs(
        &add(&[p.clone(), inverse(&solution)?])?,
        &t,
        &inverse(&sub(&first, p)?)?,
    )?;
    let general: Basic = tidy(&general, n)?;
    with_first_values(&firsts, &shifted(&general, n, -start)?, n).map(Some)
}

/// The solution of `v(n + 1) = A(n)*v(n) + B(n)`, `v(0) = v0`, by
/// [`rsolve_linear`], or else as `P(n)*(v0 + Sum(B(i)/P(i + 1), (i, 0, n -
/// 1)))` with `P(n) = Product(A(j), (j, 0, n - 1))`, closed by `product` and
/// `summation` where they can (`A` must not vanish at an integer `n >= 0`)
/// (`_first_order_linear`).
fn first_order_linear(a: &Basic, b: &Basic, n: &Basic, v0: &Basic) -> PolyResult<Option<Basic>> {
    let v: Basic = applied("_v", n)?;
    let equation: Basic = add(&[
        at(&v, &add(&[n.clone(), int(1)])?)?,
        mul(&[int(-1), a.clone(), v.clone()])?,
        minus(b)?,
    ])?;
    let init: Vec<(Basic, Basic)> = vec![(at(&v, &Basic::zero())?, v0.clone())];
    if let Some(solution) = rsolve_linear(&equation, &v, Some(&init))? {
        return Ok(Some(solution));
    }
    if a.has(&v) || b.has(&v) {
        return Ok(None);
    }
    let i: Basic = index_symbol(&add(&[a.clone(), b.clone(), v0.clone()])?);
    let j: Basic = Dummy::new("j", &[]).0;
    let last: Basic = add(&[n.clone(), int(-1)])?;
    let products: Basic = product(&subs(a, n, &j)?, &(j.clone(), Basic::zero(), last.clone()))?;
    if undefined(&products) || zero_node(&products) {
        return Ok(None);
    }
    let term: Basic = mul(&[
        subs(b, n, &i)?,
        inverse(&subs(&products, n, &add(&[i.clone(), int(1)])?)?)?,
    ])?;
    let total: Basic = if zero_node(b) {
        Basic::zero()
    } else {
        summation(&term, &(i, Basic::zero(), last))?
    };
    mul(&[products, add(&[v0.clone(), total])?]).map(Some)
}

/// `c(n)*y(n) + d(n) = u(n + 1)/u(n)`, `u` the solution of a second order
/// linear recurrence (`_riccati_by_linearisation`).
fn riccati_by_linearisation(form: &Moebius, n: &Basic, y0: &Basic) -> PolyResult<Option<Basic>> {
    let det: Basic = form.determinant()?;
    let mut bad: Vec<i64> = nonnegative_integer_zeros(&det, n)?;
    bad.extend(nonnegative_integer_zeros(&form.c, n)?);
    let start: i64 = bad.iter().max().map_or(0, |last| last + 1);
    let Some(mut firsts) = first_values(form, n, y0, start)? else {
        return Ok(None);
    };
    let first: Basic = firsts.pop().expect("the value at start");
    let Moebius { a, b, c, d } = form.at(n, start)?;
    let ratio: Basic = cancel(&mul(&[shifted(&c, n, 1)?, inverse(&c)?])?)?;
    let u: Basic = applied("_u", n)?;
    let linear: Basic = add(&[
        at(&u, &add(&[n.clone(), int(2)])?)?,
        mul(&[
            int(-1),
            add(&[shifted(&d, n, 1)?, mul(&[a.clone(), ratio.clone()])?])?,
            at(&u, &add(&[n.clone(), int(1)])?)?,
        ])?,
        mul(&[
            ratio,
            add(&[mul(&[a, d.clone()])?, mul(&[int(-1), b, c.clone()])?])?,
            u.clone(),
        ])?,
    ])?;
    let zero: Basic = Basic::zero();
    let second: Basic = expand(&add(&[mul(&[subs(&c, n, &zero)?, first])?, subs(&d, n, &zero)?])?)?;
    let init: Vec<(Basic, Basic)> = vec![(at(&u, &zero)?, Basic::one()), (at(&u, &int(1))?, second)];
    let Some(solution) = rsolve_linear(&cancel(&linear)?, &u, Some(&init))? else {
        return Ok(None);
    };
    let following: Basic = shifted(&solution, n, 1)?;
    let quotient: Basic = mul(&[
        add(&[mul(&[following, inverse(&solution)?])?, minus(&d)?])?,
        inverse(&c)?,
    ])?;
    let general: Basic = tidy(&quotient, n)?;
    with_first_values(&firsts, &shifted(&general, n, -start)?, n).map(Some)
}

/// The solution of `y(n + 1) = (a*y(n) + b)/(c*y(n) + d)`, `c != 0`, the
/// coefficients functions of `n`, through a solution free of `n` and a first
/// order linear recurrence, or the second order linear recurrence of `u` with
/// `c(n)*y(n) + d(n) = u(n + 1)/u(n)` (see the module documentation); `None` for
/// another equation, when the linear recurrence is not solved, or when the time
/// of the cases of the parameters runs out (`rsolve_riccati`): `(3**n -
/// 1)/(3**n + 1)` for `y(n + 1) = (2*y(n) + 1)/(y(n) + 2)`, `y(0) = 0`; the
/// Bernoulli case `b = 0`, with a coefficient vanishing at `n = 0`:
/// `2*C0/(C0*n**2 - C0*n + 2)` for `y(n + 1) = y(n)/(n*y(n) + 1)`.
pub fn rsolve_riccati(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let Some(explicit) = explicit_form(equation, y, init)? else {
        return Ok(None);
    };
    let Some(form) = moebius_form(&explicit)? else {
        return Ok(None);
    };
    if zero_node(&form.c) {
        return Ok(None);
    }
    let n: &Basic = &explicit.n;
    let y0: Basic = explicit.start().remove(0);
    let det: Basic = form.determinant()?;
    if zero_node(&det) {
        return Ok(None);
    }
    let mut solution: Option<Basic> = None;
    for p in constant_solutions(&form, n)? {
        solution = riccati_by_solution(&form, &p, n, &y0)?;
        if solution.is_some() {
            break;
        }
    }
    if solution.is_none() {
        solution = riccati_by_linearisation(&form, n, &y0)?;
    }
    let Some(solution) = solution else {
        return Ok(None);
    };
    let mut parts: Vec<Basic> = free_of_n_factors(&det, n)?;
    parts.extend(free_of_n_factors(&form.c, n)?);
    with_parameter_cases(&solution, equation, y, &explicit.values, &parts)
}

// ---------------------------------------------------------------------------
// autonomous maps conjugate to powers and Chebyshev polynomials

/// `D_k(x)`, with `D_k(t + 1/t) = t**k + t**(-k)` (`_dickson`).
fn dickson(k: i64, x: &Basic) -> R {
    let mut previous: Basic = int(2);
    let mut current: Basic = x.clone();
    for _ in 1..k {
        let following: Basic = expand(&sub(&mul(&[x.clone(), current.clone()])?, &previous)?)?;
        previous = std::mem::replace(&mut current, following);
    }
    Ok(current)
}

/// A square root of the rational function `e`, free of radicals when it is a
/// square (`_square_root`).
fn square_root(e: &Basic) -> R {
    let e: Basic = cancel(e)?;
    let mut parts: Vec<Basic> = Vec::new();
    for part in [numer_of(&e)?, denom_of(&e)?] {
        let symbols: Vec<Basic> = sorted_symbols(part.free_symbols());
        let (content, factors): (Basic, Vec<(Poly, usize)>) = if symbols.is_empty() {
            (part, Vec::new())
        } else {
            match unless_polynomial_error(Poly::new(&part, &symbols).and_then(|p| p.sqf_list()))? {
                Some(found) => found,
                None => return sqrt(&e),
            }
        };
        if factors.iter().any(|(_, k)| k % 2 == 1) {
            return sqrt(&e);
        }
        let mut roots: Vec<Basic> = vec![sqrt(&content)?];
        for (f, k) in &factors {
            roots.push(power_int(&f.as_expr()?, (k / 2) as i64)?);
        }
        parts.push(mul(&roots)?);
    }
    cancel(&mul(&[parts[0].clone(), inverse(&parts[1])?])?)
}

/// `(A, B, s)` with `A*g(x) + B = s*D_k(A*x + B)`, `s = +-1`
/// (`_chebyshev_conjugacy`).
fn chebyshev_conjugacy(g: &Poly, x: &Basic) -> PolyResult<Option<(Basic, Basic, i64)>> {
    let k: i64 = g.degree(0)?;
    let (lc, next): (Basic, Basic) = (nth(g, k)?, nth(g, k - 1)?);
    let mut sign: i64 = 1;
    let (mut a, mut b): (Basic, Basic);
    if k == 2 {
        let discriminant: Basic = cancel(&add(&[
            mul(&[lc.clone(), nth(g, 0)?])?,
            mul(&[next.clone(), Basic::half()])?,
            mul(&[ratio_of(-1, 4), power_int(&next, 2)?])?,
            int(2),
        ])?)?;
        if !zero_node(&discriminant) {
            return Ok(None);
        }
        b = mul(&[next, Basic::half()])?;
        a = lc;
    } else {
        let delta: Basic = cancel(&add(&[
            mul(&[int(k - 1), power_int(&next, 2)?])?,
            mul(&[int(-2 * k), lc.clone(), nth(g, k - 2)?])?,
        ])?)?;
        if zero_node(&delta) {
            return Ok(None);
        }
        a = square_root(&mul(&[int(2 * k * k), power_int(&lc, 2)?, inverse(&delta)?])?)?;
        let s: Basic = cancel(&mul(&[power_int(&a, k - 1)?, inverse(&lc)?])?)?;
        if s == int(-1) {
            sign = -1;
        } else if !one_node(&s) {
            return Ok(None);
        }
        b = cancel(&mul(&[a.clone(), next, inverse(&mul(&[int(k), lc])?)?])?)?;
        if sign == -1 && k % 2 == 0 {
            a = minus(&a)?;
            b = minus(&b)?;
            sign = 1;
        }
    }
    let inner: Basic = add(&[mul(&[a.clone(), x.clone()])?, b.clone()])?;
    let identity: Basic = add(&[
        mul(&[a.clone(), g.as_expr()?])?,
        b.clone(),
        mul(&[int(-sign), dickson(k, &inner)?])?,
    ])?;
    if !is_zero(&identity)? {
        return Ok(None);
    }
    Ok(Some((a, b, sign)))
}

/// `t**K + t**(-K)` for `t + 1/t = w0` (`_dickson_power`).
fn dickson_power(w0: &Basic, k: &Basic) -> R {
    let half: Basic = Basic::half();
    if is_number(w0)
        && holds(w0, Predicate::real)
        && holds(&add(&[w0.clone(), int(-2)])?, Predicate::nonpositive)
        && holds(&add(&[w0.clone(), int(2)])?, Predicate::nonnegative)
    {
        let angle: Basic = crate::functions::elementary::inverse::acos(&mul(&[w0.clone(), half])?)?;
        let cosine: Basic = crate::functions::elementary::trigonometric::cos(&mul(&[k.clone(), angle])?)?;
        return mul(&[int(2), cosine]);
    }
    // any square root will do: the two values of t are swapped
    let square: Basic = together(&add(&[power_int(w0, 2)?, int(-4)])?)?;
    let root: Basic = mul(&[
        radical(&expand(&numer_of(&square)?)?)?,
        inverse(&square_root(&denom_of(&square)?)?)?,
    ])?;
    let first: Basic = expand(&mul(&[add(&[w0.clone(), root.clone()])?, half.clone()])?)?;
    let second: Basic = expand(&mul(&[sub(w0, &root)?, half])?)?;
    add(&[power(&first, k)?, power(&second, k)?])
}

/// `sqrt(e)` with the content of the polynomial `e` taken out of the root
/// (`sqrt(16*x**2 - 16)` is `4*sqrt(x**2 - 1)`) (`_radical`).
fn radical(e: &Basic) -> R {
    let symbols: Vec<Basic> = sorted_symbols(e.free_symbols());
    if is_number(e) || symbols.is_empty() {
        return sqrt(e);
    }
    let Some((mut content, primitive)) = unless_polynomial_error(Poly::new(e, &symbols).and_then(|p| p.primitive()))?
    else {
        return sqrt(e);
    };
    let mut rest: Basic = primitive.as_expr()?;
    if !(is_number(&content) && holds(&content, Predicate::real)) {
        return sqrt(e);
    }
    if holds(&content, Predicate::negative) {
        content = minus(&content)?;
        rest = minus(&rest)?;
    }
    mul(&[sqrt(&content)?, sqrt(&rest)?])
}

/// A rational `a` with `a**k = c`, for a rational `c` (`c` itself for `k = 1`);
/// `None` when there is none or `c` is no number (`_exact_root`).
fn exact_root(c: &Basic, k: i64) -> PolyResult<Option<Basic>> {
    if k == 1 {
        return Ok(Some(c.clone()));
    }
    let Some(value) = rational_value(c).filter(|v| *v != Rat::ZERO) else {
        return Ok(None);
    };
    let (top, bottom): (Int, Int) = (numer(&value), denom(&value));
    let negative: bool = is_negative(&top);
    if negative && k % 2 == 0 {
        return Ok(None);
    }
    let index: Int = Int::from(k);
    let (p, exact_p) = crate::core::intfunc::integer_nthroot(&abs(&top), &index)?;
    let (q, exact_q) = crate::core::intfunc::integer_nthroot(&bottom, &index)?;
    if !(exact_p && exact_q) {
        return Ok(None);
    }
    Basic::rational(if negative { -p } else { p }, q).map(Some)
}

/// `g^n(start)` for a polynomial affinely conjugate to a monomial or to a
/// Chebyshev polynomial up to sign (`_polynomial_iterate`).
fn polynomial_iterate(g: &Poly, x: &Basic, start: &Basic, n: &Basic) -> PolyResult<Option<Basic>> {
    let k: i64 = g.degree(0)?;
    if k < 2 {
        return Ok(None);
    }
    let (lc, next): (Basic, Basic) = (nth(g, k)?, nth(g, k - 1)?);
    let iterated: Basic = power(&int(k), n)?;
    let exponent: Basic = mul(&[add(&[iterated.clone(), int(-1)])?, ratio_of(1, k - 1)])?;
    let p: Basic = cancel(&mul(&[int(-1), next, inverse(&mul(&[int(k), lc.clone()])?)?])?)?;
    let from_monomial: Basic = add(&[
        g.as_expr()?,
        mul(&[int(-1), lc.clone(), power_int(&sub(x, &p)?, k)?])?,
        minus(&p)?,
    ])?;
    if is_zero(&from_monomial)? {
        // g(x) - p = lc*(x - p)**k; with a**(k - 1) = lc, a*(g(x) - p) = (a*(x - p))**k
        let distance: Basic = sub(start, &p)?;
        let Some(a) = exact_root(&lc, k - 1)? else {
            let value: Basic = mul(&[power(&lc, &exponent)?, power(&distance, &iterated)?])?;
            return add(&[p, value]).map(Some);
        };
        let scaled: Basic = expand(&mul(&[a.clone(), distance])?)?;
        return add(&[p, mul(&[power(&scaled, &iterated)?, inverse(&a)?])?]).map(Some);
    }
    let Some((a, b, sign)) = chebyshev_conjugacy(g, x)? else {
        return Ok(None);
    };
    let w0: Basic = expand(&add(&[mul(&[a.clone(), start.clone()])?, b.clone()])?)?;
    let mut w: Basic = dickson_power(&w0, &iterated)?;
    if sign == -1 {
        w = mul(&[power(&int(-1), n)?, w])?;
    }
    mul(&[sub(&w, &b)?, inverse(&a)?]).map(Some)
}

/// A point of the Riemann sphere: `None` is infinity (`Point`).
type Point = Option<Basic>;

/// `f(q)` for `f = P/Q` (`_image`).
fn image(p: &Poly, q: &Poly, x: &Basic, point: &Point) -> PolyResult<Point> {
    let Some(point) = point else {
        let (above, below): (i64, i64) = (p.degree(0)?, q.degree(0)?);
        if above > below {
            return Ok(None);
        }
        if above < below {
            return Ok(Some(Basic::zero()));
        }
        return cancel(&mul(&[p.LC()?, inverse(&q.LC()?)?])?).map(Some);
    };
    let den: Basic = subs(&q.as_expr()?, x, point)?;
    if is_zero(&den)? {
        return Ok(None);
    }
    let value: Basic = mul(&[subs(&p.as_expr()?, x, point)?, inverse(&den)?])?;
    cancel(&radsimp(&expand(&value)?)?).map(Some)
}

fn same(p: &Point, q: &Point) -> PolyResult<bool> {
    match (p, q) {
        (Some(p), Some(q)) => is_zero(&sub(p, q)?),
        (None, None) => Ok(true),
        _ => Ok(false),
    }
}

/// `M(v)` for `M(y) = (y - q1)/(y - q2)` (`y - q1` when `q2` is infinity)
/// (`_moebius_value`).
fn moebius_value(q1: &Basic, q2: &Point, v: &Point) -> R {
    match (v, q2) {
        (None, Some(_)) => Ok(Basic::one()),
        (None, None) => Ok(Basic::atom(Head::ComplexInfinity)),
        (Some(v), None) => sub(v, q1),
        (Some(v), Some(q2)) => cancel(&radsimp(&mul(&[sub(v, q1)?, inverse(&sub(v, q2)?)?])?)?),
    }
}

/// `M^-1(c**E*M(start)**K)`, the iterate of `c*z**k` (`c*z**(-k)` with `swap`),
/// written over one denominator (`_power_conjugate`).
fn power_conjugate(q1: &Basic, q2: &Point, c: &Basic, k: i64, start: &Basic, n: &Basic, swap: bool) -> R {
    let iterated: Basic = power(&int(if swap { -k } else { k }), n)?;
    let exponent: Basic = if swap {
        mul(&[sub(&Basic::one(), &iterated)?, ratio_of(1, k + 1)])?
    } else {
        mul(&[add(&[iterated.clone(), int(-1)])?, ratio_of(1, k - 1)])?
    };
    let second: Basic = mul(&[power(c, &exponent)?, power(&sub(start, q1)?, &iterated)?])?;
    let Some(q2) = q2 else {
        return add(&[q1.clone(), second]);
    };
    let first: Basic = power(&sub(start, q2)?, &iterated)?;
    mul(&[
        add(&[
            mul(&[q1.clone(), first.clone()])?,
            mul(&[int(-1), q2.clone(), second.clone()])?,
        ])?,
        inverse(&sub(&first, &second)?)?,
    ])
}

/// The points of local degree `k` (critical of multiplicity `k - 1`): the
/// finite ones of a split factor and infinity in the list, an irreducible
/// quadratic factor separately (`_candidates`).
fn candidates(p: &Poly, q: &Poly, x: &Basic, k: i64) -> PolyResult<Option<(Vec<Point>, Option<Poly>)>> {
    let wronskian: Basic = expand(&add(&[
        mul(&[p.diff(0).as_expr()?, q.as_expr()?])?,
        mul(&[int(-1), p.as_expr()?, q.diff(0).as_expr()?])?,
    ])?)?;
    let w: Poly = Poly::new(&wronskian, std::slice::from_ref(x))?;
    if w.is_zero() {
        return Ok(None);
    }
    let mut points: Vec<Point> = Vec::new();
    if 2 * k - 2 - w.degree(0)? == k - 1 {
        points.push(None);
    }
    let mut quadratic: Option<Poly> = None;
    for (part, multiplicity) in w.sqf_list()?.1 {
        if multiplicity as i64 != k - 1 {
            continue;
        }
        for (factor, _) in part.factor_list()?.1 {
            let degree: i64 = factor.degree(0)?;
            if degree == 1 {
                points.push(Some(root_of_linear(&factor)?));
            } else if degree == 2 && quadratic.is_none() {
                quadratic = Some(factor);
            } else {
                return Ok(None);
            }
        }
    }
    Ok(Some((points, quadratic)))
}

fn sorted_roots(s: &Poly) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = crate::polys::polyroots::roots_list(&s.as_expr()?, &s.gens, true, true, None)?;
    found.sort_by_cached_key(|root| Reverse(sort_key(root)));
    Ok(found)
}

/// The closed form of the iterates, and the initial values at which it is
/// undefined though the sequence is, with the cycle of the sequence there (a
/// point the conjugacy sends to infinity, fixed or in a 2-cycle) (`_Iterate`).
struct Iterate {
    formula: Basic,
    special: Vec<(Basic, Vec<Basic>)>,
}

/// The two points of a 2-cycle, each with the cycle from it.
fn two_cycle(q1: &Basic, q2: &Basic) -> Vec<(Basic, Vec<Basic>)> {
    vec![
        (q1.clone(), vec![q1.clone(), q2.clone()]),
        (q2.clone(), vec![q2.clone(), q1.clone()]),
    ]
}

/// `f^n(start)` for `f = P/Q` with an exceptional point (`_rational_iterate`).
fn rational_iterate(p: &Poly, q: &Poly, x: &Basic, start: &Basic, n: &Basic) -> PolyResult<Option<Iterate>> {
    let gen: &[Basic] = std::slice::from_ref(x);
    let (top, bottom): (Basic, Basic) = (p.as_expr()?, q.as_expr()?);
    if q.degree(0)? == 0 {
        let g: Poly = Poly::new(&cancel(&mul(&[top, inverse(&bottom)?])?)?, gen)?;
        return Ok(polynomial_iterate(&g, x, start, n)?.map(|formula| Iterate {
            formula,
            special: Vec::new(),
        }));
    }
    let k: i64 = p.degree(0)?.max(q.degree(0)?);
    let Some((points, quadratic)) = candidates(p, q, x, k)? else {
        return Ok(None);
    };
    let f_infinity: Point = image(p, q, x, &None)?;
    if let Some(s) = quadratic {
        // conjugate roots: both fixed, swapped, or not exceptional
        let pair: Vec<Basic> = sorted_roots(&s)?;
        if pair.len() != 2 || !points.is_empty() {
            return Ok(None);
        }
        let (q1, q2): (&Basic, Point) = (&pair[0], Some(pair[1].clone()));
        let fixed: bool = Poly::new(&add(&[top.clone(), mul(&[int(-1), x.clone(), bottom.clone()])?])?, gen)?
            .rem(&s)?
            .is_zero();
        let total: Basic = cancel(&mul(&[int(-1), nth(&s, 1)?, inverse(&nth(&s, 2)?)?])?)?;
        let swapped: bool = Poly::new(&add(&[top, mul(&[int(-1), sub(&total, x)?, bottom])?])?, gen)?
            .rem(&s)?
            .is_zero();
        if !fixed && !swapped {
            return Ok(None);
        }
        let c: Basic = moebius_value(q1, &q2, &f_infinity)?;
        return Ok(Some(Iterate {
            formula: power_conjugate(q1, &q2, &c, k, start, n, !fixed)?,
            special: if fixed { Vec::new() } else { two_cycle(q1, &pair[1]) },
        }));
    }
    let images: Vec<Point> = points
        .iter()
        .map(|point| image(p, q, x, point))
        .collect::<PolyResult<_>>()?;
    let mut fixed_points: Vec<Basic> = Vec::new();
    for (point, value) in points.iter().zip(&images) {
        if let Some(finite) = point {
            if same(point, value)? {
                fixed_points.push(finite.clone());
            }
        }
    }
    if fixed_points.len() == 2 {
        // two totally invariant points (infinity is not one: f is no polynomial)
        let (q1, q2): (&Basic, Point) = (&fixed_points[0], Some(fixed_points[1].clone()));
        let c: Basic = moebius_value(q1, &q2, &f_infinity)?;
        return Ok(Some(Iterate {
            formula: power_conjugate(q1, &q2, &c, k, start, n, false)?,
            special: Vec::new(),
        }));
    }
    if points.len() == 2 && same(&images[0], &points[1])? && same(&images[1], &points[0])? {
        // a 2-cycle of totally ramified points
        let finite: Vec<Basic> = points.iter().flatten().cloned().collect();
        let q1: &Basic = &finite[0];
        if let Some(second) = finite.get(1) {
            let q2: Point = Some(second.clone());
            let c: Basic = moebius_value(q1, &q2, &f_infinity)?;
            return Ok(Some(Iterate {
                formula: power_conjugate(q1, &q2, &c, k, start, n, true)?,
                special: two_cycle(q1, second),
            }));
        }
        // q1 <-> infinity: f(q1 + z) - q1 = c/z**k
        let Some(value) = image(p, q, x, &Some(add(&[q1.clone(), int(1)])?))? else {
            return Ok(None);
        };
        let c: Basic = cancel(&sub(&value, q1)?)?;
        return Ok(Some(Iterate {
            formula: power_conjugate(q1, &None, &c, k, start, n, true)?,
            special: Vec::new(),
        }));
    }
    if let [fixed] = fixed_points.as_slice() {
        // one totally invariant point q: 1/(y - q) conjugates f to a polynomial
        let zed: Basic = Dummy::new("z", &[]).0;
        let moved: Basic = subs(
            &mul(&[top, inverse(&bottom)?])?,
            x,
            &add(&[fixed.clone(), inverse(&zed)?])?,
        )?;
        let conjugate: Basic = cancel(&inverse(&sub(&moved, fixed)?)?)?;
        if denom_of(&conjugate)?.has(&zed) {
            return Ok(None);
        }
        let Some(g) = polynomial(&conjugate, std::slice::from_ref(&zed))? else {
            return Ok(None);
        };
        let Some(w) = polynomial_iterate(&g, &zed, &inverse(&sub(start, fixed)?)?, n)? else {
            return Ok(None);
        };
        return Ok(Some(Iterate {
            formula: add(&[fixed.clone(), inverse(&w)?])?,
            special: vec![(fixed.clone(), vec![fixed.clone()])],
        }));
    }
    Ok(None)
}

/// Whether `formula` (in the initial value `t`) gives the iterates of `f` at
/// `n = 0, 1, 2`, exactly, at a few rational initial values and values of the
/// parameters; at least one sample must be defined (`_sample_check`).
fn sample_check(formula: &Basic, f: &Basic, x: &Basic, t: &Basic, n: &Basic) -> PolyResult<bool> {
    let mut free: BTreeSet<Basic> = f.free_symbols();
    free.extend(formula.free_symbols());
    let parameters: Vec<Basic> = sorted_symbols(free.into_iter().filter(|s| s != x && s != t && s != n));
    let mut checked: bool = false;
    for attempt in 0..3i64 {
        let mut rule: HashMap<Basic, Basic> = (0i64..)
            .zip(&parameters)
            .map(|(i, s)| (s.clone(), ratio_of(7 + 4 * attempt + 3 * i, 11 + 2 * i + attempt)))
            .collect();
        let g: Basic = f.xreplace(&rule);
        let mut value: Basic = ratio_of(13 + 5 * attempt, 5 + 2 * attempt);
        rule.insert(t.clone(), value.clone());
        let here: Basic = formula.xreplace(&rule);
        let mut defined: bool = true;
        for k in 0..3i64 {
            let computed: Basic = subs(&here, n, &int(k))?;
            if undefined(&value) || undefined(&computed) {
                defined = false;
                break;
            }
            if !is_zero(&sub(&computed, &value)?)? {
                return Ok(false);
            }
            value = cancel(&subs(&g, x, &value)?)?;
        }
        checked = checked || defined;
    }
    Ok(checked)
}

/// The `n`-th iterate `f(f(...f(start)))` of a rational function `f` of `x` of
/// degree two or more, free of `n`, in closed form when `f` has an exceptional
/// point (see the module documentation); `None` otherwise. The initial values at
/// which the closed form is undefined though the sequence is get cases of their
/// own. The closed form is checked exactly at `n = 0, 1, 2` on a few samples
/// before it is returned (`iterate_map`): `(3/2 - sqrt(5)/2)**(2**n) +
/// (sqrt(5)/2 + 3/2)**(2**n)` for `x**2 - 2` from `3`.
pub fn iterate_map(f: &Basic, x: &Basic, start: &Basic, n: &Basic) -> PolyResult<Option<Basic>> {
    let f: Basic = cancel(f)?;
    let Some((p, q)) = rational(&f, std::slice::from_ref(x))? else {
        return Ok(None);
    };
    if f.has(n) || p.degree(0)?.max(q.degree(0)?) < 2 {
        return Ok(None);
    }
    let t: Basic = Dummy::new("T", &[]).0;
    let Some(generic) = rational_iterate(&p, &q, x, &t, n)? else {
        return Ok(None);
    };
    if !sample_check(&generic.formula, &f, x, &t, n)? {
        return Ok(None);
    }
    let Some(iterate) = rational_iterate(&p, &q, x, start, n)? else {
        return Ok(None);
    };
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    for (value, cycle) in &iterate.special {
        let distance: Basic = cancel(&sub(start, value)?)?;
        if is_zero(&distance)? {
            return cyclic(cycle, n).map(Some);
        }
        if is_number(&distance) {
            continue;
        }
        let here: Basic = equation_node(start, value);
        if let [only] = cycle.as_slice() {
            pairs.push((only.clone(), here));
        } else {
            let even: Basic = equation_node(&modulo(n, 2)?, &Basic::zero());
            pairs.push((cycle[0].clone(), Basic::new(Head::And, vec![here.clone(), even])));
            pairs.push((cycle[1].clone(), here));
        }
    }
    if pairs.is_empty() {
        return Ok(Some(iterate.formula));
    }
    pairs.push((iterate.formula, true_()));
    Ok(Some(piecewise_cases(&pairs)))
}

/// The solution of `y(n + 1) = f(y(n))`, `f` rational of degree two or more and
/// free of `n`, by [`iterate_map`], with cases for the isolated values of the
/// parameters at which it fails or the map degenerates; `None` when it does not
/// apply, or when the time of those cases runs out (`rsolve_map`):
/// `cos(2**n*pi/3)` for `y(n + 1) = 2*y(n)**2 - 1`, `y(0) = 1/2`.
pub fn rsolve_map(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let Some(explicit) = explicit_form(equation, y, init)? else {
        return Ok(None);
    };
    if explicit.order() != 1 || explicit.value.has(&explicit.n) {
        return Ok(None);
    }
    let x: Basic = Dummy::new("x", &[]).0;
    let rule: HashMap<Basic, Basic> = HashMap::from([(explicit.unknowns[0].clone(), x.clone())]);
    let f: Basic = explicit.value.xreplace(&rule);
    let Some(solution) = iterate_map(&f, &x, &explicit.start()[0], &explicit.n)? else {
        return Ok(None);
    };
    let Some((p, q)) = rational(&f, std::slice::from_ref(&x))? else {
        return Ok(Some(solution));
    };
    // where the degree drops: a common root, a vanishing leading coefficient
    let resultant: Basic = match p.resultant(&q)? {
        PolyOrExpr::Poly(found) => found.as_expr()?,
        PolyOrExpr::Expr(found) => found,
    };
    let mut parts: Vec<Basic> = vec![p.LC()?, q.LC()?, resultant];
    parts.retain(|e| e.free_symbols().iter().any(|s| *s != explicit.n));
    with_parameter_cases(&solution, equation, y, &explicit.values, &parts)
}

/// A method for the nonlinear recurrences, `(equation, y, init)`.
type Method = fn(&Basic, &Basic, &[(Basic, Basic)]) -> PolyResult<Option<Basic>>;

/// The solution of a nonlinear recurrence by the first of [`rsolve_periodic`],
/// [`rsolve_multiplicative`], [`rsolve_riccati`] and [`rsolve_map`] which solves
/// it; `None` when none does (`rsolve_nonlinear`): `Piecewise((C0, Eq(Mod(n, 2),
/// 0)), (1/C0, True))` for `y(n + 1) = 1/y(n)`.
pub fn rsolve_nonlinear(equation: &Basic, y: &Basic, init: &[(Basic, Basic)]) -> PolyResult<Option<Basic>> {
    let Some(explicit) = explicit_form(equation, y, init)? else {
        return Ok(None);
    };
    if let Some(linear) = linear_after_cancellation(&explicit, y)? {
        return Ok(Some(linear));
    }
    let methods: [Method; 4] = [rsolve_periodic, rsolve_multiplicative, rsolve_riccati, rsolve_map];
    for method in methods {
        if let Some(solution) = method(equation, y, init)? {
            return Ok(Some(solution));
        }
    }
    Ok(None)
}

/// The solution of a recurrence which is linear once `y(n + m)` is written as
/// one cancelled fraction (`y(n + 1) = (1 - y(n))/(y(n) - 1)`, `-1` wherever it
/// is defined), by [`rsolve_linear`] (`_linear_after_cancellation`).
fn linear_after_cancellation(explicit: &Explicit, y: &Basic) -> PolyResult<Option<Basic>> {
    let Some((p, q)) = rational(&explicit.value, &explicit.unknowns)? else {
        return Ok(None);
    };
    if q.total_degree() > 0 || p.total_degree() > 1 {
        return Ok(None);
    }
    let n: &Basic = &explicit.n;
    let mut rule: HashMap<Basic, Basic> = HashMap::new();
    for (i, u) in (0i64..).zip(&explicit.unknowns) {
        rule.insert(u.clone(), at(y, &add(&[n.clone(), int(i)])?)?);
    }
    let value: Basic = cancel(&explicit.value)?.xreplace(&rule);
    let start: Vec<(Basic, Basic)> = explicit
        .values
        .iter()
        .map(|(k, v)| Ok((at(y, &int(*k))?, v.clone())))
        .collect::<PolyResult<_>>()?;
    let top: Basic = at(y, &add(&[n.clone(), int(explicit.order() as i64)])?)?;
    rsolve_linear(
        &sub(&top, &value)?,
        y,
        if start.is_empty() { None } else { Some(&start) },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{configure, Changes};
    use crate::solvers::rsolve::rsolve;

    fn read(text: &str) -> Basic {
        crate::core::parsing::parse(text, true).unwrap()
    }

    /// The solution of `y(n + 1) = right` from `y(0)` (or free).
    fn solved(right: &str, first: Option<&str>) -> Option<Basic> {
        let equation: Basic = read(&format!("y(n + 1) - ({})", right));
        let init: Vec<(Basic, Basic)> = first.iter().map(|v| (int(0), read(v))).collect();
        rsolve(&equation, &read("y(n)"), &init).unwrap()
    }

    /// The solution gives the iterates of `right` (in `v` and `k`) from `first`.
    fn iterates(right: &str, first: &str, count: i64) {
        let solution: Basic = solved(right, Some(first)).unwrap();
        let mut value: Basic = read(first);
        for k in 0..count {
            let here: Basic = subs(&solution, &read("n"), &int(k)).unwrap();
            assert!(is_zero(&sub(&here, &value).unwrap()).unwrap(), "{} at {}", solution, k);
            let next: Basic = subs(&read(right), &read("y(n)"), &value).unwrap();
            value = cancel(&radsimp(&expand(&subs(&next, &read("n"), &int(k)).unwrap()).unwrap()).unwrap()).unwrap();
        }
    }

    #[test]
    fn dickson_polynomials_and_exact_roots() {
        assert_eq!(dickson(4, &read("x")).unwrap(), read("x**4 - 4*x**2 + 2"));
        assert_eq!(exact_root(&read("-8/27"), 3).unwrap(), Some(read("-2/3")));
        assert_eq!(exact_root(&int(-4), 2).unwrap(), None);
        assert_eq!(exact_root(&int(2), 2).unwrap(), None);
        assert_eq!(square_root(&read("4*x**2/(x + 1)**2")).unwrap(), read("2*x/(x + 1)"));
        assert_eq!(radical(&read("16*x**2 - 16")).unwrap(), read("4*sqrt(x**2 - 1)"));
    }

    #[test]
    fn periodic_maps() {
        let found: Basic = solved("-1/(y(n) + 1)", None).unwrap();
        assert_eq!(pairs_of(&found).map(|pairs| pairs.len()), Some(3));
        iterates("-1/(y(n) + 1)", "2/3", 8);
        iterates("(y(n) + 1)/(1 - y(n))", "2", 9);
        // a pole of the map is the initial value
        let equation: Basic = read("y(n + 1) + 1/(y(n) + 1)");
        assert_eq!(
            rsolve_periodic(&equation, &read("y(n)"), &[(int(0), int(-1))]).unwrap(),
            None
        );
    }

    #[test]
    fn riccati_recurrences() {
        // c(0) = 0: the old linearisation lost y(0)
        assert_eq!(
            solved("y(n)/(n*y(n) + 1)", None),
            Some(read("2*C0/(C0*n**2 - C0*n + 2)"))
        );
        iterates("(2*y(n) + 1)/(y(n) + 2)", "0", 6);
        iterates("1/(1 + y(n))", "1", 6);
    }

    #[test]
    fn maps_with_exceptional_points() {
        iterates("y(n)**2 - 2", "3", 4);
        iterates("(y(n)**2 + 2)/(2*y(n))", "1", 4);
        iterates("y(n)**2/(1 - 2*y(n)**2)", "1", 4);
        assert_eq!(solved("2*y(n)**2 - 1", Some("1/2")), Some(read("cos(2**n*pi/3)")));
        assert_eq!(solved("y(n)**2 + 1", None), None);
    }

    #[test]
    fn cases_out_of_time() {
        // (known bugs, batch 31: with no time left for the cases, Newton's map came without its case Eq(a, 0))
        let newton: Basic = solved("(y(n)**2 + a)/(2*y(n))", None).unwrap();
        assert_eq!(pairs_of(&newton).unwrap()[0].1, equation_node(&read("a"), &int(0)));
        let _short = configure(&Changes {
            timeout: Some(1e-11),
            ..Changes::default()
        })
        .unwrap();
        assert_eq!(solved("(y(n)**2 + a)/(2*y(n))", None), None);
    }
}
