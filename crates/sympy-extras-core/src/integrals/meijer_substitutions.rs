//! Port of `sympy_extras/integrals/meijer_substitutions.py`: definite
//! integrals by Meijer G-functions over finite ranges, and of arguments which
//! are not monomials.
//!
//! The front end of [`crate::integrals::meijerint::meijerint_definite`], whose
//! theorems integrate over `(0, oo)`. This module adds:
//!
//! 1. **The integral over** `(0, B)` **of one G-function** (the incomplete
//!    Mellin transform, [P] section 2.24.2):
//!
//!    ```text
//!    int_0^B x**(alpha - 1) G^{m,n}_{p,q}(eta x | a_p; b_q) dx
//!        = B**alpha G^{m,n+1}_{p+1,q+1}(eta B | 1 - alpha, a_p; b_q, -alpha),
//!    ```
//!
//!    the Mellin–Barnes integral of `G` integrated under the integral sign
//!    (`x**(alpha - 1 + s)` gives `B**(alpha + s) Gamma(alpha + s)/Gamma(alpha +
//!    s + 1)`). The exchange holds when the integral converges at 0, `Re(alpha +
//!    b_j) > 0` for `j <= m` [L] (section 5.6), and the contour integral
//!    converges uniformly on the segment `(0, eta B]`: for `p < q` always (the
//!    loop around the poles of `Gamma(b_j - s)`, `G` is entire on the Riemann
//!    surface of the logarithm); for `p = q` inside the unit disc, `|eta| B <
//!    1`, and in the sector `|arg eta| < c* pi`, `c* = m + n - p > 0`, where the
//!    integral along a vertical line converges and has no singular point. On the
//!    edge of the sector lies the singular point `|z| = 1`, `arg z = (p - m - n)
//!    pi (mod 2 pi)` ([D] 16.21), where `G` behaves as `(1 - |z|)**sigma`, `sigma
//!    = sum(a) - sum(b) - 1` (the exponent of the hypergeometric series of its
//!    residues at 1, [D] 16.2(iii)): the segment may end there when `Re sigma >
//!    -1`, the value being the limit along it. For `c* <= 0` the function is
//!    defined apart inside and outside the unit circle, by series which do not
//!    continue each other: only `|eta| B < 1` is taken. These conditions are
//!    sufficient, not necessary (the singular point is not always one:
//!    `log(x)/(x - 1)`). The functions with `p > q` are left to the Heaviside
//!    form of [`crate::integrals::meijerint`] (they are those of `1/x`, whose
//!    integral over `(1/B, oo)` needs the conditions at infinity). A power `x**b`
//!    in the argument is the substitution `t = x**b`, a negative `b` a flip of the
//!    G-function first: no exponent has to be rational. The Heaviside forms of
//!    the table (`(1 - x**2)**a*Heaviside(1 - x)`, also after `t = x**b`) are
//!    tried first: their integral over `(0, oo)` is a quotient of gamma
//!    functions, quicker than a G-function at its singular point.
//!
//!    This is what the Heaviside form `G(eta x) H(B - x)` of the product theorem
//!    misses: `elliptic_k(x**2)*x` over `(0, 1)` is `1`, the singular point of `K`
//!    at the end, where the conditions of the product theorem (`|arg sigma| < c*
//!    pi`) fail.
//!
//! 2. **Finite ranges and half lines**, split at the points where the arguments
//!    vanish ([`find_splitting_points`], and 0) and brought to pieces `(0, d)` by
//!    the translations and reflections `x = c +- u` ([`finite_integral`]), the
//!    half line `(c, oo)` also by the inversion `x = c + 1/u`, which keeps
//!    monomial arguments monomial, and as the sum of `(c', oo)` and `(c, c')`
//!    ([`half_line_integral`]).
//!
//! 3. **Substitutions** which make the arguments monomials ([`substitutions`]):
//!    `u = (x - x0)**2 + d` for an argument with a quadratic polynomial
//!    (`besselj(0, sqrt(x**2 + 1))`, `exp(-sqrt(x**2 + a))`), `u = 1/(x - x1)` for
//!    a linear fractional argument (`exp(-a*x/(1 + x))`), `u = exp(-k*x)` for
//!    exponentials and hyperbolic functions (`1/cosh(x)`, `exp(x - exp(x))`), each
//!    with its Jacobian, on the range it maps the original one to (split where the
//!    map is not monotonic).
//!
//! 4. **Cases of the parameters** ([`isolated_value_cases`], [`sign_cases`],
//!    applied by [`crate::integrals::meijerint::meijerint_definite`] to its
//!    answer): the isolated values where the condition fails (its inequations
//!    `Ne(lhs, rhs)`) or the value keeps an unevaluated G-function of a positive
//!    argument `z` (the case `|z| = 1` between the expansions for `|z| < 1` and
//!    `|z| > 1`) are integrated at the point and put first, `Eq(a, b)`; a real
//!    parameter `r` for which the condition holds on one side of 0 only gets the
//!    value at `r = 0` and that of the other side, computed with `r = -t`, `t >
//!    0`. A case whose integral is not found (it diverges there, as `exp(-r*x**2)`
//!    at `r <= 0`) is left out, with the condition saying where the value holds.
//!
//! References
//! ==========
//!
//! - [P] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals and
//!   series*, vol. 3: More special functions, Gordon and Breach, 1990.
//! - [L] Y. L. Luke, *The special functions and their approximations*, volume 1,
//!   Academic Press, 1969.
//! - [D] NIST Digital Library of Mathematical Functions, https://dlmf.nist.gov,
//!   sections 16.2 and 16.21.

use std::collections::BTreeMap;

use super::expression::{ex, E};
use super::foxh::monomial_of;
use super::meijerint::*;
use crate::core::assumptions::is_number;
use crate::core::assumptions::Predicate;
use crate::core::basic::{Basic, Function, Head, RelOp};
use crate::core::expr::{as_numer_denom, is, is_expr};
use crate::core::function::{rebuild_evaluated, replace_where};
use crate::core::symbol::Dummy;
use crate::error::PolyResult;
use crate::integrals::conditions::lower_parameters_defined;

type R = PolyResult<Basic>;
type Found = PolyResult<Option<ConditionalExpr>>;

/// A piece of an integral after a change of variable: the integral of `integrand`
/// in `variable` over `(lower, upper)` (`Substitution`).
#[derive(Debug, Clone)]
pub struct Substitution {
    pub integrand: Basic,
    pub variable: Basic,
    pub lower: Basic,
    pub upper: Basic,
}

/// The pieces of one change of variable, whose integrals add up to the integral
/// sought, and the name of the substitution (`Change`).
pub type Change = (&'static str, Vec<Substitution>);

fn positive_(e: &Basic) -> bool {
    yes(e, Predicate::extended_positive)
}

fn is_plus_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::Infinity)
}

fn is_minus_infinity(e: &Basic) -> bool {
    matches!(e.head(), Head::NegativeInfinity)
}

fn has_g(e: &Basic) -> bool {
    has_any(e, &is_meijerg)
}

/// `found` unless its condition is false.
fn possible(found: Option<ConditionalExpr>) -> Option<ConditionalExpr> {
    found.filter(|f| !is_false(&f.1))
}

// ---------------------------------------------------------------------------
// the integral of one G-function over (0, B)

/// The condition that the G-function `g` (`p = q`) of the argument `eta*t` is the
/// analytic function of the integrand for `t` in `(0, end)`, integrable at `end`:
/// inside the unit disc; or in the sector `|arg z| < c*pi` (`c = m + n - p > 0`),
/// where its Mellin–Barnes integral converges and it has no singular point; or on
/// the edge of the sector, which holds the singular point `|z| = 1`, `arg z = (p -
/// m - n)*pi` (mod `2*pi`), up to that point when the integrand is integrable
/// there (the exponent `sum(a) - sum(b) - 1 > -1`). Elsewhere (`c <= 0`) the
/// function is defined apart inside and outside the unit circle, by different
/// series, which are not continuations of each other
/// (`_regular_on_the_segment`).
fn regular_on_the_segment(g: &Basic, eta: &Basic, end: &Basic) -> R {
    let (p, m, n) = (g_ap(g).len() as i64, g_bm(g).len() as i64, g_an(g).len() as i64);
    let radius: Basic = m2(&unpolarify(&abs_(eta)?, false)?, end)?;
    let inside: Basic = lt(&radius, &one())?;
    let c_star: i64 = m + n - p;
    if c_star <= 0 {
        return Ok(inside);
    }
    let theta: Basic = abs_(&unbranched_argument(eta)?)?;
    let total: Basic = s2(&add_n(&g_ap(g))?, &add_n(&g_bq(g))?)?;
    let half_opening: Basic = m2(&int(c_star), &pi())?;
    let in_sector: Basic = lt(&theta, &half_opening)?;
    let edge: Basic = and_(&[
        eq(&theta, &half_opening)?,
        eq(&radius, &one())?,
        gt(&re(&total)?, &zero())?,
    ]);
    Ok(or_(&[inside, in_sector, edge]))
}

/// The integral of `x**sigma*g` over `(0, upper)` (`upper > 0`) and the condition
/// under which it holds; `None` when the theorem does not apply (`p > q`, an
/// exponent of unknown sign) (`_term_up_to`).
fn term_up_to(g: &Basic, sigma: &Basic, x: &Basic, upper: &Basic) -> Found {
    let mut g: Basic = g.clone();
    let Some((mut eta, mut b)) = monomial_of(&g_argument(&g), x)? else {
        return Ok(None);
    };
    if yes(&b, Predicate::extended_negative) {
        g = flip_g(&g)?;
        let Some(flipped) = monomial_of(&g_argument(&g), x)? else {
            return Ok(None);
        };
        (eta, b) = flipped;
    }
    if !positive_(&b) || eta == zero() {
        return Ok(None);
    }
    let (p, q) = (g_ap(&g).len(), g_bq(&g).len());
    if p > q {
        return Ok(None);
    }
    // t = x**b: the integral of t**(alpha - 1)*g(eta*t)/b over (0, upper**b)
    let alpha: Basic = ((ex(sigma) + 1) / &b).get()?;
    let end: Basic = p2(upper, &b)?;
    let mut an: Vec<Basic> = vec![s2(&one(), &alpha)?];
    an.extend(g_an(&g));
    let mut bother: Vec<Basic> = g_bother(&g);
    bother.push(ng(&alpha)?);
    let h: Basic = match g_(&an, &g_aother(&g), &g_bm(&g), &bother, &m2(&eta, &end)?) {
        Ok(h) => h,
        // parameters which the G-function refuses (an a_j - b_k a positive integer)
        Err(e) if is_value_error(&e) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut conditions: Vec<Basic> = Vec::new();
    for c in g_bm(&g) {
        conditions.push(gt(&re(&a2(&alpha, &c)?)?, &zero())?);
    }
    if p == q {
        conditions.push(regular_on_the_segment(&g, &eta, &end)?);
    }
    let value: Basic = (ex(p2(&end, &alpha)) * h / &b).get()?;
    Ok(Some((value, and_(&conditions))))
}

/// The integral of `f`, a sum of single G-functions times powers of `x`, over `(0,
/// upper)` (section 1 of the module documentation) (`_one_g_up_to`).
fn one_g_up_to(f: &Basic, x: &Basic, upper: &Basic) -> Found {
    let (fac, po, rest) = split_mul(f, x)?;
    let Some((_, sigma)) = monomial_of(&po, x)? else {
        return Ok(None);
    };
    if rest == one() {
        // a power: the representation of the constant would be two
        // G-functions with their singular point at 1
        let next: Basic = a2(&sigma, &one())?;
        let value: Basic = my_unpolarify(&(ex(fac) * p2(upper, &next) / &next).get()?)?;
        return Ok(Some((value, my_unpolarify_cond(&gt(&re(&sigma)?, &int(-1))?)?)));
    }
    let Some((fac, po, terms, mut cond)) = rewrite1(f, x, false)? else {
        return Ok(None);
    };
    let Some((_, sigma)) = monomial_of(&po, x)? else {
        return Ok(None);
    };
    let mut total: Basic = zero();
    for (c, s, g) in &terms {
        if *c == zero() {
            continue;
        }
        let Some((value, more)) = term_up_to(g, &a2(&sigma, s)?, x, upper)? else {
            return Ok(None);
        };
        total = a2(&total, &m2(c, &value)?)?;
        cond = and_(&[cond, more]);
        if is_false(&cond) {
            return Ok(None);
        }
    }
    let cond: Basic = my_unpolarify_cond(&cond)?;
    if is_false(&cond) {
        return Ok(None);
    }
    let value: Basic = my_unpolarify(&hyperexpand(&m2(&fac, &total)?)?)?;
    let mut conditions: Vec<Basic> = vec![cond];
    conditions.extend(lower_parameters_defined(&value)?);
    Ok(Some((value, and_(&conditions))))
}

/// The integral of `f` over `(0, upper)` when `f*Heaviside(upper - x)` is one
/// G-function of the table (`(1 - x**2)**a*Heaviside(1 - x)`,
/// `log(x)**n*Heaviside(1 - x)`): its integral over `(0, oo)`, a quotient of gamma
/// functions (`_heaviside_one_g`).
fn heaviside_one_g(f: &Basic, x: &Basic, upper: &Basic) -> Found {
    let mut x: Basic = x.clone();
    let mut h: Basic = m2(f, &heaviside(&s2(upper, &x)?)?)?;
    if rewrite1(&h, &x, false)?.is_none() {
        // the argument x**b of the G-function made x: sqrt(1 - x**2) is
        // sqrt(1 - t)/(2*sqrt(t)), whose Heaviside form is in the table
        let Some(found) = rewrite1(f, &x, false)? else {
            return Ok(None);
        };
        let [(_, _, g)] = found.2.as_slice() else {
            return Ok(None);
        };
        let Some((_, b)) = monomial_of(&g_argument(g), &x)? else {
            return Ok(None);
        };
        if b == one() || !positive_(&b) {
            return Ok(None);
        }
        let t: Basic = dummy("t", "meijer-heaviside-power", f, true);
        let inverse: Basic = d2(&one(), &b)?;
        let moved: Basic = subs(f, &x, &p2(&t, &inverse)?)?;
        let jacobian: Basic = p2(&t, &s2(&inverse, &one())?)?;
        h = (ex(moved) * jacobian / &b * heaviside(&s2(&p2(upper, &b)?, &t)?)).get()?;
        x = t;
        if rewrite1(&h, &x, false)?.is_none() {
            return Ok(None);
        }
    }
    Ok(possible(meijerint_definite_4(&h, &x, false)?))
}

/// The integral over `(0, upper)` of one G-function: in its Heaviside form, else by
/// the incomplete Mellin transform (`_up_to`).
fn up_to(f: &Basic, x: &Basic, upper: &Basic) -> Found {
    match heaviside_one_g(f, x, upper)? {
        Some(found) => Ok(Some(found)),
        None => one_g_up_to(f, x, upper),
    }
}

/// The integral of `f` over `(0, upper)`, `upper > 0`: by the theorem for one
/// G-function (each form of [`guess_expansion`], then term by term), then (with
/// `heaviside_form`) by the product theorem for `f*Heaviside(upper - x)` over `(0,
/// oo)` (`integral_up_to`).
pub fn integral_up_to(f: &Basic, x: &Basic, upper: &Basic, heaviside_form: bool) -> Found {
    let d: Basic = dummy("x", "meijer-up-to", f, true);
    let f: Basic = subs(f, x, &d)?;
    let x: &Basic = &d;
    if f == zero() {
        return Ok(Some((zero(), true_())));
    }
    // (an end of unknown sign, abs(c): the Heaviside form alone)
    if positive_(upper) {
        for g in guess_expansion(&f)? {
            let mut found = up_to(&g, x, upper)?;
            if found.is_none() && g.is_add() {
                found = termwise_up_to(&g, x, upper, heaviside_form)?;
            }
            if found.is_some() {
                return Ok(found);
            }
        }
    }
    if !heaviside_form {
        return Ok(None);
    }
    meijerint_definite_2(&m2(&f, &heaviside(&s2(upper, x)?)?)?, x)
}

/// `_termwise_up_to`.
fn termwise_up_to(g: &Basic, x: &Basic, upper: &Basic, heaviside_form: bool) -> Found {
    let mut values: Vec<Basic> = Vec::new();
    let mut conditions: Vec<Basic> = Vec::new();
    for t in g.args() {
        let mut found = up_to(t, x, upper)?;
        if found.is_none() && heaviside_form {
            found = meijerint_definite_4(&m2(t, &heaviside(&s2(upper, x)?)?)?, x, false)?;
        }
        let Some((value, condition)) = possible(found) else {
            return Ok(None);
        };
        values.push(value);
        conditions.push(condition);
    }
    let condition: Basic = and_(&conditions);
    if is_false(&condition) {
        return Ok(None);
    }
    Ok(Some((add_n(&values)?, condition)))
}

// ---------------------------------------------------------------------------
// finite ranges and half lines

/// The real points among `points` (and 0), those in `[lower, upper]` first, then by
/// their distance to the range (`_real_points`).
fn real_points(points: &[Basic], lower: &Basic, upper: &Basic) -> PolyResult<Vec<Basic>> {
    let mut keyed: Vec<(bool, f64, Basic)> = Vec::new();
    for c in points.iter().chain(std::iter::once(&zero())) {
        if !yes(c, Predicate::extended_real) || keyed.iter().any(|(_, _, other)| other == c) {
            continue;
        }
        let before: Basic = s2(lower, c)?;
        let is_before: bool = positive_(&before);
        // (only points whose place in the range is known)
        if !(c == lower || c == upper || is_before || positive_(&s2(c, lower)?)) {
            continue;
        }
        let mut distance: Basic = zero();
        let mut is_after: bool = false;
        if !is_plus_infinity(upper) {
            let after: Basic = s2(c, upper)?;
            is_after = positive_(&after);
            if is_after {
                distance = after;
            }
        }
        if is_before {
            distance = before;
        }
        let number: f64 = if is_rational(&distance) {
            float_of(&distance)
        } else {
            f64::INFINITY
        };
        keyed.push((is_before || is_after, number, c.clone()));
    }
    keyed.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then_with(|| sort_key(&a.2).cmp(&sort_key(&b.2)))
    });
    Ok(keyed.into_iter().map(|(_, _, c)| c).collect())
}

/// A piece `sign*integral(f(c + direction*u), (u, 0, length))` (`Piece`).
type Piece = (i64, Basic, i64, Basic);

/// The integral over `(lower, upper)` (`lower < upper`, finite) as integrals over
/// `(0, d)` of the translations `x = c + u` and the reflections `x = c - u`; `None`
/// when the place of `c` is not known (`_pieces`).
fn pieces_at(c: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<Option<Vec<Piece>>> {
    let piece = |sign_: i64, direction: i64, length: Basic| (sign_, c.clone(), direction, length);
    if c == lower {
        return Ok(Some(vec![piece(1, 1, s2(upper, lower)?)]));
    }
    if c == upper {
        return Ok(Some(vec![piece(1, -1, s2(upper, lower)?)]));
    }
    let (after_lower, before_upper) = (s2(c, lower)?, s2(upper, c)?);
    if positive_(&after_lower) && positive_(&before_upper) {
        return Ok(Some(vec![piece(1, 1, before_upper), piece(1, -1, after_lower)]));
    }
    let before_lower: Basic = s2(lower, c)?;
    if positive_(&before_lower) {
        return Ok(Some(vec![piece(1, 1, before_upper), piece(-1, 1, before_lower)]));
    }
    let after_upper: Basic = s2(c, upper)?;
    if positive_(&after_upper) {
        return Ok(Some(vec![piece(1, -1, after_lower), piece(-1, -1, after_upper)]));
    }
    Ok(None)
}

/// The integral of `f` over the finite range `(lower, upper)`, `lower < upper`
/// real, split at a point of `points` (or 0) into integrals over `(0, d)` of
/// translations and reflections of `f`: the points inside the range first, the
/// theorem for one G-function first, then the Heaviside forms
/// (`finite_integral`).
pub fn finite_integral(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, points: &[Basic]) -> Found {
    if !positive_(&s2(upper, lower)?) {
        return Ok(None);
    }
    let u: Basic = dummy("u", "meijer-finite", f, false);
    // (the first value without a G-function, else the first one: `_preferred`)
    let mut first: Option<ConditionalExpr> = None;
    let candidates: Vec<Basic> = real_points(points, lower, upper)?;
    for heaviside_form in [false, true] {
        for c in &candidates {
            let Some(pieces) = pieces_at(c, lower, upper)? else {
                continue;
            };
            let Some(value) = sum_of_pieces(f, x, &u, &pieces, heaviside_form)? else {
                continue;
            };
            if !has_where(&value.0, &is_meijerg)? {
                return Ok(Some(value));
            }
            first.get_or_insert(value);
        }
    }
    Ok(first)
}

/// `_sum_of_pieces`.
fn sum_of_pieces(f: &Basic, x: &Basic, u: &Basic, pieces: &[Piece], heaviside_form: bool) -> Found {
    let mut total: Basic = zero();
    let mut conditions: Vec<Basic> = Vec::new();
    for (sign_, c, direction, length) in pieces {
        if *length == zero() {
            continue;
        }
        let place: Basic = a2(c, &m2(&int(*direction), u)?)?;
        let found = integral_up_to(&subs(f, x, &place)?, u, length, heaviside_form)?;
        let Some((value, condition)) = possible(found) else {
            return Ok(None);
        };
        total = a2(&total, &m2(&int(*sign_), &value)?)?;
        conditions.push(condition);
    }
    let condition: Basic = and_(&conditions);
    if is_false(&condition) {
        return Ok(None);
    }
    Ok(Some((total, condition)))
}

/// The integral of `f` over `(lower, oo)`, `lower` real, by the routes the
/// Heaviside form misses: for a point `c < lower` the inversion `x = c + 1/u` onto
/// `(0, 1/(lower - c))`, which keeps monomial arguments monomial
/// (`elliptic_k(1/x**2)/x**3` over `(1, oo)`); for a point `c > lower` the sum of
/// the integrals over `(c, oo)` and `(lower, c)` (`half_line_integral`).
pub fn half_line_integral(f: &Basic, x: &Basic, lower: &Basic, points: &[Basic]) -> Found {
    let u: Basic = dummy("u", "meijer-half-line", f, true);
    let mut first: Option<ConditionalExpr> = None;
    for c in real_points(points, lower, &oo())? {
        let before: Basic = s2(lower, &c)?;
        let after: Basic = s2(&c, lower)?;
        let value: Option<ConditionalExpr> = if positive_(&before) {
            let moved: Basic = subs(f, x, &(ex(&c) + (ex(1) / &u).get()).get()?)?;
            let g: Basic = d2(&moved, &p2(&u, &int(2))?)?;
            integral_up_to(&g, &u, &d2(&one(), &before)?, false)?
        } else if positive_(&after) {
            let Some(right) = possible(meijerint_definite_2(&subs(f, x, &a2(&c, &u)?)?, &u)?) else {
                continue;
            };
            let Some(left) = possible(integral_up_to(&subs(f, x, &s2(&c, &u)?)?, &u, &after, true)?) else {
                continue;
            };
            Some((a2(&right.0, &left.0)?, and_(&[right.1, left.1])))
        } else {
            continue;
        };
        let Some(value) = possible(value) else { continue };
        if !has_where(&value.0, &is_meijerg)? {
            return Ok(Some(value));
        }
        first.get_or_insert(value);
    }
    Ok(first)
}

// ---------------------------------------------------------------------------
// substitutions

/// Whether `e` is `c*u**k` (`c` and `k` free of `u`) (`_monomial`).
fn is_monomial(e: &Basic, u: &Basic) -> PolyResult<bool> {
    Ok(monomial_of(e, u)?.is_some())
}

/// Whether the terms of `e` with `u` are monomials, at most `most` of them.
fn monomial_terms(e: &Basic, u: &Basic, most: usize) -> PolyResult<bool> {
    let dependent: Vec<Basic> = add_args(&expand_mul(e)?).into_iter().filter(|t| t.has(u)).collect();
    if dependent.len() > most {
        return Ok(false);
    }
    for t in &dependent {
        if !is_monomial(t, u)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether every function of `e` with `u` has a monomial argument `c*u**k` (an
/// exponential a sum of monomials, a Heaviside function a binomial `c0 + c*u**k`),
/// and every power with `u` a binomial base and an exponent free of `u`: the form
/// in which the table of G-functions applies, the translations aside
/// (`monomial_arguments`).
pub fn monomial_arguments(e: &Basic, u: &Basic) -> PolyResult<bool> {
    for node in e.preorder() {
        if !is_expr(&node) || !node.has(u) {
            continue;
        }
        if node.is_pow() {
            if node.args()[1].has(u) || !monomial_terms(&node.args()[0], u, 1)? {
                return Ok(false);
            }
        } else if is_fn(&node, &[Function::Exp]) {
            if !monomial_terms(&node.args()[0], u, usize::MAX)? {
                return Ok(false);
            }
        } else if is_fn(&node, &[Function::Heaviside]) {
            if !monomial_terms(&node.args()[0], u, 1)? {
                return Ok(false);
            }
        } else if is_function_node(&node) {
            for a in node.args().iter().filter(|a| a.has(u)) {
                if !is_monomial(a, u)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// The coefficients of `e` as a polynomial in `x`, `None` when it is not one
/// (`_polynomial_coefficients`).
fn polynomial_coefficients(e: &Basic, x: &Basic) -> PolyResult<Option<BTreeMap<i64, Basic>>> {
    let mut coefficients: BTreeMap<i64, Basic> = BTreeMap::new();
    for term in add_args(&expand(e)?) {
        let Some((c, k)) = monomial_of(&term, x)? else {
            return Ok(None);
        };
        let Some(k) = int_value(&k).filter(|k| *k >= 0) else {
            return Ok(None);
        };
        let entry: &mut Basic = coefficients.entry(k).or_insert_with(zero);
        *entry = a2(entry, &c)?;
    }
    Ok(Some(coefficients))
}

fn coefficient(coefficients: &BTreeMap<i64, Basic>, k: i64) -> Basic {
    coefficients.get(&k).cloned().unwrap_or_else(zero)
}

/// The arguments of the functions of `f` with `x` and the bases of its powers with
/// `x`, with the subexpressions of them (`_inner_arguments`).
fn inner_arguments(f: &Basic, x: &Basic) -> Vec<Basic> {
    let mut found: Vec<Basic> = Vec::new();
    for node in f.preorder() {
        if !is_expr(&node) || !node.has(x) {
            continue;
        }
        let parts: Vec<Basic> = if node.is_pow() {
            vec![node.args()[0].clone()]
        } else if is_function_node(&node) {
            node.args().iter().filter(|a| a.has(x)).cloned().collect()
        } else {
            continue;
        };
        for part in parts {
            for sub in part.preorder() {
                if is_expr(&sub) && sub.has(x) && !found.contains(&sub) {
                    found.push(sub);
                }
            }
        }
    }
    found
}

/// `_ordered_range`.
fn ordered_range(lower: &Basic, upper: &Basic) -> PolyResult<bool> {
    Ok(lower == upper || positive_(&s2(upper, lower)?) || is_minus_infinity(lower) || is_plus_infinity(upper))
}

/// Whether the range is right of `c`, `c` its lower end or below it.
fn is_right_of(c: &Basic, lower: &Basic) -> PolyResult<bool> {
    Ok(!is_minus_infinity(lower) && (lower == c || positive_(&s2(lower, c)?)))
}

/// Whether the range is left of `c`, `c` its upper end or above it.
fn is_left_of(c: &Basic, upper: &Basic) -> PolyResult<bool> {
    Ok(!is_plus_infinity(upper) && (upper == c || positive_(&s2(c, upper)?)))
}

/// `u = (x - x0)**2 + d` for each quadratic `a*((x - x0)**2 + d)` of the arguments
/// of `f`; on each side of `x0` `x = x0 +- sqrt(u - d)`, `dx = +-du/(2*sqrt(u -
/// d))` (`_quadratic_changes`).
fn quadratic_changes(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, u: &Basic) -> PolyResult<Vec<Change>> {
    let mut changes: Vec<Change> = Vec::new();
    let mut seen: Vec<(Basic, Basic)> = Vec::new();
    for inner in inner_arguments(f, x) {
        let Some(coefficients) = polynomial_coefficients(&inner, x)? else {
            continue;
        };
        let c2: Basic = coefficient(&coefficients, 2);
        if coefficients.keys().any(|k| *k > 2) || c2 == zero() {
            continue;
        }
        let (c1, c0) = (coefficient(&coefficients, 1), coefficient(&coefficients, 0));
        let x0: Basic = (-ex(&c1) / (ex(2) * &c2).get()).get()?;
        let d: Basic = (ex(&c0) / &c2 - ex(&x0).pow(2).get()).get()?;
        if d == zero()
            || seen.iter().any(|(a, b)| *a == x0 && *b == d)
            || !yes(&x0, Predicate::extended_real)
            || !yes(&d, Predicate::extended_real)
        {
            continue;
        }
        seen.push((x0.clone(), d.clone()));
        let sides: Vec<(i64, Basic, Basic)> = if is_right_of(&x0, lower)? {
            vec![(1, lower.clone(), upper.clone())]
        } else if is_left_of(&x0, upper)? {
            vec![(-1, lower.clone(), upper.clone())]
        } else if (is_minus_infinity(lower) || positive_(&s2(&x0, lower)?))
            && (is_plus_infinity(upper) || positive_(&s2(upper, &x0)?))
        {
            vec![(-1, lower.clone(), x0.clone()), (1, x0.clone(), upper.clone())]
        } else {
            continue;
        };
        let image = |end: &Basic| -> R {
            if is_plus_infinity(end) || is_minus_infinity(end) {
                return Ok(oo());
            }
            ((ex(end) - &x0).pow(2) + &d).get()
        };
        let mut pieces: Vec<Substitution> = Vec::new();
        for (sign_, left, right) in sides {
            let root: Basic = sqrt(&s2(u, &d)?)?;
            let place: Basic = (ex(&x0) + (ex(sign_) * &root).get()).get()?;
            let rule: [(Basic, Basic); 1] = [(inner.clone(), m2(&c2, u)?)];
            let g: Basic = d2(&replaced(f, x, &place, u, &rule)?, &m2(&int(2), &root)?)?;
            // (left of x0 u decreases with x)
            let (from, to) = if sign_ > 0 { (left, right) } else { (right, left) };
            pieces.push(Substitution {
                integrand: g,
                variable: u.clone(),
                lower: image(&from)?,
                upper: image(&to)?,
            });
        }
        changes.push(("quadratic", pieces));
    }
    Ok(changes)
}

/// `u = 1/(x - x1)` for each linear fractional argument `(a*x + b)/(x - x1)` of
/// `f`, on a range on one side of `x1` (`_fractional_changes`).
fn fractional_changes(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, u: &Basic) -> PolyResult<Vec<Change>> {
    let mut changes: Vec<Change> = Vec::new();
    let mut seen: Vec<Basic> = Vec::new();
    for inner in inner_arguments(f, x) {
        let (numerator, denominator) = as_numer_denom(&cancel(&inner)?)?;
        let top = polynomial_coefficients(&numerator, x)?;
        let bottom = polynomial_coefficients(&denominator, x)?;
        let (Some(top), Some(bottom)) = (top, bottom) else {
            continue;
        };
        let (b0, b1) = (coefficient(&bottom, 0), coefficient(&bottom, 1));
        if top.keys().chain(bottom.keys()).any(|k| *k > 1) || b0 == zero() || b1 == zero() {
            continue;
        }
        let x1: Basic = (-ex(b0) / b1).get()?;
        if seen.contains(&x1) || !yes(&x1, Predicate::extended_real) {
            continue;
        }
        seen.push(x1.clone());
        let sign_: i64 = if is_right_of(&x1, lower)? {
            1
        } else if is_left_of(&x1, upper)? {
            -1
        } else {
            continue;
        };
        // x = x1 + sign/u, dx = -sign*du/u**2, u = sign/(x - x1) > 0:
        // u decreases with x right of x1 and increases left of it
        let image = |end: &Basic| -> R {
            if is_plus_infinity(end) || is_minus_infinity(end) {
                return Ok(zero());
            }
            if *end == x1 {
                return Ok(oo());
            }
            d2(&int(sign_), &s2(end, &x1)?)
        };
        let place: Basic = (ex(&x1) + (ex(sign_) / u).get()).get()?;
        let g: Basic = d2(&replaced(f, x, &place, u, &[])?, &p2(u, &int(2))?)?;
        let (from, to) = if sign_ > 0 { (upper, lower) } else { (lower, upper) };
        changes.push((
            "fractional",
            vec![Substitution {
                integrand: g,
                variable: u.clone(),
                lower: image(from)?,
                upper: image(to)?,
            }],
        ));
    }
    Ok(changes)
}

/// `u = exp(-k*x)` (`k > 0`) when `x` enters `f` through exponentials `exp(c*x +
/// ...)` (hyperbolic functions and powers `b**(c*x)` written so) and polynomials:
/// `x = -log(u)/k`, `dx = -du/(k*u)` (`_exponential_changes`).
fn exponential_changes(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic, u: &Basic) -> PolyResult<Vec<Change>> {
    const HYPERBOLIC: [Function; 6] = [
        Function::Sinh,
        Function::Cosh,
        Function::Tanh,
        Function::Coth,
        Function::Sech,
        Function::Csch,
    ];
    let mut f: Basic = f.clone();
    if has_heads(&f, &HYPERBOLIC) {
        f = rewrite_hyperbolics_as_exp(&f)?;
    }
    f = replace_where(&f, &|n| n.is_pow() && n.args()[1].has(x) && !n.args()[0].has(x), &|n| {
        exp(&m2(&n.args()[1], &log(&n.args()[0])?)?)
    })?;
    let is_exponential = |n: &Basic| is_fn(n, &[Function::Exp]) && n.has(x);
    let mut rate: Option<Basic> = None;
    'nodes: for node in sorted(atoms_where(&f, &is_exponential)) {
        for term in add_args(&node.args()[0]) {
            if let Some((c, _)) = monomial_of(&term, x)?.filter(|m| m.1 == one()) {
                rate = Some(c);
                break 'nodes;
            }
        }
    }
    let Some(mut k) = rate else { return Ok(Vec::new()) };
    if yes(&k, Predicate::extended_negative) {
        k = ng(&k)?;
    }
    if !positive_(&k) {
        return Ok(Vec::new());
    }
    let image = |node: &Basic| -> R {
        // exp(c*x + rest) = u**(-c/k)*exp(rest), bottom up
        let mut slope: Basic = zero();
        let mut rest: Vec<Basic> = Vec::new();
        for term in add_args(&node.args()[0]) {
            match monomial_of(&term, x)? {
                Some((c, power)) if power == one() => slope = a2(&slope, &c)?,
                _ => rest.push(term),
            }
        }
        let power: Basic = p2(u, &(-ex(slope) / &k).get()?)?;
        m2(&powdenest(&power)?, &exp(&add_n(&rest)?)?)
    };
    let written: Basic = replace_where(&f, &is_exponential, &image)?;
    let place: Basic = (-ex(log(u)) / &k).get()?;
    let g: Basic = d2(&replaced(&written, x, &place, u, &[])?, &m2(&k, u)?)?;
    if g.has(x) {
        return Ok(Vec::new());
    }
    let end_image = |end: &Basic| -> R {
        if is_plus_infinity(end) {
            return Ok(zero());
        }
        if is_minus_infinity(end) {
            return Ok(oo());
        }
        exp(&(-ex(&k) * end).get()?)
    };
    // u decreases with x
    Ok(vec![(
        "exponential",
        vec![Substitution {
            integrand: g,
            variable: u.clone(),
            lower: end_image(upper)?,
            upper: end_image(lower)?,
        }],
    )])
}

fn powdenest(e: &Basic) -> R {
    crate::simplify::powsimp::powdenest(e, false, false)
}

/// `f` with the subexpressions of `rule` replaced, then `x` by `value`, the
/// arguments of its functions and the bases of its powers cancelled (`1/(u + 1/u)`
/// is `u/(u**2 + 1)`), the powers denested (`_replaced`).
fn replaced(f: &Basic, x: &Basic, value: &Basic, u: &Basic, rule: &[(Basic, Basic)]) -> R {
    let mut g: Basic = if rule.is_empty() { f.clone() } else { xreplace(f, rule)? };
    g = subs(&g, x, value)?;
    let chosen = |n: &Basic| (n.is_pow() || (is_expr(n) && is_function_node(n))) && n.has(u);
    let tidy = |node: &Basic| -> R {
        if node.is_pow() {
            let (base, exponent) = (cancel(&node.args()[0])?, &node.args()[1]);
            if is_integer_node(exponent) {
                let (numerator, denominator) = as_numer_denom(&base)?;
                return d2(&p2(&numerator, exponent)?, &p2(&denominator, exponent)?);
            }
            return p2(&powdenest(&base)?, exponent);
        }
        if is_function_node(node) {
            let mut args: Vec<Basic> = Vec::new();
            for a in node.args() {
                args.push(if a.has(u) { cancel(a)? } else { a.clone() });
            }
            return rebuild_evaluated(node, args);
        }
        Ok(node.clone())
    };
    powdenest(&replace_where(&g, &chosen, &tidy)?)
}

/// The changes of variable which make the arguments of `f` monomials: each a name
/// and the pieces (integrals over ranges in the new variable) whose sum is the
/// integral of `f` over `(lower, upper)`; empty when the arguments of `f` are
/// monomials already ([`monomial_arguments`]) or no change applies
/// (`substitutions`).
pub fn substitutions(f: &Basic, x: &Basic, lower: &Basic, upper: &Basic) -> PolyResult<Vec<Change>> {
    if monomial_arguments(f, x)? || !ordered_range(lower, upper)? {
        return Ok(Vec::new());
    }
    let u: Basic = dummy("u", "meijer-substitution", f, false);
    let mut all: Vec<Change> = quadratic_changes(f, x, lower, upper, &u)?;
    all.extend(fractional_changes(f, x, lower, upper, &u)?);
    all.extend(exponential_changes(f, x, lower, upper, &u)?);
    let mut changes: Vec<Change> = Vec::new();
    'changes: for (name, pieces) in all {
        for p in &pieces {
            if p.integrand.has(x) || !monomial_arguments(&p.integrand, &u)? {
                continue 'changes;
            }
        }
        changes.push((name, pieces));
    }
    Ok(changes)
}

// ---------------------------------------------------------------------------
// the cases of the parameters

/// The integral of the problem with a parameter replaced (in the integrand and the
/// ends) by the theorems, without cases (`Integrator`).
pub type Integrator<'a> = &'a dyn Fn(&[(Basic, Basic)]) -> PolyResult<Option<ConditionalExpr>>;

/// The value of a case, under a tenth of the time limit (`_case_budget`), without a
/// G-function.
fn case_value(integrate: Integrator, rule: &[(Basic, Basic)]) -> Found {
    let budget: Option<f64> = crate::settings::settings().timeout.map(|t| t / 10.0);
    let found = crate::timeout::attempt_within(budget, || integrate(rule))?.flatten();
    Ok(possible(found).filter(|f| !has_g(&f.0)))
}

/// The roots in `p` of the numerator of `e` when it is a polynomial of degree 1 or 2
/// in `p`, those which the assumptions on `p` allow (a positive `p` takes the roots
/// known positive) (`_roots_in`).
pub fn roots_in(e: &Basic, p: &Basic) -> PolyResult<Vec<Basic>> {
    let (numerator, _) = as_numer_denom(&cancel(e)?)?;
    let Some(coefficients) = polynomial_coefficients(&numerator, p)? else {
        return Ok(Vec::new());
    };
    if coefficients.values().any(|c| c.has(p)) {
        return Ok(Vec::new());
    }
    let degree: i64 = coefficients
        .iter()
        .filter(|(_, c)| **c != zero())
        .map(|(k, _)| *k)
        .max()
        .unwrap_or(0);
    let (c0, c1) = (coefficient(&coefficients, 0), coefficient(&coefficients, 1));
    let roots: Vec<Basic> = if degree == 1 {
        vec![(-ex(&c0) / &c1).get()?]
    } else if degree == 2 {
        let c2: Basic = coefficient(&coefficients, 2);
        let discriminant: E = ex(&c1).pow(2) - (ex(4) * &c2 * &c0).get();
        let root: Basic = sqrt(&discriminant.get()?)?;
        let twice: Basic = m2(&int(2), &c2)?;
        vec![
            ((-ex(&c1) + &root) / &twice).get()?,
            ((-ex(&c1) - &root) / &twice).get()?,
        ]
    } else {
        return Ok(Vec::new());
    };
    let mut kept: Vec<Basic> = Vec::new();
    for root in roots {
        let value: Basic = if is_number(&root) && has_any(&root, &|n| n.is_pow()) {
            // (sympy/sympy#32178, LT3 of sympy/sympy#32173: the root 1 - I/2
            // of s**2 + (1/2 + I)**2 was -(-24 + 32*I)*sqrt(1200 + 1600*I)/1600,
            // whose Eq with a number is not decided)
            expand(&crate::simplify::sqrtdenest::sqrtdenest(&root, 3)?)?
        } else {
            root
        };
        let refused: bool = [
            Predicate::extended_positive,
            Predicate::extended_negative,
            Predicate::extended_real,
        ]
        .into_iter()
        .any(|fact| yes(p, fact) && !yes(&value, fact));
        if !refused && !kept.contains(&value) {
            kept.push(value);
        }
    }
    Ok(kept)
}

/// The expressions `e` whose zeros are isolated values of the parameters which the
/// value or its condition leaves out: `lhs - rhs` of the inequations `Ne(lhs, rhs)`
/// of the condition, `z - 1` for an unevaluated G-function of a positive argument
/// `z` (the case `|z| = 1` of the expansions of `hyperexpand`, between `|z| < 1` and
/// `|z| > 1`) (`_isolated_equations`).
fn isolated_equations(value: &Basic, condition: &Basic) -> PolyResult<Vec<Basic>> {
    let mut found: Vec<Basic> = Vec::new();
    let is_ne = |n: &Basic| is_relational(n) && matches!(rel_op(n), RelOp::Ne);
    for node in sorted(atoms_where(condition, &is_ne)) {
        found.push(s2(&node.args()[0], &node.args()[1])?);
    }
    for node in sorted(atoms_where(value, &is_meijerg)) {
        if g_ap(&node).len() == g_bq(&node).len() {
            let z: Basic = unpolarify(&g_argument(&node), false)?;
            if !z.free_symbols().is_empty() && positive_(&z) {
                found.push(s2(&z, &one())?);
            }
        }
    }
    Ok(found)
}

/// `condition` with its equations and inequations between numbers decided:
/// exactly when the difference expands to 0, numerically when it is reliably
/// not 0 (sympy/sympy#32178, LT3 of sympy/sympy#32173: the integral of
/// `bessely(0, (1/2 + I)*x)*exp(-s*x)` at its isolated value `s = 1 - I/2`,
/// where it diverges, kept the condition `Ne((-1 + I/2)**2/(1/2 + I)**2, -1)`,
/// which is false) (`_numbers_decided`).
pub fn numbers_decided(condition: &Basic) -> R {
    let mut rule: Vec<(Basic, Basic)> = Vec::new();
    let is_equation = |n: &Basic| is_relational(n) && matches!(rel_op(n), RelOp::Eq | RelOp::Ne);
    for node in atoms_where(condition, &is_equation) {
        if !node.free_symbols().is_empty() {
            continue;
        }
        let equation: bool = matches!(rel_op(&node), RelOp::Eq);
        let difference: Basic = expand(&s2(&node.args()[0], &node.args()[1])?)?;
        if difference == zero() {
            rule.push((node, boolean(equation)));
            continue;
        }
        if let Some((x, y)) = crate::numeric::reliable_complex(&difference, 15, &[]) {
            if x.hypot(y) > 1e-10 {
                rule.push((node, boolean(!equation)));
            }
        }
    }
    if rule.is_empty() {
        return Ok(condition.clone());
    }
    subs_map(condition, &rule)
}

/// The largest number of isolated values which get a case (`limit`).
const ISOLATED_VALUES: usize = 2;

/// `found` with the cases of the isolated values of the parameters where its
/// condition or its value fail ([`isolated_equations`]), each computed at the
/// point, `Eq` first: `sin(a*x)*cos(b*x)/x` over `(0, oo)` has the case `a = b`,
/// where the generic value has a G-function of argument 1 and the condition
/// `a**2/b**2 != 1`. At most [`ISOLATED_VALUES`] cases, each under a tenth of the
/// time limit (`isolated_value_cases`).
pub fn isolated_value_cases(
    found: ConditionalExpr,
    parameters: &[Basic],
    integrate: Integrator,
) -> PolyResult<ConditionalExpr> {
    let mut pairs: Vec<(Basic, Basic)> = Vec::new();
    let mut conditions: Vec<Basic> = Vec::new();
    let mut seen: Vec<(Basic, Basic)> = Vec::new();
    for equation in isolated_equations(&found.0, &found.1)? {
        let Some(p) = parameters.iter().find(|p| equation.has(p)) else {
            continue;
        };
        for root in roots_in(&equation, p)? {
            let rule: (Basic, Basic) = (p.clone(), root);
            if pairs.len() >= ISOLATED_VALUES || seen.contains(&rule) {
                continue;
            }
            seen.push(rule.clone());
            let Some((value, condition)) = case_value(integrate, std::slice::from_ref(&rule))? else {
                continue;
            };
            if is_false(&numbers_decided(&condition)?) {
                continue;
            }
            let at: Basic = eq(p, &rule.1)?;
            pairs.push((value, at.clone()));
            conditions.push(and_(&[at, condition]));
        }
    }
    if pairs.is_empty() {
        return Ok(found);
    }
    pairs.push((found.0, true_()));
    conditions.push(found.1);
    Ok((piecewise(&pairs)?, or_(&conditions)))
}

/// `found` with the cases of the sign of a real parameter `r` when its condition
/// holds for one sign only (`sin(r*x)/x` over `(0, oo)`, `r > 0`): the value at `r =
/// 0`, the generic value on its side, the value of the problem at `r = -t` (`t > 0`)
/// on the other side, each computed and kept when found, under a tenth of the time
/// limit (`sign_cases`).
pub fn sign_cases(found: ConditionalExpr, parameters: &[Basic], integrate: Integrator) -> PolyResult<ConditionalExpr> {
    let (value, condition) = &found;
    if is_true(condition) {
        return Ok(found);
    }
    for r in parameters {
        if !yes(r, Predicate::extended_real)
            || is(r, Predicate::extended_positive).is_some()
            || is(r, Predicate::extended_negative).is_some()
            || is(r, Predicate::zero).is_some()
        {
            continue;
        }
        let t: Basic = Dummy::new(
            &crate::integrals::antiderivative::symbol_name(r),
            &[(Predicate::positive, true)],
        )
        .0;
        let holds_at =
            |place: &Basic| -> PolyResult<bool> { Ok(is_true(&my_unpolarify_cond(&subs(condition, r, place)?)?)) };
        let side: i64 = if holds_at(&t)? {
            1
        } else if holds_at(&ng(&t)?)? {
            -1
        } else {
            continue;
        };
        let other = case_value(integrate, &[(r.clone(), m2(&int(-side), &t)?)])?;
        let at_zero = case_value(integrate, &[(r.clone(), zero())])?;
        let (above, below) = (gt(r, &zero())?, lt(r, &zero())?);
        let (generic_side, other_side) = if side > 0 { (above, below) } else { (below, above) };
        // (the three signs, each case found where it is defined: every real r)
        let whole: bool = [&at_zero, &other]
            .iter()
            .all(|case| case.as_ref().is_some_and(|c| is_true(&c.1)));
        let mut pairs: Vec<(Basic, Basic)> = Vec::new();
        let mut conditions: Vec<Basic> = vec![generic_side.clone()];
        if let Some((v, c)) = at_zero {
            let at: Basic = eq(r, &zero())?;
            pairs.push((v, at.clone()));
            conditions.push(and_(&[at, c]));
        }
        pairs.push((value.clone(), generic_side));
        if let Some((v, c)) = other {
            let back: [(Basic, Basic); 1] = [(t, m2(&int(-side), r)?)];
            pairs.push((xreplace(&v, &back)?, other_side.clone()));
            conditions.push(and_(&[other_side, xreplace(&c, &back)?]));
        }
        if pairs.len() == 1 {
            return Ok(found);
        }
        let total: Basic = if whole { true_() } else { or_(&conditions) };
        return Ok((piecewise(&pairs)?, total));
    }
    Ok(found)
}
